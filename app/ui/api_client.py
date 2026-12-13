import re
from urllib.parse import urlparse

import httpx


ID_PATTERN = re.compile(r"^[a-fA-F0-9]{32}$")


class PortalAPIError(RuntimeError):
    pass


def valid_id(value):
    return bool(ID_PATTERN.fullmatch((value or "").strip()))


class PortalAPI:
    def __init__(self, base_url, token, transport=None):
        base = (base_url or "").strip().rstrip("/")
        parsed = urlparse(base)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
            raise PortalAPIError("仅允许本机 FastAPI 地址，如 http://127.0.0.1:8000")
        try:
            if parsed.port is None:
                raise ValueError('missing port')
        except ValueError as exc:
            raise PortalAPIError("请填写完整的本地 FastAPI 地址和端口，例如 :8000") from exc
        if not (token or "").strip():
            raise PortalAPIError("请先在左侧填写 FastAPI 访问 Token")
        self.base = base
        self.token = token.strip()
        self.transport = transport  # 仅供测试 MockTransport 注入

    def request(self, method, path, payload=None):
        if not path.startswith("/api/") or "?" in path or "#" in path:
            raise PortalAPIError("无效的 API 路径")
        try:
            with httpx.Client(
                timeout=httpx.Timeout(600, connect=5),
                trust_env=False,
                follow_redirects=False,
                transport=self.transport,
            ) as client:
                response = client.request(
                    method, self.base + path,
                    headers={"Authorization": "Bearer " + self.token},
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise PortalAPIError("请求超时，请检查 FastAPI 运行日志和工具执行耗时") from exc
        except httpx.HTTPError as exc:
            raise PortalAPIError("无法连接到 FastAPI，请确认服务已在本机 8000 端口运行") from exc
        try:
            body = response.json()
        except ValueError as exc:
            ct = response.headers.get("content-type", "未提供")
            raise PortalAPIError(
                f"HTTP {response.status_code}: 后端返回非 JSON 内容（类型 {ct}）。"
                "请检查 Uvicorn 终端；若 Swagger 正常，请确认本页面使用最新客户端。"
            ) from exc
        if response.status_code >= 400:
            detail = body.get("detail") if isinstance(body, dict) else None
            if response.status_code == 401:
                raise PortalAPIError("API Token 无效：请核对与 FastAPI 终端设置的值是否一致")
            raise PortalAPIError(f"HTTP {response.status_code}: {detail or '请检查后端日志'}")
        if not isinstance(body, dict):
            raise PortalAPIError("后端返回格式异常：预期 JSON 对象")
        return body

    def ready(self):
        return self.request("GET", "/api/ready")

    def chat(self, question, session_id=None):
        payload = {"question": question}
        if session_id:
            if not valid_id(session_id):
                raise PortalAPIError("会话 ID 格式不正确")
            payload["session_id"] = session_id
        return self.request("POST", "/api/chat", payload)

    def session(self, sid):
        if not valid_id(sid):
            raise PortalAPIError("会话 ID 应为 32 位十六进制字符，请从原页面复制")
        return self.request("GET", "/api/sessions/" + sid)

    def review(self, tid):
        if not valid_id(tid):
            raise PortalAPIError("待审任务 ID 格式不正确")
        return self.request("GET", "/api/reviews/" + tid)

    def decide(self, tid, action, comment="", edited_text=""):
        if not valid_id(tid):
            raise PortalAPIError("待审任务 ID 格式不正确")
        if action not in {"approve", "reject", "edit_approve"}:
            raise PortalAPIError("未知的审核决定")
        if action == "reject" and not (comment or "").strip():
            raise PortalAPIError("驳回时必须填写原因")
        if action == "edit_approve" and not (edited_text or "").strip():
            raise PortalAPIError("修改后通过时需要填写完整的修订报告")
        return self.request("POST", "/api/reviews/" + tid + "/decision", {
            "action": action,
            "comment": comment,
            "edited_text": edited_text if action == "edit_approve" else "",
        })

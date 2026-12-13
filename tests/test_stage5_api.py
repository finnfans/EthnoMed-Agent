# -*- coding: utf-8 -*-
"""离线验证 FastAPI 边界、Bearer 鉴权及 4 个端点，绝不联网。"""
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from app.api.server import create_app
from app.api.service import APIError, APISettings

TOKEN = "local-only-test-token-very-long"


class FakeEngine:
    def __init__(self):
        self.pending = {}
        self.call_count = 0

    def start_turn(self, question, session_id=None):
        self.call_count += 1
        if session_id and session_id != "session1":
            raise APIError(404, "会话不存在")
        if "报告" in question:
            self.pending["thread1"] = {"draft": "原始研究草稿", "session_id": "session1"}
            return {"status": "pending_review", "session_id": "session1",
                    "thread_id": "thread1", "answer": None, "tools_called": ["get_drug_treat_records"],
                    "review_reasons": ["综合研究报告待审"]}
        return {"status": "completed", "session_id": "session1", "thread_id": "thread2",
                "answer": "图谱事实查询结果", "tools_called": ["search_direct_treatment"]}

    def get_review(self, thread_id):
        task = self.pending.get(thread_id)
        if task is None:
            raise APIError(404, "待审任务不存在")
        return {"status": "pending_review", "session_id": task["session_id"],
                "thread_id": thread_id, "draft": task["draft"],
                "review_reasons": ["综合研究报告待审"], "tools": ["get_drug_treat_records"]}

    def resume_review(self, thread_id, decision):
        if thread_id not in self.pending:
            raise APIError(404, "待审任务不存在")
        if decision["action"] == "reject" and not decision.get("comment"):
            raise APIError(422, "驳回时必须填写理由")
        self.pending.pop(thread_id)
        return {"status": "completed", "review_status": "approved",
                "session_id": "session1", "thread_id": thread_id,
                "answer": "【人工审核通过】报告", "audit_written": True}


class TestAPIServer(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.client = TestClient(create_app(engine=self.engine, token=TOKEN))
        self.header = {"Authorization": "Bearer " + TOKEN}

    def test_health_does_not_claim_backend_connected(self):
        data = self.client.get("/api/health").json()
        self.assertEqual(data["status"], "alive")
        self.assertFalse(data["backend_verified"])

    def test_auth_required_for_chat_and_review(self):
        for method, path in [("post", "/api/chat"), ("get", "/api/reviews/thread1"),
                             ("post", "/api/reviews/thread1/decision")]:
            kwargs = {"json": {"question": "你好"}} if path == "/api/chat" else {}
            r = getattr(self.client, method)(path, **kwargs)
            self.assertEqual(r.status_code, 401)
        self.assertEqual(self.engine.call_count, 0)
        self.assertEqual(self.client.post("/api/chat", headers={"Authorization": "Bearer wrong"},
                          json={"question": "你好"}).status_code, 401)

    def test_api_lifecycle_chat_review_resume(self):
        r = self.client.post("/api/chat", headers=self.header,
                             json={"question": "请生成卷柏报告"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "pending_review")
        self.assertIsNone(r.json()["answer"])
        r = self.client.get("/api/reviews/thread1", headers=self.header)
        self.assertEqual(r.json()["draft"], "原始研究草稿")
        r = self.client.post("/api/reviews/thread1/decision", headers=self.header,
                             json={"action": "approve", "comment": "审核同意"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["review_status"], "approved")
        self.assertEqual(self.client.get("/api/reviews/thread1", headers=self.header).status_code, 404)
        self.assertEqual(self.client.post("/api/reviews/thread1/decision", headers=self.header,
                          json={"action": "approve"}).status_code, 404)

    def test_validation_and_denial(self):
        r = self.client.post("/api/chat", headers=self.header, json={"question": ""})
        self.assertEqual(r.status_code, 422)
        r = self.client.post("/api/chat", headers=self.header,
                             json={"question": "研究报告", "allow_scoring": True})
        self.assertEqual(r.status_code, 422)  # 客户端不能传服务端授权开关
        self.client.post("/api/chat", headers=self.header, json={"question": "研究报告"})
        r = self.client.post("/api/reviews/thread1/decision", headers=self.header,
                             json={"action": "reject", "comment": ""})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(self.client.get("/api/reviews/thread1", headers=self.header).status_code, 200)
        r = self.client.post("/api/reviews/thread1/decision", headers=self.header,
                             json={"action": "overwrite_score"})
        self.assertEqual(r.status_code, 422)

    def test_short_unset_api_key_rejects_requests(self):
        client = TestClient(create_app(engine=self.engine, token=""))
        self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertEqual(client.post("/api/chat", json={"question": "hello"}).status_code, 503)

    def test_openapi_contains_endpoints(self):
        data = self.client.get("/openapi.json").json()
        self.assertIn("/api/chat", data["paths"])
        self.assertIn("/api/reviews/{thread_id}/decision", data["paths"])


class TestAPISettings(unittest.TestCase):
    def test_permissions_default_to_closed(self):
        env = {"NEO4J_PASSWORD": "fake", "DEEPSEEK_API_KEY": "fake"}
        with patch.dict(os.environ, env, clear=True):
            s = APISettings.from_env()
            self.assertFalse(s.allow_scoring)
            self.assertFalse(s.allow_ingest)
            self.assertTrue(s.review_enabled)
            self.assertEqual(s.candidate_limit, 50)

    def test_config_required_for_real_chat(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(APIError):
                APISettings.from_env()


if __name__ == "__main__":
    unittest.main()

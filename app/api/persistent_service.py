import logging
import os
import sqlite3
from pathlib import Path
from uuid import uuid4

from app.api.service import AgentAPIService, APIError, ROOT
from app.api.prompts import system_prompt
from app.api.state_store import RedisStateStore
from app.agent.review_policy import finalize_review
from app.agent.review_audit import save_review_record

LOG = logging.getLogger(__name__)


class PersistentAgentAPIService(AgentAPIService):
    MAX_HISTORY_MESSAGES = 12

    def __init__(self, settings, graph_factory=None, audit_path=None,
                 redis_client=None, checkpointer=None, checkpoint_path=None):
        super().__init__(settings, graph_factory=graph_factory, audit_path=audit_path)
        try:
            if redis_client is None:
                import redis
                redis_client = redis.Redis.from_url(
                    os.getenv("ETHNOMED_REDIS_URL", "redis://127.0.0.1:6379/0"),
                    decode_responses=True, socket_connect_timeout=3, socket_timeout=5,
                    health_check_interval=30)
            self.state = RedisStateStore(redis_client)
            if not self.state.ping():
                raise RuntimeError("Redis PING 无响应")
        except Exception as exc:
            LOG.exception("Redis initialization failed")
            raise APIError(503, "Redis 连接失败；阶段六不会静默退回 MemorySaver") from exc

        self._checkpoint_conn = None
        if checkpointer is not None:
            self._checkpoint = checkpointer
        else:
            try:
                from langgraph.checkpoint.sqlite import SqliteSaver
                filename = Path(checkpoint_path or os.getenv(
                    "ETHNOMED_CHECKPOINT_DB", str(ROOT / "data/checkpoints/langgraph.sqlite3")))
                filename = filename.resolve()
                filename.parent.mkdir(parents=True, exist_ok=True)
                self._checkpoint_conn = sqlite3.connect(str(filename), check_same_thread=False,
                                                        timeout=30)
                self._checkpoint_conn.execute("PRAGMA busy_timeout=30000")
                self._checkpoint_conn.execute("PRAGMA journal_mode=WAL")
                self._checkpoint = SqliteSaver(self._checkpoint_conn)
                # Fail early if SQLite path not writable; SqliteSaver creates tables lazily.
                self._checkpoint_conn.execute("CREATE TABLE IF NOT EXISTS stage6_healthcheck (id INTEGER)")
                self._checkpoint_conn.commit()
            except Exception as exc:
                LOG.exception("Checkpoint initialization failed")
                raise APIError(503, "SQLite Checkpointer 初始化失败；检查依赖或路径写入权限") from exc

    def readiness(self):
        try:
            if not self.state.ping():
                raise RuntimeError("Redis PING failed")
            if self._checkpoint_conn is not None:
                self._checkpoint_conn.execute("SELECT 1").fetchone()
            return {"status": "ready", "stage": 6,
                    "state": "redis", "checkpoint": "sqlite",
                    "neo4j_verified": False, "deepseek_verified": False}
        except Exception as exc:
            raise APIError(503, "持久化存储暂时不可用，请查看服务端日志") from exc

    @staticmethod
    def _msg_to_json(role: str, text: str) -> dict:
        return {"role": role, "content": text}

    def _load_session(self, session_id):
        try:
            value = self.state.get_session(session_id)
        except Exception as exc:
            raise APIError(503, "无法读取 Redis 会话状态") from exc
        if value is None:
            raise APIError(404, "会话不存在或已过期（默认保存30天）")
        return value

    def get_session(self, session_id):
        with self._lock:
            session = self._load_session(session_id)
            return {"status": "ok", "session_id": session_id,
                    "pending_thread_id": session.get("active_thread_id"),
                    "history": session.get("history", []),
                    "history_is_truncated": bool(session.get("history_is_truncated", False))}

    def start_turn(self, question: str, session_id=None):
        from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
        question = question.strip()
        if not question:
            raise APIError(422, "提问不能为空")
        with self._lock:
            # Fail closed before any costly LLM/tool work if Redis is unavailable.
            try:
                if not self.state.ping():
                    raise RuntimeError("Redis PING failed")
            except Exception as exc:
                raise APIError(503, "Redis 当前不可用；未执行本轮 Agent 任务") from exc
            fresh = not session_id
            sid = session_id or uuid4().hex
            session = ({"history": [], "active_thread_id": None,
                        "history_is_truncated": False} if fresh else self._load_session(sid))
            if session.get("active_thread_id"):
                raise APIError(409, "该会话已有待审核任务，请先在 /api/reviews 中处理")
            tid = uuid4().hex
            history = []
            for entry in session.get("history", [])[-self.MAX_HISTORY_MESSAGES:]:
                if entry.get("role") == "user":
                    history.append(HumanMessage(content=entry.get("content", "")))
                elif entry.get("role") == "assistant":
                    history.append(AIMessage(content=entry.get("content", "")))
            inputs = {
                "messages": [SystemMessage(content=system_prompt(
                    self.settings.allow_scoring, self.settings.allow_ingest))]
                    + history + [HumanMessage(content=question)],
                "tool_rounds": 0,
                "review_enabled": self.settings.review_enabled,
            }
            try:
                graph = self.graph_factory()
                result = graph.invoke(inputs, config={"configurable": {"thread_id": tid},
                                                      "recursion_limit": 20})
            except Exception as exc:
                LOG.exception("Agent stage6 invocation failed, thread_id=%s", tid)
                raise APIError(502, "Agent 后端执行失败；查看 Uvicorn 日志") from exc
            names = self._tool_names(result.get("messages", []))
            interrupts = result.get("__interrupt__") or []
            if interrupts:
                info = interrupts[0].value
                if not isinstance(info, dict) or info.get("kind") != "ethnomed_research_review_v1":
                    raise APIError(500, "收到未知审核中断数据")
                session["active_thread_id"] = tid
                pending = {"session_id": sid, "thread_id": tid, "question": question,
                           "draft": str(info.get("draft", "")),
                           "reasons": list(info.get("reasons", [])),
                           "tools": list(info.get("tools", []))}
                try:
                    self.state.set_pending_and_session(tid, pending, sid, session)
                except Exception as exc:
                    LOG.exception("Failed writing Redis pending metadata")
                    raise APIError(503, "审核检查点可能已保存，但 Redis 待审元数据保存失败") from exc
                return {"status": "pending_review", "session_id": sid,
                        "thread_id": tid, "answer": None,
                        "tools_called": names, "review_reasons": pending["reasons"]}
            answer = str(result["messages"][-1].content)
            old = session.get("history", [])
            new = (old + [self._msg_to_json("user", question),
                          self._msg_to_json("assistant", answer)])
            session["history_is_truncated"] = (session.get("history_is_truncated", False)
                                               or len(new) > self.MAX_HISTORY_MESSAGES)
            session["history"] = new[-self.MAX_HISTORY_MESSAGES:]
            try:
                self.state.set_session(sid, session)
            except Exception as exc:
                raise APIError(503, "Agent 已运行，但 Redis 会话保存失败；勿盲目重试费用操作") from exc
            return {"status": "completed", "session_id": sid, "thread_id": tid,
                    "answer": answer, "tools_called": names}

    def get_review(self, thread_id):
        with self._lock:
            try:
                pending = self.state.get_pending(thread_id)
            except Exception as exc:
                raise APIError(503, "Redis 待审任务读取失败") from exc
            if pending is None:
                raise APIError(404, "待审任务不存在、已完成或已过期")
            return {"status": "pending_review", "thread_id": thread_id,
                    "session_id": pending["session_id"], "draft": pending["draft"],
                    "review_reasons": pending["reasons"], "tools": pending["tools"]}

    def resume_review(self, thread_id, decision):
        from langchain_core.messages import HumanMessage, AIMessage
        from langgraph.types import Command
        with self._lock:
            try:
                cached = self.state.get_result(thread_id)
                if cached is not None:
                    expected = {"approve": "approved", "reject": "rejected",
                                "edit_approve": "edited_approved"}.get(decision.get("action"))
                    if expected != cached.get("review_status"):
                        raise APIError(409, "该审核已经完成，不能再次更改审核决定")
                    return cached
                task = self.state.get_pending(thread_id)
            except APIError:
                raise
            except Exception as exc:
                raise APIError(503, "Redis 审核信息读取失败") from exc
            if task is None:
                raise APIError(404, "待审任务不存在、已完成或已过期")
            try:
                finalize_review(task["draft"], decision)
            except ValueError as exc:
                raise APIError(422, str(exc)) from exc
            sid = task["session_id"]
            session = self._load_session(sid)
            if session.get("active_thread_id") != thread_id:
                raise APIError(409, "会话待审任务与 thread_id 不匹配")
            config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
            try:
                graph = self.graph_factory()  # new graph object, same SQLite checkpointer
                # If process died after checkpoint finish but before Redis update,
                # recover the finished answer rather than resuming twice.
                snapshot = graph.get_state(config)
                saved = snapshot.values or {}
                if saved.get("review_status") in {"approved", "rejected", "edited_approved"}:
                    expected = {"approve": "approved", "reject": "rejected",
                                "edit_approve": "edited_approved"}.get(decision.get("action"))
                    if saved["review_status"] != expected:
                        raise APIError(409, "检查点中的任务已按另一决定完成，不能覆盖")
                    result = saved
                else:
                    result = graph.invoke(Command(resume=decision), config=config)
                if result.get("__interrupt__"):
                    raise RuntimeError("工作流仍在等待审核")
                final_text = str(result["messages"][-1].content)
            except APIError:
                raise
            except Exception as exc:
                LOG.exception("Persistent review resume failed, thread_id=%s", thread_id)
                raise APIError(502, "人工审核恢复失败；Redis 待审记录仍保留") from exc
            new = (session.get("history", [])
                   + [self._msg_to_json("user", task["question"]),
                      self._msg_to_json("assistant", final_text)])
            session["history_is_truncated"] = (session.get("history_is_truncated", False)
                                               or len(new) > self.MAX_HISTORY_MESSAGES)
            session["history"] = new[-self.MAX_HISTORY_MESSAGES:]
            session["active_thread_id"] = None
            response = {"status": "completed", "review_status": result.get("review_status", "unknown"),
                        "session_id": sid, "thread_id": thread_id,
                        "answer": final_text, "audit_written": False}
            try:
                # Audit is best effort but report truthfully. JSONL hash-only audit remains unchanged.
                save_review_record(self.audit_path, thread_id, decision,
                                   task["draft"], final_text, task["reasons"], task["tools"])
                response["audit_written"] = True
            except OSError:
                LOG.exception("Audit write failed, thread_id=%s", thread_id)
            try:
                self.state.finish_review(thread_id, sid, session, response)
            except Exception as exc:
                LOG.exception("Redis finish update failed, thread_id=%s", thread_id)
                raise APIError(503, "审核已执行但 Redis 更新失败；请恢复服务后重试相同审核") from exc
            return response

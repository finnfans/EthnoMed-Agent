# -*- coding: utf-8 -*-
"""Optional REAL LangGraph + SQLite restart test; no external Neo4j/DeepSeek/Redis."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

class FakePipeline:
    def __init__(self, redis_client):
        self.r = redis_client
        self.commands = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def setex(self, *args):
        self.commands.append(("setex", args))
        return self

    def delete(self, *args):
        self.commands.append(("delete", args))
        return self

    def execute(self):
        for action, args in self.commands:
            getattr(self.r, action)(*args)


class FakeRedis:
    def __init__(self):
        self.data = {}

    def ping(self):
        return True

    def get(self, key):
        return self.data.get(key)

    def setex(self, key, ttl, value):
        self.data[key] = value

    def delete(self, key):
        self.data.pop(key, None)

    def pipeline(self, transaction=True):
        return FakePipeline(self)


from app.api.service import APISettings
from app.api.persistent_service import PersistentAgentAPIService


class TestStage6RealGraphRestart(unittest.TestCase):
    def test_real_sqlite_interrupt_restart_resume(self):
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
            from langchain_core.messages import AIMessage
            from langchain_core.tools import tool
            from app.agent.workflow import build_agent
        except ImportError:
            self.skipTest("当前环境缺少 LangGraph/SQLite checkpointer；用户本地安装后运行")

        @tool
        def get_drug_treat_records(drug_name: str) -> str:
            """Return mocked traditional records for a herb."""
            return json.dumps({"药材": drug_name, "Treat": "创伤出血"}, ensure_ascii=False)

        @tool
        def search_indexed_literature(question: str) -> str:
            """Return mocked indexed literature without external requests."""
            return json.dumps({"status": "ok", "count": 1}, ensure_ascii=False)

        class FakeLLM:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                if messages[-1].type == "tool":
                    return AIMessage(content="已汇总卷柏的传统记录和论文摘要；等待人工核查。")
                return AIMessage(content="", tool_calls=[
                    {"name": "get_drug_treat_records", "args": {"drug_name": "卷柏"}, "id": "c1"},
                    {"name": "search_indexed_literature", "args": {"question": "卷柏止血"}, "id": "c2"}])

        settings = APISettings("bolt://fake", "neo4j", "pass", "drugdata",
                               "key", "https://example.invalid", "model")
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "state.sqlite3"
            fake_redis = FakeRedis()
            c1 = sqlite3.connect(db, check_same_thread=False)
            e1 = PersistentAgentAPIService(settings, redis_client=fake_redis,
                     checkpointer=SqliteSaver(c1), audit_path=Path(td)/"audit.jsonl")
            e1.graph_factory = lambda: build_agent(FakeLLM(),
                [get_drug_treat_records, search_indexed_literature], checkpointer=e1._checkpoint)
            first = e1.start_turn("请结合图谱和论文生成报告")
            self.assertEqual(first["status"], "pending_review")
            sid, tid = first["session_id"], first["thread_id"]
            c1.close()  # simulate old API process stopping
            c2 = sqlite3.connect(db, check_same_thread=False)
            try:
                e2 = PersistentAgentAPIService(settings, redis_client=fake_redis,
                         checkpointer=SqliteSaver(c2), audit_path=Path(td)/"audit.jsonl")
                e2.graph_factory = lambda: build_agent(FakeLLM(),
                    [get_drug_treat_records, search_indexed_literature], checkpointer=e2._checkpoint)
                self.assertEqual(e2.get_review(tid)["status"], "pending_review")
                response = e2.resume_review(tid, {"action": "approve", "comment": "符合科研解释边界"})
                self.assertEqual(response["review_status"], "approved")
                self.assertEqual(e2.get_session(sid)["pending_thread_id"], None)
                self.assertTrue(response["audit_written"])
            finally:
                c2.close()


if __name__ == "__main__":
    unittest.main()

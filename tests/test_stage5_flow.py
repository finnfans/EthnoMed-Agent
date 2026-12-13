# -*- coding: utf-8 -*-
"""真正的阶段5业务集成冒烟测试；已装 LangGraph 时自动运行，否则 skip。"""
import json
import tempfile
import unittest
from pathlib import Path

from app.api.service import APISettings, AgentAPIService, APIError


class TestStage5LangGraph(unittest.TestCase):
    def test_pending_approve_reject_and_edit(self):
        try:
            from langchain_core.messages import AIMessage
            from langchain_core.tools import tool
            from langgraph.checkpoint.memory import MemorySaver
            from app.agent.workflow import build_agent
        except ImportError:
            self.skipTest("未安装 LangGraph/LC Core；用户本机安装依赖后将真正执行")

        @tool
        def get_drug_treat_records(drug_name: str) -> str:
            """模拟图谱记录，只用于测试，不连接 Neo4j。"""
            return json.dumps({"药材": drug_name, "Treat": "创伤出血"}, ensure_ascii=False)

        @tool
        def search_indexed_literature(question: str) -> str:
            """模拟论文向量检索，只用于测试，不下载 embedding。"""
            return json.dumps({"status": "ok", "count": 1, "来源": "摘要"}, ensure_ascii=False)

        class FakeLLM:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                if messages[-1].type == "tool":
                    return AIMessage(content="候选研究解释原草稿")
                return AIMessage(content="", tool_calls=[
                    {"name": "get_drug_treat_records", "args": {"drug_name": "卷柏"}, "id": "call1"},
                    {"name": "search_indexed_literature", "args": {"question": "卷柏出血"}, "id": "call2"}])

        fake_settings = APISettings("bolt://test", "neo4j", "fake", "drugdata",
                                    "fake", "https://example.invalid", "fake")
        with tempfile.TemporaryDirectory() as td:
            saver = MemorySaver()
            factory = lambda: build_agent(FakeLLM(), [get_drug_treat_records,
                                                       search_indexed_literature],
                                           checkpointer=saver)
            engine = AgentAPIService(fake_settings, graph_factory=factory,
                                     audit_path=Path(td) / "reviews.jsonl")
            sid = None
            for action, extra, status in [
                ("approve", {}, "approved"),
                ("reject", {"comment": "证据不足"}, "rejected"),
                ("edit_approve", {"edited_text": "经人工修改的解释"}, "edited_approved")]:
                initial = engine.start_turn("请生成综合研究报告", session_id=sid)
                sid = initial["session_id"]
                self.assertEqual(initial["status"], "pending_review")
                self.assertIsNone(initial["answer"])
                tid = initial["thread_id"]
                self.assertIn("草稿", engine.get_review(tid)["draft"])
                with self.assertRaises(APIError) as e:
                    engine.start_turn("新的问题", session_id=sid)
                self.assertEqual(e.exception.status_code, 409)
                result = engine.resume_review(tid, {"action": action, "comment": "", **extra})
                self.assertEqual(result["review_status"], status)
                self.assertTrue(result["audit_written"])
                with self.assertRaises(APIError):
                    engine.get_review(tid)
            lines = (Path(td) / "reviews.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            self.assertIn("edit_approve", lines[-1])


if __name__ == "__main__":
    unittest.main()

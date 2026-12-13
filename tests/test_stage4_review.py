# -*- coding: utf-8 -*-
"""阶段4离线单测 + 在安装 LangGraph 后可执行的 interrupt/resume 集成冒烟测试。"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.agent.review_audit import save_review_record
from app.agent.review_policy import finalize_review, review_requirements


def msg(name, data):
    return SimpleNamespace(type="tool", name=name, content=json.dumps(data, ensure_ascii=False))


class TestReviewRules(unittest.TestCase):
    def test_ordinary_graph_lookup_does_not_review(self):
        output = review_requirements([msg("search_direct_treatment", {"直接候选总数": 2})])
        self.assertFalse(output["required"])

    def test_full_v15_needs_review_and_flags_low_coverage(self):
        output = review_requirements([msg("run_v15_recommendation", {
            "目标病症": "损伤出血", "按原V15分层排序的候选": [
                {"药材名称": "测试药材", "证据完整度(%)": 20}]
        })])
        self.assertTrue(output["required"])
        self.assertIn("测试药材", " ".join(output["reasons"]))

    def test_permission_denied_not_released_as_scored(self):
        output = review_requirements([msg("run_v15_recommendation", {
            "status": "needs_permission", "message": "请先授权"})])
        self.assertFalse(output["required"])

    def test_failed_research_not_combined_evidence(self):
        output = review_requirements([
            msg("get_drug_treat_records", {"药材名称": "卷柏"}),
            msg("research_herb_literature", {"status": "index_error"})
        ])
        self.assertFalse(output["required"])

    def test_graph_plus_research_needs_review(self):
        output = review_requirements([
            msg("get_drug_treat_records", {"药材名称": "卷柏"}),
            msg("search_indexed_literature", {"status": "ok", "count": 5})
        ])
        self.assertTrue(output["required"])
        self.assertEqual(len(output["reasons"]), 1)

    def test_review_toggle_disables_gate(self):
        output = review_requirements([msg("run_v15_recommendation", {
            "按原V15分层排序的候选": []})], enabled=False)
        self.assertFalse(output["required"])

    def test_approve_and_reject(self):
        a = finalize_review("草稿", {"action": "approve"})
        self.assertEqual(a["status"], "approved")
        self.assertIn("草稿", a["final_text"])
        b = finalize_review("草稿", {"action": "reject", "comment": "证据不足"})
        self.assertEqual(b["status"], "rejected")
        self.assertNotIn("草稿", b["final_text"])
        with self.assertRaises(ValueError):
            finalize_review("草稿", {"action": "reject", "comment": ""})

    def test_edit_approval_replaces_draft_only(self):
        c = finalize_review("旧文字", {"action": "edit_approve", "edited_text": "修改后的解释"})
        self.assertIn("修改后的解释", c["final_text"])
        self.assertNotIn("旧文字", c["final_text"])

    def test_audit_uses_hash_without_full_draft(self):
        with tempfile.TemporaryDirectory() as td:
            file = Path(td) / "审核日志" / "reviews.jsonl"
            save_review_record(file, "example", {"action": "approve", "comment": "OK"},
                               "一段没有必要保存全文的报告", "最终研究解释", ["研究报告审核"], ["run_v15_recommendation"])
            data = json.loads(file.read_text(encoding="utf-8"))
            self.assertEqual(data["thread_id"], "example")
            self.assertNotIn("一段没有必要保存全文的报告", file.read_text(encoding="utf-8"))
            self.assertEqual(len(data["draft_sha256"]), 64)


class TestLangGraphIntegration(unittest.TestCase):
    """真正的 LangGraph interrupt 测试：有依赖时自动运行；离线无依赖时跳过。"""
    @staticmethod
    def _dependencies():
        try:
            from langchain_core.messages import AIMessage, HumanMessage
            from langchain_core.tools import tool
            from langgraph.checkpoint.memory import MemorySaver
            from langgraph.types import Command
            from app.agent.workflow import build_agent
            return AIMessage, HumanMessage, tool, MemorySaver, Command, build_agent
        except ImportError:
            return None

    def test_interrupt_and_resume_in_graph(self):
        deps = self._dependencies()
        if deps is None:
            self.skipTest("本地未安装 LangGraph/langchain-core；用户环境安装后自动运行此集成测试")
        AIMessage, HumanMessage, tool, MemorySaver, Command, build_agent = deps

        @tool
        def run_v15_recommendation(target_tcmd: str) -> str:
            """返回假数据以模拟评分服务，绝不连接 Neo4j 或调用 DeepSeek。"""
            return json.dumps({"目标病症": target_tcmd,
                    "按原V15分层排序的候选": [{"药材名称": "假药材", "证据完整度(%)": 20}]}, ensure_ascii=False)

        class FakeLLM:
            def bind_tools(self, tools):
                return self
            def invoke(self, messages):
                if any(getattr(m, "type", "") == "tool" for m in messages):
                    return AIMessage(content="仅供研究的 V15 报告草稿")
                return AIMessage(content="", tool_calls=[{"name": "run_v15_recommendation",
                                                         "args": {"target_tcmd": "损伤出血"}, "id": "call_0001"}])

        graph = build_agent(FakeLLM(), [run_v15_recommendation], checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "stage4_test"}, "recursion_limit": 20}
        paused = graph.invoke({"messages": [HumanMessage(content="请推荐候选")],
                               "tool_rounds": 0, "review_enabled": True}, config=config)
        self.assertIn("__interrupt__", paused)
        self.assertEqual(paused["__interrupt__"][0].value["kind"], "ethnomed_research_review_v1")
        resumed = graph.invoke(Command(resume={"action": "approve", "comment": ""}), config=config)
        self.assertEqual(resumed["review_status"], "approved")
        self.assertIn("人工审核通过", resumed["messages"][-1].content)


if __name__ == "__main__":
    unittest.main()

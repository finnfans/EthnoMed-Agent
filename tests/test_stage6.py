# -*- coding: utf-8 -*-
"""No external services; validates Stage 6 Redis contract, HTTP boundary, and restart metadata.
A separate optional real LangGraph/SQLite restart test is in test_stage6_graph.py.
"""
import sys
import types
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from app.api.server import create_app
from app.api.service import APISettings, APIError
from app.api.state_store import RedisStateStore
from app.api.persistent_service import PersistentAgentAPIService


class FakePipeline:
    def __init__(self, owner):
        self.owner = owner
        self.actions = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def setex(self, *args):
        self.actions.append(("setex", args))
        return self

    def delete(self, *args):
        self.actions.append(("delete", args))
        return self

    def execute(self):
        for name, args in self.actions:
            getattr(self.owner, name)(*args)
        self.actions = []


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.online = True

    def ping(self):
        if not self.online:
            raise OSError("simulated redis down")
        return True

    def get(self, key):
        if not self.online:
            raise OSError("simulated redis down")
        return self.data.get(key)

    def setex(self, key, ttl, value):
        if not self.online:
            raise OSError("simulated redis down")
        assert ttl > 0
        self.data[key] = value

    def delete(self, key):
        self.data.pop(key, None)

    def pipeline(self, transaction=True):
        assert transaction
        return FakePipeline(self)


class Msg:
    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class FakeInterrupt:
    def __init__(self, value):
        self.value = value


class FakeGraph:
    def __init__(self, state):
        self.state = state

    def invoke(self, input, config):
        tid = config["configurable"]["thread_id"]
        if isinstance(input, self.state.command_type):
            self.state.checkpoints[tid] = {"review_status": "approved",
                                           "messages": [Msg("最终研究解释报告")]} 
            return self.state.checkpoints[tid]
        pending = "报告" in input["messages"][-1].content
        if pending:
            self.state.checkpoints[tid] = {"status": "waiting"}
            return {"messages": [Msg("待审草稿")], "__interrupt__": [FakeInterrupt({
                "kind": "ethnomed_research_review_v1", "draft": "原始草稿",
                "reasons": ["图谱与文献融合"], "tools": ["get_drug_treat_records", "search_indexed_literature"]})]}
        return {"messages": [Msg("只返回知识图谱事实")], "__interrupt__": []}

    def get_state(self, config):
        tid = config["configurable"]["thread_id"]
        return types.SimpleNamespace(values=self.state.checkpoints.get(tid, {}))


class GraphState:
    def __init__(self):
        self.checkpoints = {}
        self.command_type = type("Command", (), {"__init__": lambda self, resume: setattr(self,"resume",resume)})


class FakeHTTPStage6:
    def get_session(self, sid):
        if sid != "a":
            raise APIError(404, "没有这个会话")
        return {"session_id": "a", "pending_thread_id": "t", "history": []}

    def readiness(self):
        return {"status": "ready", "checkpoint": "sqlite", "state": "redis"}


class TestStage6RedisState(unittest.TestCase):
    def test_roundtrip_and_atomic_review_cleanup(self):
        fake = FakeRedis()
        store1 = RedisStateStore(fake)
        session = {"history": [], "active_thread_id": None}
        store1.set_session("s", session)
        store2 = RedisStateStore(fake)
        self.assertEqual(store2.get_session("s"), session)
        session["active_thread_id"] = "t"
        store2.set_pending_and_session("t", {"draft": "论文草稿"}, "s", session)
        self.assertEqual(store1.get_pending("t")["draft"], "论文草稿")
        store2.finish_review("t", "s", {"history": [], "active_thread_id": None},
                             {"review_status": "approved"})
        self.assertIsNone(store1.get_pending("t"))
        self.assertIsNone(store1.get_session("s")["active_thread_id"])
        self.assertEqual(store1.get_result("t")["review_status"], "approved")

    def test_redis_unavailable_must_not_fall_back(self):
        fake = FakeRedis()
        fake.online = False
        config = APISettings("bolt://fake", "neo4j", "pass", "drugdata",
                             "key", "https://example.invalid", "model")
        with self.assertRaises(APIError) as caught:
            PersistentAgentAPIService(config, redis_client=fake, checkpointer=object())
        self.assertEqual(caught.exception.status_code, 503)


class TestStage6HTTP(unittest.TestCase):
    def test_protected_session_and_readiness(self):
        token = "local-test-token-0123456789"
        c = TestClient(create_app(engine=FakeHTTPStage6(), token=token))
        self.assertEqual(c.get("/api/ready").status_code, 401)
        self.assertEqual(c.get("/api/sessions/a").status_code, 401)
        headers = {"Authorization": "Bearer " + token}
        self.assertEqual(c.get("/api/ready", headers=headers).json()["status"], "ready")
        self.assertEqual(c.get("/api/sessions/a", headers=headers).json()["pending_thread_id"], "t")
        self.assertEqual(c.get("/api/sessions/no", headers=headers).status_code, 404)


class TestStage6MetadataRestart(unittest.TestCase):
    def test_resume_from_new_service_without_inmemory_pending(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        redis = FakeRedis()
        graph_state = GraphState()
        fake_msgs = types.ModuleType("langchain_core.messages")
        fake_msgs.HumanMessage = lambda content: Msg(content)
        fake_msgs.AIMessage = lambda content: Msg(content)
        fake_msgs.SystemMessage = lambda content: Msg(content)
        fake_types = types.ModuleType("langgraph.types")
        fake_types.Command = graph_state.command_type
        settings = APISettings("bolt://fake", "neo4j", "pass", "drugdata",
                               "key", "https://example.invalid", "model")
        with patch.dict(sys.modules, {"langchain_core.messages": fake_msgs,
                                      "langgraph.types": fake_types}), TemporaryDirectory() as td:
            make_graph = lambda: FakeGraph(graph_state)
            e1 = PersistentAgentAPIService(settings, redis_client=redis,
                 checkpointer=object(), graph_factory=make_graph,
                 audit_path=Path(td) / "audit.jsonl")
            first = e1.start_turn("请生成综合报告")
            self.assertEqual(first["status"], "pending_review")
            sid, tid = first["session_id"], first["thread_id"]
            # Restart API service: no Python _sessions/_pending survive.
            e2 = PersistentAgentAPIService(settings, redis_client=redis,
                 checkpointer=object(), graph_factory=make_graph,
                 audit_path=Path(td) / "audit.jsonl")
            self.assertEqual(e2.get_session(sid)["pending_thread_id"], tid)
            self.assertEqual(e2.get_review(tid)["draft"], "原始草稿")
            with self.assertRaises(APIError) as ctx:
                e2.start_turn("另外一个问题", session_id=sid)
            self.assertEqual(ctx.exception.status_code, 409)
            result = e2.resume_review(tid, {"action": "approve", "comment": "可以"})
            self.assertEqual(result["review_status"], "approved")
            self.assertTrue(result["audit_written"])
            self.assertEqual(e2.resume_review(tid, {"action": "approve"}), result)
            with self.assertRaises(APIError) as ctx2:
                e2.resume_review(tid, {"action": "reject", "comment": "不能追改"})
            self.assertEqual(ctx2.exception.status_code, 409)
            self.assertIsNone(e2.get_session(sid)["pending_thread_id"])
            next_turn = e2.start_turn("普通知识图谱问题", session_id=sid)
            self.assertEqual(next_turn["status"], "completed")
            self.assertTrue((Path(td)/"audit.jsonl").exists())


if __name__ == "__main__":
    unittest.main()

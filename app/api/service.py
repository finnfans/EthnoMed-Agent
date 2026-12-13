import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from app.agent.review_audit import save_review_record
from app.agent.review_policy import finalize_review
from app.api.prompts import system_prompt

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger(__name__)


class APIError(Exception):
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(message)


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class APISettings:
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neo4j_db: str
    deepseek_key: str
    deepseek_base_url: str
    deepseek_model: str
    allow_scoring: bool = False
    allow_ingest: bool = False
    review_enabled: bool = True
    candidate_limit: int = 50
    enable_modern: bool = False

    @classmethod
    def from_env(cls):
        missing = [n for n in ("NEO4J_PASSWORD", "DEEPSEEK_API_KEY") if not os.getenv(n)]
        if missing:
            raise APIError(503, "服务端缺少环境变量：" + ", ".join(missing))
        try:
            limit = int(os.getenv("ETHNOMED_CANDIDATE_LIMIT", "50"))
        except ValueError as exc:
            raise APIError(503, "ETHNOMED_CANDIDATE_LIMIT 必须是整数") from exc
        if not 50 <= limit <= 1000:
            raise APIError(503, "候选数量必须在 50 到 1000 之间")
        return cls(
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.environ["NEO4J_PASSWORD"],
            neo4j_db=os.getenv("NEO4J_DB", "drugdata"),
            deepseek_key=os.environ["DEEPSEEK_API_KEY"],
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            allow_scoring=_flag("ETHNOMED_ALLOW_SCORING"),
            allow_ingest=_flag("ETHNOMED_ALLOW_LIT_INGEST"),
            review_enabled=_flag("ETHNOMED_REVIEW_ENABLED", True),
            candidate_limit=limit,
            enable_modern=_flag("ETHNOMED_ENABLE_MODERN"),
        )


@dataclass
class Conversation:
    history: List[Any] = field(default_factory=list)
    active_thread_id: Optional[str] = None


@dataclass
class PendingReview:
    session_id: str
    thread_id: str
    question: str
    graph: Any
    draft: str
    reasons: list
    tools: list


class AgentAPIService:
    """进程内单实例：线程安全地顺序执行图谱/文件索引，保留待审 graph。

    数据只在内存中存活；下一阶段接持久化 checkpoint/Redis。
    """
    MAX_SESSIONS = 80
    MAX_HISTORY_MESSAGES = 12

    def __init__(self, settings: APISettings, graph_factory=None, audit_path=None):
        self.settings = settings
        self.graph_factory = graph_factory or self._build_runtime_graph
        self.audit_path = Path(audit_path or ROOT / "data/review_logs/reviews.jsonl")
        self._sessions: Dict[str, Conversation] = {}
        self._pending: Dict[str, PendingReview] = {}
        self._scoring_cache: Dict = {}
        self._checkpoint = None
        self._repository = None
        self._lock = threading.RLock()  # 3B FAISS 写入和 V15 cache 均为本地进程共享资源

    def _build_runtime_graph(self):
        # 首次真实请求时才载入重量级依赖，/health 和 OpenAPI 不触发 Neo4j/Embedding。
        from langchain_openai import ChatOpenAI
        from langgraph.checkpoint.memory import MemorySaver
        from app.agent.workflow import build_agent
        from app.core.config import DeepSeekConfig, Neo4jConfig, ScoringConfig
        from app.database.neo4j_repository import Neo4jRepository
        from app.services.recommend_service import RecommendService
        from app.services.scoring_service import ScoringService
        from app.services.semantic_service import SemanticService
        from app.tools.ethnomed_tools import build_tools
        from app.tools.literature_tools import build_literature_rag_tools, search_scientific_papers

        if self._repository is None:
            self._repository = Neo4jRepository(Neo4jConfig(
                uri=self.settings.neo4j_uri, user=self.settings.neo4j_user,
                password=self.settings.neo4j_password, database=self.settings.neo4j_db))
        if self._checkpoint is None:
            self._checkpoint = MemorySaver()
        scoring_config = ScoringConfig(candidate_limit=self.settings.candidate_limit,
                                       enable_modern=self.settings.enable_modern)
        semantic = SemanticService(DeepSeekConfig(
            api_key=self.settings.deepseek_key, base_url=self.settings.deepseek_base_url,
            model=self.settings.deepseek_model,
            cache_file=ROOT / "deepseek_relevance_cache_v13.json"))
        scorer = ScoringService(self._repository, semantic, scoring_config)
        recommender = RecommendService(self._repository, scorer, scoring_config)
        tools = build_tools(self._repository, recommender,
                            allow_full_scoring=self.settings.allow_scoring,
                            scoring_cache=self._scoring_cache)
        tools.append(search_scientific_papers)
        tools.extend(build_literature_rag_tools(
            self._repository, ROOT / "data/literature_db",
            allow_ingest=self.settings.allow_ingest))
        llm = ChatOpenAI(model=self.settings.deepseek_model,
                         api_key=self.settings.deepseek_key,
                         base_url=self.settings.deepseek_base_url,
                         temperature=0, timeout=60, max_retries=1)
        return build_agent(llm, tools, max_tool_rounds=4, checkpointer=self._checkpoint)

    @staticmethod
    def _tool_names(messages) -> List[str]:
        result = []
        for msg in messages:
            for call in getattr(msg, "tool_calls", []) or []:
                name = call.get("name", "")
                if name and name not in result:
                    result.append(name)
        return result

    def _conversation(self, session_id):
        if session_id:
            item = self._sessions.get(session_id)
            if item is None:
                raise APIError(404, "会话不存在或服务已重启，请创建新会话")
            return session_id, item
        if len(self._sessions) >= self.MAX_SESSIONS:
            raise APIError(503, "单进程会话数量达到上限，请重启本地服务或等待阶段6会话清理机制")
        session_id = uuid4().hex
        item = Conversation()
        self._sessions[session_id] = item
        return session_id, item

    def start_turn(self, question: str, session_id: Optional[str] = None) -> dict:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        question = question.strip()
        if not question:
            raise APIError(422, "提问不能为空")
        with self._lock:
            fresh = session_id is None
            session_id, conv = self._conversation(session_id)
            if conv.active_thread_id:
                raise APIError(409, "该会话有待审核报告，请先完成审核")
            thread_id = uuid4().hex
            inputs = {
                "messages": [SystemMessage(content=system_prompt(
                    self.settings.allow_scoring, self.settings.allow_ingest))]
                    + conv.history[-self.MAX_HISTORY_MESSAGES:] + [HumanMessage(content=question)],
                "tool_rounds": 0,
                "review_enabled": self.settings.review_enabled,
            }
            try:
                graph = self.graph_factory()
                result = graph.invoke(inputs, config={
                    "configurable": {"thread_id": thread_id}, "recursion_limit": 20})
            except Exception as exc:
                if fresh:
                    self._sessions.pop(session_id, None)
                LOG.exception("Agent work failed, thread_id=%s", thread_id)
                raise APIError(502, "Agent 后端执行失败；请检查服务端日志") from exc
            names = self._tool_names(result.get("messages", []))
            interrupts = result.get("__interrupt__") or []
            if interrupts:
                info = interrupts[0].value
                if not isinstance(info, dict) or info.get("kind") != "ethnomed_research_review_v1":
                    raise APIError(500, "收到未知的审核中断结构")
                conv.active_thread_id = thread_id
                self._pending[thread_id] = PendingReview(
                    session_id, thread_id, question, graph,
                    str(info.get("draft", "")), list(info.get("reasons", [])),
                    list(info.get("tools", [])))
                return {"status": "pending_review", "session_id": session_id,
                        "thread_id": thread_id, "answer": None,
                        "tools_called": names, "review_reasons": list(info.get("reasons", []))}
            answer = str(result["messages"][-1].content)
            conv.history = (conv.history + [HumanMessage(content=question),
                                            AIMessage(content=answer)])[-self.MAX_HISTORY_MESSAGES:]
            return {"status": "completed", "session_id": session_id,
                    "thread_id": thread_id, "answer": answer, "tools_called": names}

    def get_review(self, thread_id: str) -> dict:
        with self._lock:
            task = self._pending.get(thread_id)
            if task is None:
                raise APIError(404, "待审任务不存在、已结束或服务已重启")
            return {"status": "pending_review", "thread_id": task.thread_id,
                    "session_id": task.session_id, "draft": task.draft,
                    "review_reasons": task.reasons, "tools": task.tools}

    def resume_review(self, thread_id: str, decision: dict) -> dict:
        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.types import Command

        with self._lock:
            task = self._pending.get(thread_id)
            if task is None:
                raise APIError(404, "待审任务不存在、已结束或服务已重启")
            # 校验在 resume 前运行；无效决定不能消费 checkpoint。
            try:
                finalize_review(task.draft, decision)
            except ValueError as exc:
                raise APIError(422, str(exc)) from exc
            try:
                result = task.graph.invoke(Command(resume=decision), config={
                    "configurable": {"thread_id": thread_id}, "recursion_limit": 20})
                if result.get("__interrupt__"):
                    raise RuntimeError("工作流仍处于暂停状态")
            except Exception:
                LOG.exception("Human review resume failed, thread_id=%s", thread_id)
                raise APIError(502, "审核恢复失败；请查看服务端日志，待审记录仍保留")
            final_text = str(result["messages"][-1].content)
            conv = self._sessions[task.session_id]
            conv.history = (conv.history + [HumanMessage(content=task.question),
                                           AIMessage(content=final_text)])[-self.MAX_HISTORY_MESSAGES:]
            conv.active_thread_id = None
            del self._pending[thread_id]
            audit_written = True
            try:
                save_review_record(self.audit_path, thread_id, decision,
                                   task.draft, final_text, task.reasons, task.tools)
            except OSError:
                audit_written = False
                LOG.exception("Review audit write failed, thread_id=%s", thread_id)
            return {"status": "completed", "review_status": result.get("review_status", "unknown"),
                    "session_id": task.session_id, "thread_id": thread_id,
                    "answer": final_text, "audit_written": audit_written}

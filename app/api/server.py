import hmac
import os
from functools import lru_cache
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.api.schemas import ChatRequest, ReviewDecision
from app.api.service import APIError, APISettings, AgentAPIService

security = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def _get_real_engine() -> AgentAPIService:
    settings = APISettings.from_env()
    if os.getenv("ETHNOMED_STATE_BACKEND", "memory").strip().lower() == "redis_sqlite":
        from app.api.persistent_service import PersistentAgentAPIService
        return PersistentAgentAPIService(settings)
    return AgentAPIService(settings)


def create_app(engine: Optional[AgentAPIService] = None,
               token: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="EthnoMed-Agent API", version="6.0.0",
                  description="本地单用户研究 Agent；阶段六可启用 Redis + SQLite checkpoint。请勿公开部署。")
    expected_token = token if token is not None else os.getenv("ETHNOMED_API_TOKEN", "")

    def require_token(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)):
        if len(expected_token) < 16:
            raise HTTPException(status_code=503, detail="服务端必须设置至少16字符的 ETHNOMED_API_TOKEN")
        if not credentials or not hmac.compare_digest(credentials.credentials, expected_token):
            raise HTTPException(status_code=401, detail="Bearer token 缺失或无效",
                                headers={"WWW-Authenticate": "Bearer"})
        return True

    def get_engine():
        try:
            return engine if engine is not None else _get_real_engine()
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    def api_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    @app.get("/api/health", tags=["health"])
    def health():
        # 只能证明 HTTP 服务存活；不宣称 Neo4j、DeepSeek 或 FAISS 已连接。
        persistent = os.getenv("ETHNOMED_STATE_BACKEND", "memory").lower() == "redis_sqlite"
        return {"status": "alive", "service": "ethnomed-agent",
                "stage": 6 if persistent else 5,
                "checkpoint": "sqlite_configured" if persistent else "in_memory",
                "backend_verified": False}

    @app.get("/api/ready", dependencies=[Depends(require_token)], tags=["health"])
    def ready():
        api = get_engine()
        if not hasattr(api, "readiness"):
            raise HTTPException(status_code=503, detail="当前后端不支持持久化就绪检查")
        return api_call(api.readiness)

    @app.get("/api/sessions/{session_id}", dependencies=[Depends(require_token)], tags=["agent"])
    def session_detail(session_id: str):
        api = get_engine()
        if not hasattr(api, "get_session"):
            raise HTTPException(status_code=503, detail="请先启用 ETHNOMED_STATE_BACKEND=redis_sqlite")
        return api_call(api.get_session, session_id)

    @app.post("/api/chat", dependencies=[Depends(require_token)], tags=["agent"])
    def chat(payload: ChatRequest):
        api = get_engine()
        return api_call(api.start_turn, payload.question, payload.session_id)

    @app.get("/api/reviews/{thread_id}", dependencies=[Depends(require_token)], tags=["review"])
    def review_detail(thread_id: str):
        api = get_engine()
        return api_call(api.get_review, thread_id)

    @app.post("/api/reviews/{thread_id}/decision", dependencies=[Depends(require_token)], tags=["review"])
    def review_decide(thread_id: str, payload: ReviewDecision):
        api = get_engine()
        return api_call(api.resume_review, thread_id, payload.model_dump())

    return app

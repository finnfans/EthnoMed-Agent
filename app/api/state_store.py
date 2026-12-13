import json
from typing import Any, Dict, Optional


class RedisStateStore:
    def __init__(self, client, prefix: str = "ethnomed:v6", ttl_seconds: int = 30 * 86400):
        self.client = client
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds

    def _key(self, kind: str, identifier: str) -> str:
        return f"{self.prefix}:{kind}:{identifier}"

    @staticmethod
    def _decode(raw: Any) -> Optional[dict]:
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def _write(self, key, value):
        self.client.setex(key, self.ttl_seconds, json.dumps(value, ensure_ascii=False))

    def ping(self) -> bool:
        return bool(self.client.ping())

    def get_session(self, session_id: str) -> Optional[Dict]:
        return self._decode(self.client.get(self._key("session", session_id)))

    def set_session(self, session_id: str, session: Dict):
        self._write(self._key("session", session_id), session)

    def get_pending(self, thread_id: str) -> Optional[Dict]:
        return self._decode(self.client.get(self._key("pending", thread_id)))

    def set_pending_and_session(self, thread_id: str, pending: Dict, session_id: str, session: Dict):
        # Redis transaction: metadata and session active pointer appear together.
        with self.client.pipeline(transaction=True) as pipe:
            pipe.setex(self._key("pending", thread_id), self.ttl_seconds,
                       json.dumps(pending, ensure_ascii=False))
            pipe.setex(self._key("session", session_id), self.ttl_seconds,
                       json.dumps(session, ensure_ascii=False))
            pipe.execute()

    def finish_review(self, thread_id: str, session_id: str, session: Dict, result: Dict):
        # Save the result too, so a repeated approval request can be idempotent.
        with self.client.pipeline(transaction=True) as pipe:
            pipe.setex(self._key("session", session_id), self.ttl_seconds,
                       json.dumps(session, ensure_ascii=False))
            pipe.setex(self._key("result", thread_id), self.ttl_seconds,
                       json.dumps(result, ensure_ascii=False))
            pipe.delete(self._key("pending", thread_id))
            pipe.execute()

    def get_result(self, thread_id: str) -> Optional[Dict]:
        return self._decode(self.client.get(self._key("result", thread_id)))

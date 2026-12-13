import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def save_review_record(path: Path, thread_id: str, decision: dict, draft: str,
                       final_text: str, reasons: list, tools: list):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "thread_id": str(thread_id),
        "action": str(decision.get("action", "")),
        "comment": str(decision.get("comment", ""))[:1000],
        "reasons": list(reasons),
        "tools": list(tools),
        "draft_sha256": hashlib.sha256(draft.encode("utf-8")).hexdigest(),
        "final_sha256": hashlib.sha256(final_text.encode("utf-8")).hexdigest(),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry

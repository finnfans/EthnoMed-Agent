from app.literature.pipeline import min_chunk
from app.rag.indexer import LiteratureIndex


def retrieve_evidence(index: LiteratureIndex, question: str, herb_name: str = "", k: int = 4):
    question = (question or "").strip()
    if len(question) < 2:
        return {"status": "invalid_question", "message": "检索问题过短"}
    try:
        hits = index.search(question, k=max(1, min(int(k), 8)), herb_name=herb_name.strip())
    except Exception as exc:
        return {"status": "search_error", "error": f"向量检索失败：{type(exc).__name__}: {exc}"}
    return {
        "status": "ok" if hits else "empty_index_or_no_match",
        "count": len(hits), "hits": [min_chunk(h) for h in hits],
        "notice": "相似度只用于寻找文献段落，不是论文可信度、证据强度或疗效证明；引用必须保留 DOI/来源及摘要或全文标记。",
    }

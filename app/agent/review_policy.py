import json
from typing import Any, Dict, Iterable

GRAPH_TOOLS = {"search_direct_treatment", "get_drug_treat_records", "search_target_nodes"}
LITERATURE_TOOLS = {"research_herb_literature", "search_indexed_literature", "search_scientific_papers"}


def _parse_content(content: Any) -> Dict:
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            value = json.loads(content)
            return value if isinstance(value, dict) else {}
        except (ValueError, TypeError):
            return {}
    return {}


def review_requirements(messages: Iterable, enabled: bool = True) -> Dict[str, Any]:
    """根据本轮成功的 ToolMessage 决定是否送审；只决定报告是否待审，不参与 V15 评分。"""
    if not enabled:
        return {"required": False, "reasons": [], "tools": []}

    seen = set()
    report_scored = False
    low_evidence = []
    graph_evidence = False
    paper_evidence = False
    for msg in messages:
        if getattr(msg, "type", None) != "tool":
            continue
        name = str(getattr(msg, "name", "") or "")
        data = _parse_content(getattr(msg, "content", ""))
        if data.get("error") or data.get("status") in {"error", "index_error", "needs_permission", "not_authorized"}:
            continue
        seen.add(name)
        if name == "run_v15_recommendation" and "按原V15分层排序的候选" in data:
            report_scored = True
            for candidate in data.get("按原V15分层排序的候选", []):
                if not isinstance(candidate, dict):
                    continue
                try:
                    pct = float(candidate.get("证据完整度(%)", 100))
                except (TypeError, ValueError):
                    continue
                if pct < 40:
                    low_evidence.append(str(candidate.get("药材名称", "未知药材")))
        elif name in GRAPH_TOOLS:
            graph_evidence = True
        elif name in LITERATURE_TOOLS:
            paper_evidence = True

    reasons = []
    if report_scored:
        reasons.append("包含完整 V15 候选研究排序，发布前需要人工核查解释与证据边界")
        if low_evidence:
            reasons.append("候选中有证据完整度低于40%的药材（仅为五类证据覆盖统计，不是疗效概率）：" + "、".join(low_evidence[:8]))
    if graph_evidence and paper_evidence:
        reasons.append("同时融合图谱事实和论文证据，需要人工核查间接研究是否被表述成直接药效")
    return {"required": bool(reasons), "reasons": reasons, "tools": sorted(seen)}


def finalize_review(draft: str, decision: Dict[str, str]) -> Dict[str, str]:
    """人审只控制发布的解释文本，不改底层推荐或知识库数据。"""
    action = str(decision.get("action", "") or "").strip()
    comment = str(decision.get("comment", "") or "").strip()[:1000]
    if action == "approve":
        return {"status": "approved", "final_text": "【人工审核通过 · 研究解释】\n\n" + draft}
    if action == "reject":
        if not comment:
            raise ValueError("驳回时必须填写理由")
        return {"status": "rejected", "final_text": "【人工审核未通过】本次研究解释不予发布。\n\n审核原因：" + comment}
    if action == "edit_approve":
        edited = str(decision.get("edited_text", "") or "").strip()
        if not edited or len(edited) > 12000:
            raise ValueError("修订后的解释文本不能为空，且不能超过12000字")
        return {"status": "edited_approved", "final_text": "【人工修改并通过 · 解释文本已修订】\n\n" + edited + "\n\n（人工修改仅涉及解释文本，未改动 Neo4j 事实、V15 评分或文献索引。）"}
    raise ValueError("审核决定不合法")

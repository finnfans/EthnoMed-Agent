import re
from typing import Dict, List


def paper_key(paper: Dict) -> str:
    for field in ("doi", "pmcid", "pmid"):
        val = str(paper.get(field) or "").strip().lower()
        if val:
            return field + ":" + val
    return "title:" + " ".join(str(paper.get("title") or "").lower().split())


def _contains(text: str, term: str) -> bool:
    if not term:
        return False
    if re.search(r"[\u4e00-\u9fff]", term):
        return term in text
    return bool(re.search(r"(?<![a-z])" + re.escape(term.lower()) + r"(?![a-z])", text))


def filter_papers(papers: List[Dict], plant_term: str, topic_terms: List[str], limit: int = 6) -> List[Dict]:
    unique = {}
    for paper in papers:
        # 只用 API 真实返回的信息，不让模型生成虚构论文
        title = str(paper.get("title") or "")
        abstract = str(paper.get("abstract") or "")
        text = (title + " " + abstract).lower()
        if not _contains(text, plant_term.lower()):
            continue
        topic_hit = any(_contains(text, term.lower()) for term in topic_terms)
        ranked = dict(paper)
        ranked["relevance_label"] = "药材及主题词均出现（仍非功效证实）" if topic_hit else "药材相关；尚未确认与目标病症有关"
        ranked["topic_term_matched"] = topic_hit
        ranked["relevance_score"] = 2 if topic_hit else 1
        key = paper_key(ranked)
        if key not in unique or ranked["relevance_score"] > unique[key]["relevance_score"]:
            unique[key] = ranked
    def order(p):
        year = int(p.get("year") or 0) if str(p.get("year") or "").isdigit() else 0
        return (-p["relevance_score"], -year)
    return sorted(unique.values(), key=order)[:limit]

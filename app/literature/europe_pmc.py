import re
from html import unescape
from typing import Any, Dict, List

import requests

EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def _clean_abstract(value: str) -> str:
    # Europe PMC 的某些摘要包含 HTML/XML 子标签；保留文字即可。
    without_tags = re.sub(r"<[^>]+>", " ", value or "")
    return " ".join(unescape(without_tags).split())


def _paper_link(item: Dict[str, Any]) -> str:
    pmcid = str(item.get("pmcid") or "").strip()
    if re.fullmatch(r"PMC\d+", pmcid):
        return f"https://europepmc.org/articles/{pmcid}"
    doi = str(item.get("doi") or "").strip()
    if doi:
        # DOI 仅来自上游记录，不使用模型自行拼造。
        return f"https://doi.org/{doi}"
    source = str(item.get("source") or "").strip()
    paper_id = str(item.get("id") or "").strip()
    if source and paper_id:
        return f"https://europepmc.org/article/{source}/{paper_id}"
    return ""


def parse_search_response(payload: Dict[str, Any], max_results: int) -> Dict[str, Any]:
    """分离数据解析，方便完全离线的单元测试。"""
    items = payload.get("resultList", {}).get("result", []) or []
    papers: List[Dict[str, Any]] = []
    for item in items[:max_results]:
        journal_info = item.get("journalInfo") or {}
        journal = (journal_info.get("journal") or {}).get("title") or ""
        abstract = _clean_abstract(str(item.get("abstractText") or ""))
        papers.append({
            "title": str(item.get("title") or ""),
            "authors": str(item.get("authorString") or ""),
            "year": str(item.get("pubYear") or ""),
            "journal": str(journal),
            "doi": str(item.get("doi") or ""),
            "pmid": str(item.get("id") or "") if item.get("source") == "MED" else str(item.get("pmid") or ""),
            "pmcid": str(item.get("pmcid") or ""),
            "is_open_access": item.get("isOpenAccess") == "Y",
            "abstract": abstract[:1800],
            "abstract_truncated": len(abstract) > 1800,
            "article_url": _paper_link(item),
        })
    return {
        "total_hits": int(payload.get("hitCount") or 0),
        "returned": len(papers),
        "papers": papers,
        "source": "Europe PMC",
        "notice": "仅提供检索数据库返回的元数据与摘要；开放获取标记不代表已经下载或阅读全文。",
    }


def search_europe_pmc(query: str, max_results: int = 5,
                      open_access_only: bool = False,
                      timeout_seconds: int = 20) -> Dict[str, Any]:
    """根据关键词实时检索论文，失败时返回错误，不伪造文献。"""
    query = (query or "").strip()
    if len(query) < 2:
        return {"error": "检索词至少需要2个字符", "papers": []}
    if len(query) > 200:
        return {"error": "检索词不能超过200字符", "papers": []}
    try:
        max_results = min(8, max(1, int(max_results)))
    except (TypeError, ValueError):
        max_results = 5
    effective_query = f"({query}) AND OPEN_ACCESS:Y" if open_access_only else query
    try:
        response = requests.get(
            EUROPE_PMC_SEARCH_URL,
            params={
                "query": effective_query,
                "format": "json",
                "resultType": "core",  # core 才能拿到可用的摘要（若源记录提供）
                "pageSize": max_results,
            },
            headers={"Accept": "application/json",
                     "User-Agent": "EthnoMed-Agent/0.3A (academic-research-prototype)"},
            timeout=timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("响应不是 JSON 对象")
        result = parse_search_response(payload, max_results)
        result["query"] = query
        result["open_access_filter"] = bool(open_access_only)
        return result
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        return {"error": f"Europe PMC 请求或解析失败：{type(exc).__name__}: {exc}",
                "query": query, "papers": []}

from typing import Dict
from app.literature.europe_pmc import search_europe_pmc
from app.literature.fulltext_loader import load_licensed_fulltext
from app.literature.paper_filter import filter_papers, paper_key
from app.literature.plant_resolver import resolve_latin_name
from app.literature.query_builder import build_query_plan
from app.rag.indexer import LiteratureIndex


def research_and_index(repository, index: LiteratureIndex, herb_name: str,
                       topic: str = "损伤出血", latin_name: str = "",
                       max_results: int = 5, allow_ingest: bool = True) -> Dict:
    if not allow_ingest:
        return {"status": "not_authorized", "message": "用户未开启文献自动入库开关"}
    max_results = max(1, min(int(max_results), 6))
    resolved = {"latin_name": "", "status": "使用用户给出的拉丁学名"}
    if not latin_name and not herb_name.strip().isascii():
        resolved = resolve_latin_name(repository, herb_name.strip())
        latin_name = resolved["latin_name"]
    try:
        plan = build_query_plan(herb_name, topic, latin_name)
    except ValueError as exc:
        return {"status": "invalid_query", "message": str(exc)}
    found = []
    executed = []
    total_hits = 0
    for query in plan["queries"]:
        result = search_europe_pmc(query, max_results=8)
        executed.append(query)
        if result.get("error"):
            return {"status": "search_error", "error": result["error"],
                    "queries": executed, "name_resolution": resolved}
        total_hits += int(result.get("total_hits") or 0)
        found.extend(result.get("papers") or [])
        matched = filter_papers(found, plan["plant_term"], plan["topic_terms"], limit=6)
        if len(matched) >= max_results:
            break
    matched = filter_papers(found, plan["plant_term"], plan["topic_terms"], limit=max_results)
    if not matched:
        return {"status": "no_species_match", "herb_name": herb_name,
                "latin_name": plan["latin_name"], "name_resolution": resolved,
                "queries": executed, "database_hits_raw": total_hits,
                "papers": [], "notice": "没有在返回记录的标题或摘要中核验到指定物种；未引入泛泛的创伤愈合论文。请核实拉丁学名或改用其他文献源。"}
    existing = index.load_records()
    docs = []
    warnings = []
    for p in matched:
        identity = paper_key(p) + "|herb:" + herb_name.strip()
        if identity in existing and existing[identity].get("text"):
            continue
        text = p.get("abstract") or ""
        content_type = "abstract"
        license_name = ""
        if p.get("is_open_access") and p.get("pmcid"):
            full = load_licensed_fulltext(p["pmcid"], is_open_access=True)
            if full.get("status") == "fulltext":
                text = full["text"]
                content_type = "fulltext"
                license_name = full["license"]
            else:
                warnings.append(f'{p.get("title", "")}：仅索引摘要（{full.get("reason", "不符合全文要求")}）')
        if not text.strip():
            warnings.append(f'{p.get("title", "")}：无可用摘要或可授权全文，跳过入库')
            continue
        docs.append({
            "paper_id": identity,
            "herb_name": herb_name.strip(),
            "latin_name": plan["latin_name"],
            "title": p.get("title", ""), "doi": p.get("doi", ""),
            "pmcid": p.get("pmcid", ""), "year": p.get("year", ""),
            "article_url": p.get("article_url", ""),
            "content_type": content_type, "license": license_name,
            "relevance_label": p.get("relevance_label", ""),
            "text": text,
        })
    try:
        # 即使本次全部是重复论文，也调用 add_papers([])：
        # 如上次 papers.json 已写但 FAISS 写入失败，它会自动执行 rebuild() 修复。
        stats = index.add_papers(docs)
        snippets = index.search(f"{herb_name} {plan['latin_name']} {topic}", k=3, herb_name=herb_name)
    except Exception as exc:
        return {"status": "index_error", "message": f"向量索引失败：{type(exc).__name__}: {exc}",
                "papers": [min_paper(p) for p in matched], "queries": executed,
                "notice": "在线论文搜索成功，但不能声称向量入库完成"}
    return {
        "status": "ok" if stats.get("indexed_chunks", 0) > 0 else "no_indexable_text",
        "herb_name": herb_name, "latin_name": plan["latin_name"],
        "name_resolution": resolved, "queries": executed,
        "papers": [min_paper(p) for p in matched],
        "index": stats,
        "retrieved_evidence": [min_chunk(c) for c in snippets],
        "warnings": warnings[:5],
        "notice": "只有在标题/摘要出现指定药材名或学名的记录才会收录；主题词命中不代表药效证实；未明示宽松许可证的全文只索引可用摘要。",
    }


def min_paper(p: Dict):
    return {k: p.get(k) for k in (
        "title", "year", "doi", "pmid", "pmcid", "article_url",
        "is_open_access", "relevance_label", "topic_term_matched")}


def min_chunk(c: Dict):
    return {k: c.get(k) for k in (
        "title", "year", "doi", "pmcid", "url", "content_type",
        "relevance_label", "similarity", "chunk_id", "text")}

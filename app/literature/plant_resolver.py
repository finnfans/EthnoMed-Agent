# 维持与已存在的 Neo4jRepository.DRUG_NAME_EXPR 相同的名称优先级，
# 但不依赖数据库驱动导入，方便单独进行离线测试。
DRUG_NAME_EXPR = "COALESCE(d.Chin, d.Name, d.name, d.title, d.Latin, d.medicine, toString(d.id), '未知药材')"
from app.literature.query_builder import valid_binomial


def resolve_latin_name(repository, herb_name: str):
    # 参数化、只读查询；原 Neo4jRepository 与评分代码均不改。
    q = f"""
    MATCH (d:Drug)
    WITH d, {DRUG_NAME_EXPR} AS drug_name
    WHERE drug_name = $herb
    RETURN d.Latin AS latin, d.Name AS name, d.Chin AS chinese
    LIMIT 3
    """
    try:
        rows = repository.run_query(q, {"herb": herb_name})
    except Exception as exc:
        return {"latin_name": "", "status": f"图谱学名查询失败：{type(exc).__name__}"}
    # 只接受图谱中明示的、符合植物双名法格式的字段；不利用 LLM 猜名。
    values = [str(row.get(field) or "").strip()
              for row in rows for field in ("latin", "name")]
    candidates = sorted({x for x in values if valid_binomial(x)})
    if len(candidates) == 1:
        return {"latin_name": candidates[0], "status": "来自 Drug.Latin 字段；仍需核验物种鉴定"}
    if len(candidates) > 1:
        return {"latin_name": "", "status": "图谱存在多个学名，需人工核验，未自动选择"}
    return {"latin_name": "", "status": "图谱未找到有效双名法学名，不自动猜测"}

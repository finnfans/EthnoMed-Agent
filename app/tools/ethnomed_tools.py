import json
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from app.database.neo4j_repository import (
    DRUG_NAME_EXPR,
    S_NAME_EXPR,
    Neo4jRepository,
)
from app.services.recommend_service import RecommendService


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def build_tools(
    repository: Neo4jRepository,
    recommender: RecommendService,
    allow_full_scoring: bool = False,
    scoring_cache: Optional[Dict[str, Any]] = None,
):
    """使用固定、参数化、只读的 Cypher；从不接受模型生成的 Cypher。"""
    if scoring_cache is None:
        scoring_cache = {}

    @tool
    def search_direct_treatment(target_tcmd: str) -> str:
        """查询图谱直接记录 Treat 目标传统病症的药材。适合问「有哪些直接治疗记录」，无需跑完整评分。"""
        target_tcmd = target_tcmd.strip()
        if not target_tcmd:
            return _json({"error": "目标病症不能为空"})
        try:
            records = repository.get_direct_candidates(target_tcmd)
            # 完整候选集合不变；这里只限制向 LLM 返回的记录长度。
            shown = [{"药材名称": name,
                      "直接病症": rec.get("direct_diseases", []),
                      "记录民族": rec.get("direct_ethnic", [])}
                     for name, rec in list(records.items())[:30]]
            return _json({"目标病症": target_tcmd,
                          "直接候选总数": len(records), "直接候选": shown,
                          "备注": "来自 Neo4j Treat 关系，仅表示传统记录，不能推出临床疗效"})
        except Exception as exc:
            return _json({"error": f"图谱查询失败：{exc}"})

    @tool
    def get_drug_treat_records(drug_name: str) -> str:
        """查询某个药材在 Neo4j 中的 Treat 传统病症记录和民族来源，供药材证据解释使用。"""
        drug_name = drug_name.strip()
        if not drug_name:
            return _json({"error": "药材名称不能为空"})
        query = f"""
        MATCH (d:Drug)-[r:Treat]->(s)
        WITH d, r, s, {DRUG_NAME_EXPR} AS drug_name, {S_NAME_EXPR} AS disease_name
        WHERE drug_name = $name
        RETURN DISTINCT disease_name AS disease, r.Ethnic AS ethnic
        ORDER BY disease
        LIMIT 40
        """
        try:
            rows: List[Dict[str, Any]] = repository.run_query(query, {"name": drug_name})
            return _json({"药材名称": drug_name, "传统病症记录": rows,
                          "说明": "最多展示40条 Treat 记录，非临床推荐"})
        except Exception as exc:
            return _json({"error": f"药材证据查询失败：{exc}"})

    @tool
    def search_target_nodes(target_tcmd: str) -> str:
        """检查目标病症名称是否在知识图谱中存在，并返回匹配节点的标签和属性。"""
        try:
            nodes = repository.get_target_nodes(target_tcmd.strip())
            return _json({"目标": target_tcmd, "匹配数量": len(nodes), "节点": nodes[:10]})
        except Exception as exc:
            return _json({"error": f"节点查询失败：{exc}"})

    @tool
    def run_v15_recommendation(target_tcmd: str, top_n: int = 5) -> str:
        """根据指定目标传统病症，运行原 V15 多维证据候选筛选与完整 A/B/C/D 分层评分。
        当用户自然语言要求「哪些民族药值得研究」「推荐/筛选相关研究候选」「比较候选优先级」
        「给出优先研究名单、排名、评分、证据强弱或 A/B/C/D 分层」时，应该调用本工具；
        用户不需要知道 V15 或内部工具名。仅问直接 Treat 记录时则应选 search_direct_treatment。
        该操作可能耗时并产生 DeepSeek API 费用，必须通过服务端授权检查后才能执行。
        结果仅供领域研究，不等同于安全有效的临床用药建议。"""
        if not allow_full_scoring:
            return _json({"status": "needs_permission",
                          "message": "完整V15评分尚未授权；请用户在左侧勾选‘允许运行完整 V15 评分’后重试"})
        target_tcmd = target_tcmd.strip()
        if not target_tcmd:
            return _json({"error": "目标病症不能为空"})
        count = min(max(int(top_n), 1), 10)
        try:
            # 同一次 Streamlit 会话复用计算结果，不影响 V15 内部运算和排序。
            cache_key = repr((target_tcmd, recommender.config))
            if cache_key not in scoring_cache:
                scoring_cache[cache_key] = recommender.recommend(target_tcmd)
            raw = scoring_cache[cache_key]
            df = raw["results_df"]
            columns = ["药材名称", "候选类型", "类内推荐分",
                       "多民族共识(30)", "同属植物类比(25)", "TCMD语义相关性(45)",
                       "现代机制分(0-35)", "置信度", "证据完整度(%)", "核心证据"]
            candidates = df[columns].head(count).where(df[columns].notna(), None)
            summary = df["候选类型"].value_counts().to_dict()
            return _json({"目标病症": target_tcmd,
                          "总候选数": len(df), "各层候选数": summary,
                          "按原V15分层排序的候选": candidates.to_dict(orient="records"),
                          "提示": "排序先A/B/C/D，再按层内推荐分；现代机制分不参与主排序；证据完整度不等同于经过验证的概率置信度。"})
        except Exception as exc:
            return _json({"error": f"V15 完整评分失败：{exc}"})

    return [search_direct_treatment, get_drug_treat_records,
            search_target_nodes, run_v15_recommendation]

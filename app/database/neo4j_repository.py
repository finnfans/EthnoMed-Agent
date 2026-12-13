from typing import Any, Dict, List, Optional

import pandas as pd
from neo4j import GraphDatabase

from app.core.config import Neo4jConfig
from app.utils.text_utils import parse_ethnic

DRUG_NAME_EXPR = "COALESCE(d.Chin, d.Name, d.name, d.title, d.Latin, d.medicine, toString(d.id), '未知药材')"
S_NAME_EXPR = "COALESCE(s.Name, s.name, s.title, s.Chin, s.Latin, s.medicine, toString(s.id), '未知病症')"
N_NAME_EXPR = "COALESCE(n.Name, n.name, n.title, n.Chin, n.Latin, n.medicine, toString(n.id), 'Unknown')"
G_NAME_EXPR = "COALESCE(g.Chin, g.Name, g.name, g.Latin, toString(g.id), '未知属')"
M_NAME_EXPR = "COALESCE(m.Name, m.name, m.title, m.Chin, m.Latin, m.medicine, toString(m.id), '未知现代疾病')"


class Neo4jRepository:
    def __init__(self, config: Neo4jConfig):
        self.config = config
        self.driver = GraphDatabase.driver(
            config.uri,
            auth=(config.user, config.password),
        )

    def verify_connectivity(self) -> None:
        self.driver.verify_connectivity()

    def close(self) -> None:
        self.driver.close()

    def run_query(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        with self.driver.session(database=self.config.database) as session:
            return [r.data() for r in session.run(query, params or {})]

    def get_target_nodes(self, target_name: str) -> List[Dict[str, Any]]:
        q = f"""
        MATCH (n)
        WITH n, {N_NAME_EXPR} AS node_name
        WHERE node_name = $target
        RETURN labels(n) AS 标签, node_name AS 名称, properties(n) AS 属性
        LIMIT 50
        """
        return self.run_query(q, {"target": target_name})

    def get_direct_candidates(self, target_name: str) -> Dict[str, Dict[str, Any]]:
        """直接 Treat 目标病症的药材，强制召回，不设 LIMIT。"""
        q = f"""
        MATCH (d:Drug)-[r:Treat]->(s)
        WITH d, r, s, {DRUG_NAME_EXPR} AS drug_name, {S_NAME_EXPR} AS disease_name
        WHERE disease_name = $target
        RETURN DISTINCT drug_name AS drug,
               collect(DISTINCT disease_name) AS direct_diseases,
               collect(DISTINCT r.Ethnic) AS ethnic_raw,
               collect(DISTINCT properties(r)) AS rel_props
        ORDER BY drug
        """
        rows = self.run_query(q, {"target": target_name})
        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            eth = []
            for x in r.get("ethnic_raw", []):
                eth.extend(parse_ethnic(x))
            out[r["drug"]] = {
                "direct_diseases": sorted(set(r.get("direct_diseases", []))),
                "direct_ethnic": sorted(set(eth)),
                "rel_props": r.get("rel_props", []),
            }
        return out

    def load_treat_pairs(self) -> pd.DataFrame:
        q = f"""
        MATCH (d:Drug)-[r:Treat]->(s)
        WITH d, r, s, {DRUG_NAME_EXPR} AS drug_name, {S_NAME_EXPR} AS disease_name
        WHERE drug_name <> '未知药材' AND disease_name <> '未知病症'
        RETURN drug_name AS drug, disease_name AS disease, collect(DISTINCT r.Ethnic) AS ethnic_raw
        """
        rows = self.run_query(q)
        data = []
        for r in rows:
            eth = []
            for x in r.get("ethnic_raw", []):
                eth.extend(parse_ethnic(x))
            data.append({
                "drug": r["drug"],
                "disease": r["disease"],
                "ethnic": sorted(set(eth)),
            })
        return pd.DataFrame(data)

    def load_drug_genus(self) -> pd.DataFrame:
        q = f"""
        MATCH (d:Drug)-[:Belong]->(g:Genus)
        WITH d, g, {DRUG_NAME_EXPR} AS drug_name, {G_NAME_EXPR} AS genus_name
        WHERE drug_name <> '未知药材' AND genus_name <> '未知属'
        RETURN DISTINCT drug_name AS drug, genus_name AS genus
        """
        return pd.DataFrame(self.run_query(q))

    def get_modern_diseases_for_drug(self, drug: str, limit_n: int) -> List[str]:
        if limit_n <= 0:
            return []

        queries = [
            f"""
            MATCH (d:Drug)
            WITH d, {DRUG_NAME_EXPR} AS drug_name
            WHERE drug_name = $drug
            MATCH (d)-[:Has]->(c)
            MATCH p=(c)-[*1..3]-(m:Disease)
            WITH DISTINCT {M_NAME_EXPR} AS mmd
            WHERE mmd <> '未知现代疾病'
            RETURN mmd LIMIT $limit
            """,
            f"""
            MATCH (d:Drug)
            WITH d, {DRUG_NAME_EXPR} AS drug_name
            WHERE drug_name = $drug
            MATCH p=(d)-[*2..3]-(m:Disease)
            WITH DISTINCT {M_NAME_EXPR} AS mmd
            WHERE mmd <> '未知现代疾病'
            RETURN mmd LIMIT $limit
            """,
        ]

        out: List[str] = []
        for q in queries:
            try:
                for r in self.run_query(q, {"drug": drug, "limit": limit_n}):
                    m = r.get("mmd")
                    if m and m not in out:
                        out.append(m)
                    if len(out) >= limit_n:
                        break
            except Exception:
                pass
            if len(out) >= limit_n:
                break
        return out[:limit_n]

    def load_modern_candidate_drugs(self, limit_n: int) -> pd.DataFrame:
        """
        独立召回“现代机制候选”药材。
        这一部分不依赖 Drug-[:Treat]->TCMD 关系，而是从成分/靶点/现代疾病链路中召回，
        用于产生真正的 C 类候选；后续仍需要 DeepSeek 判断 MMD 与目标 TCMD 是否相关。
        """
        if limit_n <= 0:
            return pd.DataFrame(columns=["drug", "mmd_count"])

        q = f"""
        MATCH (d:Drug)
        WITH d, {DRUG_NAME_EXPR} AS drug_name
        WHERE drug_name <> '未知药材'
        OPTIONAL MATCH (d)-[:Has]->(c)
        OPTIONAL MATCH p1=(c)-[*1..3]-(m1:Disease)
        WITH d, drug_name, collect(DISTINCT m1) AS mmd_nodes_1
        OPTIONAL MATCH p2=(d)-[*2..3]-(m2:Disease)
        WITH drug_name, mmd_nodes_1, collect(DISTINCT m2) AS mmd_nodes_2
        WITH drug_name, mmd_nodes_1 + mmd_nodes_2 AS all_mmd_nodes
        WITH drug_name, [x IN all_mmd_nodes WHERE x IS NOT NULL] AS mmd_nodes
        WITH drug_name, size(mmd_nodes) AS mmd_count
        WHERE mmd_count > 0
        RETURN drug_name AS drug, mmd_count
        ORDER BY mmd_count DESC, drug_name
        LIMIT $limit
        """
        return pd.DataFrame(self.run_query(q, {"limit": limit_n}))

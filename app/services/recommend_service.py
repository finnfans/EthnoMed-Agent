# -*- coding: utf-8 -*-
from typing import Any, Callable, Dict, Optional

import pandas as pd

from app.core.config import ScoringConfig
from app.database.neo4j_repository import Neo4jRepository
from app.services.scoring_service import ScoringService
from app.utils.text_utils import type_order

ProgressCallback = Optional[Callable[[int, int, str], None]]


class RecommendService:
    def __init__(
        self,
        repository: Neo4jRepository,
        scoring_service: ScoringService,
        config: ScoringConfig,
    ):
        self.repository = repository
        self.scoring = scoring_service
        self.config = config

    def recommend(
        self,
        target: str,
        progress_callback: ProgressCallback = None,
    ) -> Dict[str, Any]:
        target = target.strip()
        if not target:
            raise ValueError("请输入目标病症。")

        target_nodes = self.repository.get_target_nodes(target)
        direct = self.repository.get_direct_candidates(target)
        direct_names = set(direct.keys())

        treat_df = self.repository.load_treat_pairs()
        genus_df = self.repository.load_drug_genus()

        modern_candidate_df = self.repository.load_modern_candidate_drugs(
            self.config.modern_candidate_limit if self.config.enable_modern else 0
        )

        candidates = self.scoring.build_candidates(
            target,
            treat_df,
            direct,
            modern_candidate_df,
        )

        if treat_df.empty or not candidates:
            raise ValueError("Treat 数据或候选药材为空。")

        treat_group = {k: v.copy() for k, v in treat_df.groupby("drug")}
        rows = []

        for i, drug in enumerate(candidates):
            if progress_callback is not None:
                progress_callback(i + 1, len(candidates), drug)

            sub = treat_group.get(
                drug,
                pd.DataFrame(columns=["drug", "disease", "ethnic"]),
            )
            diseases = (
                sub["disease"].dropna().unique().tolist()
                if not sub.empty
                else []
            )

            rel_map = self.scoring.compute_relevance_map(target, diseases)

            s_ethnic, weighted_ethnic, ethnics = self.scoring.ethnic_score(
                sub,
                rel_map,
            )

            s_genus, weighted_genus, genus_count, genus_evi = self.scoring.genus_score(
                drug,
                target,
                genus_df,
                treat_df,
            )

            (
                s_tcmd,
                max_tcmd,
                top3_tcmd,
                related_tcmd_count,
                related_tcmds,
            ) = self.scoring.tcmd_semantic_score(rel_map, target)

            mmds = (
                self.repository.get_modern_diseases_for_drug(
                    drug,
                    self.config.max_mmd_eval,
                )
                if self.config.enable_modern
                else []
            )

            (
                s_modern,
                max_mmd,
                top3_mmd,
                related_mmd_count,
                modern_evi,
            ) = self.scoring.modern_score(target, mmds)

            direct_diseases = direct.get(drug, {}).get("direct_diseases", [])
            direct_ethnic = direct.get(drug, {}).get("direct_ethnic", [])

            recommend_score = round(s_ethnic + s_genus + s_tcmd, 2)

            is_strong_tcmd = (
                s_tcmd >= float(self.config.min_b_tcmd_score)
                and related_tcmd_count >= int(self.config.min_b_related_count)
                and max_tcmd >= float(self.config.relevance_threshold)
            )

            is_strong_modern = (
                self.config.enable_modern
                and related_mmd_count > 0
                and s_modern >= float(self.config.min_c_modern_score)
            )

            if drug in direct_names:
                cand_type = "A 直接记录候选"
            elif is_strong_tcmd:
                cand_type = "B 高相关TCMD候选"
            elif is_strong_modern:
                cand_type = "C 现代机制候选"
            else:
                cand_type = "D 弱证据候选"

            if self.config.enable_modern and len(mmds) > 0:
                modern_status = (
                    "有现代链路"
                    if related_mmd_count > 0
                    else "有MMD但低相关"
                )
                modern_norm = round((s_modern / 35.0) * 100, 2)
                research_score = round(
                    recommend_score * 0.75 + modern_norm * 0.25,
                    2,
                )
            elif self.config.enable_modern:
                modern_status = "未覆盖"
                research_score = None
            else:
                modern_status = "未启用"
                research_score = None

            ev = []
            ev.append(
                "直接Treat："
                + ("、".join(direct_diseases) if direct_diseases else "无")
            )

            if ethnics:
                ev.append("民族证据：" + "、".join(ethnics[:8]))
            if genus_evi:
                ev.append("同属支持：" + "、".join(genus_evi[:5]))
            if related_tcmds:
                ev.append("相关TCMD：" + "、".join(related_tcmds[:6]))
            if modern_evi:
                ev.append("现代关联：" + "、".join(modern_evi[:6]))
            elif self.config.enable_modern and not mmds:
                ev.append("现代机制：图谱未召回MMD候选，不参与推荐优先排序")

            evidence_flags = sum(
                [
                    bool(direct_diseases),
                    s_ethnic > 0,
                    s_genus > 0,
                    s_tcmd > 0,
                    s_modern > 0,
                ]
            )

            confidence_pct = min(100, evidence_flags * 20)
            confidence = (
                "高"
                if confidence_pct >= 80
                else ("中" if confidence_pct >= 50 else "低")
            )

            rows.append(
                {
                    "药材名称": drug,
                    "候选类型": cand_type,
                    "类内推荐分": recommend_score,
                    "现代机制分(0-35)": s_modern,
                    "现代机制状态": modern_status,
                    "综合研究潜力分": research_score,
                    "多民族共识(30)": s_ethnic,
                    "同属植物类比(25)": s_genus,
                    "TCMD语义相关性(45)": s_tcmd,
                    "直接记录病症": "、".join(direct_diseases),
                    "直接民族": "、".join(direct_ethnic),
                    "最高TCMD语义": max_tcmd,
                    "Top3TCMD均值": top3_tcmd,
                    "相关TCMD数": related_tcmd_count,
                    "加权民族数": weighted_ethnic,
                    "民族体系数": len(ethnics),
                    "加权同属数": weighted_genus,
                    "同属有效药材数": genus_count,
                    "MMD候选数": len(mmds),
                    "现代最高相关": max_mmd,
                    "Top3MMD均值": top3_mmd,
                    "相关MMD数": related_mmd_count,
                    "置信度": confidence,
                    "证据完整度(%)": confidence_pct,
                    "核心证据": "；".join(ev),
                    "候选类型排序": type_order(cand_type),
                }
            )

        if not rows:
            raise ValueError("没有评分结果。")

        df = pd.DataFrame(rows)
        df = df.sort_values(
            ["候选类型排序", "类内推荐分"],
            ascending=[True, False],
        ).reset_index(drop=True)

        return {
            "target": target,
            "target_nodes": target_nodes,
            "direct": direct,
            "direct_names": sorted(direct_names),
            "candidate_count": len(candidates),
            "candidates": candidates,
            "treat_df": treat_df,
            "treat_group": treat_group,
            "genus_df": genus_df,
            "results_df": df,
        }

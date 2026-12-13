# -*- coding: utf-8 -*-
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.core.config import ScoringConfig
from app.database.neo4j_repository import Neo4jRepository
from app.services.semantic_service import SemanticService
from app.utils.text_utils import (
    normalize_text,
    saturation_score,
    weighted_count_to_score,
)


class ScoringService:
    def __init__(
        self,
        repository: Neo4jRepository,
        semantic_service: SemanticService,
        config: ScoringConfig,
    ):
        self.repository = repository
        self.semantic = semantic_service
        self.config = config

    def compute_relevance_map(
        self,
        target_name: str,
        diseases: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        unique = []
        for d in diseases:
            if d and d not in unique:
                unique.append(d)

        unique = sorted(
            unique,
            key=lambda x: self.semantic.fallback_relevance(target_name, x).get("relevance", 0),
            reverse=True,
        )

        out: Dict[str, Dict[str, Any]] = {}
        for d in unique[: self.config.max_tcmd_eval]:
            out[d] = self.semantic.tcmd_relevance(target_name, d)
        return out

    def ethnic_score(
        self,
        treat_rows: pd.DataFrame,
        rel_map: Dict[str, Dict[str, Any]],
    ) -> Tuple[float, float, List[str]]:
        weights: Dict[str, float] = {}

        for _, row in treat_rows.iterrows():
            disease = row["disease"]
            rel = float(rel_map.get(disease, {}).get("relevance", 0))
            if rel < self.config.relevance_threshold:
                continue

            for eth in row.get("ethnic", []) or []:
                weights[eth] = max(weights.get(eth, 0.0), rel)

        w = sum(weights.values())
        return (
            weighted_count_to_score(w, 30, 15),
            round(w, 3),
            sorted(weights.keys()),
        )

    def tcmd_semantic_score(
        self,
        rel_map: Dict[str, Dict[str, Any]],
        target_name: str,
    ) -> Tuple[float, float, float, int, List[str]]:
        """
        TCMD语义相关性（0-45），用于衡量药材除目标病症外的相关传统病症证据。
        V15 收紧规则：不再让一个高相似病症把分数直接拉满，强调 Top3 均值与适度广度。
        """
        rels: List[float] = []
        names: List[str] = []

        for disease, res in rel_map.items():
            if normalize_text(disease) == normalize_text(target_name):
                continue

            r = float(res.get("relevance", 0))
            if r >= self.config.relevance_threshold:
                rels.append(r)
                names.append(disease)

        if not rels:
            return 0.0, 0.0, 0.0, 0, []

        rels = sorted(rels, reverse=True)
        max_r = rels[0]
        top3 = sum(rels[:3]) / min(3, len(rels))
        breadth_bonus = min(15.0, len(rels) * 1.5)

        score = max_r * 18 + top3 * 12 + breadth_bonus
        return (
            round(min(45, score), 2),
            round(max_r, 3),
            round(top3, 3),
            len(rels),
            names,
        )

    def genus_score(
        self,
        drug: str,
        target_name: str,
        genus_df: pd.DataFrame,
        treat_df: pd.DataFrame,
    ) -> Tuple[float, float, int, List[str]]:
        if genus_df.empty:
            return 0.0, 0.0, 0, []

        my_genus = (
            genus_df[genus_df["drug"] == drug]["genus"]
            .dropna()
            .unique()
            .tolist()
        )
        if not my_genus:
            return 0.0, 0.0, 0, []

        same_drugs = (
            genus_df[
                (genus_df["genus"].isin(my_genus))
                & (genus_df["drug"] != drug)
            ]["drug"]
            .dropna()
            .unique()
            .tolist()
        )

        weights: Dict[str, float] = {}
        evidence: List[str] = []

        for od in same_drugs:
            sub = treat_df[treat_df["drug"] == od]
            if sub.empty:
                continue

            diseases = sub["disease"].dropna().unique().tolist()
            diseases = sorted(
                diseases,
                key=lambda x: self.semantic.fallback_relevance(target_name, x).get("relevance", 0),
                reverse=True,
            )[: self.config.max_tcmd_eval]

            best_r = 0.0
            best_d = ""

            for dis in diseases:
                r = float(
                    self.semantic.tcmd_relevance(target_name, dis).get("relevance", 0)
                )
                if r > best_r:
                    best_r = r
                    best_d = dis

            if best_r >= self.config.relevance_threshold:
                weights[od] = best_r
                evidence.append(f"{od}({best_d}:{round(best_r, 2)})")

        w = sum(weights.values())
        return (
            saturation_score(w, 25, k=0.34),
            round(w, 3),
            len(weights),
            evidence[:8],
        )

    def modern_score(
        self,
        target_name: str,
        mmds: List[str],
    ) -> Tuple[float, float, float, int, List[str]]:
        if not self.config.enable_modern or not mmds:
            return 0.0, 0.0, 0.0, 0, []

        threshold = max(self.config.relevance_threshold, 0.60)
        rels: List[float] = []
        evidence: List[str] = []

        for m in mmds[: self.config.max_mmd_eval]:
            res = self.semantic.mmd_relevance(target_name, m)
            r = float(res.get("relevance", 0))
            if r >= threshold:
                rels.append(r)
                evidence.append(f"{m}({round(r, 2)})")

        if not rels:
            return 0.0, 0.0, 0.0, 0, []

        rels = sorted(rels, reverse=True)
        max_r = rels[0]
        top3 = sum(rels[:3]) / min(3, len(rels))
        score = max_r * 20 + top3 * 10 + min(5.0, len(rels) * 1.25)

        return (
            round(min(35, score), 2),
            round(max_r, 3),
            round(top3, 3),
            len(rels),
            evidence[:8],
        )

    def build_candidates(
        self,
        target_name: str,
        treat_df: pd.DataFrame,
        direct: Dict[str, Dict[str, Any]],
        modern_df: Optional[pd.DataFrame] = None,
    ) -> List[str]:
        """
        候选池构造：
        1. A类直接 Treat 目标病症药材强制加入，不受上限截断；
        2. 从传统 TCMD 粗相关中召回 B/D 候选；
        3. 从现代链路中独立召回 C 候选，避免 C 类永远为 0。
        """
        direct_names = list(direct.keys())
        out: List[str] = []

        for d in direct_names:
            if d not in out:
                out.append(d)

        if not treat_df.empty:
            df = treat_df.copy()
            df["rough"] = df["disease"].apply(
                lambda x: self.semantic.fallback_relevance(target_name, x).get("relevance", 0)
            )

            rel_df = df[
                df["rough"]
                >= max(0.20, self.config.relevance_threshold - 0.35)
            ]

            grouped = (
                rel_df.groupby("drug")
                .agg(
                    max_rough=("rough", "max"),
                    cnt=("disease", "nunique"),
                )
                .reset_index()
            )

            grouped = grouped.sort_values(
                ["max_rough", "cnt"],
                ascending=[False, False],
            )

            related = grouped["drug"].head(self.config.candidate_limit).tolist()
            for d in related:
                if d not in out:
                    out.append(d)

        if modern_df is not None and not modern_df.empty:
            for d in modern_df["drug"].dropna().astype(str).tolist():
                if d not in out:
                    out.append(d)

        return out

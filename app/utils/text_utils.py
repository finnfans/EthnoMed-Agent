# -*- coding: utf-8 -*-
import math
from typing import Any, List

ETHNIC_MAPPING = {
    "侗族": "侗药", "侗药": "侗药", "苗族": "苗药", "苗药": "苗药", "瑶族": "瑶药", "瑶药": "瑶药",
    "藏族": "藏药", "藏药": "藏药", "维族": "维药", "维吾尔": "维药", "维吾尔族": "维药", "维吾尔药": "维药", "维药": "维药",
    "傣族": "傣药", "傣药": "傣药", "彝族": "彝药", "彝药": "彝药", "土家族": "土家药", "土家药": "土家药",
    "壮族": "壮药", "壮药": "壮药", "仡佬族": "仡佬药", "仡佬药": "仡佬药", "哈尼族": "哈尼药", "哈尼药": "哈尼药",
    "基诺族": "基诺药", "基诺药": "基诺药", "回族": "回药", "回药": "回药", "蒙古族": "蒙药", "蒙族": "蒙药", "蒙药": "蒙药",
    "怒族": "怒药", "怒药": "怒药", "白族": "白药", "白药": "白药", "傈僳族": "傈僳药", "傈僳药": "傈僳药",
}


def normalize_text(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip().replace(" ", "").replace("　", "")
    s = s.replace("，", ",").replace("、", ",")
    return s


def parse_ethnic(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        res = []
        for item in raw:
            res.extend(parse_ethnic(item))
        return sorted(set(res))
    s = str(raw).strip()
    if not s:
        return []
    s = s.replace("，", ",").replace("、", ",").replace("/", ",").replace("；", ",").replace(";", ",")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return sorted(set([ETHNIC_MAPPING.get(p, p) for p in parts]))


def type_order(t: str) -> int:
    if str(t).startswith("A"):
        return 0
    if str(t).startswith("B"):
        return 1
    if str(t).startswith("C"):
        return 2
    return 3


def weighted_count_to_score(x: float, max_score: float, first_score: float) -> float:
    """加权证据数量 -> 非线性分数。第一个证据价值较高，后续逐渐饱和。"""
    if x <= 0:
        return 0.0
    if x < 1:
        return round(first_score * x, 2)
    if x < 2:
        return round(first_score + (x - 1) * (max_score - first_score) * 0.45, 2)
    if x < 3:
        base = first_score + (max_score - first_score) * 0.45
        return round(base + (x - 2) * (max_score - base) * 0.50, 2)
    if x < 4:
        base1 = first_score + (max_score - first_score) * 0.45
        base2 = base1 + (max_score - base1) * 0.50
        return round(base2 + (x - 3) * (max_score - base2) * 0.60, 2)
    return float(max_score)


def saturation_score(x: float, max_score: float, k: float = 0.33) -> float:
    """
    更温和的饱和函数，用于同属类比等间接证据。
    一个同属有效药材有价值，但不会起步过高；证据越多越接近满分。
    """
    if x <= 0:
        return 0.0
    return round(max_score * (1 - math.exp(-k * x)), 2)

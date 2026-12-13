# -*- coding: utf-8 -*-
"""
民族药推荐评分系统 V15：严格分层候选版
运行：streamlit run 11_marking_deepseek_v13_layered_tabs.py --server.port 8503

核心修正：
1. 直接 Treat 目标病症的药材强制进入候选池，不受候选上限截断。
2. 直接 Treat 不计入数值分，只作为候选类型和证据标签；排序时 A 类直接记录候选优先。
3. 类内推荐分100 = 多民族共识30 + 同属植物类比25 + TCMD语义相关45。
4. 现代机制分0-35单独展示，不再用现代链路缺失惩罚民族药推荐排序。
5. TCMD-TCMD 和 TCMD-MMD 相关性调用 DeepSeek API，并做本地 JSON 缓存。
6. 兼容 Python 3.9。
"""

import os
import re
import json
import time
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st
from neo4j import GraphDatabase

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# =========================
# 1. 页面与基础配置
# =========================
st.set_page_config(page_title="民族药推荐评分系统 V15", page_icon="🌿", layout="wide")

APP_DIR = Path(__file__).resolve().parent
CACHE_FILE = APP_DIR / "deepseek_relevance_cache_v13.json"

ETHNIC_MAPPING = {
    "侗族": "侗药", "侗药": "侗药", "苗族": "苗药", "苗药": "苗药", "瑶族": "瑶药", "瑶药": "瑶药",
    "藏族": "藏药", "藏药": "藏药", "维族": "维药", "维吾尔": "维药", "维吾尔族": "维药", "维吾尔药": "维药", "维药": "维药",
    "傣族": "傣药", "傣药": "傣药", "彝族": "彝药", "彝药": "彝药", "土家族": "土家药", "土家药": "土家药",
    "壮族": "壮药", "壮药": "壮药", "仡佬族": "仡佬药", "仡佬药": "仡佬药", "哈尼族": "哈尼药", "哈尼药": "哈尼药",
    "基诺族": "基诺药", "基诺药": "基诺药", "回族": "回药", "回药": "回药", "蒙古族": "蒙药", "蒙族": "蒙药", "蒙药": "蒙药",
    "怒族": "怒药", "怒药": "怒药", "白族": "白药", "白药": "白药", "傈僳族": "傈僳药", "傈僳药": "傈僳药",
}

DRUG_NAME_EXPR = "COALESCE(d.Chin, d.Name, d.name, d.title, d.Latin, d.medicine, toString(d.id), '未知药材')"
S_NAME_EXPR = "COALESCE(s.Name, s.name, s.title, s.Chin, s.Latin, s.medicine, toString(s.id), '未知病症')"
N_NAME_EXPR = "COALESCE(n.Name, n.name, n.title, n.Chin, n.Latin, n.medicine, toString(n.id), 'Unknown')"
G_NAME_EXPR = "COALESCE(g.Chin, g.Name, g.name, g.Latin, toString(g.id), '未知属')"
M_NAME_EXPR = "COALESCE(m.Name, m.name, m.title, m.Chin, m.Latin, m.medicine, toString(m.id), '未知现代疾病')"

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
#MainMenu {visibility: hidden;} footer {visibility: hidden;}
[data-testid="stMetric"] {background:#fff;border-radius:10px;padding:12px;box-shadow:0 3px 8px rgba(0,0,0,.06);border:1px solid #e5e7eb;}
</style>
""", unsafe_allow_html=True)


def safe_secret(key: str, default: str = "") -> str:
    v = os.getenv(key)
    if v:
        return v
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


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

# =========================
# 2. 侧边栏
# =========================
with st.sidebar:
    st.title("🌿 评分参数")
    target = st.text_input("输入目标病症 / TCMD", value="损伤出血")
    top_n = st.slider("展示 Top N", 5, 100, 30, step=5)
    candidate_limit = st.slider("相关候选药材上限", 50, 1000, 150, step=50)
    relevance_threshold = st.slider("DeepSeek 高相关阈值", 0.30, 0.90, 0.65, step=0.05)
    min_b_tcmd_score = st.slider("进入B类的最低TCMD语义分", 15.0, 45.0, 30.0, step=1.0)
    min_b_related_count = st.slider("进入B类的最低相关TCMD数", 1, 6, 2, step=1)
    min_c_modern_score = st.slider("进入C类的最低现代机制分", 5.0, 35.0, 18.0, step=1.0)
    max_tcmd_eval = st.slider("每个药材最多评估 TCMD 数", 1, 12, 6, step=1)
    enable_modern = st.checkbox("启用现代机制分 0-35（单独展示，不参与主排序）", value=False)
    max_mmd_eval = st.slider("每个药材最多评估 MMD 数", 1, 15, 5, step=1)
    modern_candidate_limit = st.slider("独立现代机制候选上限", 0, 500, 120, step=20)
    st.divider()

    st.subheader("Neo4j 设置")
    neo4j_uri = st.text_input("Neo4j URI", value=safe_secret("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user = st.text_input("Neo4j User", value=safe_secret("NEO4J_USER", "neo4j"))
    neo4j_password = st.text_input("Neo4j Password", value=safe_secret("NEO4J_PASSWORD", "12345678"), type="password")
    neo4j_db = st.text_input("Neo4j Database", value=safe_secret("NEO4J_DB", "drugdata"))
    st.divider()

    st.subheader("DeepSeek 设置")
    deepseek_key = st.text_input("DeepSeek API Key", value=safe_secret("DEEPSEEK_API_KEY", ""), type="password")
    deepseek_base_url = st.text_input("Base URL", value=safe_secret("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    deepseek_model = st.text_input("模型名称", value=safe_secret("DEEPSEEK_MODEL", "deepseek-chat"))
    bypass_cache = st.checkbox("忽略缓存，重新请求 DeepSeek", value=False)
    run_btn = st.button("开始评分", type="primary", use_container_width=True)
    if st.button("清除 DeepSeek 缓存", use_container_width=True):
        if CACHE_FILE.exists():
            CACHE_FILE.unlink()
        st.success("缓存已清除")

# =========================
# 3. Neo4j 查询服务
# =========================
@st.cache_resource(show_spinner=False)
def get_driver(uri: str, user: str, password: str):
    return GraphDatabase.driver(uri, auth=(user, password))

try:
    driver = get_driver(neo4j_uri, neo4j_user, neo4j_password)
except Exception as e:
    st.error(f"Neo4j 连接失败：{e}")
    st.stop()


def run_query(query: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    with driver.session(database=neo4j_db) as session:
        return [r.data() for r in session.run(query, params or {})]


def get_target_nodes(target_name: str) -> List[Dict[str, Any]]:
    q = f"""
    MATCH (n)
    WITH n, {N_NAME_EXPR} AS node_name
    WHERE node_name = $target
    RETURN labels(n) AS 标签, node_name AS 名称, properties(n) AS 属性
    LIMIT 50
    """
    return run_query(q, {"target": target_name})


def get_direct_candidates(target_name: str) -> Dict[str, Dict[str, Any]]:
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
    rows = run_query(q, {"target": target_name})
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


@st.cache_data(show_spinner=False, ttl=3600)
def load_treat_pairs(uri: str, user: str, password: str, db: str) -> pd.DataFrame:
    local_driver = GraphDatabase.driver(uri, auth=(user, password))
    q = f"""
    MATCH (d:Drug)-[r:Treat]->(s)
    WITH d, r, s, {DRUG_NAME_EXPR} AS drug_name, {S_NAME_EXPR} AS disease_name
    WHERE drug_name <> '未知药材' AND disease_name <> '未知病症'
    RETURN drug_name AS drug, disease_name AS disease, collect(DISTINCT r.Ethnic) AS ethnic_raw
    """
    with local_driver.session(database=db) as session:
        rows = [r.data() for r in session.run(q)]
    data = []
    for r in rows:
        eth = []
        for x in r.get("ethnic_raw", []):
            eth.extend(parse_ethnic(x))
        data.append({"drug": r["drug"], "disease": r["disease"], "ethnic": sorted(set(eth))})
    return pd.DataFrame(data)


@st.cache_data(show_spinner=False, ttl=3600)
def load_drug_genus(uri: str, user: str, password: str, db: str) -> pd.DataFrame:
    local_driver = GraphDatabase.driver(uri, auth=(user, password))
    q = f"""
    MATCH (d:Drug)-[:Belong]->(g:Genus)
    WITH d, g, {DRUG_NAME_EXPR} AS drug_name, {G_NAME_EXPR} AS genus_name
    WHERE drug_name <> '未知药材' AND genus_name <> '未知属'
    RETURN DISTINCT drug_name AS drug, genus_name AS genus
    """
    with local_driver.session(database=db) as session:
        rows = [r.data() for r in session.run(q)]
    return pd.DataFrame(rows)


def get_modern_diseases_for_drug(drug: str, limit_n: int) -> List[str]:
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
    out = []
    for q in queries:
        try:
            for r in run_query(q, {"drug": drug, "limit": limit_n}):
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


@st.cache_data(show_spinner=False, ttl=3600)
def load_modern_candidate_drugs(uri: str, user: str, password: str, db: str, limit_n: int) -> pd.DataFrame:
    """
    独立召回“现代机制候选”药材。
    这一部分不依赖 Drug-[:Treat]->TCMD 关系，而是从成分/靶点/现代疾病链路中召回，
    用于产生真正的 C 类候选；后续仍需要 DeepSeek 判断 MMD 与目标 TCMD 是否相关。
    """
    if limit_n <= 0:
        return pd.DataFrame(columns=["drug", "mmd_count"])
    local_driver = GraphDatabase.driver(uri, auth=(user, password))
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
    try:
        with local_driver.session(database=db) as session:
            rows = [r.data() for r in session.run(q, {"limit": limit_n})]
        return pd.DataFrame(rows)
    finally:
        try:
            local_driver.close()
        except Exception:
            pass

# =========================
# 4. DeepSeek 相关性
# =========================
def load_cache() -> Dict[str, Any]:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache: Dict[str, Any]) -> None:
    try:
        CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

REL_CACHE = load_cache()


def heuristic_tags(name: str) -> Set[str]:
    s = normalize_text(name)
    tags = set()
    rules = {
        "出血": ["出血", "衄", "便血", "吐血", "尿血", "血淋", "崩漏", "咯血", "呕血"],
        "外伤": ["损伤", "外伤", "创伤", "跌打", "扭伤", "伤口", "刀伤"],
        "瘀血": ["瘀", "瘀血", "血瘀"],
        "疼痛": ["痛", "疼", "疼痛"],
        "炎症": ["炎", "肿", "热", "红肿"],
        "消化道": ["胃", "肠", "腹", "消化"],
        "妇科": ["崩漏", "月经", "带下", "子宫", "产后"],
        "呼吸": ["咳", "喘", "肺", "喉", "咽"],
        "皮肤": ["疮", "疡", "皮", "癣", "疹", "痒"],
    }
    for tag, kws in rules.items():
        if any(k in s for k in kws):
            tags.add(tag)
    return tags


def fallback_relevance(a: str, b: str) -> Dict[str, Any]:
    if normalize_text(a) == normalize_text(b):
        return {"relevance": 1.0, "shared_symptom_tags": ["完全相同"], "reason": "名称完全相同"}
    ta, tb = heuristic_tags(a), heuristic_tags(b)
    inter = sorted(ta & tb)
    if not inter:
        score = 0.0
    elif "出血" in inter and "外伤" in inter:
        score = 0.85
    elif "出血" in inter:
        score = 0.65
    elif "外伤" in inter or "瘀血" in inter:
        score = 0.55
    else:
        score = 0.40
    return {"relevance": score, "shared_symptom_tags": inter, "reason": "规则兜底：" + "、".join(inter)}


def call_deepseek_json(prompt: str) -> Dict[str, Any]:
    if not deepseek_key:
        raise RuntimeError("缺少 DeepSeek API Key")
    if OpenAI is None:
        raise RuntimeError("未安装 openai 包，请先 pip install openai")
    client = OpenAI(api_key=deepseek_key, base_url=deepseek_base_url)
    try:
        resp = client.chat.completions.create(
            model=deepseek_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
    except Exception:
        resp = client.chat.completions.create(
            model=deepseek_model,
            messages=[{"role": "user", "content": prompt + "\n只输出JSON，不要输出Markdown。"}],
            temperature=0.0,
        )
    text = resp.choices[0].message.content.strip().replace("```json", "").replace("```", "").strip()
    return json.loads(text)


def deepseek_tcmd_relevance(target_name: str, other_name: str) -> Dict[str, Any]:
    key = "TCMD|" + normalize_text(target_name) + "|" + normalize_text(other_name)
    if (not bypass_cache) and key in REL_CACHE:
        return REL_CACHE[key]
    if normalize_text(target_name) == normalize_text(other_name):
        res = {"relevance": 1.0, "shared_symptom_tags": ["完全相同"], "reason": "目标病症与记录病症完全相同。"}
        REL_CACHE[key] = res; save_cache(REL_CACHE); return res
    prompt = f"""
你是中医药知识图谱语义评分助手。请判断两个中医/民族医病症是否存在症状表型、病位、病机或治疗方向相关性。
注意：相关性不代表二者是同一种病，也不代表治疗方案相同；只用于民族药推荐系统的证据加权。
请严格评分，避免把所有疾病都评高：
1.00：完全相同或明确同义词；0.80-0.95：核心症状高度一致且病位/病机高度重合；
0.60-0.79：共享明确核心症状表型（如均以出血为核心），但病位、病因或病机存在明显差异；
0.40-0.59：弱到中等相关，只共享外伤、疼痛、炎症、瘀血等部分表型；
0.00-0.39：低相关或无明显相关。请不要因为都属于“损伤/疼痛/炎症”就给高分，0.80以上必须有非常明确的核心表型一致性。
目标病症A：{target_name}
待评估病症B：{other_name}
只返回 JSON：{{"relevance":0.xx,"shared_symptom_tags":["共同标签"],"reason":"一句话理由"}}
"""
    try:
        res = call_deepseek_json(prompt)
        res["relevance"] = max(0.0, min(1.0, float(res.get("relevance", 0))))
    except Exception as e:
        res = fallback_relevance(target_name, other_name)
        res["api_error"] = str(e)
    REL_CACHE[key] = res; save_cache(REL_CACHE); time.sleep(0.03)
    return res


def deepseek_mmd_relevance(target_name: str, mmd_name: str) -> Dict[str, Any]:
    key = "MMD|" + normalize_text(target_name) + "|" + normalize_text(mmd_name)
    if (not bypass_cache) and key in REL_CACHE:
        return REL_CACHE[key]
    prompt = f"""
你是中西医结合知识图谱语义评分助手。请判断一个中医/民族医病症与一个现代医学疾病是否存在症状表型、组织器官或病理机制相关性。
注意：相关性不代表二者完全等价，也不代表可以直接替代临床诊断；只用于民族药推荐系统现代机制证据加权。
请严格评分：1.00 基本等价；0.80-0.95 核心症状、病位或机制高度一致；0.60-0.79 共享关键症状表型；0.40-0.59 弱到中等相关；0-0.39 低相关。
TCMD：{target_name}
MMD：{mmd_name}
只返回 JSON：{{"relevance":0.xx,"shared_symptom_tags":["共同标签"],"reason":"一句话理由"}}
"""
    try:
        res = call_deepseek_json(prompt)
        res["relevance"] = max(0.0, min(1.0, float(res.get("relevance", 0))))
    except Exception as e:
        res = fallback_relevance(target_name, mmd_name)
        res["api_error"] = str(e)
    REL_CACHE[key] = res; save_cache(REL_CACHE); time.sleep(0.03)
    return res

# =========================
# 5. 评分函数
# =========================
def compute_relevance_map(target_name: str, diseases: List[str]) -> Dict[str, Dict[str, Any]]:
    unique = []
    for d in diseases:
        if d and d not in unique:
            unique.append(d)
    unique = sorted(unique, key=lambda x: fallback_relevance(target_name, x).get("relevance", 0), reverse=True)
    out = {}
    for d in unique[:max_tcmd_eval]:
        out[d] = deepseek_tcmd_relevance(target_name, d)
    return out


def ethnic_score(treat_rows: pd.DataFrame, rel_map: Dict[str, Dict[str, Any]]) -> Tuple[float, float, List[str]]:
    weights: Dict[str, float] = {}
    for _, row in treat_rows.iterrows():
        disease = row["disease"]
        rel = float(rel_map.get(disease, {}).get("relevance", 0))
        if rel < relevance_threshold:
            continue
        for eth in row.get("ethnic", []) or []:
            weights[eth] = max(weights.get(eth, 0.0), rel)
    w = sum(weights.values())
    return weighted_count_to_score(w, 30, 15), round(w, 3), sorted(weights.keys())


def tcmd_semantic_score(rel_map: Dict[str, Dict[str, Any]], target_name: str) -> Tuple[float, float, float, int, List[str]]:
    """
    TCMD语义相关性（0-45），用于衡量药材除目标病症外的相关传统病症证据。
    V15 收紧规则：不再让一个高相似病症把分数直接拉满，强调 Top3 均值与适度广度。
    """
    rels = []
    names = []
    for disease, res in rel_map.items():
        # 语义相关分用于“额外相关证据”，排除完全同名目标病症。
        if normalize_text(disease) == normalize_text(target_name):
            continue
        r = float(res.get("relevance", 0))
        if r >= relevance_threshold:
            rels.append(r)
            names.append(disease)
    if not rels:
        return 0.0, 0.0, 0.0, 0, []
    rels = sorted(rels, reverse=True)
    max_r = rels[0]
    top3 = sum(rels[:3]) / min(3, len(rels))
    breadth_bonus = min(15.0, len(rels) * 1.5)
    # 最高相关性 18 + Top3均值 12 + 广度最高15，总上限45。
    score = max_r * 18 + top3 * 12 + breadth_bonus
    return round(min(45, score), 2), round(max_r, 3), round(top3, 3), len(rels), names


def genus_score(drug: str, target_name: str, genus_df: pd.DataFrame, treat_df: pd.DataFrame) -> Tuple[float, float, int, List[str]]:
    if genus_df.empty:
        return 0.0, 0.0, 0, []
    my_genus = genus_df[genus_df["drug"] == drug]["genus"].dropna().unique().tolist()
    if not my_genus:
        return 0.0, 0.0, 0, []
    same_drugs = genus_df[(genus_df["genus"].isin(my_genus)) & (genus_df["drug"] != drug)]["drug"].dropna().unique().tolist()
    weights: Dict[str, float] = {}
    evidence = []
    for od in same_drugs:
        sub = treat_df[treat_df["drug"] == od]
        if sub.empty:
            continue
        diseases = sub["disease"].dropna().unique().tolist()
        diseases = sorted(diseases, key=lambda x: fallback_relevance(target_name, x).get("relevance", 0), reverse=True)[:max_tcmd_eval]
        best_r = 0.0; best_d = ""
        for dis in diseases:
            r = float(deepseek_tcmd_relevance(target_name, dis).get("relevance", 0))
            if r > best_r:
                best_r = r; best_d = dis
        if best_r >= relevance_threshold:
            weights[od] = best_r
            evidence.append(f"{od}({best_d}:{round(best_r,2)})")
    w = sum(weights.values())
    return saturation_score(w, 25, k=0.34), round(w, 3), len(weights), evidence[:8]


def modern_score(target_name: str, mmds: List[str]) -> Tuple[float, float, float, int, List[str]]:
    if not enable_modern or not mmds:
        return 0.0, 0.0, 0.0, 0, []
    threshold = max(relevance_threshold, 0.60)
    rels = []
    evidence = []
    for m in mmds[:max_mmd_eval]:
        res = deepseek_mmd_relevance(target_name, m)
        r = float(res.get("relevance", 0))
        if r >= threshold:
            rels.append(r)
            evidence.append(f"{m}({round(r,2)})")
    if not rels:
        return 0.0, 0.0, 0.0, 0, []
    rels = sorted(rels, reverse=True)
    max_r = rels[0]
    top3 = sum(rels[:3]) / min(3, len(rels))
    score = max_r * 20 + top3 * 10 + min(5.0, len(rels) * 1.25)
    return round(min(35, score), 2), round(max_r, 3), round(top3, 3), len(rels), evidence[:8]


def build_candidates(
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
        df["rough"] = df["disease"].apply(lambda x: fallback_relevance(target_name, x).get("relevance", 0))
        rel_df = df[df["rough"] >= max(0.20, relevance_threshold - 0.35)]
        grouped = rel_df.groupby("drug").agg(max_rough=("rough", "max"), cnt=("disease", "nunique")).reset_index()
        grouped = grouped.sort_values(["max_rough", "cnt"], ascending=[False, False])
        related = grouped["drug"].head(candidate_limit).tolist()
        for d in related:
            if d not in out:
                out.append(d)

    if modern_df is not None and not modern_df.empty:
        for d in modern_df["drug"].dropna().astype(str).tolist():
            if d not in out:
                out.append(d)

    return out

# =========================
# 6. 主流程（V15：严格分层 + 结果缓存版，避免下拉框切换时重新评分）
# =========================
st.title("🌿 民族药推荐评分系统 V15（严格分层候选 + 稳定证据解释版）")
st.caption(
    "本版采用分层推荐策略：A类直接记录候选、B类高相关TCMD候选、C类现代机制候选、D类弱证据候选分表展示。"
    "各类内部按类内推荐分排序，不建议跨类别直接比较分值；现代机制分单独展示，不因现代链路缺失惩罚传统证据药材。"
    "评分结果会保存到 session_state，切换‘单个药材证据解释’下拉框时不会重新评分。"
)

# Session 缓存说明：Streamlit 的任何组件交互都会触发脚本 rerun，这是框架机制。
# 这里把评分结果放入 st.session_state；只有点击“开始评分”才重新访问 Neo4j 和 DeepSeek。
RESULT_KEYS = [
    "marking_v14_has_result", "marking_v14_df", "marking_v14_treat_group", "marking_v14_target",
    "marking_v14_top_n", "marking_v14_enable_modern", "marking_v14_max_mmd_eval"
]

if run_btn:
    target = target.strip()
    if not target:
        st.error("请输入目标病症。")
        st.stop()
    if not deepseek_key:
        st.warning("未输入 DeepSeek API Key，将使用规则兜底，不能代表最终大模型语义评分。")

    progress = st.progress(0)
    status = st.empty()

    try:
        status.info("读取图谱数据……")
        target_nodes = get_target_nodes(target)
        direct = get_direct_candidates(target)
        direct_names = set(direct.keys())
        treat_df = load_treat_pairs(neo4j_uri, neo4j_user, neo4j_password, neo4j_db)
        genus_df = load_drug_genus(neo4j_uri, neo4j_user, neo4j_password, neo4j_db)
        modern_candidate_df = load_modern_candidate_drugs(
            neo4j_uri, neo4j_user, neo4j_password, neo4j_db,
            modern_candidate_limit if enable_modern else 0
        )
        candidates = build_candidates(target, treat_df, direct, modern_candidate_df)
        progress.progress(10)
    except Exception as e:
        st.error(f"读取图谱失败：{e}")
        st.stop()

    st.subheader("🔎 目标病症与直接候选诊断")
    a, b, c, d = st.columns(4)
    a.metric("目标病症", target)
    b.metric("命中病症节点数", len(target_nodes))
    c.metric("直接 Treat 药材数", len(direct_names))
    d.metric("候选药材总数", len(candidates))

    if direct_names:
        st.success("直接 Treat 目标病症的药材已强制加入并排序优先：" + "、".join(sorted(direct_names)))
    else:
        st.warning("未查到直接 Treat 目标病症的药材。")

    with st.expander("目标病症节点详情", expanded=False):
        if target_nodes:
            st.dataframe(pd.DataFrame(target_nodes), use_container_width=True)
        else:
            st.write("未精确命中目标病症节点。")

    if treat_df.empty or not candidates:
        st.error("Treat 数据或候选药材为空。")
        st.stop()

    treat_group = {k: v.copy() for k, v in treat_df.groupby("drug")}
    rows = []
    bar = st.progress(0)

    for i, drug in enumerate(candidates):
        status.info(f"评分中：{drug}（{i+1}/{len(candidates)}）")
        sub = treat_group.get(drug, pd.DataFrame(columns=["drug", "disease", "ethnic"]))
        diseases = sub["disease"].dropna().unique().tolist() if not sub.empty else []

        rel_map = compute_relevance_map(target, diseases)
        s_ethnic, weighted_ethnic, ethnics = ethnic_score(sub, rel_map)
        s_genus, weighted_genus, genus_count, genus_evi = genus_score(drug, target, genus_df, treat_df)
        s_tcmd, max_tcmd, top3_tcmd, related_tcmd_count, related_tcmds = tcmd_semantic_score(rel_map, target)

        mmds = get_modern_diseases_for_drug(drug, max_mmd_eval) if enable_modern else []
        s_modern, max_mmd, top3_mmd, related_mmd_count, modern_evi = modern_score(target, mmds)

        direct_diseases = direct.get(drug, {}).get("direct_diseases", [])
        direct_ethnic = direct.get(drug, {}).get("direct_ethnic", [])

        recommend_score = round(s_ethnic + s_genus + s_tcmd, 2)

        # V15 严格分层规则：
        # A：存在直接 Treat 目标病症记录；
        # B：无直接记录，但 TCMD 语义证据达到较强阈值（避免 1000 个候选全被塞进 B 类）；
        # C：无 A/B 证据，但现代机制链路达到阈值；
        # D：有一定证据但未达到 B/C 标准的低优先级候选。
        is_strong_tcmd = (
            s_tcmd >= float(min_b_tcmd_score)
            and related_tcmd_count >= int(min_b_related_count)
            and max_tcmd >= float(relevance_threshold)
        )
        is_strong_modern = enable_modern and related_mmd_count > 0 and s_modern >= float(min_c_modern_score)

        if drug in direct_names:
            cand_type = "A 直接记录候选"
        elif is_strong_tcmd:
            cand_type = "B 高相关TCMD候选"
        elif is_strong_modern:
            cand_type = "C 现代机制候选"
        else:
            cand_type = "D 弱证据候选"

        if enable_modern and len(mmds) > 0:
            modern_status = "有现代链路" if related_mmd_count > 0 else "有MMD但低相关"
            modern_norm = round((s_modern / 35.0) * 100, 2)
            research_score = round(recommend_score * 0.75 + modern_norm * 0.25, 2)
        elif enable_modern:
            modern_status = "未覆盖"
            modern_norm = None
            research_score = None
        else:
            modern_status = "未启用"
            modern_norm = None
            research_score = None

        ev = []
        ev.append("直接Treat：" + ("、".join(direct_diseases) if direct_diseases else "无"))
        if ethnics:
            ev.append("民族证据：" + "、".join(ethnics[:8]))
        if genus_evi:
            ev.append("同属支持：" + "、".join(genus_evi[:5]))
        if related_tcmds:
            ev.append("相关TCMD：" + "、".join(related_tcmds[:6]))
        if modern_evi:
            ev.append("现代关联：" + "、".join(modern_evi[:6]))
        elif enable_modern and not mmds:
            ev.append("现代机制：图谱未召回MMD候选，不参与推荐优先排序")

        evidence_flags = sum([bool(direct_diseases), s_ethnic > 0, s_genus > 0, s_tcmd > 0, s_modern > 0])
        confidence_pct = min(100, evidence_flags * 20)
        confidence = "高" if confidence_pct >= 80 else ("中" if confidence_pct >= 50 else "低")

        rows.append({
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
        })
        bar.progress(int((i + 1) / max(1, len(candidates)) * 100))

    progress.progress(100)
    status.success("评分完成。")

    if not rows:
        st.warning("没有评分结果。")
        st.stop()

    df = pd.DataFrame(rows)
    df = df.sort_values(["候选类型排序", "类内推荐分"], ascending=[True, False]).reset_index(drop=True)

    # 保存结果。后续切换单个药材下拉框时，只读取这里的缓存，不重新计算。
    st.session_state["marking_v14_has_result"] = True
    st.session_state["marking_v14_df"] = df
    st.session_state["marking_v14_treat_group"] = treat_group
    st.session_state["marking_v14_target"] = target
    st.session_state["marking_v14_top_n"] = top_n
    st.session_state["marking_v14_enable_modern"] = enable_modern
    st.session_state["marking_v14_max_mmd_eval"] = max_mmd_eval
    st.session_state["marking_v14_last_status"] = f"已缓存 {len(df)} 条评分结果。切换下方药材下拉框不会重新评分。"

else:
    if not st.session_state.get("marking_v14_has_result"):
        st.info("请设置参数后点击左侧“开始评分”。")
        st.stop()
    df = st.session_state["marking_v14_df"]
    treat_group = st.session_state["marking_v14_treat_group"]
    target = st.session_state["marking_v14_target"]
    top_n = int(st.session_state.get("marking_v14_top_n", top_n))
    enable_modern = bool(st.session_state.get("marking_v14_enable_modern", enable_modern))
    max_mmd_eval = int(st.session_state.get("marking_v14_max_mmd_eval", max_mmd_eval))
    st.success(st.session_state.get("marking_v14_last_status", "已加载上一次评分结果。"))

# =========================
# 7. 分层榜单展示
# =========================
# =========================
base_cols = [
    "药材名称", "候选类型", "类内推荐分",
    "多民族共识(30)", "同属植物类比(25)", "TCMD语义相关性(45)",
    "现代机制状态", "现代机制分(0-35)", "综合研究潜力分",
    "直接记录病症", "最高TCMD语义", "Top3TCMD均值", "相关TCMD数",
    "加权民族数", "民族体系数", "加权同属数", "同属有效药材数",
    "MMD候选数", "现代最高相关", "Top3MMD均值", "相关MMD数",
    "置信度", "证据完整度(%)", "核心证据",
]

st.subheader("📊 分层榜单总览")
st.info(
    "本系统采用分层推荐策略：A类为图谱中存在直接 Treat 记录的药材，优先展示；"
    "B类为没有直接记录但与目标病症存在高语义相关传统适应症的拓展候选；"
    "C类为主要具有现代成分—靶点—疾病链路支持的研究候选；D类为弱证据候选。"
    "各类别内部按类内推荐分排序，不建议跨类别直接比较分值。"
)

summary_rows = []
for label in ["A 直接记录候选", "B 高相关TCMD候选", "C 现代机制候选", "D 弱证据候选"]:
    sub = df[df["候选类型"] == label]
    summary_rows.append({
        "候选层级": label,
        "药材数量": len(sub),
        "最高类内推荐分": None if sub.empty else round(float(sub["类内推荐分"].max()), 2),
        "平均类内推荐分": None if sub.empty else round(float(sub["类内推荐分"].mean()), 2),
        "有现代机制覆盖数量": int((sub["现代机制状态"] != "未覆盖").sum()) if not sub.empty else 0,
    })
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

# 总览图只作为分层浏览入口，不用于跨层级比较。
vis_df = df.head(top_n).copy()
fig = px.bar(
    vis_df.sort_values(["候选类型排序", "类内推荐分"], ascending=[False, True]),
    x="类内推荐分",
    y="药材名称",
    color="候选类型",
    orientation="h",
    hover_data=["现代机制状态", "现代机制分(0-35)", "核心证据"],
    title=f"{target} 分层推荐药材 Top {top_n}（颜色代表候选层级；分数主要用于类内比较）",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("📋 分层评分结果明细")
tab_a, tab_b, tab_c, tab_d, tab_all = st.tabs([
    "A 直接记录候选",
    "B 高相关TCMD候选",
    "C 现代机制候选",
    "D 弱证据候选",
    "全部结果 / 导出",
])

def show_layer_table(layer_name: str, tab, note: str):
    with tab:
        sub = df[df["候选类型"] == layer_name].copy()
        st.markdown(note)
        if sub.empty:
            st.warning(f"当前目标病症没有 {layer_name}。")
            return
        sub = sub.sort_values("类内推荐分", ascending=False).reset_index(drop=True)
        st.metric("本层候选数量", len(sub))
        chart_n = min(top_n, len(sub))
        chart_df = sub.head(chart_n).sort_values("类内推荐分", ascending=True)
        fig_layer = px.bar(
            chart_df,
            x="类内推荐分",
            y="药材名称",
            orientation="h",
            hover_data=["现代机制状态", "现代机制分(0-35)", "核心证据"],
            title=f"{target} - {layer_name} Top {chart_n}",
        )
        st.plotly_chart(fig_layer, use_container_width=True)
        st.dataframe(sub[base_cols], use_container_width=True, hide_index=True, height=430)

show_layer_table(
    "A 直接记录候选",
    tab_a,
    "**A类说明：**图谱中存在 `Drug -[:Treat]-> 目标病症` 的直接记录，优先作为已有传统用药记录候选。类内推荐分用于比较 A 类内部证据强弱。",
)
show_layer_table(
    "B 高相关TCMD候选",
    tab_b,
    "**B类说明：**没有直接 Treat 目标病症，但药材已治疗的其他 TCMD 与目标病症存在较高语义相关性，适合作为拓展研究候选，不等同于直接用药推荐。",
)
show_layer_table(
    "C 现代机制候选",
    tab_c,
    "**C类说明：**传统 TCMD 证据较弱，但成分—靶点—现代疾病链路提供一定机制线索，适合作为现代药理研究候选。",
)
show_layer_table(
    "D 弱证据候选",
    tab_d,
    "**D类说明：**当前图谱证据较弱，仅作为低优先级补充候选。",
)

with tab_all:
    st.markdown(
        "**全部结果说明：**该表按候选层级 A/B/C/D 排序，再按类内推荐分排序。"
        "A类与B类不建议直接横向比较分值，优先参考候选类型。"
    )
    st.dataframe(df[base_cols], use_container_width=True, hide_index=True, height=520)
    st.download_button(
        "下载完整评分结果 CSV",
        data=df[base_cols].to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{target}_民族药推荐评分结果_V15_严格分层.csv",
        mime="text/csv",
    )

st.divider()
st.subheader("🔍 单个药材证据解释")
sel = st.selectbox("选择药材查看证据", df["药材名称"].tolist(), key="marking_v14_selected_drug")
if sel:
    row = df[df["药材名称"] == sel].iloc[0]
    st.markdown(f"### 🌱 {sel}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("候选类型", row["候选类型"])
    m2.metric("类内推荐分", row["类内推荐分"])
    m3.metric("民族共识", row["多民族共识(30)"])
    m4.metric("同属类比", row["同属植物类比(25)"])
    m5.metric("现代机制", row["现代机制分(0-35)"] if row["现代机制状态"] != "未覆盖" else "未覆盖")
    st.write(row["核心证据"])
    sub = treat_group.get(sel, pd.DataFrame(columns=["drug", "disease", "ethnic"]))
    if not sub.empty:
        sub_show = sub.copy()
        sub_show["ethnic"] = sub_show["ethnic"].apply(lambda x: "、".join(x) if isinstance(x, list) else x)
        st.markdown("#### Treat 病症记录")
        st.dataframe(sub_show[["disease", "ethnic"]].drop_duplicates(), use_container_width=True, hide_index=True)
    if enable_modern:
        st.markdown("#### 现代疾病候选及 DeepSeek 判断")
        mmds = get_modern_diseases_for_drug(sel, max_mmd_eval)
        tmp = []
        for m in mmds:
            r = deepseek_mmd_relevance(target, m)
            tmp.append({
                "现代疾病": m,
                "相关性": r.get("relevance", 0),
                "共同标签": "、".join(r.get("shared_symptom_tags", [])) if isinstance(r.get("shared_symptom_tags", []), list) else r.get("shared_symptom_tags", ""),
                "理由": r.get("reason", ""),
            })
        if tmp:
            st.dataframe(pd.DataFrame(tmp), use_container_width=True, hide_index=True)
        else:
            st.info("未召回现代疾病候选。")
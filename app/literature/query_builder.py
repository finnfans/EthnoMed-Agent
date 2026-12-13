import re
from typing import Dict, List

TOPIC_TERMS = {
    "损伤出血": ['"wound healing"', 'hemostasis', 'haemostasis', 'bleeding'],
    "止血": ['hemostasis', 'haemostasis', 'bleeding'],
    "创伤": ['"wound healing"', '"wound repair"'],
    "抗炎": ['"anti-inflammatory"', 'inflammation'],
    "抗菌": ['antimicrobial', 'antibacterial'],
}


def _safe_phrase(value: str) -> str:
    value = " ".join(str(value or "").split()).strip()
    # 作为术语处理，而不是允许 LLM 注入 Europe PMC 的任意查询语法
    value = re.sub(r'["\\()\[\]{}:;*?]', ' ', value)
    value = " ".join(value.split())
    if not 2 <= len(value) <= 100:
        raise ValueError("检索药材名称长度需要在2~100个字符之间")
    return value


def valid_binomial(value: str) -> bool:
    value = " ".join(str(value or "").split())
    return bool(re.fullmatch(r"[A-Z][a-z]+ [a-z][a-z-]+(?: [a-z][a-z-]+)?", value))


def build_query_plan(herb_name: str, topic: str, latin_name: str = "") -> Dict:
    herb = _safe_phrase(herb_name)
    topic = " ".join(str(topic or "").split())[:80]
    latin = " ".join(str(latin_name or "").split())
    if not latin and valid_binomial(herb):
        latin = herb
    if latin and not valid_binomial(latin):
        raise ValueError("拉丁学名需要是明确的双名法名称；不接受未经确认的属名/任意字符串")

    # 给上游真实图谱或用户核实的学名以更强的优先级
    plant = latin or herb
    plant_expr = 'TITLE_ABS:"' + _safe_phrase(plant) + '"'
    if topic in TOPIC_TERMS:
        topic_terms = TOPIC_TERMS[topic]
    elif re.fullmatch(r"[A-Za-z][A-Za-z\- ]{2,65}", topic):
        topic_terms = ['"' + _safe_phrase(topic) + '"']
    else:
        # 不把未知中文疾病词直接翻译成具体的药效断言
        topic_terms = []
    strict = plant_expr
    if topic_terms:
        strict += " AND (" + " OR ".join("TITLE_ABS:" + t for t in topic_terms) + ")"
    queries = [strict]
    if strict != plant_expr:
        queries.append(plant_expr)  # 只放宽疾病词，不放宽物种词
    return {
        "herb_name": herb,
        "topic": topic,
        "latin_name": latin,
        "plant_term": plant,
        "queries": queries,
        "topic_terms": [t.strip('"') for t in topic_terms],
        "name_status": "拉丁学名已提供/图谱字段已匹配" if latin else "仅中文名称，英文数据库召回可能不足",
        "notice": "只检索含指定药材名/学名的论文，不自动降级到所有药用植物文献。",
    }

from typing import Optional


def _needed(value: str, field: str) -> str:
    result = (value or "").strip()
    if not result:
        raise ValueError(f"请先填写{field}")
    return result[:120]


def graph_by_disease(disease: str) -> str:
    name = _needed(disease, "目标病症")
    return (
        f"请只查询 Neo4j 知识图谱中与「{name}」存在直接 Treat 关系的民族药材，"
        "逐条展示药材名称、直接关联的病症、民族来源和实际记录数量。"
        "不要执行完整 V15 推荐，不要将传统用药记载表述为临床疗效。"
        "如没有直接记录，请明确说明。"
    )


def graph_by_herb(herb: str) -> str:
    name = _needed(herb, "药材名称")
    return (
        f"请查询 Neo4j 中「{name}」已有的传统 Treat 病症记录，按病症与民族来源展示，"
        "区分实际记录数量与工具展示数量。如果有截断，必须说明；不要补造未返回的记录。"
    )


def graph_check_disease(disease: str) -> str:
    name = _needed(disease, "病症名称")
    return f"请检查知识图谱里是否存在名为「{name}」的病症节点，仅返回真实节点及类型，若未找到明确说明。"


def score_candidates(disease: str, top_n: int = 5) -> str:
    name = _needed(disease, "目标病症")
    n = max(1, min(10, int(top_n)))
    return (
        f"请针对「{name}」运行完整的 V15 民族药研究候选推荐，使用原 A/B/C/D 分层规则。"
        f"展示各层实际候选数量、排序前 {n} 名的药材、类内推荐分和核心证据，"
        "明确评分与现代机制分的区别。服务端如未授权执行完整评分，请如实提示，"
        "不要凭模型自行编造排名或分数。所有结果只用于研究优先级筛选。"
    )


def paper_search(herb: str, topic: str = "止血 损伤出血") -> str:
    name = _needed(herb, "药材名称")
    target = _needed(topic, "研究主题")
    return (
        f"请对「{name}」开展精准学术论文检索，先从 Neo4j 核查其拉丁学名，研究主题为「{target}」。"
        "优先检索明确涉及目标物种的真实论文，不要把同属其他物种混入该药材直接证据。"
        "返回真实标题、年份、DOI 或来源链接、摘要相关性判断；区分传统用途引述与直接实验。"
        "如果服务端已允许文献入库，请尝试按现有流程将可用摘要或合法开放获取全文入库，"
        "并报告实际入库与索引状态；未授权或失败则不能声称成功。"
        "不要把非开放获取论文称为已阅读全文。"
    )


def general_paper_search(topic: str) -> str:
    target = _needed(topic, "检索主题")
    return (
        f"请检索与「{target}」有关的公开可核验学术论文背景资料，"
        "列出标题、年份、DOI 或来源链接；说明它们是否为一般背景，"
        "不要将未核实的植物研究称为卷柏的直接证据。"
    )


def local_rag(herb: str, question: str) -> str:
    name = _needed(herb, "药材名称")
    topic = _needed(question, "文献问题")
    return (
        f"请仅从已经入库的本地文献向量库检索「{name}」的论文片段，回答：「{topic}」。"
        "优先调用本地向量检索工具，不要重新搜索 Europe PMC 或再次入库。"
        "请展示可追溯的论文标题、DOI、摘要或全文标识、所依据的真实片段。"
        "若本地库没有匹配证据，请明确说明；向量相似度不是药效证据强度。"
    )


def research_report(herb: str, disease: str, include_score: bool = False) -> str:
    name = _needed(herb, "药材名称")
    target = _needed(disease, "研究病症")
    scoring = (
        f"同时运行「{target}」的完整 V15 推荐评分，并只引用真实工具返回的「{name}」分层及分数。"
        if include_score else
        "本次不要求完整 V15 候选评分，避免不必要的耗时和调用成本。"
    )
    return (
        f"请综合分析「{name}」与「{target}」的关系，生成供研究人员审核的结构化科研解释报告。"
        "分别查询图谱传统 Treat 记录与本地已入库论文向量片段；如本地没有证据则如实说明，"
        "不要把没有检索到的证据填成肯定结论。"
        + scoring +
        "报告应有：传统记录与民族来源、现代论文及 DOI/文本来源、直接证据与间接推断、"
        "证据缺口、研究结论及局限。不能把传统用途或抗炎结果当成临床止血疗效。"
        "如满足后端人工审核条件，请生成待审草稿并等待人工决定，不要跳过审核。"
    )


def example_questions():
    """文档展示用示例，不涉及任何实际 API 访问。"""
    return [
        ("查传统记录", graph_by_disease("损伤出血")),
        ("研究候选排序", score_candidates("损伤出血", 5)),
        ("搜索真实论文", paper_search("卷柏", "止血 损伤出血")),
        ("本地文献追问", local_rag("卷柏", "有哪些止血直接实验证据？")),
        ("生成综合报告", research_report("卷柏", "损伤出血")),
    ]

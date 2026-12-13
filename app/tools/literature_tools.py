import json
from pathlib import Path

from langchain_core.tools import tool
from app.literature.europe_pmc import search_europe_pmc
from app.literature.pipeline import research_and_index
from app.rag.indexer import EMBEDDING_MODEL, LiteratureIndex
from app.rag.retriever import retrieve_evidence


@tool
def search_scientific_papers(query: str, max_results: int = 5,
                             open_access_only: bool = False) -> str:
    """检索一般背景性学术论文（Europe PMC 元数据/摘要），不自动入库。
    适合广泛研究主题，没有指定某一种药材的问法。
    如果用户指定某种药材并要求证明关联，请优先用 research_herb_literature，
    避免把所有创伤愈合药用植物论文冒充药材的直接证据。"""
    data = search_europe_pmc(query=query, max_results=max_results,
                             open_access_only=open_access_only)
    return json.dumps(data, ensure_ascii=False)


def build_literature_rag_tools(repository, root_dir: Path,
                               allow_ingest: bool = True,
                               embedding_model: str = EMBEDDING_MODEL):
    """每轮请求使用相同的本地目录；建索引操作仅在具体工具调用时进行。"""
    index = LiteratureIndex(Path(root_dir), model_name=embedding_model)

    @tool
    def research_herb_literature(herb_name: str, topic: str = "损伤出血",
                                 latin_name: str = "", max_results: int = 5) -> str:
        """精准研究指定民族药/植物：自动查其真实拉丁学名记录、组合 Europe PMC 查询，
        核验标题/摘要确实出现指定药材，去重，自动将允许使用的摘要或 CC 许可全文
        Chunk+Embedding+FAISS 入库，再返回有 DOI/链接的可追溯证据片段。
        适用于「卷柏对损伤出血有何论文证据？」「某药材研究依据是什么？」。
        herb_name 请使用用户提供的药材中文名或明确植物双名；不得自行编造 latin_name。
        当无证据时如实说明，不得用别的植物研究证明该药材疗效。"""
        result = research_and_index(repository, index, herb_name, topic, latin_name,
                                    max_results=max_results, allow_ingest=allow_ingest)
        return json.dumps(result, ensure_ascii=False, default=str)

    @tool
    def search_indexed_literature(question: str, herb_name: str = "", k: int = 4) -> str:
        """在之前自动入库的文献 FAISS 向量库中检索与问题最相关的摘要/开放许可全文段落；
        适合已检索入库后的进一步追问、比较研究。返回来源 DOI、文献标题与片段。
        如果还没有入库文献，应先调用 research_herb_literature。"""
        result = retrieve_evidence(index, question, herb_name, k)
        return json.dumps(result, ensure_ascii=False, default=str)

    return [research_herb_literature, search_indexed_literature]

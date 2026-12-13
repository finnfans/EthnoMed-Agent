import hashlib
import json
import os
import tempfile
from pathlib import Path
from threading import Lock
from typing import Dict, Iterable, List

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_EMBEDDERS = {}
_EMBED_LOCK = Lock()


def get_embedding(model_name: str):
    with _EMBED_LOCK:
        if model_name not in _EMBEDDERS:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("尚未安装 sentence-transformers，请先安装 requirements-agent.txt") from exc
            _EMBEDDERS[model_name] = SentenceTransformer(model_name)
        return _EMBEDDERS[model_name]


def _numpy():
    import numpy as np
    return np


def _faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("尚未安装 faiss-cpu，请先安装 requirements-agent.txt") from exc
    return faiss


def _atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as fp:
        temp = Path(fp.name)
        json.dump(obj, fp, ensure_ascii=False, indent=2)
    os.replace(temp, path)


def _load_faiss_index(path: Path):
    """读入 Python 字节，再反序列化；规避 Windows FAISS C++ 不支持中文路径的问题。"""
    data = path.read_bytes()
    if not data:
        raise ValueError(f"FAISS 索引为空：{path}")
    np = _numpy()
    # .copy() 提供 FAISS 可安全使用的连续可写字节缓冲区。
    return _faiss().deserialize_index(np.frombuffer(data, dtype=np.uint8).copy())


def _save_faiss_index(index, path: Path):
    """FAISS 在内存中序列化，交给 pathlib/open 写文件；再原子替换。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _faiss().serialize_index(index).tobytes()
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=".faiss_", suffix=".tmp", delete=False) as f:
            temp = Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    except OSError as exc:
        raise OSError(
            f"文献索引写入失败：{path}。请检查目录是否有写权限、是否被安全软件占用。"
            f"原始错误：{exc}"
        ) from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def make_chunks(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    if size <= overlap or overlap < 0:
        raise ValueError("size 必须大于 overlap >=0")
    compact = " ".join((text or "").split())
    result = []
    pos = 0
    while pos < len(compact):
        chunk = compact[pos:pos + size]
        if chunk.strip():
            result.append(chunk)
        if pos + size >= len(compact):
            break
        pos += size - overlap
    return result


class LiteratureIndex:
    """单用户本地索引；不改变项目的 Neo4j 及 V15 结果。"""
    def __init__(self, base_dir: Path, model_name: str = EMBEDDING_MODEL):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.records_file = self.base_dir / "papers.json"
        self.index_file = self.base_dir / "vectors.faiss"
        self.meta_file = self.base_dir / "chunks.json"

    def load_records(self) -> Dict[str, Dict]:
        if not self.records_file.exists():
            return {}
        data = json.loads(self.records_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("papers.json 数据格式错误")
        return data

    def add_papers(self, papers: Iterable[Dict]) -> Dict:
        data = self.load_records()
        added = updated = 0
        for paper in papers:
            identity = str(paper.get("paper_id") or "").strip()
            if not identity:
                continue
            doc = dict(paper)
            # 防止无限扩大的本地全文存档
            doc["text"] = str(doc.get("text") or "")[:250000]
            if not doc["text"].strip():
                continue
            existing = data.get(identity)
            if existing is None:
                data[identity] = doc
                added += 1
            elif len(doc["text"]) > len(str(existing.get("text") or "")):
                data[identity] = doc
                updated += 1
        if not (added or updated):
            # 上次可能在 records 落盘后中断，或 metadata 与 FAISS 不匹配
            damaged = not self.index_file.exists() or not self.meta_file.exists()
            if not damaged:
                try:
                    expected = json.loads(self.meta_file.read_text(encoding="utf-8"))
                    actual = _load_faiss_index(self.index_file).ntotal
                    damaged = actual != len(expected.get("chunks", []))
                except Exception:
                    damaged = True
            if data and damaged:
                rebuilt = self.rebuild()
                return {"added": 0, "updated": 0, "total": len(data), "indexed_chunks": rebuilt}
            return {"added": 0, "updated": 0, "total": len(data), "indexed_chunks": self.count_chunks()}
        if len(data) > 300:
            raise ValueError("文献库超过300篇上限；请先备份并整理入库内容")
        _atomic_json(self.records_file, data)
        chunk_count = self.rebuild()
        return {"added": added, "updated": updated, "total": len(data), "indexed_chunks": chunk_count}

    def count_chunks(self):
        if not self.meta_file.exists():
            return 0
        return len(json.loads(self.meta_file.read_text(encoding="utf-8")).get("chunks", []))

    def rebuild(self):
        records = self.load_records()
        chunks = []
        for paper_id, paper in sorted(records.items()):
            for i, content in enumerate(make_chunks(str(paper.get("text") or ""))):
                chunks.append({
                    "chunk_id": hashlib.sha256((paper_id + ":" + str(i)).encode()).hexdigest()[:20],
                    "paper_id": paper_id, "herb_name": paper.get("herb_name", ""),
                    "latin_name": paper.get("latin_name", ""),
                    "title": paper.get("title", ""), "year": paper.get("year", ""),
                    "doi": paper.get("doi", ""), "pmcid": paper.get("pmcid", ""),
                    "url": paper.get("article_url", ""),
                    "content_type": paper.get("content_type", "abstract"),
                    "license": paper.get("license", ""),
                    "relevance_label": paper.get("relevance_label", ""),
                    "text": content,
                })
        if not chunks:
            return 0
        if len(chunks) > 12000:
            raise ValueError("超过12000个 chunk 的原型安全上限")
        model = get_embedding(self.model_name)
        np = _numpy()
        vectors = np.asarray(model.encode([x["text"] for x in chunks],
                                          normalize_embeddings=True, batch_size=16,
                                          show_progress_bar=False), dtype="float32")
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise RuntimeError("Embedding 维度或数量不正确")
        faiss = _faiss()
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        # 不能直接 faiss.write_index(含中文路径)：Windows C++ IO 可能无法打开路径。
        # 通过内存序列化 + Python 写入，兼容含中文字符的工程目录。
        _save_faiss_index(index, self.index_file)
        _atomic_json(self.meta_file, {"embedding_model": self.model_name,
                                      "count": len(chunks), "chunks": chunks})
        return len(chunks)

    def search(self, question: str, k: int = 4, herb_name: str = "") -> List[Dict]:
        if not self.meta_file.exists() or not self.index_file.exists():
            return []
        meta = json.loads(self.meta_file.read_text(encoding="utf-8"))
        if meta.get("embedding_model") != self.model_name:
            raise RuntimeError("Embedding 模型不一致，需使用同一模型或重建向量库")
        faiss = _faiss()
        index = _load_faiss_index(self.index_file)
        chunks = meta.get("chunks", [])
        if index.ntotal != len(chunks):
            raise RuntimeError("FAISS 索引和元数据不一致；请执行索引重建")
        np = _numpy()
        vec = np.asarray(get_embedding(self.model_name).encode([question],
                              normalize_embeddings=True), dtype="float32")
        fetch = min(len(chunks), max(1, int(k)) * 20 if herb_name else max(1, int(k)))
        distances, indices = index.search(vec, fetch)
        out = []
        for score, idx in zip(distances[0].tolist(), indices[0].tolist()):
            if idx < 0 or idx >= len(chunks):
                continue
            hit = dict(chunks[idx])
            if herb_name and herb_name.lower() not in str(hit.get("herb_name", "")).lower() \
                and herb_name.lower() not in str(hit.get("latin_name", "")).lower():
                continue
            hit["similarity"] = round(float(score), 4)
            out.append(hit)
            if len(out) >= max(1, min(int(k), 8)):
                break
        return out

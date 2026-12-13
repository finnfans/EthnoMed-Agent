# -*- coding: utf-8 -*-
"""阶段3B离线单元测试：不请求真实 PMC、不下载模型。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pickle
import numpy as np

from app.literature.query_builder import build_query_plan, valid_binomial
from app.literature.paper_filter import filter_papers, paper_key
from app.literature.fulltext_loader import load_licensed_fulltext
from app.literature.pipeline import research_and_index
from app.rag.indexer import LiteratureIndex, make_chunks
from app.rag.retriever import retrieve_evidence


class FakeResponse:
    def __init__(self, data: bytes): self.data = data
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def raise_for_status(self): pass
    def iter_content(self, chunk_size=65536): yield self.data


class FakeRepo:
    def run_query(self, q, params):
        return [{"latin": "Selaginella tamariscina", "name": "卷柏", "chinese": "卷柏"}]


class InMemoryFakeIndex:
    def __init__(self): self.documents = {}
    def load_records(self): return self.documents
    def add_papers(self, docs):
        for doc in docs: self.documents[doc["paper_id"]] = doc
        return {"added": len(docs), "updated": 0, "total": len(self.documents), "indexed_chunks": len(self.documents)}
    def count_chunks(self): return len(self.documents)
    def search(self, question, k, herb_name=""):
        return [{"title": d["title"], "text": d["text"], "doi": d["doi"],
                 "herb_name": d["herb_name"], "url": d["article_url"],
                 "content_type": d["content_type"], "similarity": 0.5}
                for d in self.documents.values() if d["herb_name"] == herb_name][:k]


class Stage3BTests(unittest.TestCase):
    def test_query_never_drops_species_on_fallback(self):
        plan = build_query_plan("卷柏", "损伤出血", "Selaginella tamariscina")
        self.assertEqual(len(plan["queries"]), 2)
        self.assertTrue(all('Selaginella tamariscina' in q for q in plan["queries"]))
        self.assertIn("hemostasis", plan["queries"][0])
        with self.assertRaises(ValueError):
            build_query_plan("卷柏", "损伤出血", "a made up scientific species blah")
        self.assertFalse(valid_binomial("Selaginella"))

    def test_filter_excludes_wrong_plant_and_deduplicates(self):
        same = {"title": "Selaginella tamariscina in wound healing", "abstract": "Selaginella tamariscina extract for wound healing.", "doi": "10.1111/example", "year": "2024"}
        other = {"title": "Centella asiatica promotes wound healing", "abstract": "Centella extract", "doi": "10.2222/example"}
        found = filter_papers([same, same, other], "Selaginella tamariscina", ["wound healing"])
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0]["topic_term_matched"])
        self.assertEqual(paper_key(found[0]), "doi:10.1111/example")

    @patch("app.literature.fulltext_loader.requests.get")
    def test_fulltext_license_guard(self, get):
        xml = b'<article><front><article-meta><permissions><license license-type="open-access"><license-p><ext-link href="https://creativecommons.org/licenses/by/4.0/"/></license-p></license></permissions></article-meta></front><body><sec><title>Results</title><p>' + (b'valid science text ' * 15) + b'</p></sec></body></article>'
        get.return_value = FakeResponse(xml)
        full = load_licensed_fulltext("PMC12345", is_open_access=True)
        self.assertEqual(full["status"], "fulltext")
        xml_restricted = xml.replace(b'https://creativecommons.org/licenses/by/4.0/', b'https://creativecommons.org/licenses/by-nc-nd/4.0/')
        get.return_value = FakeResponse(xml_restricted)
        blocked = load_licensed_fulltext("PMC12345", is_open_access=True)
        self.assertEqual(blocked["status"], "abstract_only")
        self.assertEqual(load_licensed_fulltext("PMC12345", is_open_access=False)["status"], "abstract_only")

    @patch("app.literature.pipeline.load_licensed_fulltext")
    @patch("app.literature.pipeline.search_europe_pmc")
    def test_pipeline_strict_species_and_abstract_fallback(self, search, fulltext):
        search.return_value = {"total_hits": 30, "papers": [
            {"title": "Research on Selaginella tamariscina wound healing", "abstract": "Selaginella tamariscina was studied for wound healing.", "year": "2020", "doi": "10.5555/test", "is_open_access": True, "pmcid": "PMC123"},
            {"title": "Centella asiatica wound healing", "abstract": "Something about Centella asiatica", "doi": "10.9999/test", "is_open_access": True}]}
        fulltext.return_value = {"status": "abstract_only", "reason": "许可不足"}
        index = InMemoryFakeIndex()
        result = research_and_index(FakeRepo(), index, "卷柏", "损伤出血")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["papers"]), 1)
        self.assertEqual(result["index"]["added"], 1)
        self.assertEqual(list(index.documents.values())[0]["content_type"], "abstract")
        self.assertEqual(result["latin_name"], "Selaginella tamariscina")
        self.assertTrue(all("Selaginella tamariscina" in q for q in result["queries"]))

    def test_chunker(self):
        x = make_chunks("x"*1000, size=500, overlap=100)
        self.assertEqual(len(x), 3)
        self.assertEqual(x[0][-100:], x[1][:100])

    def test_fake_faiss_persistence_and_retrieval(self):
        class FakeEmbedding:
            def encode(self, texts, **kwargs):
                return np.asarray([[1.0, 0.0] if "Selaginella" in t else [0.0, 1.0]
                                   for t in texts], dtype="float32")
        class FakeIndex:
            def __init__(self, dim): self.vectors = np.empty((0, dim), dtype="float32")
            def add(self, vectors): self.vectors = np.concatenate((self.vectors, vectors))
            @property
            def ntotal(self): return len(self.vectors)
            def search(self, query, k):
                scores = (self.vectors @ query.T).ravel()
                ranked = np.argsort(scores)[::-1][:k]
                return scores[ranked].reshape(1,-1), ranked.reshape(1,-1)
        class FakeFaiss:
            IndexFlatIP = FakeIndex
            _last_index = None

            @staticmethod
            def serialize_index(index):
                FakeFaiss._last_index = index
                return np.frombuffer(b"FAISS_TEST", dtype=np.uint8).copy()

            @staticmethod
            def deserialize_index(data):
                assert bytes(data) == b"FAISS_TEST"
                return FakeFaiss._last_index

            @staticmethod
            def write_index(index, path):
                raise AssertionError("禁止调用 FAISS C++ 文件接口，中文路径不安全")

            @staticmethod
            def read_index(path):
                raise AssertionError("禁止调用 FAISS C++ 文件接口，中文路径不安全")
        with tempfile.TemporaryDirectory() as d, \
                patch("app.rag.indexer.get_embedding", return_value=FakeEmbedding()), \
                patch("app.rag.indexer._faiss", return_value=FakeFaiss):
            kb = LiteratureIndex(Path(d) / "云南大学民族药研究" / "文献库")
            doc = {"paper_id": "doi:10.4444/demo|herb:卷柏", "herb_name": "卷柏",
                   "latin_name": "Selaginella tamariscina", "title": "Selaginella research",
                   "text": "Selaginella wound healing test abstract", "doi": "10.4444/demo",
                   "article_url": "https://doi.org/10.4444/demo"}
            report = kb.add_papers([doc])
            self.assertEqual(report["added"], 1)
            self.assertEqual(report["indexed_chunks"], 1)
            self.assertTrue((kb.base_dir / "vectors.faiss").exists())
            hit = kb.search("Selaginella wound healing", herb_name="卷柏")
            self.assertEqual(hit[0]["doi"], "10.4444/demo")
            self.assertEqual(kb.add_papers([doc])["added"], 0)
            # 从已有 papers.json 进行索引断点恢复
            (kb.base_dir / "vectors.faiss").unlink()
            self.assertEqual(kb.add_papers([])["indexed_chunks"], 1)

    def test_empty_index(self):
        with tempfile.TemporaryDirectory() as d:
            index = LiteratureIndex(Path(d))
            self.assertEqual(retrieve_evidence(index, "Selaginella research")["status"], "empty_index_or_no_match")

    @patch("app.literature.pipeline.load_licensed_fulltext")
    @patch("app.literature.pipeline.search_europe_pmc")
    def test_pipeline_recovers_from_failed_previous_index(self, search, fulltext):
        search.return_value = {"total_hits": 1, "papers": [{
            "title": "Selaginella tamariscina wound healing observations",
            "abstract": "Selaginella tamariscina was examined for wound healing.",
            "year": "2024", "doi": "10.1111/previous-run"}]}
        fulltext.return_value = {"status": "abstract_only", "reason": "仅摘要"}
        class FakeEmbedding:
            def encode(self, texts, **kwargs):
                return np.ones((len(texts), 2), dtype="float32")
        class FakeIndex:
            def __init__(self, dim): self.vectors = np.empty((0, dim), dtype="float32")
            def add(self, vectors): self.vectors = np.concatenate((self.vectors, vectors))
            @property
            def ntotal(self): return len(self.vectors)
            def search(self, query, k):
                ind = np.arange(min(k,self.ntotal), dtype=int)
                return np.ones((1,len(ind)), dtype=float), ind.reshape(1,-1)
        class FakeFaiss:
            IndexFlatIP=FakeIndex
            last_index = None
            @staticmethod
            def serialize_index(index):
                FakeFaiss.last_index = index
                return np.frombuffer(b"F",dtype=np.uint8).copy()
            @staticmethod
            def deserialize_index(data): return FakeFaiss.last_index
        with tempfile.TemporaryDirectory() as d, \
                patch("app.rag.indexer.get_embedding", return_value=FakeEmbedding()), \
                patch("app.rag.indexer._faiss", return_value=FakeFaiss):
            index = LiteratureIndex(Path(d) / "中文项目名")
            report = research_and_index(FakeRepo(), index, "卷柏", "损伤出血")
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["index"]["added"], 1)
            index.index_file.unlink()  # 模拟前次记录写入成功但索引写入失败
            report2 = research_and_index(FakeRepo(), index, "卷柏", "损伤出血")
            self.assertEqual(report2["status"], "ok")
            self.assertEqual(report2["index"]["added"], 0)
            self.assertEqual(report2["index"]["indexed_chunks"], 1)
            self.assertTrue(index.index_file.exists())


if __name__ == "__main__":
    unittest.main()

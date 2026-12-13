# -*- coding: utf-8 -*-
"""使用真实 FAISS 测试当前项目目录（可能含中文）的文件读写。不会改动正式文献库。"""
from pathlib import Path
import sys
import numpy as np
import faiss

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from app.rag.indexer import _load_faiss_index, _save_faiss_index

directory = root / "data" / "literature_db"
path = directory / "_faiss_test_中文路径.faiss"
index = faiss.IndexFlatIP(2)
index.add(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype="float32"))
try:
    _save_faiss_index(index, path)
    loaded = _load_faiss_index(path)
    assert loaded.ntotal == 2, "读取向量数不正确"
    print("FAISS 磁盘读写通过（含中文文件名），正式文献库未修改")
    print("测试目录:", directory)
finally:
    path.unlink(missing_ok=True)

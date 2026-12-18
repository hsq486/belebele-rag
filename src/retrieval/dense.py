# -*- coding: utf-8 -*-
"""Dense 检索器：多语言句向量 + FAISS（FR-03）。"""
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# LaBSE：mBERT 骨干，覆盖 104 种语言（含阿萨姆语 as），跨语言对齐，无需 query/passage 前缀
DEFAULT_MODEL = "sentence-transformers/LaBSE"


class DenseRetriever:
    def __init__(self, passages: List[Tuple[str, str]], model_name: str = DEFAULT_MODEL):
        self.passages = passages
        self.pids = [p[0] for p in passages]
        self.corpus = [p[1] for p in passages]
        self.model_name = model_name
        self.model = None
        self.embeddings = None
        self.index = None

    def build_index(self):
        self.model = SentenceTransformer(self.model_name)
        self.model.max_seq_length = 512  # 覆盖最长 passage（1267 字符）
        self.embeddings = self.model.encode(
            self.corpus, normalize_embeddings=True, show_progress_bar=False,
        )
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # 内积 = 余弦（向量已归一化）
        self.index.add(self.embeddings.astype("float32"))

    def _search_faiss(self, query: str, top_k: int):
        if self.index is None:
            self.build_index()
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, idxs = self.index.search(q, top_k)
        return scores[0], idxs[0]

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        scores, idxs = self._search_faiss(query, top_k)
        return [(self.pids[i], float(s)) for s, i in zip(scores, idxs) if i >= 0]

    def search_all(self, query: str) -> Dict[str, float]:
        scores, idxs = self._search_faiss(query, len(self.pids))
        return {self.pids[i]: float(s) for s, i in zip(scores, idxs) if i >= 0}

    def save(self, dir_path):
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(dir_path / "faiss.index"))
        np.save(dir_path / "embeddings.npy", self.embeddings)

    def load(self, dir_path):
        dir_path = Path(dir_path)
        self.index = faiss.read_index(str(dir_path / "faiss.index"))
        self.embeddings = np.load(dir_path / "embeddings.npy")

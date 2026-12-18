# -*- coding: utf-8 -*-
"""混合检索器：BM25 与 Dense 分数归一化后加权融合（FR-03）。"""
from pathlib import Path
from typing import Dict, List, Tuple

from .bm25 import BM25Retriever
from .dense import DEFAULT_MODEL, DenseRetriever


class HybridRetriever:
    def __init__(self, passages: List[Tuple[str, str]], alpha: float = 0.5,
                 model_name: str = None):
        self.bm25 = BM25Retriever(passages)
        self.dense = DenseRetriever(passages, model_name or DEFAULT_MODEL)
        self.alpha = alpha
        self.pids = self.bm25.pids

    def build_index(self):
        self.bm25.build_index()
        self.dense.build_index()

    @staticmethod
    def _minmax(d: Dict[str, float]) -> Dict[str, float]:
        vals = list(d.values())
        lo, hi = min(vals), max(vals)
        if hi == lo:
            return {k: 0.0 for k in d}
        return {k: (v - lo) / (hi - lo) for k, v in d.items()}

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        b = self._minmax(self.bm25.search_all(query))
        d = {k: (v + 1.0) / 2.0 for k, v in self.dense.search_all(query).items()}
        all_pids = set(b) | set(d)
        fused = {
            pid: self.alpha * b.get(pid, 0.0) + (1.0 - self.alpha) * d.get(pid, 0.0)
            for pid in all_pids
        }
        return sorted(fused.items(), key=lambda x: -x[1])[:top_k]

    def save(self, dir_path):
        dir_path = Path(dir_path)
        self.bm25.save(dir_path / "bm25.pkl")
        self.dense.save(dir_path / "dense")

    def load(self, dir_path):
        dir_path = Path(dir_path)
        self.bm25.load(dir_path / "bm25.pkl")
        self.dense.load(dir_path / "dense")

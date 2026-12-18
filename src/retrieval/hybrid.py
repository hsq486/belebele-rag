# -*- coding: utf-8 -*-
"""混合检索器：BM25 与 Char-TFIDF 的 Reciprocal Rank Fusion（FR-03）。

RRF 无需分数归一化，对词法（BM25）与字符级（Char-TFIDF）两种信号融合更稳健。
"""
from pathlib import Path
from typing import Dict, List, Tuple

from .bm25 import BM25Retriever
from .char_tfidf import CharTFIDFRetriever


class HybridRetriever:
    def __init__(self, passages: List[Tuple[str, str]], rrf_k: int = 60,
                 rrf_top_n: int = 100, ngram_range=(3, 5),
                 weights: Tuple[float, float] = (0.3, 0.7)):
        # weights 为 (BM25 权重, Char-TFIDF 权重)；默认加权 RRF，抑制较弱 BM25 的稀释
        self.bm25 = BM25Retriever(passages)
        self.char_tfidf = CharTFIDFRetriever(passages, ngram_range=ngram_range)
        self.rrf_k = rrf_k
        self.rrf_top_n = rrf_top_n
        self.weights = weights
        self.pids = self.bm25.pids

    def build_index(self):
        self.bm25.build_index()
        self.char_tfidf.build_index()

    @staticmethod
    def _rrf(ranked_lists: List[List[str]], k: int,
             weights: Tuple[float, float]) -> Dict[str, float]:
        """加权 Reciprocal Rank Fusion：score(d) = Σ_r w_r / (k + rank_r(d))。

        weights=(1.0, 1.0) 时退化为等权 RRF。
        """
        scores: Dict[str, float] = {}
        for ranked, w in zip(ranked_lists, weights):
            for rank, pid in enumerate(ranked, start=1):
                scores[pid] = scores.get(pid, 0.0) + w / (k + rank)
        return scores

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        bm25_ranked = [pid for pid, _ in self.bm25.search(query, self.rrf_top_n)]
        char_ranked = [pid for pid, _ in self.char_tfidf.search(query, self.rrf_top_n)]
        rrf = self._rrf([bm25_ranked, char_ranked], self.rrf_k, self.weights)
        return sorted(rrf.items(), key=lambda x: -x[1])[:top_k]

    def save(self, dir_path):
        dir_path = Path(dir_path)
        self.bm25.save(dir_path / "bm25.pkl")
        self.char_tfidf.save(dir_path / "char_tfidf.joblib")

    def load(self, dir_path):
        dir_path = Path(dir_path)
        self.bm25.load(dir_path / "bm25.pkl")
        self.char_tfidf.load(dir_path / "char_tfidf.joblib")

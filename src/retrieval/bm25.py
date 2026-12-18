# -*- coding: utf-8 -*-
"""BM25 检索器（FR-03）。"""
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> List[str]:
    """按空白分词（阿萨姆语/孟加拉文为空格分词语言）。

    不能用 \\w+：\\w 不匹配孟加拉文组合元音符号（如 ু、ি），会拆碎单词。
    """
    return [t for t in text.split() if t]


class BM25Retriever:
    def __init__(self, passages: List[Tuple[str, str]]):
        # passages: [(passage_id, text), ...]
        self.passages = passages
        self.pids = [p[0] for p in passages]
        self.corpus = [p[1] for p in passages]
        self.index = None

    def build_index(self):
        self.index = BM25Okapi([tokenize(t) for t in self.corpus])

    def _scores(self, query: str) -> List[float]:
        if self.index is None:
            self.build_index()
        return [float(s) for s in self.index.get_scores(tokenize(query))]

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        scores = self._scores(query)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [(self.pids[i], scores[i]) for i in order]

    def search_all(self, query: str) -> Dict[str, float]:
        scores = self._scores(query)
        return {pid: s for pid, s in zip(self.pids, scores)}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.index, f)

    def load(self, path):
        with open(path, "rb") as f:
            self.index = pickle.load(f)

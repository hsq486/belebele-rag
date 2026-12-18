# -*- coding: utf-8 -*-
"""字符 n-gram TF-IDF 检索器（FR-03）。

对低资源语言采用字符 n-gram（词边界内），鲁棒地处理形态变化与拼写噪声，
无需分词与语言模型。
"""
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class CharTFIDFRetriever:
    def __init__(self, passages: List[Tuple[str, str]], ngram_range=(3, 5)):
        self.passages = passages
        self.pids = [p[0] for p in passages]
        self.corpus = [p[1] for p in passages]
        self.ngram_range = ngram_range
        self.vectorizer = None
        self.doc_matrix = None  # (n_docs, n_features) L2 归一化稀疏矩阵

    def build_index(self):
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=self.ngram_range)
        self.doc_matrix = self.vectorizer.fit_transform(self.corpus)

    def _scores(self, query: str) -> np.ndarray:
        if self.vectorizer is None:
            self.build_index()
        q = self.vectorizer.transform([query])
        # doc_matrix 与 query 均已 L2 归一化，点积即余弦相似度
        return np.asarray(self.doc_matrix.dot(q.T).todense()).ravel()

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        scores = self._scores(query)
        order = np.argsort(-scores)[:top_k]
        return [(self.pids[i], float(scores[i])) for i in order]

    def search_all(self, query: str) -> Dict[str, float]:
        scores = self._scores(query)
        return {pid: float(s) for pid, s in zip(self.pids, scores)}

    def save(self, path):
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump((self.vectorizer, self.doc_matrix), path)

    def load(self, path):
        import joblib
        self.vectorizer, self.doc_matrix = joblib.load(path)

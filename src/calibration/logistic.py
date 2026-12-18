# -*- coding: utf-8 -*-
"""小样本逻辑回归校准（FR-06）。

在校准集（dev_calib）上用特征拟合逻辑回归，输出 P(答案正确) 作为校准置信度。
特征不含标签；测试集不参与拟合。
"""
from typing import List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_FIELDS


class LogisticCalibrator:
    def __init__(self, C: float = 1.0):
        self.C = C
        self.scaler = StandardScaler()
        self.model = LogisticRegression(C=C, max_iter=1000)
        self._constant = None  # 单类别兜底

    def _matrix(self, rows: Sequence[dict]) -> np.ndarray:
        return np.array([[float(r[f]) for f in FEATURE_FIELDS] for r in rows], dtype=float)

    def fit(self, rows: Sequence[dict], labels: Sequence[int]):
        y = np.asarray(labels, dtype=int)
        if len(set(y.tolist())) < 2:
            # 退化：全 0 或全 1，输出常数概率
            self._constant = float(y.mean()) if len(y) else 0.0
            return self
        self._constant = None
        X = self._matrix(rows)
        self.scaler.fit(X)
        self.model.fit(self.scaler.transform(X), y)
        return self

    def predict_proba(self, rows: Sequence[dict]) -> List[float]:
        if self._constant is not None:
            return [self._constant] * len(rows)
        if not rows:
            return []
        X = self._matrix(rows)
        return self.model.predict_proba(self.scaler.transform(X))[:, 1].tolist()

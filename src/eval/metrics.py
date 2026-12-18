# -*- coding: utf-8 -*-
"""评估指标（检索与通用，含 bootstrap 置信区间）。"""
import numpy as np


def recall_at_k(correct_id, ranked_ids, k):
    """正确 passage 是否在 top-k 中（0/1）。"""
    return 1.0 if correct_id in ranked_ids[:k] else 0.0


def mrr_at_k(correct_id, ranked_ids, k):
    """正确 passage 排名倒数的平均（不在 top-k 则为 0）。"""
    for i, pid in enumerate(ranked_ids[:k]):
        if pid == correct_id:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(correct_id, ranked_ids, k):
    """单相关文档时的 nDCG@k（IDCG=1）。"""
    for i, pid in enumerate(ranked_ids[:k]):
        if pid == correct_id:
            return 1.0 / np.log2(i + 2)
    return 0.0


def bootstrap_ci(values, n=1000, seed=42, alpha=0.05):
    """bootstrap 95% 置信区间（百分位法）。"""
    rng = np.random.RandomState(seed)
    values = np.asarray(values, dtype=float)
    means = np.array([rng.choice(values, size=len(values), replace=True).mean()
                      for _ in range(n)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ece(confidences, labels, n_bins=10):
    """期望校准误差 ECE：置信度分箱后 |平均置信度 - 平均准确率| 的加权和。"""
    conf = np.asarray(confidences, dtype=float)
    y = np.asarray(labels, dtype=float)
    n = len(conf)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    err = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if mask.sum() == 0:
            continue
        err += (mask.sum() / n) * abs(conf[mask].mean() - y[mask].mean())
    return float(err)


def brier(confidences, labels):
    """Brier 分数：置信度与正确性指示的均方误差。"""
    conf = np.asarray(confidences, dtype=float)
    y = np.asarray(labels, dtype=float)
    if len(conf) == 0:
        return 0.0
    return float(np.mean((conf - y) ** 2))

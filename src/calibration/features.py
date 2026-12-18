# -*- coding: utf-8 -*-
"""校准特征提取（FR-05）。

特征字段对应需求文档 8.1 CalibrationFeature：
qid, top1_score, top1_top2_gap, retrieval_entropy, path_length,
option_entropy, option_aggregate_score, evidence_consistency,
support_count, conflict_count。
所有特征仅依赖问题/选项/检索证据，不含任何“是否正确”标签（防泄漏）。
"""
import math
from typing import Dict, List, Tuple

from ..search.astar import PathResult

FEATURE_FIELDS = [
    "top1_score", "top1_top2_gap", "retrieval_entropy",
    "path_length", "option_entropy", "option_aggregate_score",
    "evidence_consistency", "support_count", "conflict_count",
]


def _norm_entropy(vals: List[float]) -> float:
    """归一化熵（∈[0,1]）：0 表示完全集中，1 表示均匀。"""
    vals = [max(v, 0.0) for v in vals]
    total = sum(vals)
    if total <= 0 or len(vals) <= 1:
        return 0.0
    ps = [v / total for v in vals]
    ent = -sum(p * math.log(p) for p in ps if p > 0)
    return float(ent / math.log(len(vals)))


def extract_features(qid: str, retrieved: List[Tuple[str, float]],
                     path_result: PathResult) -> Dict[str, float]:
    top1 = retrieved[0][1] if len(retrieved) >= 1 else 0.0
    top2 = retrieved[1][1] if len(retrieved) >= 2 else 0.0
    retrieval_entropy = _norm_entropy([s for _, s in retrieved])
    supp = path_result.option_support
    option_entropy = _norm_entropy([supp[o] for o in sorted(supp)]) if supp else 0.0
    return {
        "qid": qid,
        "top1_score": float(top1),
        "top1_top2_gap": float(top1 - top2),
        "retrieval_entropy": float(retrieval_entropy),
        "path_length": int(path_result.path_length),
        "option_entropy": float(option_entropy),
        "option_aggregate_score": float(path_result.option_aggregate_score),
        "evidence_consistency": float(path_result.evidence_consistency),
        "support_count": int(path_result.support_count),
        "conflict_count": int(path_result.conflict_count),
    }

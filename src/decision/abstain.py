# -*- coding: utf-8 -*-
"""决策模块：阈值拒答与答案选择（FR-07）。"""


def decide(selected_option: str, confidence: float, threshold=None) -> dict:
    """置信度低于阈值时拒答；否则返回选项。"""
    abstain = threshold is not None and confidence < threshold
    return {
        "selected_option": None if abstain else selected_option,
        "predicted_option": selected_option,
        "abstain": bool(abstain),
        "confidence": float(confidence),
    }


def select_threshold(records, min_coverage=0.5):
    """在 dev_threshold 上选择拒答阈值。

    records: [{"confidence": float, "correct": bool}, ...]
    规则：Coverage >= min_coverage 时最大化 Selective Accuracy（并列取更高 Coverage）。
    返回 (threshold, info)。
    """
    if not records:
        return 0.0, {"rule": "no_records_fallback_t0", "coverage": 1.0, "selective_accuracy": None}
    confs = sorted({r["confidence"] for r in records})
    best = None
    for t in confs:
        abstain = [r["confidence"] < t for r in records]
        cov = sum(1 for a in abstain if not a) / len(records)
        if cov < min_coverage:
            continue
        answered = [r for r, a in zip(records, abstain) if not a]
        sel = sum(1 for r in answered if r["correct"]) / max(len(answered), 1)
        key = (round(sel, 6), round(cov, 6))
        if best is None or key > best[0]:
            best = (key, float(t), round(cov, 4), round(sel, 4))
    if best is None:
        return 0.0, {
            "rule": "dev_threshold 上无满足 Coverage>=%.2f 的阈值，回退 t=0" % min_coverage,
            "coverage": 1.0, "selective_accuracy": None,
        }
    return best[1], {
        "rule": "dev_threshold 上 Coverage>=%.2f 时最大化 Selective Accuracy（并列取更高 Coverage）" % min_coverage,
        "threshold": best[1],
        "dev_coverage": best[2],
        "dev_selective_accuracy": best[3],
    }

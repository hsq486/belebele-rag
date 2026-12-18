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

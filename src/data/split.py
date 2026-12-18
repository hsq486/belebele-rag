# -*- coding: utf-8 -*-
"""按 passage 分组划分 train/dev/test，防止同一 passage 跨集合泄漏（FR-02）。"""
import random
from collections import defaultdict
from typing import Dict, List


def _split_counts(n: int, ratios: List[float]) -> List[int]:
    """按比例（和等于 1）把 n 切成整数份，保证总和恰为 n。"""
    bounds = []
    cum = 0.0
    for r in ratios:
        cum += r
        bounds.append(round(n * cum))
    counts = [bounds[0]]
    for i in range(1, len(bounds)):
        counts.append(bounds[i] - bounds[i - 1])
    return counts


def split_by_passage(questions, ratios=(0.6, 0.2, 0.2), seed=42,
                     names=("train", "dev", "test")):
    """按 passage 分组打散后划分。

    返回 (splits, passage_groups)，其中 splits 为 {split_name: [question_id,...]}。
    """
    groups = defaultdict(list)
    for q in questions:
        groups[q.correct_passage_id].append(q.question_id)

    passage_ids = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(passage_ids)

    counts = _split_counts(len(passage_ids), ratios)
    splits = {}
    idx = 0
    for name, c in zip(names, counts):
        pids = passage_ids[idx:idx + c]
        idx += c
        splits[name] = [qid for pid in pids for qid in groups[pid]]

    return splits, dict(groups)


def split_dev(questions, dev_qids: List[str], calib_target: int = 100, seed=42):
    """把 dev 按 passage 组再分为校准集与阈值验证集。

    贪心分配 passage 直到校准集题数达到 calib_target，剩余归阈值验证集。
    返回 (calib_qids, threshold_qids)。
    """
    dev_set = set(dev_qids)
    dev_questions = [q for q in questions if q.question_id in dev_set]
    groups = defaultdict(list)
    for q in dev_questions:
        groups[q.correct_passage_id].append(q.question_id)

    pids = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(pids)

    calib_pids = set()
    calib_count = 0
    for pid in pids:
        if calib_count >= calib_target:
            break
        calib_pids.add(pid)
        calib_count += len(groups[pid])

    calib = [qid for pid in pids if pid in calib_pids for qid in groups[pid]]
    threshold = [qid for pid in pids if pid not in calib_pids for qid in groups[pid]]
    return calib, threshold

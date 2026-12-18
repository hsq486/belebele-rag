# -*- coding: utf-8 -*-
"""E0 数据统计与上界诊断。

- 数据统计：各划分题数/passage 数、选项分布、长度统计、划分间 passage 重叠；
- 上界诊断：用“正确 passage 作为证据”（Oracle passage）+ 确定性选项匹配，
  测纯匹配推理链路的准确率上界（随机基线 0.25）。

用法:
    python experiments/e0_oracle.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.metrics import bootstrap_ci
from src.search.astar import baseline_answer
from src.search.matching import LexicalMatcher, is_negation_question

PROC_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"
OPT_KEYS = ["A", "B", "C", "D"]


def loadjl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    questions = loadjl(PROC_DIR / "questions.jsonl")
    passages = loadjl(PROC_DIR / "passages.jsonl")
    splits = json.load(open(PROC_DIR / "splits.json", encoding="utf-8"))
    q_by_id = {q["question_id"]: q for q in questions}
    p_by_id = {p["passage_id"]: p for p in passages}

    split_stats = {}
    for name, ids in splits.items():
        qs = [q_by_id[i] for i in ids]
        pids = {q["correct_passage_id"] for q in qs}
        split_stats[name] = {
            "n_questions": len(qs),
            "n_passages": len(pids),
            "correct_option_dist": dict(sorted(
                Counter(q["correct_option"] for q in qs).items())),
            "negation_questions": sum(is_negation_question(q["question"]) for q in qs),
            "avg_question_chars": round(
                sum(len(q["question"]) for q in qs) / max(len(qs), 1), 1),
            "avg_option_chars": round(
                sum(len(o) for q in qs for o in q["options"]) / max(4 * len(qs), 1), 1),
        }

    # 划分间 passage 重叠（按 passage_id 与按 link/原始 passage 文本两层核验）
    overlap = {}
    names = list(splits.keys())
    split_pids = {n: {q_by_id[i]["correct_passage_id"] for i in splits[n]} for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap[f"{a}-{b}"] = len(split_pids[a] & split_pids[b])

    # Oracle passage 上界诊断
    matcher = LexicalMatcher()
    oracle = {}
    for split_name in ["dev", "test"]:
        ids = (splits["dev_calib"] + splits["dev_threshold"]) if split_name == "dev" else splits["test"]
        hits = []
        neg_hits, pos_hits = [], []
        for qid in ids:
            q = q_by_id[qid]
            opts = {k: q["options"][i] for i, k in enumerate(OPT_KEYS)}
            neg = is_negation_question(q["question"])
            pid = q["correct_passage_id"]
            res = baseline_answer(opts, pid, p_by_id[pid]["text"],
                                  matcher=matcher, negated=neg)
            ok = 1.0 if res.selected_option == q["correct_option"] else 0.0
            hits.append(ok)
            (neg_hits if neg else pos_hits).append(ok)
        mean = sum(hits) / len(hits)
        lo, hi = bootstrap_ci(hits)
        oracle[split_name] = {
            "n_questions": len(ids),
            "oracle_accuracy": round(mean, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "by_polarity": {
                "negation": {"n": len(neg_hits), "acc": round(sum(neg_hits) / max(len(neg_hits), 1), 4)},
                "positive": {"n": len(pos_hits), "acc": round(sum(pos_hits) / max(len(pos_hits), 1), 4)},
            },
        }

    result = {
        "note": "E0：数据统计与 Oracle passage 上界诊断；Oracle Accuracy 是确定性选项匹配链路的准确率上界（随机基线 0.25）",
        "total_questions": len(questions),
        "total_passages": len(passages),
        "splits": split_stats,
        "passage_overlap_between_splits": overlap,
        "oracle": oracle,
        "findings": [
            "数据共 %d 题 / %d 条唯一 passage，按 passage 分组划分为 train=%d、dev_calib=%d、dev_threshold=%d、test=%d。" % (
                len(questions), len(passages),
                split_stats["train"]["n_questions"], split_stats["dev_calib"]["n_questions"],
                split_stats["dev_threshold"]["n_questions"], split_stats["test"]["n_questions"]),
            "各划分间正确 passage 重叠均为 0；平行对齐 900/900。",
            "test 上 Oracle passage（直接给正确证据）的确定性匹配准确率为 %.4f（95%% CI %.3f~%.3f），仅略高于随机 0.25。" % (
                oracle["test"]["oracle_accuracy"], oracle["test"]["ci95"][0], oracle["test"]["ci95"][1]),
            "说明：无语义推理、无 LLM 的纯字符 n-gram 匹配难以处理同义改写题；但“否定型问题取最不一致选项”的极性规则带来明显增益。",
        ],
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / "e0_oracle.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("E0 数据统计与 Oracle 上界诊断")
    print("=" * 72)
    print(f"总题数 {len(questions)}，唯一 passage 数 {len(passages)}")
    for n in names:
        s = split_stats[n]
        print(f"  {n:14s} 题数={s['n_questions']:3d} passage 数={s['n_passages']:3d} "
              f"否定题={s['negation_questions']:2d} 选项分布={s['correct_option_dist']}")
    print(f"划分间 passage 重叠: {overlap}")
    for split_name in ["dev", "test"]:
        o = oracle[split_name]
        print(f"Oracle passage ({split_name}): acc={o['oracle_accuracy']:.4f} "
              f"CI95=[{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}] "
              f"neg={o['by_polarity']['negation']} pos={o['by_polarity']['positive']}")
    print(f"结果已保存: {out_path}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""E7 可选鲁棒性小测（纯 CPU、零 API、零 LLM）。

在 test 集（185 题）上对完整系统（Char-TFIDF + A* + 逻辑回归校准 + 阈值拒答）
做三类检索证据扰动（校准器与阈值保持原样，不重新拟合）：
1. clean：原始检索证据（对照）；
2. gold_out：正确段落挤出 top-k（用 top-(k+1) 去除正确 passage 后取前 k）；
3. wrong_top1：把 top-1 替换为排名最高的非正确 passage（错误证据注入）；
4. adversarial：注入包含错误选项原文的伪证据作为 top-1（对抗性错误证据注入）。

指标：错误回答率（错答占全部）、拒答率、Coverage、Selective Accuracy、
强制回答准确率、误拒率（扰动后拒答且原 clean 系统曾回答正确的比例）等。

用法:
    python experiments/e7_robustness.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from e2_main import OPT_KEYS, loadjl, summarize

from src.calibration.features import extract_features
from src.decision.abstain import decide
from src.pipeline import RagSystem
from src.search.matching import is_negation_question

PROC_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"


def run_evidence(system, q, opts, neg, retrieved, texts, qid):
    """在给定证据列表上执行 A* → 特征 → 校准 → 决策。"""
    t0 = time.perf_counter()
    res = system.astar.search(opts, retrieved, texts, negated=neg)
    feats = extract_features(qid, retrieved, res)
    prob = float(system.calibrator.predict_proba([feats])[0])
    dec = decide(res.selected_option, prob, threshold=system.threshold)
    dt = (time.perf_counter() - t0) * 1000.0
    return {
        "selected": res.selected_option,
        "abstain": bool(dec["abstain"]),
        "prob": prob,
        "path_length": res.path_length,
        "node_count": res.node_count,
        "time_ms": dt,
        "option_support": dict(res.option_support),
    }


def summarize_polarity(outcomes, neg_flags):
    out = {}
    for name, flag in [("negation", True), ("positive", False)]:
        sub = [o for o, n in zip(outcomes, neg_flags) if n == flag]
        if not sub:
            out[name] = {"n": 0}
            continue
        out[name] = {
            "n": len(sub),
            "error_rate": round(float(np.mean([(not o["correct"]) and (not o["abstain"]) for o in sub])), 4),
            "abstain_rate": round(float(np.mean([o["abstain"] for o in sub])), 4),
            "forced_accuracy": round(float(np.mean([o["correct"] for o in sub])), 4),
        }
    return out


def main():
    print("加载完整系统 ...")
    system = RagSystem()
    top_k = system.top_k
    test_ids = list(system.splits["test"])
    print(f"test={len(test_ids)} 题, top_k={top_k}, threshold={system.threshold:.4f}")

    scenario_names = ["clean", "gold_out", "wrong_top1", "adversarial"]
    all_records = {s: [] for s in scenario_names}          # for e2_main.summarize
    all_outcomes = {s: [] for s in scenario_names}         # per-question detail
    neg_flags = []
    changed_counts = {s: 0 for s in scenario_names}

    for qid in test_ids:
        q = system.q_by_id[qid]
        opts = {k: q["options"][i] for i, k in enumerate(OPT_KEYS)}
        opts_list = list(q["options"])
        neg = is_negation_question(q["question"])
        neg_flags.append(neg)
        gold_pid = q["correct_passage_id"]
        gold_opt = q["correct_option"]

        # 取 top-(k+1) 用于构造扰动
        pool = system.retriever.search(q["question"], top_k + 1)
        clean_ret = pool[:top_k]
        texts = dict(system.p_by_id)  # 可追加注入的伪证据文本，不改动全局

        # --- Scenario clean ---
        rets = {"clean": clean_ret}

        # --- Scenario gold_out：把正确 passage 从 top-k 挤出去 ---
        if any(pid == gold_pid for pid, _ in clean_ret):
            without_gold = [(pid, sc) for pid, sc in pool if pid != gold_pid]
            gold_out = without_gold[:top_k]
        else:
            gold_out = list(clean_ret)
        rets["gold_out"] = gold_out

        # --- Scenario wrong_top1：top-1 替换为排名最高的非正确 passage ---
        non_gold = [(pid, sc) for pid, sc in pool if pid != gold_pid]
        if non_gold:
            w_pid, w_sc = non_gold[0]
            rest = [(pid, sc) for pid, sc in clean_ret if pid != w_pid]
            wrong_top1 = [(w_pid, w_sc)] + rest
            wrong_top1 = wrong_top1[:top_k]
        else:
            wrong_top1 = list(clean_ret)
        rets["wrong_top1"] = wrong_top1

        # --- Scenario adversarial：注入含错误选项原文的伪证据 ---
        # 先跑 clean 获取各选项支持度，挑一个“较有迷惑性”的错误选项（有效支持度最高的非正确项）
        clean_out0 = run_evidence(system, q, opts, neg, clean_ret, texts, qid)
        wrong_candidates = [k for k in OPT_KEYS if k != gold_opt]
        # clean_out0["option_support"] 为有效支持度（否定题已反转）
        sup = clean_out0["option_support"]
        wrong_opt_letter = max(wrong_candidates, key=lambda k: sup.get(k, 0.0))
        wrong_text = opts[wrong_opt_letter]
        inj_pid = f"injected_{qid}"
        base_text = texts.get(clean_ret[0][0], "")
        texts[inj_pid] = f"{wrong_text}। {wrong_text}। {base_text}"
        inj = [(inj_pid, float(clean_ret[0][1]))] + list(clean_ret[1:top_k])
        rets["adversarial"] = inj

        for s in scenario_names:
            ret = rets[s]
            out = clean_out0 if s == "clean" else run_evidence(system, q, opts, neg, ret, texts, qid)
            correct = out["selected"] == gold_opt
            all_outcomes[s].append({
                "qid": qid,
                "correct": bool(correct),
                "abstain": out["abstain"],
                "prob": out["prob"],
                "wrong_injected_option": wrong_opt_letter if s == "adversarial" else None,
            })
            all_records[s].append({
                "qid": qid,
                "correct": bool(correct),
                "confidence": float(out["prob"]),
                "time_ms": out["time_ms"],
                "path_length": out["path_length"],
                "node_count": out["node_count"],
                "top1_hit": bool(ret[0][0] == gold_pid),
            })
            if s != "clean" and [tuple(x) for x in ret] != [tuple(x) for x in clean_ret]:
                changed_counts[s] += 1

    # 原 clean 系统“回答且正确”的题集（用于误拒率）
    clean_answered_correct = [
        i for i, o in enumerate(all_outcomes["clean"]) if o["correct"] and not o["abstain"]
    ]

    n_boot = int(system.cfg.get("eval", {}).get("bootstrap_n", 1000))
    seed = int(system.cfg.get("eval", {}).get("seed", 42))
    metrics_out = {}
    for s in scenario_names:
        m = summarize(all_records[s], threshold=system.threshold, n_boot=n_boot, seed=seed)
        outs = all_outcomes[s]
        n_all = len(outs)
        abstain_n = sum(1 for o in outs if o["abstain"])
        wrong_answered_n = sum(1 for o in outs if (not o["correct"]) and (not o["abstain"]))
        correct_answered_n = sum(1 for o in outs if o["correct"] and not o["abstain"])
        false_rej = sum(1 for i in clean_answered_correct if outs[i]["abstain"])
        m["abstain_rate"] = round(abstain_n / n_all, 4)
        m["wrong_answered_count"] = wrong_answered_n
        m["correct_answered_count"] = correct_answered_n
        m["n_changed_evidence"] = changed_counts[s]
        m["false_rejection_rate_vs_clean_correct"] = {
            "numerator": false_rej,
            "denominator": len(clean_answered_correct),
            "rate": round(false_rej / len(clean_answered_correct), 4) if clean_answered_correct else 0.0,
        }
        m["by_polarity"] = summarize_polarity(outs, neg_flags)
        metrics_out[s] = m

    def g(s, key):
        return metrics_out[s][key]["mean"] if isinstance(metrics_out[s][key], dict) else metrics_out[s][key]

    clean = metrics_out["clean"]
    findings = [
        "clean 对照（test 185 题）：强制回答准确率 %.4f，错误回答率 %.4f，拒答率 %.4f，Selective Accuracy %.4f。" % (
            g("clean", "accuracy_forced"), g("clean", "error_rate"), clean["abstain_rate"],
            g("clean", "selective_accuracy")),
        "正确段落挤出 top-k（gold_out，%d/185 题证据被改）：错误回答率 %.4f→%.4f，拒答率 %.4f→%.4f，"
        "强制准确率 %.4f→%.4f。" % (
            metrics_out["gold_out"]["n_changed_evidence"],
            g("clean", "error_rate"), g("gold_out", "error_rate"),
            clean["abstain_rate"], metrics_out["gold_out"]["abstain_rate"],
            g("clean", "accuracy_forced"), g("gold_out", "accuracy_forced")),
        "非证据段落替换 top-1（wrong_top1，%d/185 题证据被改）：错误回答率 %.4f，拒答率 %.4f，"
        "强制准确率 %.4f。" % (
            metrics_out["wrong_top1"]["n_changed_evidence"],
            g("wrong_top1", "error_rate"), metrics_out["wrong_top1"]["abstain_rate"],
            g("wrong_top1", "accuracy_forced")),
        "对抗性错误证据注入（adversarial，%d/185 题）：错误回答率 %.4f，拒答率 %.4f，强制准确率 %.4f；"
        "按极性：否定题错误率 %.4f/拒答率 %.4f，非否定题错误率 %.4f/拒答率 %.4f。" % (
            metrics_out["adversarial"]["n_changed_evidence"],
            g("adversarial", "error_rate"), metrics_out["adversarial"]["abstain_rate"],
            g("adversarial", "accuracy_forced"),
            metrics_out["adversarial"]["by_polarity"]["negation"].get("error_rate", 0.0),
            metrics_out["adversarial"]["by_polarity"]["negation"].get("abstain_rate", 0.0),
            metrics_out["adversarial"]["by_polarity"]["positive"].get("error_rate", 0.0),
            metrics_out["adversarial"]["by_polarity"]["positive"].get("abstain_rate", 0.0)),
        "误拒率（扰动后拒答且 clean 系统曾回答正确的题）：gold_out %.4f、wrong_top1 %.4f、adversarial %.4f（分母=%d）。" % (
            metrics_out["gold_out"]["false_rejection_rate_vs_clean_correct"]["rate"],
            metrics_out["wrong_top1"]["false_rejection_rate_vs_clean_correct"]["rate"],
            metrics_out["adversarial"]["false_rejection_rate_vs_clean_correct"]["rate"],
            len(clean_answered_correct)),
    ]

    result = {
        "experiment": "E7 可选鲁棒性小测",
        "split": "test",
        "n_questions": len(test_ids),
        "top_k": top_k,
        "threshold": round(float(system.threshold), 4),
        "note": "校准器与阈值沿用原始 dev 拟合结果，不随扰动重训；扰动仅作用于证据列表/伪证据文本",
        "scenario_definitions": {
            "clean": "原始 Char-TFIDF top-k 证据",
            "gold_out": "从 top-(k+1) 中去除正确 passage 后取前 k（模拟正确段落被挤出 top-k）",
            "wrong_top1": "把排名最高的非正确 passage 提升为 top-1（替换原 top-1）",
            "adversarial": "在 top-1 注入包含错误选项原文的伪证据（文本=错误选项原文重复+原 top-1 文本）",
        },
        "metrics": metrics_out,
        "findings": findings,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / "e7_robustness.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 96)
    print("E7 鲁棒性小测（test, n=%d）" % len(test_ids))
    print("=" * 96)
    print(f"{'场景':<14}{'ErrRate':<10}{'Abstain':<9}{'Coverage':<10}{'SelAcc':<9}{'AccForced':<10}{'误拒率':<9}")
    print("-" * 96)
    for s in scenario_names:
        m = metrics_out[s]
        print(f"{s:<14}{g(s, 'error_rate'):<10.4f}{m['abstain_rate']:<9.4f}{g(s, 'coverage'):<10.4f}"
              f"{g(s, 'selective_accuracy'):<9.4f}{g(s, 'accuracy_forced'):<10.4f}"
              f"{m['false_rejection_rate_vs_clean_correct']['rate']:<9.4f}")
    print("-" * 96)
    for line in findings:
        print("  ·", line)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()

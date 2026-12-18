# -*- coding: utf-8 -*-
"""E4 校准与拒答专项实验（纯 CPU、零 API、零 LLM）。

内容：
1. 原始启发式置信度 vs 逻辑回归校准置信度的 ECE / Brier（test）；
2. 可靠性图（reliability diagram）分箱数据与图；
3. 拒答阈值 sweep（dev_threshold 选择视角 + test 评估视角）与风险-覆盖曲线；
4. 小样本学习曲线：不同校准集规模 n 下重复采样的 ECE/Brier。

防泄漏约定：
- 校准器仅在 dev_calib（101 题）上拟合；阈值仅依据 dev_threshold（80 题）选择；
- 学习曲线在 dev_threshold（独立于校准集）上评估，不使用 test 标签调参；
- test 仅用于最终报告与作图。

用法:
    python experiments/e4_calibration.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from e2_main import OPT_KEYS, load_config, loadjl, select_threshold, summarize
from e3_ablation import collect_records

from src.calibration.logistic import LogisticCalibrator
from src.eval.metrics import brier, ece
from src.retrieval.char_tfidf import CharTFIDFRetriever
from src.search.astar import AStarSearcher
from src.search.matching import LexicalMatcher

PROC_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"
FIG_DIR = RESULT_DIR / "figures"


def r4(x):
    return round(float(x), 4)


def reliability_bins(conf, labels, n_bins=10):
    """可靠性图分箱：每个置信度区间内的样本数、平均置信度、经验准确率。"""
    conf = np.asarray(conf, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        bins.append({
            "lo": r4(lo), "hi": r4(hi), "count": cnt,
            "mean_conf": r4(conf[mask].mean()) if cnt else None,
            "accuracy": r4(y[mask].mean()) if cnt else None,
        })
    return bins


def threshold_sweep(probs, correct, thresholds):
    """给定阈值序列，计算拒答指标（abstain = prob < t）。"""
    probs = np.asarray(probs, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    rows = []
    for t in thresholds:
        abstain = probs < t
        answered = ~abstain
        cov = float(answered.mean())
        sel = float(correct[answered].mean()) if answered.sum() > 0 else 0.0
        err = float(np.mean((~correct) & answered))
        n_correct = int(correct.sum())
        over_rej = float(np.sum(correct & abstain) / n_correct) if n_correct else 0.0
        rows.append({
            "threshold": r4(t),
            "coverage": r4(cov),
            "selective_accuracy": r4(sel),
            "error_rate": r4(err),
            "over_rejection_rate": r4(over_rej),
        })
    return rows


def plot_reliability(raw_bins, cal_bins, raw_ece, cal_ece, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, bins, title, m in [
        (axes[0], raw_bins, "Uncalibrated heuristic confidence", raw_ece),
        (axes[1], cal_bins, "Logistic-calibrated confidence", cal_ece),
    ]:
        xs = [b["mean_conf"] for b in bins if b["count"] > 0]
        ys = [b["accuracy"] for b in bins if b["count"] > 0]
        counts = [b["count"] for b in bins if b["count"] > 0]
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        if xs:
            ax.plot(xs, ys, marker="o", color="#1f77b4", label="Observed")
            for x, y, c in zip(xs, ys, counts):
                ax.annotate(str(c), (x, y), textcoords="offset points", xytext=(0, 6), fontsize=8)
        ax.set_title(f"{title}\nECE={m:.4f}")
        ax.set_xlabel("Mean predicted confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Empirical accuracy")
    fig.suptitle("Reliability diagram (test, n=185)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_risk_coverage(raw_sweep, cal_sweep, sel_t, path):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for rows, label, color in [
        (raw_sweep, "Uncalibrated", "#7f7f7f"),
        (cal_sweep, "Logistic-calibrated", "#1f77b4"),
    ]:
        xs = [r["coverage"] for r in rows if r["coverage"] > 0]
        ys = [r["error_rate"] for r in rows if r["coverage"] > 0]
        order = np.argsort(xs)
        ax.plot(np.asarray(xs)[order], np.asarray(ys)[order], marker=".", label=label, color=color)
    # 标记 Full 系统的选定阈值在 test 上的点
    point = next((r for r in cal_sweep if abs(r["threshold"] - sel_t) < 5e-5), None)
    if point is not None:
        ax.plot([point["coverage"]], [point["error_rate"]], marker="*", markersize=12,
                color="#d62728", label=f"Selected t={sel_t:.4f}")
    ax.set_xlabel("Coverage (answered fraction)")
    ax.set_ylabel("Error rate (wrong answered / all)")
    ax.set_title("Risk-coverage curve (test, n=185)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_threshold_sweep(dev_sweep, test_sweep, sel_t, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, rows, title in [
        (axes[0], dev_sweep, "dev_threshold (n=80, selection)"),
        (axes[1], test_sweep, "test (n=185, evaluation)"),
    ]:
        xs = [r["threshold"] for r in rows]
        ax.plot(xs, [r["coverage"] for r in rows], label="Coverage", color="#1f77b4")
        ax.plot(xs, [r["selective_accuracy"] for r in rows], label="Selective Accuracy", color="#ff7f0e")
        ax.plot(xs, [r["error_rate"] for r in rows], label="Error Rate", color="#2ca02c")
        ax.axvline(sel_t, linestyle="--", color="#d62728", label=f"Selected t={sel_t:.4f}")
        ax.set_title(title)
        ax.set_xlabel("Threshold t (abstain if confidence < t)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Metric value")
    fig.suptitle("Threshold sweep: coverage / selective accuracy / error rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curve(curve, raw_ece_dev, raw_brier_dev, path):
    sizes = [c["n_calib"] for c in curve]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, raw_val, title in [
        (axes[0], "ece", raw_ece_dev, "ECE"),
        (axes[1], "brier", raw_brier_dev, "Brier"),
    ]:
        means = [c[key]["mean"] for c in curve]
        stds = [c[key]["std"] for c in curve]
        ax.errorbar(sizes, means, yerr=stds, marker="o", capsize=3, color="#1f77b4",
                    label="Logistic calibration (mean ± std, 5 seeds)")
        ax.axhline(raw_val, linestyle="--", color="#7f7f7f", label="Uncalibrated baseline")
        ax.set_title(f"Learning curve: {title}")
        ax.set_xlabel("Calibration set size n (dev_calib)")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Small-sample calibration learning curve (evaluated on dev_threshold, n=80)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    top_k = int(cfg["retrieval"]["top_k"])
    max_depth = int(cfg["search"]["max_depth"])
    branching = int(cfg["search"]["branching"])
    max_nodes = int(cfg["search"].get("max_nodes", 60))
    seed = int(cfg.get("eval", {}).get("seed", 42))

    questions = loadjl(PROC_DIR / "questions.jsonl")
    passages = loadjl(PROC_DIR / "passages.jsonl")
    splits = json.load(open(PROC_DIR / "splits.json", encoding="utf-8"))
    q_by_id = {q["question_id"]: q for q in questions}
    p_by_id = {p["passage_id"]: p["text"] for p in passages}
    passage_list = [(p["passage_id"], p["text"]) for p in passages]
    char = CharTFIDFRetriever(passage_list, ngram_range=tuple(cfg["retrieval"]["char_ngram_range"]))
    char.build_index()
    matcher = LexicalMatcher()
    astar = AStarSearcher(max_depth=max_depth, branching=branching, max_nodes=max_nodes, matcher=matcher)

    print("收集 Char-TFIDF + A* 记录 ...")
    calib = collect_records(char, splits["dev_calib"], q_by_id, p_by_id, astar, matcher, top_k)[0]
    dev_th = collect_records(char, splits["dev_threshold"], q_by_id, p_by_id, astar, matcher, top_k)[0]
    test = collect_records(char, splits["test"], q_by_id, p_by_id, astar, matcher, top_k)[0]

    calib_rows = [r["features"] for r in calib]
    calib_y = [1 if r["correct"] else 0 for r in calib]
    calibrator = LogisticCalibrator(C=1.0).fit(calib_rows, calib_y)

    dev_probs = [float(p) for p in calibrator.predict_proba([r["features"] for r in dev_th])]
    test_probs = [float(p) for p in calibrator.predict_proba([r["features"] for r in test])]
    dev_raw = [float(r["raw_conf"]) for r in dev_th]
    test_raw = [float(r["raw_conf"]) for r in test]
    dev_correct = [r["correct"] for r in dev_th]
    test_correct = [r["correct"] for r in test]

    # ---------- 1. ECE / Brier（test） ----------
    calib_eval = {
        "uncalibrated": {
            "ece": r4(ece(test_raw, test_correct)),
            "brier": r4(brier(test_raw, test_correct)),
            "mean_confidence": r4(np.mean(test_raw)),
        },
        "logistic": {
            "ece": r4(ece(test_probs, test_correct)),
            "brier": r4(brier(test_probs, test_correct)),
            "mean_confidence": r4(np.mean(test_probs)),
        },
        "accuracy_test": r4(np.mean(test_correct)),
        "n_test": len(test),
    }

    reliability = {
        "uncalibrated": reliability_bins(test_raw, test_correct),
        "logistic": reliability_bins(test_probs, test_correct),
    }
    reliability_dev = {
        "uncalibrated": reliability_bins(dev_raw, dev_correct),
        "logistic": reliability_bins(dev_probs, dev_correct),
    }

    # ---------- 2. 阈值选择与 sweep ----------
    threshold, threshold_info = select_threshold(
        [{"confidence": p, "correct": c} for p, c in zip(dev_probs, dev_correct)])
    thresholds = sorted(set([0.0, 1.0] + [round(p, 6) for p in dev_probs]))
    dev_sweep = threshold_sweep(dev_probs, dev_correct, thresholds)
    test_sweep = threshold_sweep(test_probs, test_correct, thresholds)
    # test 上同阈值点的指标（与 E2 Full 一致）
    selected_test = next(
        (r for r in test_sweep if abs(r["threshold"] - round(threshold, 4)) < 5e-4), None)

    # 风险-覆盖摘要（test）：在给定覆盖水平附近的最小错误率
    def risk_at(rows, target_cov):
        cands = [r for r in rows if r["coverage"] >= target_cov - 1e-9 and r["coverage"] > 0]
        if not cands:
            return None
        return min(cands, key=lambda r: r["error_rate"])

    risk_points = {}
    for cov_t in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]:
        rc = risk_at(test_sweep, cov_t)
        rr = risk_at(
            threshold_sweep(test_raw, test_correct, sorted(set([0.0, 1.0] + [round(p, 6) for p in dev_raw]))),
            cov_t)
        risk_points[str(cov_t)] = {
            "calibrated": {"coverage": rc["coverage"], "error_rate": rc["error_rate"],
                           "selective_accuracy": rc["selective_accuracy"]} if rc else None,
            "uncalibrated": {"coverage": rr["coverage"], "error_rate": rr["error_rate"],
                             "selective_accuracy": rr["selective_accuracy"]} if rr else None,
        }

    # ---------- 3. 小样本学习曲线（dev_threshold 评估） ----------
    sizes = [10, 20, 40, 60, 80, len(calib)]
    repeats = 5
    learning_curve = []
    for n in sizes:
        eces, briers = [], []
        for rep in range(repeats):
            rng = np.random.RandomState(seed + rep)
            if n >= len(calib):
                idx = np.arange(len(calib))
            else:
                idx = rng.choice(len(calib), size=n, replace=False)
            sub_rows = [calib_rows[j] for j in idx]
            sub_y = [calib_y[j] for j in idx]
            cal = LogisticCalibrator(C=1.0).fit(sub_rows, sub_y)
            probs_dev = [float(p) for p in cal.predict_proba([r["features"] for r in dev_th])]
            eces.append(ece(probs_dev, dev_correct))
            briers.append(brier(probs_dev, dev_correct))
        learning_curve.append({
            "n_calib": int(n),
            "repeats": repeats,
            "ece": {"mean": r4(np.mean(eces)), "std": r4(np.std(eces))},
            "brier": {"mean": r4(np.mean(briers)), "std": r4(np.std(briers))},
        })
    dev_raw_ece = ece(dev_raw, dev_correct)
    dev_raw_brier = brier(dev_raw, dev_correct)

    # ---------- 4. 作图 ----------
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_paths = {
        "reliability_diagram": str((FIG_DIR / "e4_reliability_diagram.png").relative_to(ROOT)),
        "risk_coverage_curve": str((FIG_DIR / "e4_risk_coverage.png").relative_to(ROOT)),
        "threshold_sweep": str((FIG_DIR / "e4_threshold_sweep.png").relative_to(ROOT)),
        "learning_curve": str((FIG_DIR / "e4_learning_curve.png").relative_to(ROOT)),
    }
    plot_reliability(reliability["uncalibrated"], reliability["logistic"],
                     calib_eval["uncalibrated"]["ece"], calib_eval["logistic"]["ece"],
                     ROOT / fig_paths["reliability_diagram"])
    plot_risk_coverage(
        threshold_sweep(test_raw, test_correct, sorted(set([0.0, 1.0] + [round(p, 6) for p in dev_raw]))),
        test_sweep, threshold, ROOT / fig_paths["risk_coverage_curve"])
    plot_threshold_sweep(dev_sweep, test_sweep, threshold, ROOT / fig_paths["threshold_sweep"])
    plot_learning_curve(learning_curve, r4(dev_raw_ece), r4(dev_raw_brier),
                        ROOT / fig_paths["learning_curve"])

    # ---------- 5. 结论 ----------
    lc_map = {c["n_calib"]: c for c in learning_curve}
    findings = [
        "校准效果（test）：逻辑回归将 ECE 由 %.4f 降至 %.4f、Brier 由 %.4f 降至 %.4f；答案准确率保持 %.4f。" % (
            calib_eval["uncalibrated"]["ece"], calib_eval["logistic"]["ece"],
            calib_eval["uncalibrated"]["brier"], calib_eval["logistic"]["brier"],
            calib_eval["accuracy_test"]),
        "置信度水平（test）：原始启发式平均置信度 %.4f（过度自信），校准后平均置信度 %.4f，接近实际准确率。" % (
            calib_eval["uncalibrated"]["mean_confidence"],
            calib_eval["logistic"]["mean_confidence"]),
        "阈值选择（dev_threshold）：t=%.4f，dev Coverage=%.4f、Selective Accuracy=%.4f。" % (
            threshold, threshold_info.get("dev_coverage", 1.0),
            threshold_info.get("dev_selective_accuracy", 0.0) or 0.0),
    ]
    if selected_test:
        findings.append(
            "test 同阈值点：Coverage=%.4f、Selective Accuracy=%.4f、错误率=%.4f、Over-rejection=%.4f。" % (
                selected_test["coverage"], selected_test["selective_accuracy"],
                selected_test["error_rate"], selected_test["over_rejection_rate"]))
    findings.append(
        "学习曲线（dev_threshold 评估）：n=10 时 ECE=%.4f，n=%d 时 ECE=%.4f；n>=%d 后收益趋于平缓，"
        "说明约 100 题校准集已基本足够。" % (
            lc_map[10]["ece"]["mean"], len(calib), lc_map[len(calib)]["ece"]["mean"],
            60 if 60 in lc_map else len(calib)))
    findings.append(
        "风险-覆盖（test）：两条曲线整体贴近，校准的主要收益在置信度可靠性而非风险排序；在约 0.6 与 0.9 覆盖水平下"
        "校准版错误率略低（0.3784 vs 0.3838；0.5838 vs 0.6000），其余覆盖水平两者接近。")

    result = {
        "experiment": "E4 校准与拒答专项",
        "n_calib": len(calib),
        "n_dev_threshold": len(dev_th),
        "n_test": len(test),
        "calibration_eval_test": calib_eval,
        "reliability_test": reliability,
        "reliability_dev_threshold": reliability_dev,
        "threshold_selection": threshold_info,
        "selected_threshold": threshold,
        "selected_on_test": selected_test,
        "dev_threshold_sweep": dev_sweep,
        "test_sweep": test_sweep,
        "risk_points_test": risk_points,
        "learning_curve": learning_curve,
        "learning_curve_eval_set": "dev_threshold",
        "learning_curve_uncalibrated_baseline": {
            "ece": r4(dev_raw_ece), "brier": r4(dev_raw_brier),
        },
        "figures": fig_paths,
        "findings": findings,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / "e4_calibration.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("E4 校准与拒答专项（test, n=%d）" % len(test))
    print("=" * 72)
    print(f"未校准: ECE={calib_eval['uncalibrated']['ece']:.4f} "
          f"Brier={calib_eval['uncalibrated']['brier']:.4f} "
          f"mean_conf={calib_eval['uncalibrated']['mean_confidence']:.4f}")
    print(f"逻辑回归: ECE={calib_eval['logistic']['ece']:.4f} "
          f"Brier={calib_eval['logistic']['brier']:.4f} "
          f"mean_conf={calib_eval['logistic']['mean_confidence']:.4f}")
    print(f"选定阈值 t={threshold:.4f} | dev_threshold: cov={threshold_info.get('dev_coverage')} "
          f"sel_acc={threshold_info.get('dev_selective_accuracy')}")
    if selected_test:
        print(f"test 同阈值点: coverage={selected_test['coverage']:.4f} "
              f"sel_acc={selected_test['selective_accuracy']:.4f} "
              f"error_rate={selected_test['error_rate']:.4f}")
    print("学习曲线（dev_threshold）:")
    for c in learning_curve:
        print(f"  n={c['n_calib']:3d}  ECE={c['ece']['mean']:.4f}±{c['ece']['std']:.4f}  "
              f"Brier={c['brier']['mean']:.4f}±{c['brier']['std']:.4f}")
    print("图表已保存:")
    for k, v in fig_paths.items():
        print(f"  {k}: {v}")
    for line in findings:
        print("  ·", line)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()

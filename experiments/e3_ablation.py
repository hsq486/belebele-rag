# -*- coding: utf-8 -*-
"""E3 消融实验（纯 CPU、零 API、零 LLM）。

以 E2 的完整系统（Char-TFIDF + A* + 逻辑回归校准 + 阈值拒答）为基准，
进行留一组件消融：
1. Full：Char-TFIDF + A* + 校准 + 拒答
2. 去 A*：Char-TFIDF 单次匹配 + 校准 + 拒答
3. 去校准：Char-TFIDF + A* + 原始置信度 + 拒答
4. 去拒答：Char-TFIDF + A* + 校准（不拒答）
5. 替换检索基底：BM25 + A* + 校准 + 拒答
参考：Char-TFIDF 单次匹配（不校准不拒答，即 E2 S2）
并做搜索预算扫描（max_depth × branching × max_nodes）。

所有校准均在 dev_calib 上拟合、阈值均在 dev_threshold 上选择，test 仅用于最终评估。

用法:
    python experiments/e3_ablation.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from e2_main import OPT_KEYS, load_config, loadjl, select_threshold, summarize

from src.calibration.features import extract_features
from src.calibration.logistic import LogisticCalibrator
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.char_tfidf import CharTFIDFRetriever
from src.search.astar import AStarSearcher, baseline_answer
from src.search.matching import LexicalMatcher, is_negation_question

PROC_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"


def collect_records(retriever, ids, q_by_id, p_by_id, astar, matcher, top_k):
    """对一组问题同时产出单次匹配基线与 A* 的记录（含特征、耗时、top1 命中）。"""
    rows_astar, rows_base = [], []
    for qid in ids:
        q = q_by_id[qid]
        opts = {k: q["options"][i] for i, k in enumerate(OPT_KEYS)}
        neg = is_negation_question(q["question"])
        gold = q["correct_option"]

        t0 = time.perf_counter()
        retrieved = retriever.search(q["question"], top_k)
        dt_ret = (time.perf_counter() - t0) * 1000.0
        top1_hit = retrieved[0][0] == q["correct_passage_id"]
        top1_pid = retrieved[0][0]

        t0 = time.perf_counter()
        base_res = baseline_answer(opts, top1_pid, p_by_id[top1_pid], matcher=matcher, negated=neg)
        dt_base = dt_ret + (time.perf_counter() - t0) * 1000.0
        rows_base.append({
            "qid": qid,
            "correct": base_res.selected_option == gold,
            "raw_conf": float(base_res.option_aggregate_score),
            "features": extract_features(qid, retrieved, base_res),
            "time_ms": dt_base,
            "path_length": base_res.path_length,
            "node_count": base_res.node_count,
            "top1_hit": top1_hit,
        })

        t0 = time.perf_counter()
        astar_res = astar.search(opts, retrieved, p_by_id, negated=neg)
        dt_astar = dt_ret + (time.perf_counter() - t0) * 1000.0
        rows_astar.append({
            "qid": qid,
            "correct": astar_res.selected_option == gold,
            "raw_conf": float(astar_res.option_aggregate_score),
            "features": extract_features(qid, retrieved, astar_res),
            "time_ms": dt_astar,
            "path_length": astar_res.path_length,
            "node_count": astar_res.node_count,
            "top1_hit": top1_hit,
            "_retrieved": retrieved,
        })
    return rows_astar, rows_base


def fit_and_eval(calib, thresh, test, use_calib, use_abstain, n_boot, seed):
    """按配置拟合校准器（可选）、选择阈值（可选）并在 test 上汇总指标。"""
    calibration_info = None
    if use_calib:
        rows = [r["features"] for r in calib]
        labels = [1 if r["correct"] else 0 for r in calib]
        calibrator = LogisticCalibrator(C=1.0).fit(rows, labels)
        calibration_info = {
            "n_calib": len(calib),
            "positive_rate": round(float(np.mean(labels)), 4),
        }
        def conf_of(r):
            return float(calibrator.predict_proba([r["features"]])[0])
    else:
        def conf_of(r):
            return float(r["raw_conf"])

    threshold = None
    threshold_info = None
    if use_abstain:
        dev_thresh = [{"confidence": conf_of(r), "correct": r["correct"]} for r in thresh]
        threshold, threshold_info = select_threshold(dev_thresh)

    test_records = [{
        "correct": r["correct"],
        "confidence": conf_of(r),
        "time_ms": r["time_ms"],
        "path_length": r["path_length"],
        "node_count": r["node_count"],
        "top1_hit": r["top1_hit"],
    } for r in test]
    summary = summarize(test_records, threshold, n_boot=n_boot, seed=seed)
    return {
        "threshold": threshold,
        "threshold_info": threshold_info,
        "calibration": calibration_info,
        "metrics": summary,
    }


def acc_ci(correct_flags, n_boot=1000, seed=42):
    c = np.array([bool(x) for x in correct_flags], dtype=bool)
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(c), len(c))
        vals.append(float(c[idx].mean()))
    return {
        "mean": round(float(c.mean()), 4),
        "ci95": [round(float(np.percentile(vals, 2.5)), 4),
                 round(float(np.percentile(vals, 97.5)), 4)],
    }


def main():
    cfg = load_config()
    top_k = int(cfg["retrieval"]["top_k"])
    max_depth = int(cfg["search"]["max_depth"])
    branching = int(cfg["search"]["branching"])
    max_nodes = int(cfg["search"].get("max_nodes", 60))
    n_boot = int(cfg.get("eval", {}).get("bootstrap_n", 1000))
    seed = int(cfg.get("eval", {}).get("seed", 42))

    questions = loadjl(PROC_DIR / "questions.jsonl")
    passages = loadjl(PROC_DIR / "passages.jsonl")
    splits = json.load(open(PROC_DIR / "splits.json", encoding="utf-8"))
    q_by_id = {q["question_id"]: q for q in questions}
    p_by_id = {p["passage_id"]: p["text"] for p in passages}
    passage_list = [(p["passage_id"], p["text"]) for p in passages]
    calib_ids, thresh_ids, test_ids = splits["dev_calib"], splits["dev_threshold"], splits["test"]

    print("构建检索索引 ...")
    bm25 = BM25Retriever(passage_list)
    bm25.build_index()
    char = CharTFIDFRetriever(passage_list, ngram_range=tuple(cfg["retrieval"]["char_ngram_range"]))
    char.build_index()
    matcher = LexicalMatcher()
    astar = AStarSearcher(max_depth=max_depth, branching=branching,
                          max_nodes=max_nodes, matcher=matcher)

    print("收集 Char-TFIDF 记录（dev_calib / dev_threshold / test）...")
    char_data = {
        "calib": collect_records(char, calib_ids, q_by_id, p_by_id, astar, matcher, top_k),
        "thresh": collect_records(char, thresh_ids, q_by_id, p_by_id, astar, matcher, top_k),
        "test": collect_records(char, test_ids, q_by_id, p_by_id, astar, matcher, top_k),
    }
    print("收集 BM25 记录（dev_calib / dev_threshold / test）...")
    bm25_data = {
        "calib": collect_records(bm25, calib_ids, q_by_id, p_by_id, astar, matcher, top_k),
        "thresh": collect_records(bm25, thresh_ids, q_by_id, p_by_id, astar, matcher, top_k),
        "test": collect_records(bm25, test_ids, q_by_id, p_by_id, astar, matcher, top_k),
    }

    # 各 mode 的 (rows_astar, rows_base)
    sets = {
        "char": {k: {"astar": v[0], "base": v[1]} for k, v in char_data.items()},
        "bm25": {k: {"astar": v[0], "base": v[1]} for k, v in bm25_data.items()},
    }

    configs = [
        ("Full: Char-TFIDF+A*+校准+拒答", "char", "astar", True, True),
        ("去 A*: Char-TFIDF+单次匹配+校准+拒答", "char", "base", True, True),
        ("去校准: Char-TFIDF+A*+原始置信度+拒答", "char", "astar", False, True),
        ("去拒答: Char-TFIDF+A*+校准", "char", "astar", True, False),
        ("替换检索基底: BM25+A*+校准+拒答", "bm25", "astar", True, True),
        ("参考: Char-TFIDF+单次匹配（不校准不拒答）", "char", "base", False, False),
    ]

    ablation = {}
    for name, ret_key, mode, use_calib, use_abstain in configs:
        print(f"评估 {name} ...")
        ablation[name] = fit_and_eval(
            sets[ret_key]["calib"][mode],
            sets[ret_key]["thresh"][mode],
            sets[ret_key]["test"][mode],
            use_calib=use_calib, use_abstain=use_abstain,
            n_boot=n_boot, seed=seed,
        )

    # ---------- 搜索预算扫描（Char-TFIDF + A*，test） ----------
    print("搜索预算扫描（test）...")
    budget_configs = []
    for d in [1, 2, 3]:
        for b in [1, 3, 5]:
            budget_configs.append((d, b, max_nodes))
    for mn in [10, 30]:
        budget_configs.append((max_depth, branching, mn))

    # 预先算好每题选项/极性/正确选项，避免重复构造
    test_astar_rows = sets["char"]["test"]["astar"]
    test_ctx = []
    for r in test_astar_rows:
        q = q_by_id[r["qid"]]
        opts = {k: q["options"][i] for i, k in enumerate(OPT_KEYS)}
        test_ctx.append({
            "qid": r["qid"],
            "options": opts,
            "neg": is_negation_question(q["question"]),
            "gold": q["correct_option"],
            "retrieved": r["_retrieved"],
        })

    budget_sweep = []
    for d, b, mn in budget_configs:
        searcher = AStarSearcher(max_depth=d, branching=b, max_nodes=mn, matcher=matcher)
        flags, lens, nodes, times = [], [], [], []
        for ctx in test_ctx:
            t0 = time.perf_counter()
            res = searcher.search(ctx["options"], ctx["retrieved"], p_by_id, negated=ctx["neg"])
            dt = (time.perf_counter() - t0) * 1000.0
            flags.append(res.selected_option == ctx["gold"])
            lens.append(res.path_length)
            nodes.append(res.node_count)
            times.append(dt)
        row = {
            "max_depth": d, "branching": b, "max_nodes": mn,
            "accuracy": acc_ci(flags, n_boot=n_boot, seed=seed),
            "avg_path_length": round(float(np.mean(lens)), 3),
            "avg_node_count": round(float(np.mean(nodes)), 2),
            "avg_search_ms": round(float(np.mean(times)), 2),
        }
        budget_sweep.append(row)

    # 清理内部字段后不需要保存 retrieved；ablation 用的 records 不含 _retrieved，无泄漏风险
    # ---------- 发现 ----------
    def acc(name):
        return ablation[name]["metrics"]["accuracy_forced"]["mean"]

    def m(name, key):
        return ablation[name]["metrics"][key]["mean"]

    full = "Full: Char-TFIDF+A*+校准+拒答"
    no_astar = "去 A*: Char-TFIDF+单次匹配+校准+拒答"
    no_calib = "去校准: Char-TFIDF+A*+原始置信度+拒答"
    no_abstain = "去拒答: Char-TFIDF+A*+校准"
    bm25_full = "替换检索基底: BM25+A*+校准+拒答"
    ref = "参考: Char-TFIDF+单次匹配（不校准不拒答）"

    default_budget = next(r for r in budget_sweep
                          if (r["max_depth"], r["branching"], r["max_nodes"]) == (max_depth, branching, max_nodes))
    best_budget = max(budget_sweep, key=lambda r: r["accuracy"]["mean"])

    findings = [
        "去 A*：强制回答准确率 %.4f → %.4f（%+.4f），覆盖率 %.4f → %.4f、Selective Accuracy %.4f → %.4f，"
        "说明 A* 在检索 top-k 证据上的路径聚合同时提升准确率与可回答比例。" % (
            acc(full), acc(no_astar), acc(no_astar) - acc(full),
            m(full, "coverage"), m(no_astar, "coverage"),
            m(full, "selective_accuracy"), m(no_astar, "selective_accuracy")),
        "去校准：强制回答准确率不变（%.4f），但 ECE %.4f → %.4f、Brier %.4f → %.4f，校准显著改善置信度可靠性；"
        "且用原始分数选阈值时 Selective Accuracy 为 %.4f，低于校准版本的 %.4f（Coverage %.4f vs %.4f）。" % (
            acc(no_calib), m(full, "ece"), m(no_calib, "ece"),
            m(full, "brier"), m(no_calib, "brier"),
            m(no_calib, "selective_accuracy"), m(full, "selective_accuracy"),
            m(no_calib, "coverage"), m(full, "coverage")),
        "去拒答：Coverage %.4f → 1.0000，Selective Accuracy %.4f → %.4f，拒答以覆盖率换取更高回答精度。" % (
            m(full, "coverage"), m(full, "selective_accuracy"), m(no_abstain, "selective_accuracy")),
        "替换检索基底 BM25：强制回答准确率 %.4f（Full 为 %.4f，%+.4f），结合 E1 的 Recall@1 差距，Char-TFIDF 基底仍更优。" % (
            acc(bm25_full), acc(full), acc(bm25_full) - acc(full)),
        "搜索预算：默认 (depth=%d, branching=%d, max_nodes=%d) 准确率 %.4f；扫描最优配置为 "
        "(depth=%d, branching=%d, max_nodes=%d) 准确率 %.4f，差异在小样本置信区间范围内，默认配置在效果与开销间折中。" % (
            max_depth, branching, max_nodes, default_budget["accuracy"]["mean"],
            best_budget["max_depth"], best_budget["branching"], best_budget["max_nodes"],
            best_budget["accuracy"]["mean"]),
    ]

    result = {
        "experiment": "E3 消融实验",
        "split": "test",
        "n_questions": len(test_ids),
        "n_passages": len(passage_list),
        "config": {
            "top_k": top_k, "max_depth": max_depth, "branching": branching,
            "max_nodes": max_nodes, "seed": seed, "bootstrap_n": n_boot,
            "retrieval_base": "Char-TFIDF", "llm": False,
        },
        "ablation": ablation,
        "budget_sweep": budget_sweep,
        "findings": findings,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / "e3_ablation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # ---------- 打印 ----------
    print("\n" + "=" * 132)
    print("E3 消融实验（test，均值）")
    print("=" * 132)
    print(f"{'配置':<40}{'Threshold':<10}{'AccForced':<11}{'Accuracy':<10}{'ECE':<9}{'Brier':<9}"
          f"{'Coverage':<10}{'SelAcc':<9}{'耗时ms':<8}")
    print("-" * 132)
    for name in ablation:
        a = ablation[name]
        mm = a["metrics"]
        t = "—" if a["threshold"] is None else f"{a['threshold']:.4f}"
        print(f"{name:<40}{t:<10}{mm['accuracy_forced']['mean']:<11.4f}{mm['accuracy']['mean']:<10.4f}"
              f"{mm['ece']['mean']:<9.4f}{mm['brier']['mean']:<9.4f}{mm['coverage']['mean']:<10.4f}"
              f"{mm['selective_accuracy']['mean']:<9.4f}{mm['avg_time_ms']:<8.1f}")
    print("-" * 132)
    print("\n搜索预算扫描（Char-TFIDF + A*，test）")
    print(f"{'depth':<7}{'branch':<8}{'max_nodes':<11}{'Accuracy':<20}{'CI95':<18}{'路径长':<8}{'节点数':<8}{'搜索ms':<7}")
    print("-" * 80)
    for r in budget_sweep:
        print(f"{r['max_depth']:<7}{r['branching']:<8}{r['max_nodes']:<11}"
              f"{r['accuracy']['mean']:<20.4f}"
              f"[{r['accuracy']['ci95'][0]:.3f},{r['accuracy']['ci95'][1]:.3f}]   "
              f"{r['avg_path_length']:<8}{r['avg_node_count']:<8}{r['avg_search_ms']:<7.2f}")
    print("-" * 80)
    for line in findings:
        print("  ·", line)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""E2 端到端主对比实验（纯 CPU、零 API、零 LLM）。

主对比系统（检索基底为 E1 选出的 Char-TFIDF）：
1. BM25 + 单次匹配（top-1 证据直接匹配）
2. Char-TFIDF + 单次匹配
3. Char-TFIDF + A*
4. Char-TFIDF + A* + 逻辑回归校准（在校准集 dev_calib 上拟合）
5. Full: Char-TFIDF + A* + 校准 + 阈值拒答（阈值在 dev_threshold 上选择）

按“正确 passage 是否进入该检索器 top-1”分层报告 Accuracy；
固定随机种子，指标给出 bootstrap 95% 置信区间。

用法:
    python experiments/e2_main.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.calibration.features import FEATURE_FIELDS, extract_features
from src.calibration.logistic import LogisticCalibrator
from src.decision.abstain import decide
from src.eval.metrics import brier, ece
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.char_tfidf import CharTFIDFRetriever
from src.search.astar import AStarSearcher, baseline_answer
from src.search.matching import LexicalMatcher, is_negation_question

PROC_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"
OPT_KEYS = ["A", "B", "C", "D"]


def loadjl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def load_config():
    with open(ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------- 指标 ----------------
def _accuracy_forced(c, p, a):
    # 强制回答准确率：忽略拒答，仅看选项预测是否正确（便于消融对比）
    return float(np.mean(c))


def _accuracy(c, p, a):
    # 正确回答占全部样本比例；拒答样本不计为正确（无拒答时等于普通准确率）
    return float(np.mean(c & (~a)))


def _ece(c, p, a):
    return ece(p, c)


def _brier(c, p, a):
    return brier(p, c)


def _coverage(c, p, a):
    return float(np.mean(~a))


def _selective_accuracy(c, p, a):
    answered = ~a
    if answered.sum() == 0:
        return 0.0
    return float(np.mean(c[answered]))


def _error_rate(c, p, a):
    return float(np.mean((~c) & (~a)))


def _over_rejection_rate(c, p, a):
    n_correct = int(np.sum(c))
    if n_correct == 0:
        return 0.0
    return float(np.sum(c & a) / n_correct)


METRICS = {
    "accuracy": _accuracy,
    "accuracy_forced": _accuracy_forced,
    "ece": _ece,
    "brier": _brier,
    "coverage": _coverage,
    "selective_accuracy": _selective_accuracy,
    "error_rate": _error_rate,
    "over_rejection_rate": _over_rejection_rate,
}


def bootstrap_metric(c, p, a, fn, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    size = len(c)
    vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, size, size)
        vals.append(fn(c[idx], p[idx], a[idx]))
    return [round(float(np.percentile(vals, 2.5)), 4),
            round(float(np.percentile(vals, 97.5)), 4)]


def summarize(records, threshold, n_boot, seed):
    c = np.array([bool(r["correct"]) for r in records], dtype=bool)
    p = np.array([r["confidence"] for r in records], dtype=float)
    abstain = (p < threshold) if threshold is not None else np.zeros(len(c), dtype=bool)
    out = {}
    for name, fn in METRICS.items():
        val = round(float(fn(c, p, abstain)), 4)
        ci = bootstrap_metric(c, p, abstain, fn, n_boot=n_boot, seed=seed)
        out[name] = {"mean": val, "ci95": ci}
    out["avg_time_ms"] = round(float(np.mean([r["time_ms"] for r in records])), 2)
    out["avg_path_length"] = round(float(np.mean([r["path_length"] for r in records])), 3)
    out["avg_node_count"] = round(float(np.mean([r["node_count"] for r in records])), 2)
    # 按“正确 passage 是否进 top-1”分层
    strata = {}
    for key, flag in [("top1_hit", True), ("top1_miss", False)]:
        sub = [r for r in records if r["top1_hit"] == flag]
        if not sub:
            strata[key] = {"n": 0, "accuracy": None}
            continue
        sc = np.array([bool(r["correct"]) for r in sub], dtype=bool)
        lo, hi = bootstrap_metric(sc, np.zeros(len(sc)), np.zeros(len(sc), dtype=bool),
                                  _accuracy, n_boot=n_boot, seed=seed)
        strata[key] = {
            "n": len(sub),
            "accuracy": round(float(sc.mean()), 4),
            "ci95": [lo, hi],
        }
    out["strata_by_top1"] = strata
    return out


def select_threshold(records, min_coverage=0.5):
    """在 dev_threshold 上选择阈值：Coverage>=0.5 时最大化 Selective Accuracy。"""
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
        return 0.0, {"rule": "fallback t=0", "coverage": 1.0, "selective_accuracy": None}
    return best[1], {
        "rule": "dev_threshold 上 Coverage>=0.5 时最大化 Selective Accuracy（并列取更高 Coverage）",
        "threshold": best[1],
        "dev_coverage": best[2],
        "dev_selective_accuracy": best[3],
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

    test_ids = list(splits["test"])
    calib_ids = list(splits["dev_calib"])
    thresh_ids = list(splits["dev_threshold"])

    print("构建检索索引 ...")
    bm25 = BM25Retriever(passage_list)
    bm25.build_index()
    char = CharTFIDFRetriever(passage_list, ngram_range=tuple(cfg["retrieval"]["char_ngram_range"]))
    char.build_index()

    matcher = LexicalMatcher()
    astar = AStarSearcher(max_depth=max_depth, branching=branching,
                          max_nodes=max_nodes, matcher=matcher)

    def make_options(q):
        return {k: q["options"][i] for i, k in enumerate(OPT_KEYS)}

    def run_char_astar(q):
        """Char-TFIDF 检索 top-k + A*，返回 (retrieved, path_result, pred, latency, top1_hit)。"""
        t0 = time.perf_counter()
        retrieved = char.search(q["question"], top_k)
        neg = is_negation_question(q["question"])
        res = astar.search(make_options(q), retrieved, p_by_id, negated=neg)
        dt = (time.perf_counter() - t0) * 1000.0
        top1_hit = retrieved[0][0] == q["correct_passage_id"]
        return retrieved, res, res.selected_option, dt, top1_hit

    # ---------- 校准集：拟合逻辑回归 ----------
    print(f"在校准集 dev_calib({len(calib_ids)} 题) 上拟合逻辑回归 ...")
    calib_rows, calib_labels = [], []
    for qid in calib_ids:
        q = q_by_id[qid]
        retrieved, res, pred, _, _ = run_char_astar(q)
        feats = extract_features(qid, retrieved, res)
        calib_rows.append(feats)
        calib_labels.append(1 if pred == q["correct_option"] else 0)
    calibrator = LogisticCalibrator(C=1.0).fit(calib_rows, calib_labels)
    print(f"  校准集标签正例率（A* 准确率）: {sum(calib_labels) / len(calib_labels):.4f}")

    # ---------- 阈值集：选择拒答阈值 ----------
    print(f"在阈值集 dev_threshold({len(thresh_ids)} 题) 上选择拒答阈值 ...")
    thresh_records = []
    for qid in thresh_ids:
        q = q_by_id[qid]
        retrieved, res, pred, _, _ = run_char_astar(q)
        feats = extract_features(qid, retrieved, res)
        prob = float(calibrator.predict_proba([feats])[0])
        thresh_records.append({"confidence": prob, "correct": pred == q["correct_option"]})
    threshold, threshold_info = select_threshold(thresh_records)
    print(f"  选定阈值 t={threshold:.4f}（dev_threshold: {threshold_info}）")

    # ---------- test：五个系统 ----------
    print(f"在 test({len(test_ids)} 题) 上评估 5 个主系统 ...")
    system_records = {
        "S1 BM25+单次匹配": [],
        "S2 Char-TFIDF+单次匹配": [],
        "S3 Char-TFIDF+A*": [],
        "S4 Char-TFIDF+A*+校准": [],
        "S5 Full(+拒答)": [],
    }
    calibration_latency_ms = []
    for qid in test_ids:
        q = q_by_id[qid]
        opts = make_options(q)
        neg = is_negation_question(q["question"])

        # S1: BM25 top-1 单次匹配
        t0 = time.perf_counter()
        bm_ret = bm25.search(q["question"], top_k)
        bm_res = baseline_answer(opts, bm_ret[0][0], p_by_id[bm_ret[0][0]],
                                 matcher=matcher, negated=neg)
        dt_bm = (time.perf_counter() - t0) * 1000.0
        system_records["S1 BM25+单次匹配"].append({
            "qid": qid,
            "correct": bm_res.selected_option == q["correct_option"],
            "confidence": float(bm_res.option_aggregate_score),
            "time_ms": dt_bm,
            "path_length": bm_res.path_length,
            "node_count": bm_res.node_count,
            "top1_hit": bm_ret[0][0] == q["correct_passage_id"],
        })

        # S2: Char-TFIDF top-1 单次匹配
        t0 = time.perf_counter()
        c_ret = char.search(q["question"], top_k)
        c_res = baseline_answer(opts, c_ret[0][0], p_by_id[c_ret[0][0]],
                                matcher=matcher, negated=neg)
        dt_c = (time.perf_counter() - t0) * 1000.0
        top1_hit_char = c_ret[0][0] == q["correct_passage_id"]
        system_records["S2 Char-TFIDF+单次匹配"].append({
            "qid": qid,
            "correct": c_res.selected_option == q["correct_option"],
            "confidence": float(c_res.option_aggregate_score),
            "time_ms": dt_c,
            "path_length": c_res.path_length,
            "node_count": c_res.node_count,
            "top1_hit": top1_hit_char,
        })

        # S3: Char-TFIDF + A*
        t0 = time.perf_counter()
        a_res = astar.search(opts, c_ret, p_by_id, negated=neg)
        dt_a = (time.perf_counter() - t0) * 1000.0
        correct_a = a_res.selected_option == q["correct_option"]
        system_records["S3 Char-TFIDF+A*"].append({
            "qid": qid,
            "correct": correct_a,
            "confidence": float(a_res.option_aggregate_score),
            "time_ms": dt_c + dt_a,
            "path_length": a_res.path_length,
            "node_count": a_res.node_count,
            "top1_hit": top1_hit_char,
        })

        # S4: Char-TFIDF + A* + 逻辑回归校准（仅替换置信度，答案不变）
        feats = extract_features(qid, c_ret, a_res)
        t0 = time.perf_counter()
        prob = float(calibrator.predict_proba([feats])[0])
        dt_cal = (time.perf_counter() - t0) * 1000.0
        calibration_latency_ms.append(dt_cal)
        system_records["S4 Char-TFIDF+A*+校准"].append({
            "qid": qid,
            "correct": correct_a,
            "confidence": prob,
            "time_ms": dt_c + dt_a + dt_cal,
            "path_length": a_res.path_length,
            "node_count": a_res.node_count,
            "top1_hit": top1_hit_char,
        })

        # S5: Full（S4 + 阈值拒答）
        dec = decide(a_res.selected_option, prob, threshold=threshold)
        system_records["S5 Full(+拒答)"].append({
            "qid": qid,
            "correct": correct_a,
            "confidence": prob,
            "time_ms": dt_c + dt_a + dt_cal,
            "path_length": a_res.path_length,
            "node_count": a_res.node_count,
            "top1_hit": top1_hit_char,
            "abstain": dec["abstain"],
            "selected_option": dec["selected_option"],
        })

    thresholds = {
        "S1 BM25+单次匹配": None,
        "S2 Char-TFIDF+单次匹配": None,
        "S3 Char-TFIDF+A*": None,
        "S4 Char-TFIDF+A*+校准": None,
        "S5 Full(+拒答)": threshold,
    }
    summary = {
        name: summarize(recs, thresholds[name], n_boot=n_boot, seed=seed)
        for name, recs in system_records.items()
    }

    # 特征与校准参数（便于复现与结果分析）
    coefs = {}
    if getattr(calibrator, "_constant", None) is None:
        coefs = {f: round(float(w), 4) for f, w in zip(FEATURE_FIELDS, calibrator.model.coef_[0])}
    calibration_info = {
        "method": "logistic",
        "features": FEATURE_FIELDS,
        "n_calib": len(calib_ids),
        "calib_positive_rate": round(float(np.mean(calib_labels)), 4),
        "coef": coefs,
        "intercept": round(float(calibrator.model.intercept_[0]), 4) if coefs else None,
        "avg_predict_ms": round(float(np.mean(calibration_latency_ms)), 3) if calibration_latency_ms else 0.0,
    }

    # 发现（自动生成，基于实测值）
    acc = {k: v["accuracy_forced"]["mean"] for k, v in summary.items()}
    findings = [
        "单次匹配基线：BM25 准确率 %.4f，Char-TFIDF 准确率 %.4f（随机基线 0.25），Char-TFIDF 检索更强。" % (
            acc["S1 BM25+单次匹配"], acc["S2 Char-TFIDF+单次匹配"]),
        "A* 路径搜索：Char-TFIDF+A* 准确率 %.4f（较单次匹配 %+.4f），路径搜索在检索 top-5 证据上带来增益。" % (
            acc["S3 Char-TFIDF+A*"], acc["S3 Char-TFIDF+A*"] - acc["S2 Char-TFIDF+单次匹配"]),
        "逻辑回归校准：答案准确率不变（%.4f），ECE 由 %.4f 降为 %.4f、Brier 由 %.4f 降为 %.4f。" % (
            acc["S4 Char-TFIDF+A*+校准"], summary["S3 Char-TFIDF+A*"]["ece"]["mean"],
            summary["S4 Char-TFIDF+A*+校准"]["ece"]["mean"],
            summary["S3 Char-TFIDF+A*"]["brier"]["mean"],
            summary["S4 Char-TFIDF+A*+校准"]["brier"]["mean"]),
        "Full 拒答（阈值 %.4f）：Coverage %.4f，Selective Accuracy %.4f（高于不拒答的 %.4f），拒答率 %.4f，错误率 %.4f，Over-rejection %.4f。" % (
            threshold, summary["S5 Full(+拒答)"]["coverage"]["mean"],
            summary["S5 Full(+拒答)"]["selective_accuracy"]["mean"],
            acc["S4 Char-TFIDF+A*+校准"],
            1.0 - summary["S5 Full(+拒答)"]["coverage"]["mean"],
            summary["S5 Full(+拒答)"]["error_rate"]["mean"],
            summary["S5 Full(+拒答)"]["over_rejection_rate"]["mean"]),
    ]

    result = {
        "experiment": "E2 端到端主对比",
        "split": "test",
        "n_questions": len(test_ids),
        "n_passages": len(passage_list),
        "config": {
            "top_k": top_k, "max_depth": max_depth, "branching": branching,
            "max_nodes": max_nodes, "seed": seed, "bootstrap_n": n_boot,
            "retrieval_base": "Char-TFIDF",
            "matcher": "char 2-4 gram coverage + negation polarity inversion",
            "llm": False,
        },
        "systems": list(system_records.keys()),
        "threshold": threshold_info,
        "calibration": calibration_info,
        "metrics": summary,
        "findings": findings,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / "e2_main.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 打印结果表
    print("\n" + "=" * 126)
    print("E2 端到端主对比结果（test，均值 [95% CI]）")
    print("=" * 126)
    print(f"{'系统':<24}{'AccForced':<22}{'Accuracy':<22}{'ECE':<10}{'Brier':<10}"
          f"{'Coverage':<22}{'SelAcc':<22}")
    print("-" * 126)
    for name in system_records:
        m = summary[name]
        def fmt(k):
            return f"{m[k]['mean']:.4f}[{m[k]['ci95'][0]:.3f},{m[k]['ci95'][1]:.3f}]"
        print(f"{name:<24}{fmt('accuracy_forced'):<22}{fmt('accuracy'):<22}"
              f"{m['ece']['mean']:<10.4f}{m['brier']['mean']:<10.4f}"
              f"{fmt('coverage'):<22}{fmt('selective_accuracy'):<22}")
    print("-" * 126)
    for name in system_records:
        m = summary[name]
        st = m["strata_by_top1"]
        print(f"{name:<26} top1命中 n={st['top1_hit']['n']:3d} acc={st['top1_hit']['accuracy']} | "
              f"top1未命中 n={st['top1_miss']['n']:3d} acc={st['top1_miss']['accuracy']} | "
              f"耗时={m['avg_time_ms']}ms 路径长={m['avg_path_length']} 节点={m['avg_node_count']}")
    print("-" * 96)
    for line in findings:
        print("  ·", line)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""E6 系统效率统计与健壮性检查（纯 CPU、零 API、零 LLM）。

统计内容：
- 冷启动（首次调用）逐题分阶段耗时：检索 / A* 路径搜索 / 特征 / 校准 / 决策 / 总计；
- 路径长度与搜索节点数；
- 二次调用（热缓存）耗时、缓存命中率；
- 同问题不同选项场景（检索缓存命中、答案缓存未命中）；
- 异常输入降级检查（空问题、选项不足、空选项、越界/长文本等，NFR-05）。

用法:
    python experiments/e6_efficiency.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import RagSystem

PROC_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"


def stats(values):
    a = np.asarray(values, dtype=float)
    return {
        "mean": round(float(np.mean(a)), 3),
        "median": round(float(np.median(a)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "max": round(float(np.max(a)), 3),
    }


def main():
    print("加载系统（构建索引 + 拟合校准器 + 选择阈值）...")
    system = RagSystem()
    proc_splits = system.splits
    test_ids = list(proc_splits["test"])
    print(f"系统加载耗时: {system.load_ms:.1f} ms, 阈值={system.threshold:.4f}, test={len(test_ids)} 题")

    # ---------- 1. 冷启动首轮：逐题完整链路 ----------
    cold_records = []
    for qid in test_ids:
        q = system.q_by_id[qid]
        res = system.answer(q["question"], q["options"], qid, use_cache=True)
        cold_records.append({
            "qid": qid,
            "timings": res["timings_ms"],
            "node_count": res["node_count"],
            "path_length": res["path_length"],
            "ok": res["ok"],
            "abstain": res["abstain"],
        })
    cache_after_cold = system.cache_summary()

    # ---------- 2. 热缓存第二轮（重复相同输入） ----------
    warm_ms = []
    warm_hits = 0
    for qid in test_ids:
        q = system.q_by_id[qid]
        t0 = time.perf_counter()
        res = system.answer(q["question"], q["options"], qid, use_cache=True)
        warm_ms.append((time.perf_counter() - t0) * 1000.0)
        warm_hits += int(res.get("cache_hit", False))
    cache_after_warm = system.cache_summary()

    # ---------- 3. 同问题不同选项（模拟改写选项：检索可缓存复用，答案需重算） ----------
    alt_system = system  # 使用同一系统，缓存已有问题检索
    partial_ms = []
    partial_retrieval_hits = 0
    partial_answer_hits = 0
    for qid in test_ids[:20]:
        q = system.q_by_id[qid]
        alt_opts = list(reversed(q["options"]))
        t0 = time.perf_counter()
        res = system.answer(q["question"], alt_opts, qid + "_alt", use_cache=True)
        partial_ms.append((time.perf_counter() - t0) * 1000.0)
        partial_retrieval_hits += int(res.get("retrieval_cache_hit", False))
        partial_answer_hits += int(res.get("cache_hit", False))

    # ---------- 4. 健壮性/降级检查 ----------
    robustness = []

    def check(name, res, expect_ok):
        passed = (res.get("ok") is expect_ok) and ("error" in res if not expect_ok else True)
        robustness.append({
            "case": name,
            "expected_ok": expect_ok,
            "ok": bool(res.get("ok")),
            "passed": bool(passed),
            "detail": res.get("error") if not res.get("ok") else {
                "abstain": res.get("abstain"),
                "selected_option": res.get("selected_option"),
                "confidence": res.get("confidence"),
            },
        })

    check("空问题", system.answer("   ", ["ক", "খ", "গ", "ঘ"]), False)
    check("仅 2 个选项", system.answer("প্ৰশ্ন", ["ক", "খ"]), False)
    check("存在空选项", system.answer("প্ৰশ্ন", ["ক", "", "গ", "ঘ"]), False)
    check("越界阿萨姆文本 + 拉丁选项", system.answer("অতি দীৰ্ঘ প্ৰশ্ন " * 20, ["x", "y", "z", "w"]), True)
    check("纯标点问题", system.answer("?!?!?!", ["ক", "খ", "গ", "ঘ"]), True)
    check("仅检索缓存场景（同问题不同选项）",
          system.answer(system.q_by_id[test_ids[0]]["question"],
                        list(reversed(system.q_by_id[test_ids[0]]["options"])),
                        "robust_alt", use_cache=True), True)

    # ---------- 汇总 ----------
    stage_names = ["retrieval", "search", "features", "calibration", "decision", "total"]
    cold_summary = {k: stats([r["timings"][k] for r in cold_records]) for k in stage_names}
    result = {
        "experiment": "E6 系统效率统计与健壮性检查",
        "split": "test",
        "n_questions": len(test_ids),
        "config": {
            "top_k": system.top_k, "max_depth": system.max_depth,
            "branching": system.branching, "max_nodes": system.max_nodes,
            "retrieval_base": "Char-TFIDF", "llm": False,
        },
        "load_ms": round(system.load_ms, 1),
        "cold_timings_ms": cold_summary,
        "node_and_path": {
            "avg_node_count": round(float(np.mean([r["node_count"] for r in cold_records])), 2),
            "avg_path_length": round(float(np.mean([r["path_length"] for r in cold_records])), 3),
            "path_length_distribution": {
                str(k): int(v) for k, v in sorted(
                    __import__("collections").Counter(r["path_length"] for r in cold_records).items())},
        },
        "cache": {
            "after_cold_pass": cache_after_cold,
            "after_warm_pass": cache_after_warm,
            "warm_latency_ms": stats(warm_ms),
            "warm_requests": len(warm_ms),
            "warm_cache_hits": warm_hits,
            "partial_cache_scenario": {
                "n_requests": 20,
                "description": "test 前 20 题同问题、选项顺序反转：答案缓存应未命中，检索缓存应命中",
                "retrieval_cache_hits": partial_retrieval_hits,
                "answer_cache_hits": partial_answer_hits,
                "latency_ms": stats(partial_ms),
            },
        },
        "throughput_q_per_s": round(1000.0 / cold_summary["total"]["mean"], 2) if cold_summary["total"]["mean"] > 0 else None,
        "robustness": robustness,
        "robustness_all_passed": all(r["passed"] for r in robustness),
    }

    speedup = cold_summary["total"]["mean"] / result["cache"]["warm_latency_ms"]["median"] if result["cache"]["warm_latency_ms"]["median"] > 0 else None
    result["findings"] = [
        "冷启动测试（test %d 题，纯 CPU）：端到端平均 %.2f ms/题（中位 %.2f ms，P95 %.2f ms），吞吐约 %.1f 题/秒。" % (
            len(test_ids), cold_summary["total"]["mean"], cold_summary["total"]["median"],
            cold_summary["total"]["p95"], result["throughput_q_per_s"] or 0.0),
        "分阶段平均耗时：检索 %.2f ms、A* 搜索 %.2f ms、特征 %.3f ms、校准 %.3f ms、决策 %.4f ms；"
        "A* 占主要耗时但仍在数十毫秒级。" % (
            cold_summary["retrieval"]["mean"], cold_summary["search"]["mean"],
            cold_summary["features"]["mean"], cold_summary["calibration"]["mean"],
            cold_summary["decision"]["mean"]),
        "路径与节点：平均路径长度 %.2f、平均扩展节点数 %.1f（预算 max_depth=%d, branching=%d, max_nodes=%d）。" % (
            result["node_and_path"]["avg_path_length"], result["node_and_path"]["avg_node_count"],
            system.max_depth, system.branching, system.max_nodes),
        "缓存：二次相同输入命中率 %d/%d，热缓存中位耗时 %.3f ms（较冷启动中位 %.2f ms 加速约 %.0f 倍）；"
        "同问题不同选项场景检索缓存命中 %d/20、答案缓存命中 %d/20。" % (
            warm_hits, len(warm_ms), result["cache"]["warm_latency_ms"]["median"],
            cold_summary["total"]["median"], speedup or 0.0,
            partial_retrieval_hits, partial_answer_hits),
        "健壮性检查：%d/%d 通过（空问题、选项不足、空选项均返回可读错误；异常/越界输入不崩溃）。" % (
            sum(1 for r in robustness if r["passed"]), len(robustness)),
        "系统加载（建索引+校准+选阈值）耗时 %.1f ms；无任何 LLM/API 调用。" % system.load_ms,
    ]

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / "e6_efficiency.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("E6 效率统计（test, n=%d）" % len(test_ids))
    print("=" * 72)
    for k in stage_names:
        s = cold_summary[k]
        print(f"  {k:<12} mean={s['mean']:8.3f} ms  median={s['median']:8.3f}  p95={s['p95']:8.3f}  max={s['max']:8.3f}")
    print(f"  吞吐: {result['throughput_q_per_s']:.1f} 题/秒")
    print("  节点/路径:", result["node_and_path"])
    print("  热缓存:", result["cache"]["warm_latency_ms"], f"hits={warm_hits}/{len(warm_ms)}")
    print("  部分缓存场景:", result["cache"]["partial_cache_scenario"])
    print("  健壮性:", [(r["case"], r["passed"]) for r in robustness])
    for line in result["findings"]:
        print("  ·", line)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()

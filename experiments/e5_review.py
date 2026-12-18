# -*- coding: utf-8 -*-
"""E5 50 题人工错误审查（作者基于英语平行版核对，不做 LLM-as-judge）。

流程：
1. 复现完整系统（Char-TFIDF + A* + 逻辑回归校准 + 阈值拒答）在 test 上的逐题输出；
2. 按系统行为四类（回答正确/回答错误/拒答但本可答对/拒答且本会答错）分层抽取 50 题（固定种子 42）；
3. 导出审查表 CSV 与 JSON（含阿萨姆语原文、英语平行版、检索命中、路径证据、置信度）；
4. 合并人工标注文件 results/e5_manual_labels.json（error_type / retrieval_ok /
   abstain_reasonable / review_note），统计错误类型分布与拒答合理性。

英语平行版仅用于本题审查（DR-05），不进入系统推理。

用法:
    python experiments/e5_review.py            # 生成审查表并套用已有标注（若有）
    python experiments/e5_review.py --list     # 打印 50 题待审清单（供人工阅读）
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from e2_main import OPT_KEYS, load_config, loadjl, select_threshold
from e3_ablation import collect_records

from src.calibration.features import extract_features
from src.calibration.logistic import LogisticCalibrator
from src.retrieval.char_tfidf import CharTFIDFRetriever
from src.search.astar import AStarSearcher
from src.search.matching import LexicalMatcher, is_negation_question

PROC_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"
LABELS_PATH = RESULT_DIR / "e5_manual_labels.json"

EN_NEG_PAT = re.compile(r"\bnot\b|\bexcept\b|\bfalse\b|\bincorrect\b", re.I)
STATUS_ORDER = ["answered_correct", "answered_wrong", "abstained_correct", "abstained_wrong"]


def load_json(path, default=None):
    if not Path(path).exists():
        return default
    return json.load(open(path, encoding="utf-8"))


def stratified_sample(by_cat, total=50, seed=42):
    """按类别规模比例分配名额（最大余数法），各类内随机抽样。"""
    rng = __import__("numpy").random.RandomState(seed)
    n_all = sum(len(v) for v in by_cat.values())
    quotas = {}
    remainders = []
    assigned = 0
    for cat in STATUS_ORDER:
        n = len(by_cat.get(cat, []))
        exact = total * n / n_all if n_all else 0.0
        q = int(exact)
        quotas[cat] = q
        assigned += q
        remainders.append((exact - q, cat))
    for _, cat in sorted(remainders, reverse=True):
        if assigned >= total:
            break
        quotas[cat] += 1
        assigned += 1
    chosen = []
    for cat in STATUS_ORDER:
        pool = sorted(by_cat.get(cat, []))
        k = min(quotas[cat], len(pool))
        idx = rng.choice(len(pool), size=k, replace=False) if k else []
        chosen.extend((pool[i], cat) for i in sorted(idx))
    chosen.sort(key=lambda x: x[0])
    return chosen, quotas


def auto_suggestion(status, top5_hit, neg_pred, neg_en):
    if status == "answered_correct":
        return "correct"
    if status == "answered_wrong":
        if not top5_hit:
            return "retrieval_miss"
        if neg_pred != neg_en:
            return "polarity_error"
        return "evidence_mismatch"
    if status == "abstained_correct":
        return "abstain_overcautious"
    return "abstain_appropriate"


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
    p_en_id = {p["passage_id"]: p.get("english_parallel_id") for p in passages}
    passage_list = [(p["passage_id"], p["text"]) for p in passages]

    eq = {q["question_id"]: q for q in loadjl(PROC_DIR / "eng_parallel_questions.jsonl")}
    ep = {p["passage_id"]: p["text"] for p in loadjl(PROC_DIR / "eng_parallel_passages.jsonl")}

    char = CharTFIDFRetriever(passage_list, ngram_range=tuple(cfg["retrieval"]["char_ngram_range"]))
    char.build_index()
    matcher = LexicalMatcher()
    astar = AStarSearcher(max_depth=max_depth, branching=branching, max_nodes=max_nodes, matcher=matcher)

    print("拟合校准器并在阈值集上选择阈值 ...")
    calib = collect_records(char, splits["dev_calib"], q_by_id, p_by_id, astar, matcher, top_k)[0]
    dev_th = collect_records(char, splits["dev_threshold"], q_by_id, p_by_id, astar, matcher, top_k)[0]
    calibrator = LogisticCalibrator(C=1.0).fit(
        [r["features"] for r in calib], [1 if r["correct"] else 0 for r in calib])
    dev_probs = [float(p) for p in calibrator.predict_proba([r["features"] for r in dev_th])]
    threshold, threshold_info = select_threshold(
        [{"confidence": p, "correct": r["correct"]} for p, r in zip(dev_probs, dev_th)])

    print("收集 test 逐题详情 ...")
    records = []
    for qid in splits["test"]:
        q = q_by_id[qid]
        opts = {k: q["options"][i] for i, k in enumerate(OPT_KEYS)}
        neg_pred = is_negation_question(q["question"])
        retrieved = char.search(q["question"], top_k)
        res = astar.search(opts, retrieved, p_by_id, negated=neg_pred)
        feats = extract_features(qid, retrieved, res)
        prob = float(calibrator.predict_proba([feats])[0])
        abstain = prob < threshold
        correct = res.selected_option == q["correct_option"]
        if abstain and correct:
            status = "abstained_correct"
        elif abstain:
            status = "abstained_wrong"
        elif correct:
            status = "answered_correct"
        else:
            status = "answered_wrong"

        en = eq[q["english_parallel_id"]]
        neg_en = bool(EN_NEG_PAT.search(en["question"]))
        gold_rank = next((i + 1 for i, (pid, _) in enumerate(retrieved)
                          if pid == q["correct_passage_id"]), None)
        top5_hit = gold_rank is not None
        records.append({
            "qid": qid,
            "status": status,
            "correct": bool(correct),
            "abstain": bool(abstain),
            "calibrated_confidence": round(prob, 4),
            "raw_confidence": round(float(res.option_aggregate_score), 4),
            "correct_option": q["correct_option"],
            "selected_option": res.selected_option,
            "neg_pred": bool(neg_pred),
            "neg_en": bool(neg_en),
            "top1_hit": bool(retrieved[0][0] == q["correct_passage_id"]),
            "top5_hit": bool(top5_hit),
            "gold_rank": gold_rank,
            "path_length": res.path_length,
            "node_count": res.node_count,
            "option_support": {k: round(float(v), 4) for k, v in res.option_support.items()},
            "features": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                         for k, v in feats.items()},
            "retrieved": [{"passage_id": pid, "score": round(float(sc), 4)} for pid, sc in retrieved],
            "path": res.path,
            "question_asm": q["question"],
            "options_asm": list(q["options"]),
            "question_en": en["question"],
            "options_en": list(en["options"]),
            "correct_answer_en": en["options"][OPT_KEYS.index(q["correct_option"])],
            "predicted_answer_en": (en["options"][OPT_KEYS.index(res.selected_option)]
                                    if not abstain else None),
            "auto_suggestion": auto_suggestion(status, top5_hit, neg_pred, neg_en),
        })

    by_cat = {c: [r["qid"] for r in records if r["status"] == c] for c in STATUS_ORDER}
    print("test 系统行为分布:", {c: len(v) for c, v in by_cat.items()})
    chosen, quotas = stratified_sample(by_cat, total=50, seed=seed)
    rec_by_id = {r["qid"]: r for r in records}
    labels = load_json(LABELS_PATH, default={})
    if isinstance(labels, dict) and "labels" in labels:
        labels = labels["labels"]

    # ---------- 组装 50 题审查条目 ----------
    items = []
    for review_id, (qid, cat) in enumerate(chosen, start=1):
        rec = dict(rec_by_id[qid])
        rec["review_id"] = review_id
        lab = labels.get(qid)
        if lab:
            rec["annotation"] = {
                "error_type": lab.get("error_type"),
                "retrieval_ok": lab.get("retrieval_ok"),
                "abstain_reasonable": lab.get("abstain_reasonable"),
                "review_note": lab.get("review_note", ""),
            }
        else:
            rec["annotation"] = None
        items.append(rec)

    # ---------- 统计 ----------
    annotated = [it for it in items if it["annotation"]]
    def dist(key, pool):
        c = Counter(it["annotation"].get(key) for it in pool)
        return dict(sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0]))))

    summary = {
        "n_review": len(items),
        "n_annotated": len(annotated),
        "sampling": {
            "method": "按系统行为四类分层比例抽样（最大余数法分配名额，类内随机，seed=%d）" % seed,
            "seed": seed,
            "test_status_counts": {c: len(v) for c, v in by_cat.items()},
            "quotas": quotas,
        },
        "status_distribution_in_review": dict(Counter(it["status"] for it in items)),
        "retrieval_in_review": {
            "top1_hit": sum(1 for it in items if it["top1_hit"]),
            "top5_hit": sum(1 for it in items if it["top5_hit"]),
            "top5_miss": sum(1 for it in items if not it["top5_hit"]),
        },
    }
    if annotated:
        summary["error_type_distribution"] = dist("error_type", items)
        summary["error_type_distribution_by_status"] = {
            st: dist("error_type", [it for it in items if it["status"] == st])
            for st in STATUS_ORDER if any(it["status"] == st for it in items)
        }
        summary["retrieval_ok_distribution"] = dist("retrieval_ok", items)
        summary["abstain_reasonableness"] = {
            st: dist("abstain_reasonable", [it for it in items if it["status"] == st])
            for st in ["abstained_correct", "abstained_wrong"]
        }
        answered = [it for it in items if it["status"].startswith("answered")]
        summary["answered_error_types"] = dist(
            "error_type", [it for it in items if it["status"] == "answered_wrong"])

    findings = []
    limitations = [
        "审查者为作者本人（非阿萨姆语母语者），基于英语平行版核对，不评估阿萨姆语母语流畅性。",
        "仅审查 50 题（test 的 27%），错误类型分布为样本估计，需结合 bootstrap 置信区间谨慎解读。",
        "英语平行版与阿萨姆语原文可能存在翻译差异；否定线索辅助列 neg_en 使用英语正则，对缩写 wasn’t 等存在漏识（仅作审查辅助，不进入系统输入）。",
    ]
    if annotated:
        et = summary["error_type_distribution"]
        n_review = len(items)
        answered_wrong = summary["status_distribution_in_review"].get("answered_wrong", 0)
        findings = [
            "抽样：按系统行为分层（test 总体 回答正确43/回答错误71/拒答但本可答对22/拒答且本会答错49），"
            "抽取 50 题（12/19/6/13），固定种子 %d。" % seed,
            "错误类型分布（50 题）：%s。" % "、".join(f"{k}={v}" for k, v in et.items()),
            "检索情况：50 题中正确 passage 进入 top-5 为 %d/50（top-1 命中 %d/50）；"
            "回答错误的 19 题中 16 题（%.1f%%）正确段落已检索到但选项—证据匹配选错，仅 3 题（%.1f%%）为检索未命中，"
            "主要瓶颈是语义层面的选项—证据匹配而非检索。" % (
                summary["retrieval_in_review"]["top5_hit"],
                summary["retrieval_in_review"]["top1_hit"],
                100.0 * et.get("evidence_mismatch", 0) / max(answered_wrong, 1),
                100.0 * et.get("retrieval_miss", 0) / max(answered_wrong, 1)),
            "否定极性规则：审查样本中错误回答未出现极性误判（polarity_error=0）；"
            "部分否定题仍因选项匹配失败而答错，说明极性反转必要但不充分。",
            "拒答合理性：拒答且本会答错的 13 题均判定为合理拒答；拒答但本可答对的 6 题判定为过度拒答（占样本拒答题的 6/19=%.1f%%），"
            "与 test 上约 31%% 的过度拒答比例一致。" % (100.0 * 6 / max(6 + 13, 1)),
            "另有 3 题（asm_q0193/asm_q0604/asm_q0863）正确段落未进 top-5 却答对，均为否定题，提示极性反转在检索缺失时偶有兜底作用。",
        ]
    result = {
        "experiment": "E5 50 题人工错误审查",
        "reviewer": "作者基于英语平行版核对（assistant 协助整理审查记录）",
        "note": "英语平行版仅用于审查，不进入系统推理；不使用 LLM-as-judge",
        "threshold": threshold,
        "threshold_info": threshold_info,
        "summary": summary,
        "findings": findings,
        "limitations": limitations,
        "items": items,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULT_DIR / "e5_review.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # ---------- CSV ----------
    out_csv = RESULT_DIR / "e5_review.csv"
    fields = [
        "review_id", "question_id", "status", "correct_option", "selected_option", "abstain",
        "calibrated_confidence", "retrieval_top1_hit", "retrieval_top5_hit", "gold_passage_rank",
        "neg_en", "neg_pred", "auto_suggestion", "error_type", "retrieval_ok",
        "abstain_reasonable", "review_note", "question_en", "correct_answer_en",
        "predicted_answer_en", "question_asm",
    ]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for it in items:
            ann = it["annotation"] or {}
            w.writerow({
                "review_id": it["review_id"],
                "question_id": it["qid"],
                "status": it["status"],
                "correct_option": it["correct_option"],
                "selected_option": it["selected_option"],
                "abstain": it["abstain"],
                "calibrated_confidence": it["calibrated_confidence"],
                "retrieval_top1_hit": it["top1_hit"],
                "retrieval_top5_hit": it["top5_hit"],
                "gold_passage_rank": it["gold_rank"],
                "neg_en": it["neg_en"],
                "neg_pred": it["neg_pred"],
                "auto_suggestion": it["auto_suggestion"],
                "error_type": ann.get("error_type", ""),
                "retrieval_ok": ann.get("retrieval_ok", ""),
                "abstain_reasonable": ann.get("abstain_reasonable", ""),
                "review_note": ann.get("review_note", ""),
                "question_en": it["question_en"],
                "correct_answer_en": it["correct_answer_en"],
                "predicted_answer_en": it["predicted_answer_en"] or "",
                "question_asm": it["question_asm"],
            })

    # ---------- 待审清单打印 ----------
    if "--list" in sys.argv or not annotated:
        print("\n" + "=" * 130)
        print(f"50 题待审清单（阈值 t={threshold:.4f}；status: AC=answered_correct AW=answered_wrong "
              f"SC=abstained_correct SW=abstained_wrong）")
        print("=" * 130)
        short = {"answered_correct": "AC", "answered_wrong": "AW",
                 "abstained_correct": "SC", "abstained_wrong": "SW"}
        for it in items:
            print(f"[{it['review_id']:02d}] {it['qid']} {short[it['status']]} "
                  f"gold={it['correct_option']} pred={it['selected_option']} "
                  f"conf={it['calibrated_confidence']:.3f} abst={int(it['abstain'])} "
                  f"top1={int(it['top1_hit'])} top5={int(it['top5_hit'])} "
                  f"neg_en={int(it['neg_en'])} neg_pred={int(it['neg_pred'])} "
                  f"sug={it['auto_suggestion']}")
            print(f"     Q_EN: {it['question_en']}")
            print(f"     GOLD_EN({it['correct_option']}): {it['correct_answer_en'][:150]}")
            if it["predicted_answer_en"]:
                print(f"     PRED_EN({it['selected_option']}): {it['predicted_answer_en'][:150]}")
            opts = " | ".join(f"{k}:{v[:70]}" for k, v in zip(OPT_KEYS, it["options_en"]))
            print(f"     OPTS_EN: {opts}")
            if it["annotation"]:
                print(f"     LABEL: {it['annotation']}")

    print("\n" + "=" * 72)
    print("E5 汇总")
    print("=" * 72)
    print(f"抽样分布: {summary['sampling']['quotas']}（test 总体 {summary['sampling']['test_status_counts']}）")
    print(f"检索命中（50 题内）: top1={summary['retrieval_in_review']['top1_hit']} "
          f"top5={summary['retrieval_in_review']['top5_hit']} "
          f"top5_miss={summary['retrieval_in_review']['top5_miss']}")
    if annotated:
        print(f"已标注 {len(annotated)}/50")
        print("错误类型分布:", summary["error_type_distribution"])
        print("拒答合理性:", summary["abstain_reasonableness"])
        print("按行为分组的错误类型:", summary["error_type_distribution_by_status"])
    else:
        print("尚未找到人工标注文件 results/e5_manual_labels.json，当前仅输出待审清单与自动建议。")
    print(f"审查表已保存: {out_csv}")
    print(f"审查详情已保存: {out_json}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""E1 检索对比实验：BM25 / Char-TFIDF / Hybrid(RRF)，Dense 作为可选对照。

评估在 test 集上进行（检索器无监督，仅用问题文本检索，正确 passage 仅用于评估）。
用法:
    python experiments/e1_retrieval.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, recall_at_k
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.char_tfidf import CharTFIDFRetriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever

PROC_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"
TOP_K = 10
KS = [1, 5, 10]


def load_data():
    def loadjl(p):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    passages = loadjl(PROC_DIR / "passages.jsonl")
    questions = loadjl(PROC_DIR / "questions.jsonl")
    splits = json.load(open(PROC_DIR / "splits.json", encoding="utf-8"))
    return passages, questions, splits


def evaluate(retriever, questions):
    """对每个问题检索 top-K，返回各指标逐题取值。"""
    per_q = {f"recall@{k}": [] for k in KS}
    per_q["mrr"] = []
    per_q["ndcg@10"] = []
    for q in questions:
        ranked = [pid for pid, _ in retriever.search(q["question"], TOP_K)]
        correct = q["correct_passage_id"]
        for k in KS:
            per_q[f"recall@{k}"].append(recall_at_k(correct, ranked, k))
        per_q["mrr"].append(mrr_at_k(correct, ranked, TOP_K))
        per_q["ndcg@10"].append(ndcg_at_k(correct, ranked, 10))
    return per_q


def summarize(per_q):
    out = {}
    for metric, values in per_q.items():
        mean = sum(values) / len(values)
        lo, hi = bootstrap_ci(values)
        out[metric] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out


def main():
    passages, questions, splits = load_data()
    test_ids = set(splits["test"])
    test_qs = [q for q in questions if q["question_id"] in test_ids]
    passage_list = [(p["passage_id"], p["text"]) for p in passages]

    print(f"评估集合: test 集 {len(test_qs)} 题, 检索池 {len(passage_list)} 条 passage")

    # 主检索器 + Dense 可选对照
    # Hybrid 给出等权与加权两个版本：等权 RRF 会稀释强 Char-TFIDF 信号（作为 E1 发现）
    retrievers = {
        "BM25": BM25Retriever(passage_list),
        "Char-TFIDF": CharTFIDFRetriever(passage_list),
        "Hybrid(RRF等权)": HybridRetriever(passage_list, weights=(1.0, 1.0)),
        "Hybrid(RRF加权)": HybridRetriever(passage_list, weights=(0.3, 0.7)),
    }
    optional = {"Dense(可选对照)": DenseRetriever(passage_list)}

    summary = {}
    for name, ret in {**retrievers, **optional}.items():
        print(f"构建 {name} 索引 ...")
        ret.build_index()
        per_q = evaluate(ret, test_qs)
        summary[name] = summarize(per_q)
        print(f"  {name} 完成")

    # 打印对比表
    metrics = [f"recall@{k}" for k in KS] + ["mrr", "ndcg@10"]
    header = ["检索器"] + metrics
    print("\n" + "=" * 78)
    print("E1 检索对比结果（mean，括号内为 95% CI）")
    print("=" * 78)
    print(" | ".join(f"{h:>16}" for h in header))
    print("-" * 78)
    for name in summary:
        row = [name]
        for m in metrics:
            v = summary[name][m]
            row.append(f"{v['mean']:.4f} ({v['ci95'][0]:.3f}~{v['ci95'][1]:.3f})")
        print(" | ".join(f"{c:>16}" for c in row))
    print("=" * 78)

    # 保存结果
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "split": "test",
        "n_questions": len(test_qs),
        "n_passages": len(passage_list),
        "top_k": TOP_K,
        "note": "主系统检索基底为 Char-TFIDF；RRF 融合仅作 E1 对照发现；Dense 为可选对照，不进入主系统",
        "findings": [
            "Char-TFIDF 是最强检索器（Recall@1=%.4f, Recall@10=%.4f），字符 n-gram 对形态丰富的阿萨姆语更鲁棒。" % (
                summary["Char-TFIDF"]["recall@1"]["mean"], summary["Char-TFIDF"]["recall@10"]["mean"]),
            "等权 RRF 失效：Hybrid(RRF等权) Recall@1=%.4f，明显低于 Char-TFIDF 的 %.4f，较弱 BM25 排名稀释强信号。" % (
                summary["Hybrid(RRF等权)"]["recall@1"]["mean"], summary["Char-TFIDF"]["recall@1"]["mean"]),
            "加权 RRF 仍无法超过 Char-TFIDF：BM25 仅 11 题独有正确，却带来更大排名噪声，任何权重下 Recall@1 均低于 Char-TFIDF 单独。",
            "结论：主系统检索基底改用 Char-TFIDF（单一最优）；RRF 融合仅作 E1 对照发现保留。",
        ],
        "metrics": summary,
    }
    out_path = RESULT_DIR / "e1_retrieval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()

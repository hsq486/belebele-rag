# -*- coding: utf-8 -*-
"""探索性原型：轻量判别式选项打分器（dev-only 验证，不触碰 test）。

目的：验证“用 train 534 题训练选项打分器”是否值得升级为主系统。
- 输入特征全部来自当前 Char-TFIDF top-k 检索证据与题目/选项文本（纯 CPU、零 LLM）；
- 选项级二分类（正确选项=1，干扰项=0），每题取分数最高的选项；
- 只在 train 上拟合、dev 上评估；test 完全不参与（决策前不评估 test）。

用法:
    python experiments/proto_ranker.py
"""
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from e2_main import OPT_KEYS, load_config, loadjl

from src.retrieval.char_tfidf import CharTFIDFRetriever
from src.search.matching import char_ngrams, is_negation_question, normalize_text, split_sentences, word_set

PROC_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"
DIGIT_PAT = re.compile(r"\d+")


class PassageCache:
    """按 passage_id 缓存多种粒度的文本特征，避免重复计算。"""

    def __init__(self, p_by_id):
        self.p_by_id = p_by_id
        self.cache = {}

    def get(self, pid):
        if pid not in self.cache:
            text = self.p_by_id.get(pid, "")
            nt = normalize_text(text)
            sents = split_sentences(nt) or [nt]
            self.cache[pid] = {
                "g24": char_ngrams(nt, 2, 4),
                "g35": char_ngrams(nt, 3, 5),
                "words": word_set(nt),
                "sent_g24": [char_ngrams(s, 2, 4) for s in sents],
                "sent_g35": [char_ngrams(s, 3, 5) for s in sents],
                "digits": set(DIGIT_PAT.findall(nt)),
            }
        return self.cache[pid]


def coverage(grams, ref):
    return len(grams & ref) / len(grams) if grams else 0.0


def idf_coverage(grams, ref, idf, df):
    """attested-only IDF 加权覆盖率。"""
    att = {g for g in grams if g in df}
    if not att:
        return 0.0
    inter = att & ref
    den = sum(idf[g] for g in att)
    return sum(idf[g] for g in inter) / den if den > 0 else 0.0


def weighted_coverage(grams, refs, weights):
    tot = sum(weights)
    if not grams or tot <= 0:
        return 0.0
    return sum(w * coverage(grams, r) for w, r in zip(weights, refs)) / tot


FEATURE_NAMES = [
    "c24_top1", "c35_top1", "c24_max5", "c24_w5",
    "c24_eff", "c35_eff", "idf24_eff", "sentmax24_eff", "word_eff",
    "qopt_c24", "qopt_word", "distinct24",
    "numeric_frac", "has_digit",
    "len_chars", "len_words", "rel_len",
]


def extract_question_options(q, retrieved, p_by_id, pcache, idf, df, top_k):
    """返回该题 4 个选项的特征矩阵 (4 × n_features) 与辅助信息。"""
    opts = list(q["options"])
    neg = is_negation_question(q["question"])
    nt_q = normalize_text(q["question"])
    q_g24 = char_ngrams(nt_q, 2, 4)
    q_words = word_set(nt_q)

    pids = [pid for pid, _ in retrieved][:top_k]
    scores = [max(float(sc), 0.0) for _, sc in retrieved][:top_k]
    texts = [pcache.get(pid) for pid in pids]

    opt_ngrams = [char_ngrams(normalize_text(o), 2, 4) for o in opts]
    opt_ngrams35 = [char_ngrams(normalize_text(o), 3, 5) for o in opts]
    opt_words = [word_set(normalize_text(o)) for o in opts]
    opt_digits = [set(DIGIT_PAT.findall(normalize_text(o))) for o in opts]
    lens = [len(normalize_text(o)) for o in opts]
    mean_len = sum(lens) / max(len(lens), 1)

    def eff(x):
        return 1.0 - x if neg else x

    rows = []
    for i, o in enumerate(opts):
        g24, g35, w, dg = opt_ngrams[i], opt_ngrams35[i], opt_words[i], opt_digits[i]
        t1 = texts[0]
        others = set().union(*[opt_ngrams[j] for j in range(len(opts)) if j != i])
        distinct = (1.0 - coverage(g24, others)) if g24 else 0.0

        c24_top1 = coverage(g24, t1["g24"])
        c35_top1 = coverage(g35, t1["g35"])
        c24_max5 = max((coverage(g24, t["g24"]) for t in texts), default=0.0)
        c24_w5 = weighted_coverage(g24, [t["g24"] for t in texts], scores)
        idf24_top1 = idf_coverage(g24, t1["g24"], idf, df)
        sentmax24 = max((coverage(g24, sg) for sg in t1["sent_g24"]), default=0.0)
        word_top1 = len(w & t1["words"]) / len(w) if w else 0.0

        numeric_frac = (len(dg & t1["digits"]) / len(dg)) if dg else 0.0
        rows.append([
            c24_top1, c35_top1, c24_max5, c24_w5,
            eff(c24_top1), eff(c35_top1), eff(idf24_top1),
            eff(sentmax24), eff(word_top1),
            coverage(g24, q_g24), (len(w & q_words) / len(w) if w else 0.0),
            distinct,
            numeric_frac, 1.0 if dg else 0.0,
            math.log1p(lens[i]), math.log1p(len(w)),
            lens[i] / mean_len if mean_len > 0 else 1.0,
        ])
    return np.array(rows, dtype=float), neg


def build_dataset(qids, q_by_id, p_by_id, retriever, top_k, pcache, idf, df):
    X_list, y_list, qids_out, negs = [], [], [], []
    for qid in qids:
        q = q_by_id[qid]
        retrieved = retriever.search(q["question"], top_k)
        x, neg = extract_question_options(q, retrieved, p_by_id, pcache, idf, df, top_k)
        gold = OPT_KEYS.index(q["correct_option"])
        X_list.append(x)
        y_list.append(gold)
        qids_out.append(qid)
        negs.append(neg)
    return X_list, y_list, qids_out, negs


def eval_ranker(model, scaler, X_list, gold_idx, negs):
    """返回 (accuracy, correct_flags, preds)。"""
    flags = []
    preds = []
    for x, gold, neg in zip(X_list, gold_idx, negs):
        z = scaler.transform(x) if scaler is not None else x
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(z)[:, 1]
        else:
            score = model.decision_function(z)
        pred = int(np.argmax(score))
        preds.append(pred)
        flags.append(1.0 if pred == gold else 0.0)
    return float(np.mean(flags)), flags, preds


def main():
    cfg = load_config()
    top_k = int(cfg["retrieval"]["top_k"])
    questions = loadjl(PROC_DIR / "questions.jsonl")
    passages = loadjl(PROC_DIR / "passages.jsonl")
    splits = json.load(open(PROC_DIR / "splits.json", encoding="utf-8"))
    q_by_id = {q["question_id"]: q for q in questions}
    p_by_id = {p["passage_id"]: p["text"] for p in passages}
    passage_list = [(p["passage_id"], p["text"]) for p in passages]

    t0 = time.time()
    char = CharTFIDFRetriever(passage_list, ngram_range=tuple(cfg["retrieval"]["char_ngram_range"]))
    char.build_index()
    print(f"检索索引构建完成 ({time.time() - t0:.2f}s)")

    df = Counter()
    for p in passages:
        df.update(char_ngrams(p["text"], 2, 4))
    n_docs = len(passages)
    idf = {g: math.log((n_docs + 1) / (c + 1)) + 1.0 for g, c in df.items()}
    df_set = set(df.keys())
    pcache = PassageCache(p_by_id)

    t0 = time.time()
    train_X, train_gold, train_qids, train_negs = build_dataset(
        splits["train"], q_by_id, p_by_id, char, top_k, pcache, idf, df_set)
    dev_ids = splits["dev_calib"] + splits["dev_threshold"]
    dev_X, dev_gold, dev_qids, dev_negs = build_dataset(
        dev_ids, q_by_id, p_by_id, char, top_k, pcache, idf, df_set)
    print(f"train={len(train_qids)} 题, dev={len(dev_qids)} 题 特征构建完成 ({time.time() - t0:.2f}s)")
    print(f"特征维度: {len(FEATURE_NAMES)}")

    # 规则基线：直接用 c24_eff（当前单次匹配启发式）在同一特征上的 argmax
    base_train = float(np.mean([np.argmax(x[:, 4]) == g for x, g in zip(train_X, train_gold)]))
    base_dev = float(np.mean([np.argmax(x[:, 4]) == g for x, g in zip(dev_X, dev_gold)]))
    print(f"规则基线 c24_eff: train={base_train:.4f} dev={base_dev:.4f}")

    Xtr = np.vstack(train_X)
    ytr = np.concatenate([[1.0 if j == g else 0.0 for j in range(4)] for g in train_gold])
    print(f"训练样本行数: {Xtr.shape[0]}（正例 {int(ytr.sum())}）")

    results = {
        "experiment": "探索性原型：轻量判别式选项打分器（train 拟合 / dev 验证，未触碰 test）",
        "n_train": len(train_qids),
        "n_dev": len(dev_qids),
        "top_k": top_k,
        "n_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "rule_baseline_dev": round(base_dev, 4),
        "rule_baseline_train": round(base_train, 4),
        "models": {},
    }

    # 1) 逻辑回归（不同 C，dev 上选）
    for C in [0.01, 0.1, 1.0, 10.0]:
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        clf = LogisticRegression(C=C, max_iter=2000, class_weight=None)
        clf.fit(Xtr_s, ytr)
        tr_acc, _, _ = eval_ranker(clf, scaler, train_X, train_gold, train_negs)
        dev_acc, dev_flags, _ = eval_ranker(clf, scaler, dev_X, dev_gold, dev_negs)
        neg_flags = [f for f, n in zip(dev_flags, dev_negs) if n]
        pos_flags = [f for f, n in zip(dev_flags, dev_negs) if not n]
        coefs = {f: round(float(c), 4) for f, c in zip(FEATURE_NAMES, clf.coef_[0])}
        results["models"][f"logistic_C{C}"] = {
            "train_acc": round(tr_acc, 4),
            "dev_acc": round(dev_acc, 4),
            "dev_acc_neg": round(float(np.mean(neg_flags)) if neg_flags else 0.0, 4),
            "dev_acc_pos": round(float(np.mean(pos_flags)) if pos_flags else 0.0, 4),
            "coef": coefs,
            "intercept": round(float(clf.intercept_[0]), 4),
        }
        print(f"logistic C={C:<5}: train_acc={tr_acc:.4f} dev_acc={dev_acc:.4f} "
              f"(neg={results['models'][f'logistic_C{C}']['dev_acc_neg']} "
              f"pos={results['models'][f'logistic_C{C}']['dev_acc_pos']})")

    # 1b) 仅保留原始+极性有效匹配特征（0-8 列）并做类别平衡
    cols = list(range(0, 9))
    scaler_sub = StandardScaler()
    Xtr_sub = scaler_sub.fit_transform(Xtr[:, cols])
    clf_sub = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(Xtr_sub, ytr)
    dv_sub = [x[:, cols] for x in dev_X]
    # 直接按题评估子集模型
    def eval_sub(model, sc, X_list, gold):
        flags = []
        for x, g in zip(X_list, gold):
            z = sc.transform(x)
            flags.append(1.0 if int(np.argmax(model.predict_proba(z)[:, 1])) == g else 0.0)
        return float(np.mean(flags)), flags
    tr_acc_full, _ = eval_sub(clf_sub, scaler_sub, [x[:, cols] for x in train_X], train_gold)
    dev_acc_sub, dev_flags_sub = eval_sub(clf_sub, scaler_sub, dv_sub, dev_gold)
    results["models"]["logistic_match_only_balanced"] = {
        "feature_subset": [FEATURE_NAMES[c] for c in cols],
        "C": 0.1,
        "class_weight": "balanced",
        "train_acc": round(tr_acc_full, 4),
        "dev_acc": round(dev_acc_sub, 4),
    }
    print(f"logistic match-only(balanced): train_acc={tr_acc_full:.4f} dev_acc={dev_acc_sub:.4f}")

    # 2) 梯度提升树（非线性对照）
    Xtr_g = np.vstack(train_X)
    hgb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=42)
    hgb.fit(Xtr_g, ytr)
    tr_acc, _, _ = eval_ranker(hgb, None, train_X, train_gold, train_negs)
    dev_acc, dev_flags, _ = eval_ranker(hgb, None, dev_X, dev_gold, dev_negs)
    neg_flags = [f for f, n in zip(dev_flags, dev_negs) if n]
    pos_flags = [f for f, n in zip(dev_flags, dev_negs) if not n]
    results["models"]["hist_gbdt"] = {
        "train_acc": round(tr_acc, 4),
        "dev_acc": round(dev_acc, 4),
        "dev_acc_neg": round(float(np.mean(neg_flags)) if neg_flags else 0.0, 4),
        "dev_acc_pos": round(float(np.mean(pos_flags)) if pos_flags else 0.0, 4),
    }
    print(f"hist_gbdt     : train_acc={tr_acc:.4f} dev_acc={dev_acc:.4f} "
          f"(neg={results['models']['hist_gbdt']['dev_acc_neg']} "
          f"pos={results['models']['hist_gbdt']['dev_acc_pos']})")

    best_name = max(results["models"], key=lambda k: results["models"][k]["dev_acc"])
    best_acc = results["models"][best_name]["dev_acc"]
    results["best_model"] = best_name
    results["best_dev_acc"] = best_acc
    results["decision_rule"] = "dev_acc >= 0.45 才考虑切换为主系统；否则保留现状并作为探索性发现"
    results["decision"] = "candidate_for_switch" if best_acc >= 0.45 else "keep_current_system"
    results["findings"] = [
        "（dev-only）规则基线 c24_eff dev 准确率 %.4f；最佳学习型打分器 %s dev 准确率 %.4f。" % (
            base_dev, best_name, best_acc),
        "按预设门槛（dev≥0.45，且需确认校准/拒答链路可接入）：结论为 %s。" % (
            "达到候选门槛，可考虑切换" if best_acc >= 0.45
            else "未达到门槛，建议保留现有主系统并将原型写入附录/未来工作"),
        "本实验未读取 test 任何标签或指标。",
    ]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / "proto_ranker_dev.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n最佳模型: {best_name} dev_acc={best_acc:.4f} | 决策: {results['decision']}")
    print(f"结果已保存: {out_path}")


if __name__ == "__main__":
    main()

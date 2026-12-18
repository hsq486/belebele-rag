# -*- coding: utf-8 -*-
"""端到端数据准备：加载 → 校验 → 去重 → 划分 → 统计（FR-01/FR-02，E0 数据统计）。

用法:
    python scripts/prepare_data.py
"""
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.load import build_records, load_raw, validate
from src.data.split import split_by_passage, split_dev

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
SEED = 42


def save_jsonl(records, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            d = asdict(r) if hasattr(r, "__dataclass_fields__") else r
            f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def len_stats(values):
    return {"min": min(values), "mean": round(sum(values) / len(values), 1), "max": max(values)}


def passage_overlap(splits, questions):
    """检查各集合之间正确 passage 是否有交集（应为 0）。"""
    pid_by_qid = {q.question_id: q.correct_passage_id for q in questions}
    names = list(splits.keys())
    overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = {pid_by_qid[qid] for qid in splits[names[i]]}
            b = {pid_by_qid[qid] for qid in splits[names[j]]}
            overlaps[f"{names[i]} vs {names[j]}"] = len(a & b)
    return overlaps


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    asm_raw = load_raw(RAW_DIR / "belebele_asm_Beng.jsonl")
    eng_raw = load_raw(RAW_DIR / "belebele_eng_Latn.jsonl")

    # 1. 校验字段完整性
    err_asm = validate(asm_raw, "asm_Beng")
    err_eng = validate(eng_raw, "eng_Latn")

    # 2. 平行对齐校验（唯一键为 (link, question_number)）
    asm_keys = {(r["link"], int(r["question_number"])) for r in asm_raw}
    eng_keys = {(r["link"], int(r["question_number"])) for r in eng_raw}

    # 3. 构建记录
    asm_q, asm_p, eng_q, eng_p = build_records(asm_raw, eng_raw)

    # 4. 保存记录
    save_jsonl(asm_q, PROC_DIR / "questions.jsonl")
    save_jsonl(asm_p, PROC_DIR / "passages.jsonl")
    save_jsonl(eng_q, PROC_DIR / "eng_parallel_questions.jsonl")
    save_jsonl(eng_p, PROC_DIR / "eng_parallel_passages.jsonl")

    # 5. 划分（按 passage 分组，防泄漏）
    splits, _ = split_by_passage(asm_q, ratios=(0.6, 0.2, 0.2), seed=SEED)
    calib, threshold = split_dev(asm_q, splits["dev"], calib_target=100, seed=SEED)
    final_splits = {
        "train": splits["train"],
        "dev_calib": calib,
        "dev_threshold": threshold,
        "test": splits["test"],
    }
    save_json(final_splits, PROC_DIR / "splits.json")

    # 6. 统计
    q_per_passage = list(Counter(q.correct_passage_id for q in asm_q).values())
    stats = {
        "seed": SEED,
        "n_questions_asm": len(asm_q),
        "n_passages_asm": len(asm_p),
        "n_questions_eng": len(eng_q),
        "n_passages_eng": len(eng_p),
        "correct_option_dist": dict(Counter(q.correct_option for q in asm_q)),
        "split_sizes": {k: len(v) for k, v in final_splits.items()},
        "passage_overlap": passage_overlap(final_splits, asm_q),
        "passage_len_chars": len_stats([len(p.text) for p in asm_p]),
        "question_len_chars": len_stats([len(q.question) for q in asm_q]),
        "questions_per_passage": len_stats(q_per_passage),
        "parallel_mapping_complete": all(q.english_parallel_id for q in asm_q),
    }
    save_json(stats, PROC_DIR / "data_stats.json")

    # 7. 打印报告
    print("=" * 60)
    print("数据准备完成 —— 统计报告")
    print("=" * 60)
    print(f"字段校验错误: asm={len(err_asm)}, eng={len(err_eng)}")
    if err_asm or err_eng:
        print("  (校验错误样例)", (err_asm or err_eng)[:5])
    print(f"平行对齐: (link, question_number) 交集 {len(asm_keys & eng_keys)} / {len(asm_keys)}")
    print(f"问题数: asm={len(asm_q)}, eng={len(eng_q)}")
    print(f"唯一 passage: asm={len(asm_p)}, eng={len(eng_p)}")
    print(f"正确选项分布: {stats['correct_option_dist']}")
    print(f"划分大小(题): {stats['split_sizes']}")
    print(f"passage 重叠检查: {stats['passage_overlap']}")
    print(f"passage 长度(字符): {stats['passage_len_chars']}")
    print(f"问题长度(字符): {stats['question_len_chars']}")
    print(f"每 passage 平均题数: {stats['questions_per_passage']}")
    print(f"平行映射完整: {stats['parallel_mapping_complete']}")
    print("=" * 60)
    print("输出文件:")
    for name in ["questions.jsonl", "passages.jsonl",
                 "eng_parallel_questions.jsonl", "eng_parallel_passages.jsonl",
                 "splits.json", "data_stats.json"]:
        print(f"  - {PROC_DIR / name}")


if __name__ == "__main__":
    main()

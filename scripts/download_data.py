# -*- coding: utf-8 -*-
"""下载 Belebele 数据集的阿萨姆语(asm_Beng)与英语(eng_Latn)平行子集。

保存为原始 JSONL 到 data/raw，并输出基础统计。

用法:
    python scripts/download_data.py
"""
import json
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DATASET_NAME = "facebook/belebele"
LANGS = ["asm_Beng", "eng_Latn"]


def load_lang(lang: str):
    """Belebele 按语言拆分为 config，直接加载指定语言子集（每语言约 900 题）。"""
    ds = load_dataset(DATASET_NAME, lang)
    if hasattr(ds, "keys"):  # DatasetDict：取唯一 split
        split = list(ds.keys())[0]
        ds = ds[split]
    return ds


def save_jsonl(records, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            # default=str 兼容 datetime 等非 JSON 原生类型
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return len(records)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stats = {}
    for lang in LANGS:
        ds = load_lang(lang)
        records = [dict(x) for x in ds]
        path = RAW_DIR / f"belebele_{lang}.jsonl"
        n = save_jsonl(records, path)
        unique_passages = len({r.get("flores_passage", "") for r in records})
        stats[lang] = {
            "examples": n,
            "unique_passages": unique_passages,
            "file": str(path),
        }
        print(f"[{lang}] {n} 题, {unique_passages} 条唯一 passage -> {path}")

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""数据加载、校验、去重与记录构建（FR-01）。

Belebele 中阿萨姆语(asm_Beng)与英语(eng_Latn)通过 (link, question_number) 对齐
（900 题完全一致），二者为平行版本，用于跨语言平行映射。

字段说明：
- link              来源 passage 的 URL，用于标识 passage（488 个唯一）
- question_number   passage 内题号（1~2），不是全局唯一 ID
- flores_passage    该题对应的正确 passage 文本
- correct_answer_num 正确选项编号 "1"~"4"（字符串）
"""
import json
from pathlib import Path
from typing import List, Tuple

from .schema import PassageRecord, QuestionRecord

REQUIRED_FIELDS = [
    "link", "question_number", "flores_passage", "question",
    "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4",
    "correct_answer_num", "dialect",
]
OPTION_KEYS = ["mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"]
NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}
LANG_PREFIX = {"asm_Beng": "asm", "eng_Latn": "eng"}


def load_raw(path: Path) -> List[dict]:
    """读取原始 JSONL，每行一条记录。"""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate(records: List[dict], lang: str) -> List[Tuple]:
    """校验字段完整性，返回错误列表（空列表表示通过）。"""
    errors = []
    for r in records:
        qn = r.get("question_number")
        for field in REQUIRED_FIELDS:
            if field not in r or r[field] in (None, ""):
                errors.append((qn, field, "缺失或为空"))
        if str(r.get("correct_answer_num")) not in NUM_TO_LETTER:
            errors.append((qn, "correct_answer_num", r.get("correct_answer_num")))
        if r.get("dialect") != lang:
            errors.append((qn, "dialect", r.get("dialect")))
        non_empty = [r.get(k) for k in OPTION_KEYS if r.get(k) not in (None, "")]
        if len(non_empty) != 4:
            errors.append((qn, "options", "非 4 个非空选项"))
    return errors


def _build_records_for_lang(records: List[dict], lang: str):
    """对单语言构建去重 passage 与问题记录。

    按 (link, question_number) 排序，保证与平行语言索引对齐；
    passage 按 flores_passage 文本去重，passage_id 按首次出现顺序分配。

    返回 (questions, passages, text2pid, pid2link)。
    """
    prefix = LANG_PREFIX[lang]
    records = sorted(records, key=lambda r: (r["link"], int(r["question_number"])))

    text2pid = {}
    pid2link = {}
    passages = []
    for r in records:
        text = r["flores_passage"]
        if text not in text2pid:
            pid = f"{prefix}_p{len(text2pid) + 1:04d}"
            text2pid[text] = pid
            pid2link[pid] = r["link"]
            passages.append(PassageRecord(
                passage_id=pid, lang=lang, text=text, english_parallel_id="",
            ))

    questions = []
    for i, r in enumerate(records):
        questions.append(QuestionRecord(
            question_id=f"{prefix}_q{i + 1:04d}",
            lang=lang,
            question=r["question"],
            options=[r["mc_answer1"], r["mc_answer2"], r["mc_answer3"], r["mc_answer4"]],
            correct_option=NUM_TO_LETTER[str(r["correct_answer_num"])],
            correct_passage_id=text2pid[r["flores_passage"]],
            english_parallel_id="",
        ))
    return questions, passages, text2pid, pid2link


def build_records(asm_raw: List[dict], eng_raw: List[dict]):
    """构建阿萨姆语与英语平行记录，并完成跨语言平行映射。

    返回 (asm_questions, asm_passages, eng_questions, eng_passages)。
    """
    asm_q, asm_p, _, asm_pid2link = _build_records_for_lang(asm_raw, "asm_Beng")
    eng_q, eng_p, _, eng_pid2link = _build_records_for_lang(eng_raw, "eng_Latn")

    if len(asm_q) != len(eng_q):
        raise ValueError(f"平行题数不一致: asm={len(asm_q)}, eng={len(eng_q)}")

    # 问题级平行映射：按 (link, question_number) 排序后索引对齐
    for aq, eq in zip(asm_q, eng_q):
        aq.english_parallel_id = eq.question_id
        eq.english_parallel_id = aq.question_id

    # passage 级平行映射：通过 link 找到平行语言的 passage_id
    eng_link2pid = {link: pid for pid, link in eng_pid2link.items()}
    asm_link2pid = {link: pid for pid, link in asm_pid2link.items()}
    for p in asm_p:
        p.english_parallel_id = eng_link2pid[asm_pid2link[p.passage_id]]
    for p in eng_p:
        p.english_parallel_id = asm_link2pid[eng_pid2link[p.passage_id]]

    return asm_q, asm_p, eng_q, eng_p

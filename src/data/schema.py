# -*- coding: utf-8 -*-
"""核心数据结构（对应需求文档 8.1 主要数据结构）。"""
from dataclasses import dataclass
from typing import List


@dataclass
class QuestionRecord:
    question_id: str
    lang: str
    question: str
    options: List[str]        # 四个选项 A-D
    correct_option: str       # "A"~"D"
    correct_passage_id: str
    english_parallel_id: str


@dataclass
class PassageRecord:
    passage_id: str
    lang: str
    text: str
    english_parallel_id: str

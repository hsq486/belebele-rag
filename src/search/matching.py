# -*- coding: utf-8 -*-
"""文本规范化、否定线索识别与选项—证据匹配（非 LLM，纯字符/词统计）。

用于 A* 启发式与单次检索基线的选项选择，所有指标均为确定性、无标签。

要点：
1. 字符 n-gram 覆盖率对形态丰富的阿萨姆语比词级匹配鲁棒；
2. 否定型问题（如“哪项不正确/未提及”）的答案是与证据“最不一致”的选项，
   因此识别问题极性，并在有效匹配分上做 1-x 反转；
3. 仅统计在语料中出现过的 n-gram（avoid 因翻译差异产生的未登录项拉低分母），
   可选按语料 IDF 加权突出稀有内容 n-gram。
"""
import math
import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, Optional, Set, Tuple

# 阿萨姆语否定式功能词线索（人工整理的否定词形，经 dev 校验：P=0.96, R=0.96）
NEGATION_MARKERS = frozenset({
    "নহয়", "নহয়", "নাছিল", "নাই", "নকৰে", "নকৰিব", "নহ'ব",
    "নুহিব", "নাযায়", "নাপাব", "নাথাকিব", "মিছা",
})

_TOKEN_SPLIT = re.compile(r"[\s?!.,;:\"()\[\]।]+")


def normalize_text(text: str) -> str:
    """Unicode NFC 规范化并统一弯引号（数据中 ’ 与 ' 混用）。"""
    text = unicodedata.normalize("NFC", text or "")
    return text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')


def char_ngrams(text: str, n_min: int = 2, n_max: int = 4) -> Set[str]:
    """字符 n-gram 集合（n_min..n_max）。"""
    text = normalize_text(text).strip()
    L = len(text)
    grams: Set[str] = set()
    for n in range(n_min, min(n_max, L) + 1):
        for i in range(L - n + 1):
            grams.add(text[i:i + n])
    return grams


def word_set(text: str) -> Set[str]:
    """按空白/句读切词（保留词内撇号与组合字符，适配阿萨姆语）。"""
    return set(t for t in _TOKEN_SPLIT.split(normalize_text(text)) if t)


def grams_words(text: str) -> Tuple[Set[str], Set[str]]:
    return char_ngrams(text), word_set(text)


def match_from_grams(opt_grams: Set[str], opt_words: Set[str],
                     ev_grams: Set[str], ev_words: Set[str],
                     alpha: float = 0.7) -> float:
    """无权重选项—证据匹配分：字符 n-gram 覆盖率与词覆盖率的加权（∈[0,1]）。"""
    c = len(opt_grams & ev_grams) / len(opt_grams) if opt_grams else 0.0
    w = len(opt_words & ev_words) / len(opt_words) if opt_words else 0.0
    return alpha * c + (1.0 - alpha) * w


def match_score(option: str, evidence: str, alpha: float = 0.7) -> float:
    og, ow = grams_words(option)
    eg, ew = grams_words(evidence)
    return match_from_grams(og, ow, eg, ew, alpha=alpha)


def is_negation_question(question: str) -> bool:
    """否定型问题识别：问题中含否定式功能词。"""
    return bool(word_set(question) & NEGATION_MARKERS)


def split_sentences(text: str):
    """按句子切分（阿萨姆语句号 '।' 及常见标点）。"""
    parts = re.split(r"[।.!?\n]+", text)
    return [p.strip() for p in parts if p.strip()]


class LexicalMatcher:
    """确定性选项—证据匹配器。

    raw_match: 选项字符 n-gram 被证据覆盖的比例（∈[0,1]）。
    score:     有效匹配分；否定型问题取 1 - raw_match。
    """

    def __init__(self, idf: Optional[Dict[str, float]] = None,
                 ngram_range: Tuple[int, int] = (2, 4),
                 attested_only: bool = True,
                 df: Optional[Dict[str, int]] = None):
        self.idf = idf
        self.ngram_range = ngram_range
        self.attested_only = attested_only
        self.df = df  # 语料文档频次，仅 attested_only 时使用

    @classmethod
    def from_passages(cls, texts: Iterable[str],
                      ngram_range: Tuple[int, int] = (2, 4),
                      attested_only: bool = True) -> "LexicalMatcher":
        """用 passage 语料统计文档频次与 IDF（无监督，不含任何标签）。"""
        texts = list(texts)
        df: Counter = Counter()
        for t in texts:
            df.update(char_ngrams(t, *ngram_range))
        n = len(texts)
        idf = {g: math.log((n + 1) / (c + 1)) + 1.0 for g, c in df.items()}
        return cls(idf=idf, ngram_range=ngram_range,
                   attested_only=attested_only, df=dict(df))

    def grams(self, text: str) -> Set[str]:
        return char_ngrams(text, *self.ngram_range)

    def raw_match(self, option: str, evidence: str) -> float:
        og = self.grams(option)
        if not og:
            return 0.0
        if self.attested_only and self.df is not None:
            og = {g for g in og if g in self.df}
            if not og:
                return 0.0
        eg = self.grams(evidence)
        inter = og & eg
        if not inter:
            return 0.0
        if self.idf is not None:
            den = sum(self.idf.get(g, 0.0) for g in og)
            if den <= 0:
                return 0.0
            return float(sum(self.idf.get(g, 0.0) for g in inter) / den)
        return float(len(inter) / len(og))

    def score(self, option: str, evidence: str, negated: bool = False) -> float:
        r = self.raw_match(option, evidence)
        return 1.0 - r if negated else r

    def jaccard(self, text_a: str, text_b: str) -> float:
        ga, gb = self.grams(text_a), self.grams(text_b)
        if not ga or not gb:
            return 0.0
        return len(ga & gb) / len(ga | gb)

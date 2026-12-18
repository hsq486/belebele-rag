# -*- coding: utf-8 -*-
"""端到端推理管线（供 Gradio DEMO 与 E6 效率统计复用）。

链路：Char-TFIDF 检索 top-k → 轻量 A* 路径搜索（非 LLM 启发式）→
特征提取 → 小样本逻辑回归校准 → 阈值拒答/答案选择 → 证据引用。

特性：
- 纯 CPU、零 API、零 LLM；
- 按输入哈希缓存检索结果与完整答案结果，并统计缓存命中；
- 输入异常（空问题、选项不足等）返回可读错误，不崩溃（NFR-05）。
"""
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .calibration.features import extract_features
from .calibration.logistic import LogisticCalibrator
from .decision.abstain import decide, select_threshold
from .retrieval.char_tfidf import CharTFIDFRetriever
from .search.astar import AStarSearcher
from .search.matching import LexicalMatcher, is_negation_question

OPT_KEYS = ["A", "B", "C", "D"]


class RagSystem:
    """轻量检索增强推理系统（完整链路）。"""

    def __init__(self, root: Optional[Path] = None, cfg_path: Optional[Path] = None):
        self.root = Path(root) if root else Path(__file__).resolve().parent.parent
        self.cfg_path = Path(cfg_path) if cfg_path else self.root / "configs" / "base.yaml"
        t_load0 = time.perf_counter()
        with open(self.cfg_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        proc = self.root / "data" / "processed"
        self.questions = self._loadjl(proc / "questions.jsonl")
        self.passages = self._loadjl(proc / "passages.jsonl")
        self.splits = json.load(open(proc / "splits.json", encoding="utf-8"))
        self.q_by_id = {q["question_id"]: q for q in self.questions}
        self.p_by_id = {p["passage_id"]: p["text"] for p in self.passages}
        self.passage_list = [(p["passage_id"], p["text"]) for p in self.passages]

        self.top_k = int(self.cfg["retrieval"]["top_k"])
        self.max_depth = int(self.cfg["search"]["max_depth"])
        self.branching = int(self.cfg["search"]["branching"])
        self.max_nodes = int(self.cfg["search"].get("max_nodes", 60))

        self.retriever = CharTFIDFRetriever(
            self.passage_list, ngram_range=tuple(self.cfg["retrieval"]["char_ngram_range"]))
        self.retriever.build_index()
        self.matcher = LexicalMatcher()
        self.astar = AStarSearcher(
            max_depth=self.max_depth, branching=self.branching,
            max_nodes=self.max_nodes, matcher=self.matcher)

        # 在 dev_calib 上拟合校准器；在 dev_threshold 上选择拒答阈值
        self.calibrator = self._fit_calibrator()
        self.threshold, self.threshold_info = self._select_threshold()

        # 缓存与统计
        self._retrieval_cache: Dict[str, List] = {}
        self._answer_cache: Dict[str, dict] = {}
        self.cache_stats = {
            "answer_lookups": 0, "answer_hits": 0,
            "retrieval_lookups": 0, "retrieval_hits": 0,
        }
        self.load_ms = (time.perf_counter() - t_load0) * 1000.0

    @staticmethod
    def _loadjl(path):
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

    def _run_astar_for_qid(self, qid: str):
        q = self.q_by_id[qid]
        opts = {k: q["options"][i] for i, k in enumerate(OPT_KEYS)}
        neg = is_negation_question(q["question"])
        retrieved = self.retriever.search(q["question"], self.top_k)
        res = self.astar.search(opts, retrieved, self.p_by_id, negated=neg)
        feats = extract_features(qid, retrieved, res)
        return res, feats

    def _fit_calibrator(self) -> LogisticCalibrator:
        rows, labels = [], []
        for qid in self.splits["dev_calib"]:
            q = self.q_by_id[qid]
            res, feats = self._run_astar_for_qid(qid)
            rows.append(feats)
            labels.append(1 if res.selected_option == q["correct_option"] else 0)
        return LogisticCalibrator(C=1.0).fit(rows, labels)

    def _select_threshold(self):
        records = []
        for qid in self.splits["dev_threshold"]:
            q = self.q_by_id[qid]
            res, feats = self._run_astar_for_qid(qid)
            prob = float(self.calibrator.predict_proba([feats])[0])
            records.append({
                "confidence": prob,
                "correct": res.selected_option == q["correct_option"],
            })
        return select_threshold(records)

    # ---------------- 缓存 ----------------
    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def cache_summary(self) -> dict:
        cs = self.cache_stats
        out = dict(cs)
        out["answer_hit_rate"] = round(cs["answer_hits"] / cs["answer_lookups"], 4) if cs["answer_lookups"] else 0.0
        out["retrieval_hit_rate"] = round(cs["retrieval_hits"] / cs["retrieval_lookups"], 4) if cs["retrieval_lookups"] else 0.0
        return out

    def _validate(self, question, options):
        if not isinstance(question, str) or not question.strip():
            return "问题不能为空，请输入阿萨姆语问题文本（或先载入示例）。"
        if not isinstance(options, (list, tuple)) or len(options) != 4:
            return "需要提供 4 个选项（A/B/C/D）。"
        if any((not isinstance(o, str)) or not o.strip() for o in options):
            return "四个选项均不能为空。"
        return None

    # ---------------- 主入口 ----------------
    def answer(self, question: str, options: List[str], question_id: Optional[str] = "ui_q",
               use_cache: bool = True) -> dict:
        """回答一道四选一题目；返回结构化结果（含证据、路径、置信度与耗时）。"""
        t0 = time.perf_counter()
        err = self._validate(question, options)
        if err:
            return {
                "ok": False, "error": err, "question": question, "options": options,
                "cache_hit": False, "timings_ms": {"total": round((time.perf_counter() - t0) * 1000.0, 4)},
            }

        question_s = question.strip()
        options_s = [o.strip() for o in options]
        opt_dict = {k: options_s[i] for i, k in enumerate(OPT_KEYS)}
        q_hash = self._hash(question_s)
        input_hash = self._hash(question_s + "\x1e" + "\x1f".join(options_s))

        if use_cache:
            self.cache_stats["answer_lookups"] += 1
            cached = self._answer_cache.get(input_hash)
            if cached is not None:
                self.cache_stats["answer_hits"] += 1
                hit = json.loads(json.dumps(cached, ensure_ascii=False))
                hit["cache_hit"] = True
                hit["timings_ms"] = {"total": round((time.perf_counter() - t0) * 1000.0, 4),
                                     "source": "answer_cache"}
                return hit

        # 1) 检索（按问题哈希缓存）
        if use_cache:
            self.cache_stats["retrieval_lookups"] += 1
            if q_hash in self._retrieval_cache:
                self.cache_stats["retrieval_hits"] += 1
                retrieved = self._retrieval_cache[q_hash]
                dt_ret, ret_cached = 0.0, True
            else:
                t1 = time.perf_counter()
                retrieved = self.retriever.search(question_s, self.top_k)
                dt_ret = (time.perf_counter() - t1) * 1000.0
                self._retrieval_cache[q_hash] = retrieved
                ret_cached = False
        else:
            t1 = time.perf_counter()
            retrieved = self.retriever.search(question_s, self.top_k)
            dt_ret = (time.perf_counter() - t1) * 1000.0
            ret_cached = False

        if not retrieved:
            # 降级：检索为空时直接拒答
            dt_total = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": True, "question": question_s, "options": opt_dict,
                "selected_option": None, "predicted_option": None,
                "selected_option_text": None, "predicted_option_text": None,
                "abstain": True, "raw_confidence": 0.0, "confidence": 0.0,
                "threshold": float(self.threshold),
                "retrieved": [], "path": [], "path_length": 0, "node_count": 0,
                "option_support": {}, "features": {}, "negated": is_negation_question(question_s),
                "cache_hit": False,
                "timings_ms": {"retrieval": round(dt_ret, 4), "search": 0.0, "features": 0.0,
                               "calibration": 0.0, "decision": 0.0,
                               "total": round(dt_total, 4)},
            }

        # 2) A* 路径搜索
        neg = is_negation_question(question_s)
        t1 = time.perf_counter()
        res = self.astar.search(opt_dict, retrieved, self.p_by_id, negated=neg)
        dt_search = (time.perf_counter() - t1) * 1000.0

        # 3) 特征提取
        t1 = time.perf_counter()
        feats = extract_features(question_id or "ui_q", retrieved, res)
        dt_feat = (time.perf_counter() - t1) * 1000.0

        # 4) 校准
        t1 = time.perf_counter()
        prob = float(self.calibrator.predict_proba([feats])[0])
        dt_cal = (time.perf_counter() - t1) * 1000.0

        # 5) 决策
        t1 = time.perf_counter()
        dec = decide(res.selected_option, prob, threshold=self.threshold)
        dt_dec = (time.perf_counter() - t1) * 1000.0

        path_pids = [node.get("passage_id") for node in res.path]
        retrieved_view = []
        for i, (pid, sc) in enumerate(retrieved):
            text = self.p_by_id.get(pid, "")
            retrieved_view.append({
                "rank": i + 1,
                "passage_id": pid,
                "score": round(float(sc), 4),
                "in_path": pid in path_pids,
                "text": text,
                "preview": text[:160].replace("\n", " "),
            })

        dt_total = (time.perf_counter() - t0) * 1000.0
        selected = dec["selected_option"]
        result = {
            "ok": True,
            "question": question_s,
            "question_id": question_id or "ui_q",
            "options": opt_dict,
            "negated": bool(neg),
            "abstain": bool(dec["abstain"]),
            "selected_option": selected,
            "selected_option_text": opt_dict[selected] if selected is not None else None,
            "predicted_option": dec["predicted_option"],
            "predicted_option_text": opt_dict.get(dec["predicted_option"]),
            "raw_confidence": round(float(res.option_aggregate_score), 4),
            "confidence": round(float(prob), 4),
            "threshold": round(float(self.threshold), 4),
            "retrieved": retrieved_view,
            "path": res.path,
            "path_length": int(res.path_length),
            "node_count": int(res.node_count),
            "option_support": {k: round(float(v), 4) for k, v in res.option_support.items()},
            "features": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                         for k, v in feats.items()},
            "cache_hit": False,
            "retrieval_cache_hit": bool(ret_cached),
            "timings_ms": {
                "retrieval": round(dt_ret, 4),
                "search": round(dt_search, 4),
                "features": round(dt_feat, 4),
                "calibration": round(dt_cal, 4),
                "decision": round(dt_dec, 4),
                "total": round(dt_total, 4),
            },
        }
        if use_cache:
            self._answer_cache[input_hash] = json.loads(json.dumps(result, ensure_ascii=False))
        return result

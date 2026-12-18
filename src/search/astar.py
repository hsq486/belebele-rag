# -*- coding: utf-8 -*-
"""轻量 A* 路径搜索（非 LLM 启发式，FR-04）。

在检索候选 passage 上构建搜索树：每个节点是一条证据路径，用
选项—证据匹配/证据一致性/冗余惩罚作为启发式，不调用任何生成式 LLM。
否定型问题通过 matcher.score(..., negated=True) 将匹配分反转，
使“与证据最不一致的选项”在支持度聚合中占优。
"""
import heapq
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

from .matching import LexicalMatcher, is_negation_question, split_sentences


@dataclass
class SearchNode:
    node_id: str
    parent_id: str
    action: str
    passage_id: str
    evidence_snippet: str
    score: float
    depth: int


@dataclass
class PathResult:
    selected_option: str
    option_support: Dict[str, float]
    option_aggregate_score: float
    evidence_consistency: float
    support_count: int
    conflict_count: int
    path_length: int
    node_count: int
    path: List[dict]  # 选中路径的 SearchNode 列表（从根到叶）


def _snippet_for(text: str, option_text: str, matcher: LexicalMatcher) -> str:
    """从 passage 中选取与给定选项原始匹配最高的证据句。"""
    sents = split_sentences(text) or [text]
    best_s, best_m = sents[0], -1.0
    for s in sents:
        m = matcher.raw_match(option_text, s)
        if m > best_m:
            best_m, best_s = m, s
    return best_s


def baseline_answer(options: Dict[str, str], top1_pid: str, top1_text: str,
                    matcher: Optional[LexicalMatcher] = None,
                    negated: bool = False) -> PathResult:
    """无 A* 的单次检索基线：用 top-1 passage 直接做选项—证据匹配。"""
    matcher = matcher or LexicalMatcher()
    supp = {o: matcher.score(t, top1_text, negated=negated) for o, t in options.items()}
    best_o = max(supp, key=supp.get)
    node = SearchNode(
        node_id="n0", parent_id="", action="retrieve_top1",
        passage_id=top1_pid,
        evidence_snippet=_snippet_for(top1_text, options[best_o], matcher),
        score=float(supp[best_o]), depth=1,
    )
    return PathResult(
        selected_option=best_o, option_support=supp,
        option_aggregate_score=float(supp[best_o]),
        evidence_consistency=1.0, support_count=1, conflict_count=0,
        path_length=1, node_count=1, path=[asdict(node)],
    )


class AStarSearcher:
    def __init__(self, max_depth: int = 3, branching: int = 5,
                 max_nodes: int = 60, redundancy_penalty: float = 0.15,
                 matcher: Optional[LexicalMatcher] = None,
                 retrieval_weight: bool = False):
        self.max_depth = max_depth
        self.branching = branching
        self.max_nodes = max_nodes
        self.redundancy_penalty = redundancy_penalty
        self.matcher = matcher or LexicalMatcher()
        self.retrieval_weight = retrieval_weight

    def search(self, options: Dict[str, str],
               retrieved: List[Tuple[str, float]],
               passage_text: Dict[str, str],
               negated: bool = False) -> PathResult:
        if not retrieved:
            return PathResult("", {}, 0.0, 0.0, 0, 0, 0, 0, [])

        matcher = self.matcher
        cand = [(pid, sc) for pid, sc in retrieved]
        pgw = {pid: matcher.grams(passage_text.get(pid, "")) for pid, _ in cand}
        max_sc = max((sc for _, sc in cand), default=0.0)
        # 检索分权重（相对 top-1 归一化），低排名证据对支持度贡献更小
        rw = {pid: (min(max(sc / max_sc, 0.0), 1.0) if (self.retrieval_weight and max_sc > 0) else 1.0)
              for pid, sc in cand}

        # 选项—证据原始匹配矩阵（4 × k），按检索分缩放
        raw_mat = {
            o: {pid: matcher.raw_match(t, passage_text.get(pid, "")) * rw[pid]
                for pid, _ in cand}
            for o, t in options.items()
        }
        # 有效匹配（否定型问题反转）决定各 passage 的偏好选项与启发式
        match_mat = {
            o: {pid: (1.0 - raw_mat[o][pid] if negated else raw_mat[o][pid])
                for pid, _ in cand}
            for o in options
        }
        pref = {pid: max(options, key=lambda o: match_mat[o][pid]) for pid, _ in cand}

        # 候选 passage 两两冗余度（字符 n-gram Jaccard）
        def jaccard(a: str, b: str) -> float:
            ga, gb = pgw[a], pgw[b]
            if not ga or not gb:
                return 0.0
            return len(ga & gb) / len(ga | gb)

        rmat = {(a, b): jaccard(a, b) for a, _ in cand for b, _ in cand}

        max_depth = self.max_depth
        branching = self.branching

        nodes: Dict[str, dict] = {}
        root = {
            "id": "n0", "parent_id": "", "path": (), "depth": 0, "supp": {},
            "g": 0.0, "h": 0.0, "f": 0.0, "best_o": None, "base": 0.0,
            "consistency": 0.0, "agree": 0, "conflict": 0, "sn": None,
        }
        nodes["n0"] = root
        node_counter = 1

        def make_node(parent: dict, pid: str) -> dict:
            nonlocal node_counter
            path = parent["path"] + (pid,)
            depth = len(path)
            supp = {}
            for o in options:
                ml = match_mat[o][pid]
                if negated:
                    # 否定型：答案为各证据均“不支持”的选项——取有效匹配的下界
                    prev = parent["supp"].get(o, 1.0)
                    supp[o] = min(prev, ml)
                else:
                    prev = parent["supp"].get(o, 0.0)
                    supp[o] = 1.0 - (1.0 - prev) * (1.0 - ml)  # noisy-OR 聚合
            best_o = max(supp, key=supp.get)
            base = supp[best_o]
            agree = sum(1 for p in path if pref[p] == best_o)
            consistency = agree / depth
            rg = max((rmat[(pid, q)] for q in path[:-1]), default=0.0)
            g = base * (0.7 + 0.3 * consistency) - self.redundancy_penalty * rg
            remaining = max_depth - depth
            if remaining > 0 and base < 1.0:
                bpm = max((match_mat[best_o][p2] for p2, _ in cand if p2 not in path), default=0.0)
                h = remaining * bpm * (1.0 - base) * 0.5
            else:
                h = 0.0
            f = g + h
            nid = f"n{node_counter}"
            node_counter += 1
            sn = SearchNode(
                node_id=nid, parent_id=parent["id"], action=f"add:{pid}",
                passage_id=pid,
                evidence_snippet=_snippet_for(passage_text.get(pid, ""), options[best_o], matcher),
                score=round(float(f), 6), depth=depth,
            )
            nd = {
                "id": nid, "parent_id": parent["id"], "path": path, "depth": depth,
                "supp": supp, "g": g, "h": h, "f": f, "best_o": best_o,
                "base": base, "consistency": consistency, "agree": agree,
                "conflict": depth - agree, "sn": sn,
            }
            nodes[nid] = nd
            return nd

        heap = []
        heap_counter = 0

        def push(nd: dict):
            nonlocal heap_counter
            heap_counter += 1
            heapq.heappush(heap, (-nd["f"], heap_counter, nd["id"]))

        # 直接展开根节点，生成深度 1 子节点
        added = 0
        for pid, _ in cand:
            if added >= branching or node_counter >= self.max_nodes:
                break
            push(make_node(root, pid))
            added += 1

        expanded = 0
        while heap and expanded < self.max_nodes:
            _, _, nid = heapq.heappop(heap)
            nd = nodes[nid]
            expanded += 1
            if nd["depth"] >= max_depth:
                continue
            path = nd["path"]
            added = 0
            for pid, _ in cand:
                if pid in path:
                    continue
                if added >= branching or node_counter >= self.max_nodes:
                    break
                push(make_node(nd, pid))
                added += 1

        cand_nodes = [nd for nd in nodes.values() if nd["depth"] >= 1]
        if not cand_nodes:
            return PathResult("", {}, 0.0, 0.0, 0, 0, 0, 0, [])
        best = max(cand_nodes, key=lambda nd: nd["g"])

        path_nodes: List[dict] = []
        cur = best
        while cur["id"] != "n0":
            path_nodes.append(asdict(cur["sn"]))
            cur = nodes[cur["parent_id"]]
        path_nodes.reverse()

        return PathResult(
            selected_option=best["best_o"],
            option_support=best["supp"],
            option_aggregate_score=float(best["base"]),
            evidence_consistency=float(best["consistency"]),
            support_count=int(best["agree"]),
            conflict_count=int(best["conflict"]),
            path_length=int(best["depth"]),
            node_count=int(expanded),
            path=path_nodes,
        )

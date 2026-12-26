# -*- coding: utf-8 -*-
"""Gradio 前端 DEMO（FR-11 / E6）——单页覆盘式布局，面向视频评审。

页面分区（与评审演示顺序一致）：
1. 输入区：预置 3 个典型测试样例（切换自动运行）+ 可编辑问题与 A–D 选项；
2. 检索结果区：Char-TFIDF top-k passage（ID、分数、片段），高亮 A* 选中证据句；
3. A* 路径搜索区：简化路径树 + 节点表（深度、动作、passage ID、启发式分数、证据句），
   显示路径长度、扩展节点数与搜索预算；
4. 校准与决策区：原始选项分数/原始置信度、校准后置信度、拒答阈值、最终决定（选项或拒答）；
5. 引用与风险区：最终引用 evidence IDs/片段，冲突/低证据/检索歧义等风险标记。

纯 CPU、零 API、零 LLM；首次启动会加载索引并拟合校准器（约数秒）。

运行:
    conda activate belebele-rag
    python frontend/app.py
    或 D:\\Anaconda\\envs\\belebele-rag\\python.exe frontend\\app.py
    浏览器打开 http://127.0.0.1:7860
"""
import html
import json
import os
import sys
from pathlib import Path

import pandas as pd
import gradio as gr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.features import FEATURE_FIELDS
from src.pipeline import RagSystem

_SYSTEM = None

# 预置典型样例（稳定样本，避免现场随机抽到不稳定题）
SAMPLES = [
    ("示例 1｜正常回答：输出选项 B + 证据引用（asm_q0125）", "asm_q0125", "conf≈0.426 ≥ 阈值 0.302；应输出选项 B（New Zealand）"),
    ("示例 2｜低置信度拒答：知道自己不可靠（asm_q0084）", "asm_q0084", "conf≈0.286 < 阈值 0.302；应输出 ⛔ 拒答"),
    ("示例 3｜否定型问题：极性反转（asm_q0112）", "asm_q0112", "否定题（not accurate）；应输出选项 D，且标注已做极性反转"),
]

OPT_KEYS = ["A", "B", "C", "D"]

PATH_COLS = ["深度", "节点", "父节点", "动作", "passage_id", "启发式 f", "证据句"]
FEAT_COLS = ["特征", "取值"]
FEATURE_LABELS = {
    "top1_score": "top1 检索分",
    "top1_top2_gap": "top1-top2 检索间隔",
    "retrieval_entropy": "检索分布熵",
    "path_length": "路径长度",
    "option_entropy": "选项分布熵",
    "option_aggregate_score": "选项聚合分（原始置信度）",
    "evidence_consistency": "证据一致性",
    "support_count": "支持节点数",
    "conflict_count": "冲突节点数",
}

CARD = "border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px;margin:6px 0;background:#ffffff;color:#0f172a;"
SECTION = "margin:26px 0 8px 0;padding:10px 14px;border-left:5px solid #2563eb;background:#eff6ff;border-radius:8px;color:#1e293b;"


def get_system():
    global _SYSTEM
    if _SYSTEM is None:
        _SYSTEM = RagSystem(root=ROOT)
    return _SYSTEM


# E8 LLM 零样本判题对照结果（预计算，仅用于前端展示，不实时调 API）
def _load_llm_results():
    p = ROOT / "results" / "e8_llm_judge.json"
    if not p.exists():
        return {}, None
    data = json.load(open(p, encoding="utf-8"))
    return {r["qid"]: r for r in data.get("records", [])}, data


LLM_BY_QID, LLM_SUMMARY = _load_llm_results()
_QID_BY_QUESTION = None


def _question_index():
    global _QID_BY_QUESTION
    if _QID_BY_QUESTION is None:
        _QID_BY_QUESTION = {q["question"].strip(): q["question_id"] for q in get_system().questions}
    return _QID_BY_QUESTION


def esc(t):
    return html.escape(str(t))


def section_title(num, title, sub=""):
    return (
        f'<div style="{SECTION}">'
        f'<span style="font-size:12px;font-weight:700;letter-spacing:1px;color:#2563eb;">STEP {num}</span>'
        f'<div style="font-size:18px;font-weight:700;color:#1e293b !important;">{esc(title)}</div>'
        + (f'<div style="font-size:13px;color:#475569;margin-top:2px;">{sub}</div>' if sub else "")
        + "</div>"
    )


def _error_outputs(msg):
    """错误/异常时返回与正常流程等长的友好占位输出（9 个）。"""
    err_html = (
        f'<div style="{CARD}border:2px solid #dc2626;background:#fef2f2;color:#7f1d1d;">'
        f'<div style="font-size:20px;font-weight:700;">⚠️ 输入有误 / 处理失败</div>'
        f'<div style="margin-top:6px;font-size:14px;">{esc(msg)}</div></div>'
    )
    placeholder = f'<div style="{CARD}color:#64748b;">（暂无数据）</div>'
    return (
        err_html, placeholder, placeholder,
        pd.DataFrame(columns=PATH_COLS), placeholder,
        pd.DataFrame(columns=FEAT_COLS),
        placeholder, placeholder, "—", placeholder,
    )


# ---------------- 各分区渲染 ----------------
def render_decision(res):
    if res["abstain"]:
        color, bg, icon, verdict = "#dc2626", "#fef2f2", "⛔", "拒答（ABSTAIN）"
        sub = f"强制预测（仅供审查，不作为输出）：选项 {res['predicted_option']} — {res['predicted_option_text']}"
        relation = f"{res['confidence']:.4f} &lt; {res['threshold']:.4f} → 拒绝回答"
    else:
        color, bg, icon, verdict = "#16a34a", "#f0fdf4", "✅", f"回答：选项 {res['selected_option']}"
        sub = res["selected_option_text"] or ""
        relation = f"{res['confidence']:.4f} ≥ {res['threshold']:.4f} → 输出答案"
    return (
        f'<div style="{CARD}border:2px solid {color};background:{bg};color:#0f172a;padding:18px 20px;">'
        f'<div style="font-size:12px;font-weight:700;letter-spacing:1.5px;color:#64748b;">最终决定</div>'
        f'<div style="font-size:30px;font-weight:800;color:{color};line-height:1.35;margin-top:2px;">{icon} {esc(verdict)}</div>'
        f'<div style="font-size:15px;margin-top:6px;color:#1e293b;">{esc(sub)}</div>'
        f'<div style="font-size:13px;margin-top:12px;color:#334155;">校准置信度 vs 阈值：{relation}</div>'
        f'<div style="font-size:12px;margin-top:6px;color:#64748b;">规则：校准置信度 &lt; 阈值时拒答；否则输出 A* 聚合支持度最高的选项。</div>'
        f"</div>"
    )


def render_retrieval(res):
    path_map = {}
    for node in res.get("path") or []:
        path_map.setdefault(node.get("passage_id"), []).append(node.get("evidence_snippet") or "")
    items = []
    for r in res.get("retrieved") or []:
        in_path = bool(r.get("in_path"))
        badge = (
            '<span style="display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;'
            'font-weight:700;background:#dcfce7;color:#15803d;border:1px solid #86efac;">A* 选中路径证据</span>'
            if in_path else
            '<span style="display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;'
            'background:#f1f5f9;color:#64748b;border:1px solid #e2e8f0;">未进入路径</span>'
        )
        score = max(0.0, min(float(r.get("score", 0.0)), 1.0))
        text = r.get("text") or r.get("preview") or ""
        marked = esc(text)
        highlighted = False
        for sn in path_map.get(r.get("passage_id"), []):
            sn_esc = esc(sn)
            if sn_esc and sn_esc in marked:
                marked = marked.replace(
                    sn_esc,
                    f'<mark style="background:#fef08a;padding:1px 2px;border-radius:3px;color:#0f172a;">{sn_esc}</mark>',
                    1,
                )
                highlighted = True
        snippet_fallback = ""
        if in_path and not highlighted:
            sns = " / ".join(esc(s) for s in path_map.get(r.get("passage_id"), []) if s)
            if sns:
                snippet_fallback = (
                    '<div style="margin-top:6px;font-size:13px;background:#fefce8;padding:6px 8px;'
                    f'border-radius:6px;">选中证据句：<mark style="background:#fef08a;">{sns}</mark></div>'
                )
        items.append(
            f'<div style="{CARD}border-left:4px solid {"#16a34a" if in_path else "#cbd5e1"};padding:12px 14px;margin:8px 0;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">'
            f'<div style="font-size:14px;font-weight:700;color:#0f172a;">#{r.get("rank")} · passage_id '
            f'<code style="background:#f1f5f9;padding:1px 5px;border-radius:4px;">{esc(r.get("passage_id"))}</code> '
            f'{badge}</div>'
            f'<div style="font-size:13px;color:#334155;">检索分 <b>{score:.4f}</b></div></div>'
            f'<div style="margin-top:6px;background:#e2e8f0;border-radius:6px;height:8px;overflow:hidden;">'
            f'<div style="height:100%;width:{score * 100:.1f}%;background:#2563eb;"></div></div>'
            f'<div style="margin-top:8px;max-height:118px;overflow-y:auto;font-size:13px;line-height:1.75;'
            f'color:#1e293b;white-space:pre-wrap;background:#f8fafc;padding:8px 10px;border-radius:8px;">{marked}</div>'
            f'{snippet_fallback}</div>'
        )
    if not items:
        return f'<div style="{CARD}color:#64748b;">（无检索结果）</div>'
    return "".join(items)


def render_path(res, system):
    nodes = res.get("path") or []
    chips = [
        ("路径长度", str(res.get("path_length", 0))),
        ("扩展节点数", str(res.get("node_count", 0))),
        ("搜索预算", f"depth={system.max_depth}, branching={system.branching}, max_nodes={system.max_nodes}"),
        ("否定型问题", "是（已极性反转）" if res.get("negated") else "否"),
    ]
    chip_html = "".join(
        f'<span style="display:inline-block;margin:2px 6px 2px 0;padding:4px 10px;border-radius:8px;'
        f'background:#eff6ff;border:1px solid #bfdbfe;font-size:13px;color:#1e3a8a;">'
        f'{esc(k)}：<b>{esc(v)}</b></span>'
        for k, v in chips
    )
    lines = ["ROOT (question)"]
    for i, node in enumerate(nodes):
        depth = max(int(node.get("depth", 1)), 1)
        pad = "    " * depth
        branch = "└─ " if i == len(nodes) - 1 else "├─ "
        sn = (node.get("evidence_snippet") or "").replace("\n", " ")[:90]
        lines.append(
            f"{pad}{branch}{node.get('node_id')} [passage {node.get('passage_id')}] "
            f"depth={depth} action={node.get('action')} f={node.get('score')} :: {sn}"
        )
    tree = "\n".join(lines) if nodes else "（无路径节点）"
    return (
        f'<div style="{CARD}padding:12px 14px;">{chip_html}'
        f'<div style="font-size:12px;font-weight:700;letter-spacing:1px;color:#64748b;margin-top:10px;">简化路径树（ROOT → 选中路径节点）</div>'
        f'<pre style="margin:6px 0 0 0;padding:10px 12px;background:#f8fafc;border-radius:8px;'
        f'font-family:ui-monospace,Consolas,monospace;font-size:12.5px;line-height:1.7;color:#0f172a;'
        f'white-space:pre-wrap;overflow-x:auto;">{esc(tree)}</pre></div>'
    )


def path_table(res):
    rows = [{
        "深度": int(n.get("depth", 0)),
        "节点": n.get("node_id"),
        "父节点": n.get("parent_id"),
        "动作": n.get("action"),
        "passage_id": n.get("passage_id"),
        "启发式 f": n.get("score"),
        "证据句": (n.get("evidence_snippet") or "").replace("\n", " "),
    } for n in (res.get("path") or [])]
    return pd.DataFrame(rows, columns=PATH_COLS)


def _bar(label, value, color, threshold):
    w = max(0.0, min(float(value), 1.0)) * 100.0
    tpos = max(0.0, min(float(threshold), 1.0)) * 100.0
    return (
        f'<div style="margin:10px 0;">'
        f'<div style="display:flex;justify-content:space-between;font-size:13px;color:#334155;">'
        f'<span>{esc(label)}</span><b>{float(value):.4f}</b></div>'
        f'<div style="position:relative;height:18px;background:#e2e8f0;border-radius:9px;margin-top:4px;">'
        f'<div style="height:100%;width:{w:.1f}%;background:{color};border-radius:9px;"></div>'
        f'<div title="拒答阈值" style="position:absolute;left:{tpos:.1f}%;top:-4px;bottom:-4px;'
        f'width:2px;background:#dc2626;"></div></div></div>'
    )


def render_calibration(res):
    threshold = float(res["threshold"])
    raw = float(res.get("raw_confidence", 0.0))
    cal = float(res["confidence"])
    bars = (
        _bar("原始置信度（强制预测选项的 A* 聚合支持度，未校准）", raw, "#94a3b8", threshold)
        + _bar("校准后置信度（逻辑回归 P(正确)）", cal, "#2563eb", threshold)
        + f'<div style="font-size:12px;color:#64748b;margin-top:2px;">红色竖线 = 拒答阈值 t = <b>{threshold:.4f}</b>'
          f'（阈值在 dev_threshold 上选择：Coverage≥0.5 时最大化 Selective Accuracy）。</div>'
    )
    support = res.get("option_support") or {}
    max_v = max([float(v) for v in support.values()] + [1e-9])
    rows = []
    for k in OPT_KEYS:
        v = float(support.get(k, 0.0))
        is_pred = (k == res.get("predicted_option"))
        width = max(0.0, min(v / max_v, 1.0)) * 100.0 if max_v > 0 else 0.0
        style = "background:#eff6ff;border:1px solid #93c5fd;" if is_pred else "background:#f8fafc;border:1px solid #e2e8f0;"
        tag = "（强制预测）" if is_pred else ""
        rows.append(
            f'<div style="display:flex;align-items:center;gap:8px;margin:5px 0;">'
            f'<div style="width:20px;font-weight:700;color:#1e293b;">{k}</div>'
            f'<div style="flex:1;height:14px;background:#e2e8f0;border-radius:7px;overflow:hidden;">'
            f'<div style="height:100%;width:{width:.1f}%;background:{"#2563eb" if is_pred else "#94a3b8"};"></div></div>'
            f'<div style="width:170px;font-size:12px;{style}padding:2px 6px;border-radius:4px;">'
            f'<b>{v:.4f}</b> {esc(tag)}</div></div>'
        )
    support_html = (
        '<div style="margin-top:14px;font-size:12px;font-weight:700;letter-spacing:1px;color:#64748b;">'
        '原始选项分数（A* 有效支持度；否定型问题已做 1−x 极性反转）</div>'
        + "".join(rows)
    )
    return f'<div style="{CARD}padding:14px 16px;">{bars}{support_html}</div>'


def render_citations(res):
    nodes = res.get("path") or []
    if not nodes:
        return f'<div style="{CARD}color:#64748b;">（无可用引用）</div>'
    note = ""
    if res.get("abstain"):
        note = (
            '<div style="font-size:12px;color:#92400e;background:#fffbeb;border:1px solid #fde68a;'
            'border-radius:8px;padding:6px 10px;margin-bottom:8px;">系统已拒答：无最终答案引用；'
            '以下为 A* 搜索路径证据，仅供审查其证据支持情况。</div>'
        )
    cards = []
    for node in nodes:
        snip = (node.get("evidence_snippet") or "").replace("\n", " ")
        cards.append(
            f'<div style="margin:8px 0;padding:10px 12px;border-radius:8px;background:#f8fafc;'
            f'border:1px solid #e2e8f0;border-left:4px solid #2563eb;">'
            f'<div style="font-size:13px;font-weight:700;color:#1e293b;">引用出处：'
            f'<code style="background:#e2e8f0;padding:1px 5px;border-radius:4px;">{esc(node.get("passage_id"))}</code>'
            f' · 路径深度 {node.get("depth")} · 节点 f={node.get("score")}</div>'
            f'<div style="margin-top:5px;font-size:13.5px;line-height:1.7;color:#0f172a;">'
            f'<mark style="background:#fef08a;padding:1px 2px;border-radius:3px;">{esc(snip)}</mark></div></div>'
        )
    return f'<div style="{CARD}padding:12px 14px;">{note}{"".join(cards)}</div>'


def render_risk(res):
    feats = res.get("features") or {}
    fv = lambda k: float(feats.get(k, 0.0) or 0.0)
    flags = []  # (level, title, detail)
    if res.get("negated"):
        flags.append(("info", "否定型问题", "已做极性反转：选“与证据最不一致”的选项"))
    if res.get("abstain"):
        flags.append(("danger", "低置信度拒答",
                      f"校准置信度 {res['confidence']:.4f} < 阈值 {res['threshold']:.4f}，不输出答案"))
    elif float(res["confidence"]) < float(res["threshold"]) + 0.08:
        flags.append(("warn", "置信度接近阈值",
                      f"校准置信度 {res['confidence']:.4f}，阈值 {res['threshold']:.4f}"))
    if fv("conflict_count") > 0:
        flags.append(("warn", "证据冲突标记",
                      f"{int(fv('conflict_count'))} 个路径节点偏好的选项与最终选项不一致"))
    if fv("path_length") > 1 and fv("evidence_consistency") < 0.5:
        flags.append(("warn", "证据一致性偏低",
                      f"一致性 {fv('evidence_consistency'):.3f}（路径长度 {int(fv('path_length'))}）"))
    if fv("top1_top2_gap") < 0.05:
        flags.append(("warn", "检索歧义",
                      f"top1-top2 检索分间隔 {fv('top1_top2_gap'):.3f} < 0.05，证据定位不确定"))
    if fv("retrieval_entropy") > 0.9:
        flags.append(("warn", "检索分布分散", f"归一化检索熵 {fv('retrieval_entropy'):.3f}"))
    if fv("option_aggregate_score") < 0.35:
        flags.append(("warn", "证据支持较弱",
                      f"选项聚合分（原始置信度）{fv('option_aggregate_score'):.3f} < 0.35"))

    if not flags:
        return (
            f'<div style="{CARD}border-left:4px solid #16a34a;background:#f0fdf4;">'
            f'<div style="font-size:15px;font-weight:700;color:#15803d;">✅ 未触发风险标记</div>'
            f'<div style="font-size:13px;color:#334155;margin-top:4px;">置信度、证据一致性与检索定位均未出现异常信号。</div></div>'
        )
    colors = {
        "danger": ("#dc2626", "#fef2f2", "#fecaca"),
        "warn": ("#b45309", "#fffbeb", "#fde68a"),
        "info": ("#1d4ed8", "#eff6ff", "#bfdbfe"),
    }
    cards = []
    for level, title, detail in flags:
        fg, bg, bd = colors[level]
        cards.append(
            f'<div style="margin:7px 0;padding:9px 11px;border-radius:8px;background:{bg};'
            f'border:1px solid {bd};border-left:4px solid {fg};">'
            f'<div style="font-size:13.5px;font-weight:700;color:{fg};">{esc(title)}</div>'
            f'<div style="font-size:12.5px;color:#334155;margin-top:2px;">{esc(detail)}</div></div>'
        )
    return (
        f'<div style="{CARD}padding:12px 14px;">'
        f'<div style="font-size:12px;font-weight:700;letter-spacing:1px;color:#64748b;">风险与冲突标记（'
        f'{len(flags)} 项）</div>{"".join(cards)}</div>'
    )


def features_table(res):
    feats = res.get("features") or {}
    rows = [
        {"特征": FEATURE_LABELS.get(k, k), "取值": feats[k]}
        for k in FEATURE_FIELDS if k in feats
    ]
    return pd.DataFrame(rows, columns=FEAT_COLS)


def render_timing(res):
    t = res.get("timings_ms") or {}
    cache_text = "是（答案缓存命中）" if res.get("cache_hit") else (
        "部分（检索缓存命中）" if res.get("retrieval_cache_hit") else "否")
    return (
        f"**缓存命中**：{cache_text} ｜ **检索** {t.get('retrieval', 0.0):.2f} ms ｜ "
        f"**A\\* 搜索** {t.get('search', 0.0):.2f} ms ｜ **特征** {t.get('features', 0.0):.3f} ms ｜ "
        f"**校准** {t.get('calibration', 0.0):.2f} ms ｜ **决策** {t.get('decision', 0.0):.3f} ms ｜ "
        f"**总计** {t.get('total', 0.0):.2f} ms"
    )


def render_llm_compare(res):
    """LLM 对照判题：预计算的 deepseek-flash 零样本结果 vs 本系统字符链路。"""
    if LLM_SUMMARY is None:
        return f'<div style="{CARD}color:#64748b;">（未找到 E8 LLM 对照结果）</div>'
    acc = float(LLM_SUMMARY.get("accuracy", 0.0))
    qid = _question_index().get((res.get("question") or "").strip())

    header = (
        '<div style="margin:0 0 8px 0;padding:8px 12px;border-radius:10px;'
        'background:linear-gradient(120deg,#7c2d12,#b45309);color:#fff7ed;">'
        '<div style="font-size:12px;font-weight:800;letter-spacing:1.5px;">'
        'LLM 对照判题 · deepseek-flash 零样本</div>'
        f'<div style="font-size:12px;color:#fed7aa;margin-top:2px;">test 185 题准确率 '
        f'{acc:.4f} vs 字符链路 0.3514 · 语义上界对照</div></div>'
    )

    if not (qid and qid in LLM_BY_QID):
        return (f'<div style="{CARD}padding:12px 14px;">{header}'
                '<div style="font-size:13px;color:#64748b;margin-top:6px;">'
                '当前为自定义输入，无预计算单题对照，仅展示全局统计。</div></div>')

    rec = LLM_BY_QID[qid]
    llm_pred = rec.get("pred")
    gold = rec.get("gold")
    llm_ok = bool(rec.get("correct"))
    sys_abstain = bool(res.get("abstain"))
    sys_sel = res.get("selected_option")
    sys_ok = (not sys_abstain) and (sys_sel == gold)

    def badge(ok):
        bg = "#dcfce7" if ok else "#fee2e2"
        fg = "#15803d" if ok else "#b91c1c"
        bd = "#86efac" if ok else "#fca5a5"
        mark = "✓" if ok else "✗"
        return (f'<span style="display:inline-block;margin-left:6px;padding:2px 8px;border-radius:999px;'
                f'background:{bg};color:{fg};border:1px solid {bd};font-size:12px;font-weight:700;">{mark}</span>')

    llm_cell = f'选项 {llm_pred if llm_pred else "—"}' + badge(llm_ok)
    sys_cell = ("拒答" if sys_abstain else f"选项 {sys_sel}") + badge(sys_ok)

    body = (
        '<div style="display:flex;gap:10px;margin-top:6px;flex-wrap:wrap;">'
        f'<div style="flex:1;min-width:150px;padding:10px 12px;border-radius:10px;background:#f8fafc;'
        f'border:1px solid #e2e8f0;"><div style="font-size:12px;color:#64748b;">LLM 判题</div>'
        f'<div style="font-size:16px;font-weight:700;margin-top:3px;color:#0f172a;">{llm_cell}</div></div>'
        f'<div style="flex:1;min-width:150px;padding:10px 12px;border-radius:10px;background:#f8fafc;'
        f'border:1px solid #e2e8f0;"><div style="font-size:12px;color:#64748b;">本系统（字符链路）</div>'
        f'<div style="font-size:16px;font-weight:700;margin-top:3px;color:#0f172a;">{sys_cell}</div></div>'
        f'<div style="flex:1;min-width:110px;padding:10px 12px;border-radius:10px;background:#f8fafc;'
        f'border:1px solid #e2e8f0;"><div style="font-size:12px;color:#64748b;">正确答案</div>'
        f'<div style="font-size:16px;font-weight:700;margin-top:3px;color:#0f172a;">选项 {esc(gold)}</div></div>'
        '</div>'
    )
    return f'<div style="{CARD}padding:12px 14px;">{header}{body}</div>'


# ---------------- 主回调 ----------------
def analyze(question, opt_a, opt_b, opt_c, opt_d):
    """执行完整链路，返回 9 个展示输出（顺序与 DISPLAY_OUTPUTS 一致）。"""
    try:
        system = get_system()
        res = system.answer(question, [opt_a, opt_b, opt_c, opt_d], question_id="demo")
    except Exception as e:  # 防御：异常也返回可读错误，不崩溃
        return _error_outputs(f"{type(e).__name__}: {e}")
    if not res.get("ok"):
        return _error_outputs(res.get("error", "未知错误"))

    return (
        render_decision(res),
        render_retrieval(res),
        render_path(res, system),
        path_table(res),
        render_calibration(res),
        features_table(res),
        render_citations(res),
        render_risk(res),
        render_timing(res),
        render_llm_compare(res),
    )


def load_sample(qid):
    q = get_system().q_by_id[qid]
    opts = q["options"]
    return q["question"], opts[0], opts[1], opts[2], opts[3]


def load_and_analyze(qid):
    """切换样例：填充问题/选项并自动运行一次完整链路。"""
    if not qid or qid not in get_system().q_by_id:
        qid = SAMPLES[0][1]
    q, a, b, c, d = load_sample(qid)
    return (q, a, b, c, d) + analyze(q, a, b, c, d)


def build_demo():
    """构建 Gradio Blocks 单页界面。"""
    try:
        system = get_system()
        first_q = system.q_by_id[SAMPLES[0][1]]
        init_q, init_opts = first_q["question"], list(first_q["options"])
    except Exception:
        init_q, init_opts = "", ["", "", "", ""]

    hero = (
        '<div style="padding:18px 24px;border-radius:16px;'
        'background:linear-gradient(120deg,#0f172a 0%,#1e3a8a 60%,#312e81 100%);'
        'color:#f8fafc;margin-bottom:16px;box-shadow:0 6px 20px rgba(15,23,42,.22);">'
        '<div style="font-size:23px;font-weight:800;letter-spacing:.5px;color:#f8fafc !important;">'
        '面向低资源语言的轻量检索增强推理系统</div>'
        '<div style="font-size:13px;color:#cbd5e1;margin-top:5px;">'
        'Belebele 阿萨姆语（asm_Beng）四选一问答 · 检索 → A* 路径 → 校准 → 决策 · 单页闭环</div>'
        '<div style="margin-top:12px;display:flex;flex-wrap:wrap;gap:8px;">'
        + "".join(
            f'<span style="padding:4px 11px;border-radius:999px;background:rgba(255,255,255,.12);'
            f'border:1px solid rgba(255,255,255,.28);font-size:12.5px;color:#e2e8f0 !important;">{esc(x)}</span>'
            for x in [
                "Char-TFIDF 检索", "轻量 A* 路径搜索", "小样本逻辑回归校准",
                "阈值拒答 + 证据引用", "纯 CPU · 零 API · 零 LLM",
            ]
        )
        + "</div></div>"
    )

    result_header = (
        '<div style="margin:0 0 10px 0;padding:9px 14px;border-radius:10px;'
        'background:linear-gradient(120deg,#0f172a,#1e3a8a);color:#f8fafc;">'
        '<div style="font-size:12px;font-weight:800;letter-spacing:1.5px;">核心结论 · RESULT</div>'
        '<div style="font-size:12px;color:#cbd5e1;margin-top:2px;">答案 / 拒答 · 校准置信度 vs 阈值 · 分阶段耗时</div>'
        '</div>'
    )

    with gr.Blocks(title="低资源语言轻量检索增强推理系统 DEMO") as demo:
        gr.HTML(hero)
        gr.HTML('<style>.run-row{justify-content:flex-end !important;gap:8px;}</style>')

        # 顶部：输入区（左）+ 核心结论（右，结果优先）
        with gr.Row(equal_height=False):
            with gr.Column(scale=7):
                gr.HTML(section_title("1", "输入区", "切换预置样例自动运行；或手动编辑后点击「开始分析」"))
                sample_dd = gr.Dropdown(
                    choices=[(label, qid) for label, qid, _ in SAMPLES],
                    value=SAMPLES[0][1],
                    label="预置典型样例（切换后自动填充并运行）")
                q_box = gr.Textbox(label="问题（阿萨姆语）", lines=3, value=init_q)
                with gr.Row():
                    a_box = gr.Textbox(label="选项 A", lines=2, value=init_opts[0])
                    b_box = gr.Textbox(label="选项 B", lines=2, value=init_opts[1])
                with gr.Row():
                    c_box = gr.Textbox(label="选项 C", lines=2, value=init_opts[2])
                    d_box = gr.Textbox(label="选项 D", lines=2, value=init_opts[3])
                with gr.Row(elem_classes=["run-row"]):
                    run_btn = gr.Button("开始分析（重新运行当前输入）", variant="primary")
            with gr.Column(scale=5):
                gr.HTML(result_header)
                decision_html = gr.HTML(f'<div style="{CARD}color:#64748b;">载入示例后自动显示最终决定。</div>')
                llm_compare_html = gr.HTML(f'<div style="{CARD}color:#64748b;">载入示例后自动显示 LLM 对照。</div>')
                timing_md = gr.Markdown("")

        # 详情分区：Tab 折叠，减少纵向滚动
        with gr.Tabs():
            with gr.Tab("① 检索证据"):
                retrieval_html = gr.HTML(f'<div style="{CARD}color:#64748b;">载入示例后自动显示检索结果。</div>')
            with gr.Tab("② A* 路径"):
                path_html = gr.HTML(f'<div style="{CARD}color:#64748b;">载入示例后自动显示路径。</div>')
                path_df = gr.Dataframe(headers=PATH_COLS, value=pd.DataFrame(columns=PATH_COLS),
                                       interactive=False, wrap=True,
                                       column_widths=["7%", "6%", "8%", "18%", "12%", "10%", "39%"])
            with gr.Tab("③ 校准与决策"):
                calibration_html = gr.HTML(f'<div style="{CARD}color:#64748b;">载入示例后自动显示校准信息。</div>')
                with gr.Accordion("查看 9 维校准特征明细（不泄漏标签）", open=False):
                    features_df = gr.Dataframe(headers=FEAT_COLS, value=pd.DataFrame(columns=FEAT_COLS),
                                               interactive=False, wrap=True,
                                               column_widths=["60%", "40%"])
            with gr.Tab("④ 引用与风险"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=7):
                        citations_html = gr.HTML(f'<div style="{CARD}color:#64748b;">载入示例后自动显示引用。</div>')
                    with gr.Column(scale=5):
                        risk_html = gr.HTML(f'<div style="{CARD}color:#64748b;">载入示例后自动显示风险标记。</div>')

        gr.HTML(
            '<div style="font-size:12px;color:#64748b;margin:14px 0 4px 0;border-top:1px solid #e2e8f0;padding-top:8px;">'
            "说明：本页仅调用本地 CPU 推理链路（无任何 LLM/API）；校准器在 dev_calib(101 题) 上拟合，"
            "拒答阈值在 dev_threshold(80 题) 上选择；示例题目来自 test 集，仅用于演示，不参与任何调参。</div>"
        )

        display_outputs = [
            decision_html, retrieval_html, path_html, path_df,
            calibration_html, features_df, citations_html, risk_html, timing_md,
            llm_compare_html,
        ]
        input_outputs = [q_box, a_box, b_box, c_box, d_box]

        # 页面首次加载：自动填充并运行示例 1
        demo.load(load_and_analyze, inputs=[sample_dd], outputs=input_outputs + display_outputs)
        # 切换样例：自动填充并运行
        sample_dd.change(load_and_analyze, inputs=[sample_dd], outputs=input_outputs + display_outputs)
        # 手动修改后点击运行
        run_btn.click(analyze, inputs=input_outputs, outputs=display_outputs)
    return demo


if __name__ == "__main__":
    demo = build_demo()
    port = int(os.environ.get("PORT", "7860"))
    demo.launch(
        server_name=os.environ.get("SERVER_NAME", "127.0.0.1"),
        server_port=port, inbrowser=False, show_error=True,
    )

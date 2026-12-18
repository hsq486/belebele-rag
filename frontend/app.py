# -*- coding: utf-8 -*-
"""Gradio 前端 DEMO（FR-11 / E6）。

展示完整链路：问题→检索候选→路径树→校准特征/置信度→答案/拒答→证据引用。
纯 CPU、零 API、零 LLM；首次打开会加载索引并拟合校准器（约数秒）。

运行:
    python frontend/app.py
    浏览器打开 http://127.0.0.1:7860
"""
import os
import sys
from pathlib import Path

import pandas as pd
import gradio as gr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import RagSystem

_SYSTEM = None

SAMPLES = [
    ("示例 1：正常回答（asm_q0125）", "asm_q0125"),
    ("示例 2：低置信度拒答（asm_q0084）", "asm_q0084"),
    ("示例 3：否定型问题（asm_q0112）", "asm_q0112"),
    ("示例 4：正常回答（asm_q0614）", "asm_q0614"),
]
RET_COLS = ["排名", "passage_id", "检索分", "在选中路径", "摘要"]
FEAT_COLS = ["特征", "取值"]


def get_system():
    global _SYSTEM
    if _SYSTEM is None:
        _SYSTEM = RagSystem(root=ROOT)
    return _SYSTEM


def load_sample(qid):
    q = get_system().q_by_id[qid]
    opts = q["options"]
    return q["question"], opts[0], opts[1], opts[2], opts[3]


def _error_outputs(msg):
    return (f"### ⚠️ 输入有误\n{msg}", "—",
            pd.DataFrame(columns=RET_COLS), "—",
            pd.DataFrame(columns=FEAT_COLS), "—")


def analyze(question, opt_a, opt_b, opt_c, opt_d):
    """执行完整链路并组织展示内容。"""
    try:
        system = get_system()
        res = system.answer(question, [opt_a, opt_b, opt_c, opt_d], question_id="demo")
    except Exception as e:  # 防御：任何异常都给出可读信息，不崩溃（NFR-05）
        return _error_outputs(f"`{type(e).__name__}: {e}`")

    if not res.get("ok"):
        return _error_outputs(res.get("error", "未知错误"))

    if res["abstain"]:
        answer_md = (
            f"## ⛔ 拒答\n校准置信度 **{res['confidence']:.4f}** 低于阈值 **{res['threshold']:.4f}**，"
            f"系统不输出答案。\n\n（若强制回答，预测选项为 **{res['predicted_option']}**：{res['predicted_option_text']}）"
        )
    else:
        answer_md = (
            f"## ✅ 答案：选项 {res['selected_option']}\n"
            f"**{res['selected_option_text']}**\n\n"
            f"校准置信度 **{res['confidence']:.4f}**（阈值 **{res['threshold']:.4f}**）"
        )
    answer_md += (
        f"\n\n> 否定型问题：{'是（已做极性反转）' if res['negated'] else '否'}｜"
        f"路径长度 {res['path_length']}｜扩展节点 {res['node_count']}"
    )

    # 证据引用（选中路径上的证据句）
    cit_lines = []
    for node in res["path"]:
        pid = node.get("passage_id", "")
        snip = (node.get("evidence_snippet") or "").replace("\n", " ")
        cit_lines.append(f"**[{pid}]**（路径深度 {node.get('depth')}）\n> {snip}")
    citation_md = "\n\n".join(cit_lines) if cit_lines else "（无可用证据）"

    # 检索候选
    ret_rows = [{
        "排名": r["rank"],
        "passage_id": r["passage_id"],
        "检索分": r["score"],
        "在选中路径": "✓" if r["in_path"] else "",
        "摘要": r["preview"],
    } for r in res["retrieved"]]
    retrieval_df = pd.DataFrame(ret_rows, columns=RET_COLS)

    # 路径树
    if res["path"]:
        lines = ["```text", "ROOT (question)"]
        for node in res["path"]:
            indent = "  " * max(int(node.get("depth", 1)), 1)
            snip = (node.get("evidence_snippet") or "").replace("\n", " ")[:80]
            lines.append(
                f"{indent}└─ {node.get('node_id')} [{node.get('passage_id')}] "
                f"f={node.get('score')} :: {snip}")
        lines.append("```")
        path_md = "\n".join(lines)
    else:
        path_md = "（无路径）"

    # 校准特征
    feat_rows = [{"特征": k, "取值": v} for k, v in res["features"].items()]
    features_df = pd.DataFrame(feat_rows, columns=FEAT_COLS)

    # 耗时与缓存
    t = res["timings_ms"]
    cache_text = "是（答案缓存）" if res.get("cache_hit") else (
        "部分（检索缓存）" if res.get("retrieval_cache_hit") else "否")
    timing_md = (
        f"缓存命中：**{cache_text}**  \n"
        f"检索 {t.get('retrieval', 0.0):.2f} ms ｜ A* 搜索 {t.get('search', 0.0):.2f} ms ｜ "
        f"特征 {t.get('features', 0.0):.3f} ms ｜ 校准 {t.get('calibration', 0.0):.2f} ms ｜ "
        f"决策 {t.get('decision', 0.0):.3f} ms ｜ 总计 {t.get('total', 0.0):.2f} ms"
    )
    return answer_md, citation_md, retrieval_df, path_md, features_df, timing_md


def build_demo():
    """构建 Gradio Blocks 界面（可在测试中直接调用，无需启动服务器）。"""
    try:
        system = get_system()
        first = system.q_by_id[SAMPLES[0][1]]
        init_q = first["question"]
        init_opts = list(first["options"])
    except Exception:
        init_q, init_opts = "", ["", "", "", ""]

    with gr.Blocks(title="低资源语言轻量检索增强推理系统 DEMO") as demo:
        gr.Markdown(
            "# 面向低资源语言的轻量检索增强推理系统（Belebele 阿萨姆语）\n"
            "纯 CPU ｜ 零 API ｜ 零 LLM ｜ Char-TFIDF 检索 + 轻量 A* 路径搜索 + 逻辑回归校准 + 阈值拒答"
        )
        with gr.Row():
            with gr.Column(scale=5):
                sample_dd = gr.Dropdown(
                    choices=[(label, qid) for label, qid in SAMPLES],
                    value=SAMPLES[0][1], label="示例题目（test 集）")
                load_btn = gr.Button("载入示例")
                q_box = gr.Textbox(label="问题（阿萨姆语）", lines=3, value=init_q)
                with gr.Row():
                    a_box = gr.Textbox(label="选项 A", lines=2, value=init_opts[0])
                    b_box = gr.Textbox(label="选项 B", lines=2, value=init_opts[1])
                with gr.Row():
                    c_box = gr.Textbox(label="选项 C", lines=2, value=init_opts[2])
                    d_box = gr.Textbox(label="选项 D", lines=2, value=init_opts[3])
                run_btn = gr.Button("开始分析", variant="primary")
            with gr.Column(scale=7):
                answer_md = gr.Markdown("### 结果\n点击「开始分析」查看答案/拒答、置信度与证据引用。")
                timing_md = gr.Markdown("")
                with gr.Tabs():
                    with gr.Tab("证据引用"):
                        citation_md = gr.Markdown("—")
                    with gr.Tab("检索候选（top-5）"):
                        retrieval_df = gr.Dataframe(
                            headers=RET_COLS,
                            value=pd.DataFrame(columns=RET_COLS),
                            interactive=False, wrap=True)
                    with gr.Tab("路径树"):
                        path_md = gr.Markdown("—")
                    with gr.Tab("校准特征"):
                        features_df = gr.Dataframe(
                            headers=FEAT_COLS,
                            value=pd.DataFrame(columns=FEAT_COLS),
                            interactive=False)

        load_btn.click(load_sample, inputs=[sample_dd],
                       outputs=[q_box, a_box, b_box, c_box, d_box])
        sample_dd.change(load_sample, inputs=[sample_dd],
                         outputs=[q_box, a_box, b_box, c_box, d_box])
        run_btn.click(
            analyze,
            inputs=[q_box, a_box, b_box, c_box, d_box],
            outputs=[answer_md, citation_md, retrieval_df, path_md, features_df, timing_md],
        )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    port = int(os.environ.get("PORT", "7860"))
    demo.launch(server_name=os.environ.get("SERVER_NAME", "127.0.0.1"),
                server_port=port, inbrowser=False, show_error=True)

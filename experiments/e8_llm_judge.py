# -*- coding: utf-8 -*-
"""E8：LLM 零样本判题对照实验（deepseek-flash）。

目的：检验「选项↔证据」语义判断能否突破现有字符级链路（test 强制准确率 0.3514）的天花板。
LLM 零样本（不接触任何标签），输入 = 问题 + 四选项 + Char-TFIDF top-5 完整证据段落，
输出 A/B/C/D 与置信度。结果作为「LLM 上界/对照」与零 API 主链路对比，不改动主系统。

用法：
    python experiments/e8_llm_judge.py --pilot 3    # 先试点 3 题验证连通与解析
    python experiments/e8_llm_judge.py              # 全量 test 185 题
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.retrieval.char_tfidf import CharTFIDFRetriever
from src.search.matching import is_negation_question

PROC = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"
OPT = ["A", "B", "C", "D"]
TOP_K = 5

# deepseek-flash 保守价格（人民币 / 百万 tokens，高峰、缓存未命中）
PRICE_IN = 2.0
PRICE_OUT = 8.0

SYSTEM_PROMPT = (
    "你是低资源语言（阿萨姆语）四选一阅读理解的判题助手。"
    "给定一个问题、四个选项和若干检索到的证据段落，请依据证据选出最可能正确的选项。"
    "只能依据给定证据判断，不得使用外部知识；若证据不足或相互矛盾，选择你认为最可能的选项。"
    "只输出一个 JSON 对象，不要输出任何其它文字。"
)


def load_env() -> dict:
    env = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    for k in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"):
        env[k] = os.environ.get(k, env.get(k, ""))
    return env


def build_user_prompt(q: dict, retrieved, p_by_id: dict) -> str:
    lines = [f"问题（阿萨姆语）：{q['question']}", "选项："]
    for i, k in enumerate(OPT):
        lines.append(f"{k}. {q['options'][i]}")
    lines.append("证据段落：")
    for rank, (pid, _sc) in enumerate(retrieved, 1):
        lines.append(f"[{rank}] {p_by_id[pid]}")
    lines.append(
        '请只输出 JSON：{"selected_option": "A|B|C|D", "confidence": 0.0, "reason": "不超过30词"}'
    )
    return "\n".join(lines)


def parse_answer(content: str):
    if not content:
        return None
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.DOTALL).strip()
    try:
        data = json.loads(content)
    except Exception:
        data = None
    if isinstance(data, dict):
        for key in ("selected_option", "answer", "option", "choice"):
            v = data.get(key)
            if v is not None and str(v).strip():
                ch = str(v).strip().upper()[:1]
                if ch in OPT:
                    return ch
    m = re.search(r'"selected_option"\s*:\s*"([A-Da-d])"', content)
    if m:
        return m.group(1).upper()
    return None


def call_api(env: dict, messages, retries: int = 3):
    url = env["DEEPSEEK_BASE_URL"].rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {env['DEEPSEEK_API_KEY']}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": env["DEEPSEEK_MODEL"],
        "messages": messages,
        "temperature": 0.0,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if resp.status_code == 200:
                return resp.json()
            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code in (429, 500, 502, 503):
                time.sleep(2 * (attempt + 1))
                continue
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last_err or "unknown error")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0, help="只跑前 N 题试点")
    args = ap.parse_args()

    env = load_env()
    if not env.get("DEEPSEEK_API_KEY") or env["DEEPSEEK_API_KEY"].startswith("sk-xxx"):
        print("未配置 DEEPSEEK_API_KEY，请在项目根目录 .env 中填入真实 key。")
        return

    def loadjl(p):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    questions = loadjl(PROC / "questions.jsonl")
    passages = loadjl(PROC / "passages.jsonl")
    splits = json.load(open(PROC / "splits.json", encoding="utf-8"))
    q_by_id = {q["question_id"]: q for q in questions}
    p_by_id = {p["passage_id"]: p["text"] for p in passages}
    passage_list = [(p["passage_id"], p["text"]) for p in passages]

    test_ids = list(splits["test"])
    if args.pilot:
        test_ids = test_ids[:args.pilot]

    print(f"模型 {env['DEEPSEEK_MODEL']} | 题数 {len(test_ids)} | base {env['DEEPSEEK_BASE_URL']}")
    print("构建 Char-TFIDF 检索索引 ...")
    char = CharTFIDFRetriever(passage_list, ngram_range=(3, 5))
    char.build_index()

    records = []
    total_in = total_out = 0
    t0 = time.perf_counter()
    for idx, qid in enumerate(test_ids, 1):
        q = q_by_id[qid]
        negated = bool(is_negation_question(q["question"]))
        try:
            retrieved = char.search(q["question"], TOP_K)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(q, retrieved, p_by_id)},
            ]
            data = call_api(env, messages)
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            pin = int(usage.get("prompt_tokens", 0))
            pout = int(usage.get("completion_tokens", 0))
            total_in += pin
            total_out += pout
            sel = parse_answer(content)
            correct = bool(sel and sel == q["correct_option"])
            records.append({
                "qid": qid, "pred": sel, "gold": q["correct_option"],
                "correct": correct, "parsed": sel is not None,
                "negated": negated, "prompt_tokens": pin, "completion_tokens": pout,
                "content": content[:200], "error": None,
            })
            mark = "✓" if correct else ("✗" if sel else "?解析失败")
            print(f"[{idx}/{len(test_ids)}] {qid} pred={sel} gold={q['correct_option']} {mark} "
                  f"(in={pin} out={pout})")
            if args.pilot:
                print(f"    content: {content[:160]}")
        except Exception as e:
            records.append({
                "qid": qid, "pred": None, "gold": q["correct_option"],
                "correct": False, "parsed": False, "negated": negated,
                "prompt_tokens": 0, "completion_tokens": 0,
                "content": "", "error": str(e)[:200],
            })
            print(f"[{idx}/{len(test_ids)}] {qid} ERROR {type(e).__name__}: {str(e)[:120]}")

    dt = time.perf_counter() - t0
    n = len(records)
    parsed_n = sum(1 for r in records if r["parsed"])
    correct_n = sum(1 for r in records if r["correct"])
    acc = correct_n / n if n else 0.0
    cost = total_in / 1e6 * PRICE_IN + total_out / 1e6 * PRICE_OUT

    # 分层：否定题 / 肯定题
    neg = [r for r in records if r["negated"]]
    pos = [r for r in records if not r["negated"]]
    neg_acc = sum(1 for r in neg if r["correct"]) / len(neg) if neg else 0.0
    pos_acc = sum(1 for r in pos if r["correct"]) / len(pos) if pos else 0.0

    print("\n" + "=" * 66)
    print(f"LLM 零样本判题（test）：准确率 {acc:.4f}（{correct_n}/{n}）")
    print(f"  否定题 {len(neg)} 题 acc={neg_acc:.4f}；肯定题 {len(pos)} 题 acc={pos_acc:.4f}")
    print(f"  JSON 解析率 {parsed_n}/{n}")
    print(f"  token：输入 {total_in}，输出 {total_out}；估算成本 ¥{cost:.4f}（flash 高峰价）")
    print(f"  耗时 {dt:.1f} s（约 {dt / max(n, 1):.1f} s/题）")
    print("=" * 66)

    # 全量时保存结果
    if not args.pilot:
        result = {
            "experiment": "E8 LLM 零样本判题对照",
            "model": env["DEEPSEEK_MODEL"],
            "split": "test",
            "n_questions": n,
            "retrieval": "Char-TFIDF top-5 完整证据",
            "temperature": 0.0,
            "accuracy": round(acc, 4),
            "negated_accuracy": round(neg_acc, 4),
            "positive_accuracy": round(pos_acc, 4),
            "parse_rate": round(parsed_n / n, 4) if n else 0.0,
            "prompt_tokens": total_in,
            "completion_tokens": total_out,
            "cost_cny_est": round(cost, 4),
            "records": records,
        }
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULT_DIR / "e8_llm_judge.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"结果已保存: {out_path}")


if __name__ == "__main__":
    main()

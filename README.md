# 面向低资源语言的轻量检索增强推理系统

基于 Belebele 阿萨姆语（`asm_Beng`）平行评测的**检索增强四选一问答系统**，采用**轻量判别式**路线：以 Char-TFIDF（BM25 / RRF 作为 E1 对照）检索证据池 + 轻量 A* 路径搜索（非 LLM 启发式，选项—证据字符 n-gram 匹配 + 否定型问题极性反转）+ 小样本逻辑回归校准 + 阈值拒答与证据引用。**纯 CPU、零 API、零 LLM、零 GPU**，为课程论文（主线 C）提供可复现、可评估的完整闭环。

## 项目结构

```
.
├── data/                 # 原始数据(raw)与处理后数据(processed)
├── src/                  # 核心代码
│   ├── data/             # 数据加载、校验、划分
│   ├── retrieval/        # BM25 / Char-TFIDF / Hybrid(RRF) / Dense(可选对照)
│   ├── search/           # 轻量 A* 路径搜索（非 LLM 启发式）
│   ├── calibration/      # 特征提取与逻辑回归校准
│   ├── decision/         # 拒答与证据引用决策
│   ├── eval/             # 指标计算与评估
│   └── llm/              # （预留，主实验不调用）
├── prompts/optional/     # 可选提示词（默认不启用，P1/P3~P7）
├── configs/              # 实验配置
├── experiments/          # 实验脚本（E0~E7）
├── scripts/              # 数据下载、运行脚本
├── frontend/             # Gradio DEMO
└── results/              # 实验结果
```

## 环境搭建

```bash
conda create -n belebele-rag python=3.10 -y
conda activate belebele-rag
pip install -r requirements.txt
```

## 下载并准备数据

```bash
python scripts/download_data.py     # 下载 Belebele asm_Beng / eng_Latn 到 data/raw
python scripts/prepare_data.py      # 加载校验、去重、按 passage 划分，输出统计报告
```

## 运行实验

```bash
python experiments/e0_oracle.py    # E0 数据统计与 Oracle passage 上界诊断
python experiments/e1_retrieval.py # E1 检索对比（BM25 / Char-TFIDF / Hybrid / Dense）
python experiments/e2_main.py      # E2 端到端主对比（5 个主系统，test 集）
python experiments/e3_ablation.py  # E3 消融实验（去 A*/去校准/去拒答/替换检索基底 + 搜索预算扫描）
python experiments/e4_calibration.py  # E4 校准与拒答专项（可靠性图/阈值 sweep/风险-覆盖/学习曲线）
python experiments/e5_review.py       # E5 50 题人工错误审查（分层抽样，导出审查表 CSV/JSON）
python experiments/e6_efficiency.py   # E6 效率统计（分阶段耗时/缓存命中/健壮性检查）
python experiments/e7_robustness.py   # E7 可选鲁棒性小测（正确段落挤出 top-k / 错误证据注入）
python experiments/proto_ranker.py    # 探索性原型（仅 dev 验证）：train 拟合轻量选项打分器
```

## 运行前端 DEMO（Gradio，E6）

```bash
conda activate belebele-rag
python frontend/app.py
# 或：D:\Anaconda\envs\belebele-rag\python.exe frontend/app.py
# 浏览器打开 http://127.0.0.1:7860（首次启动约 6 秒建索引并拟合校准器）
```

单页故障复盘式布局，自上而下对应完整闭环（评审看画面即可确认系统行为，无需读代码）：

1. **输入区**：3 个预置典型 test 样例（切换后自动填充并运行：正常回答 `asm_q0125`、低置信度拒答 `asm_q0084`、否定型问题 `asm_q0112`），也可手动编辑问题与 A–D 选项后点「开始分析」；
2. **检索结果区**：Char-TFIDF top-k passage（ID、检索分、片段文本），黄色高亮 A* 选中路径上的证据句，绿色左边框标记进入选中路径的证据；
3. **A* 路径搜索区**：简化路径树 + 节点表（深度、节点、动作、passage ID、启发式 f、证据句），并显示路径长度、扩展节点数与搜索预算；
4. **校准与决策区**：原始选项分数条形图、原始置信度 vs 校准后置信度（同一阈值红线）、拒答阈值与最终决定（选项 A–D 或 `⛔ 拒答 ABSTAIN`）；折叠面板可查看 9 维校准特征明细；
5. **引用与风险区**：最终引用的 evidence IDs / 证据句，以及冲突、低证据、接近阈值、检索歧义、否定型问题等风险标记；
6. 底部计时栏：缓存命中状态与检索 / A* 搜索 / 特征 / 校准 / 决策分阶段耗时。

空问题或缺少选项时返回可读错误占位，不崩溃。运行需使用 `belebele-rag` 环境；若在 base 环境运行会因缺少 `gradio` 报 `ModuleNotFoundError`。

**≤1 分钟 DEMO 录制建议**（切换样例即自动运行，无需手动点按钮）：
1. 页面打开即自动运行「示例 1｜正常回答」，展示 `✅ 回答：选项 B（New Zealand）`、校准置信度 0.4264 ≥ 阈值 0.3019、检索区高亮证据句、路径树与引用（约 15 秒）；
2. 切换「示例 2｜低置信度拒答」，展示 `⛔ 拒答（ABSTAIN）`、置信度 0.2859 < 阈值 0.3019、风险区“低置信度拒答”标记与“强制预测仅供审查”说明（约 15 秒）；
3. 切换「示例 3｜否定型问题」，展示“否定型问题：是（已做极性反转）”及答对选项 D、校准置信度 0.3515 ≥ 阈值（约 15 秒）；
4. 点「开始分析（重新运行当前输入）」展示缓存命中（热缓存 < 1 ms），展开「查看 9 维校准特征明细」查看特征表（约 10 秒）。

## 已完成结果概览

- **E0（数据统计与上界）**：900 题 / 488 条唯一 passage，划分无 passage 重叠；test 上 Oracle passage 确定性匹配准确率约 0.319（随机 0.25），说明纯字符匹配链路上界有限，需要校准与拒答兜底。
- **E1（检索对比，test）**：Char-TFIDF 最优（R@1=0.5081, R@10=0.8324）；等权/加权 RRF 均低于 Char-TFIDF 单独，因此主系统检索基底采用 Char-TFIDF，RRF 作为 E1 发现保留。
- **E2（端到端主对比，test 185 题）**：BM25+单次匹配 0.2757；Char-TFIDF+单次匹配 0.2919；Char-TFIDF+A* 0.3514；+逻辑回归校准后 ECE 0.5155→0.1182、Brier 0.4988→0.2412；Full（+拒答，阈值 0.3019）Coverage 0.6162、Selective Accuracy 0.3772（不拒答 0.3514）。
- **E3（消融，test 185 题）**：去 A* 后强制回答准确率 0.3514→0.2919；去校准后 ECE 0.1182→0.5155、Brier 0.2412→0.4988（准确率不变），且 Selective Accuracy 降至 0.3621；去拒答后 Coverage 1.0、Selective Accuracy 0.3514；替换检索基底为 BM25 后强制回答准确率 0.3405。搜索预算扫描显示 depth=2/branching=3 最优（0.3568，差异在置信区间内），默认 depth=3/branching=5/max_nodes=60 在效果与开销间折中。
- **E4（校准与拒答专项）**：test 上未校准置信度平均 0.8668（过度自信）、ECE=0.5155、Brier=0.4988，逻辑回归校准后平均置信度 0.3548、ECE=0.1182、Brier=0.2412；阈值 sweep 在 dev_threshold 选 t=0.3019（dev Coverage 0.700、SelAcc 0.3393），test 同阈值 Coverage 0.6162、SelAcc 0.3772；学习曲线（dev_threshold 评估）ECE 从 n=10 的 0.2913 收敛到 n=101 的 0.1646（n≥60 后趋平）。图见 `results/figures/e4_*.png`。
- **E5（50 题人工审查）**：按系统行为分层抽 50 题（seed=42），正确段落进 top-5 为 39/50；错误类型：evidence_mismatch 16、correct 12、abstain_appropriate 13、abstain_overcautious 6、retrieval_miss 3、polarity_error 0；19 题错误回答中 16 题是正确段落已检索到但选项—证据匹配失败。审查表见 `results/e5_review.csv`（标注源 `results/e5_manual_labels.json`），详情见 `results/e5_review.json`。
- **探索性原型（附录/未来工作，未切换主系统）**：用 train 534 题训练选项级逻辑回归/GBDT 打分器（17 维字符/IDF/句级/数值/长度特征，仅在 dev 验证，未触碰 test）。最佳逻辑回归 dev=0.3481，与现有 A* 在 dev 上的 0.3481 持平，远低于预设切换门槛 0.45；GBDT 过拟合（train 0.985 / dev 0.309）。结论：保留现有主系统，将该原型作为“学习型选项打分器收益有限”的探索性发现。见 `results/proto_ranker_dev.json`。
- **E6（效率统计与 DEMO）**：test 185 题冷启动平均 29.87 ms/题（中位 29.85、P95 39.04，吞吐约 33.5 题/秒）；分阶段：检索 1.75 ms、A* 27.53 ms、特征 0.031 ms、校准 0.470 ms、决策 0.003 ms；平均路径长 1.82、扩展节点 59.0。二次相同输入缓存命中 185/185、热缓存中位 0.075 ms（约 398 倍加速）；同问题不同选项时检索缓存 20/20 命中；健壮性检查 6/6 通过；系统加载（建索引+校准+选阈值）约 6.0 s。Gradio 前端见 `frontend/app.py`，结果见 `results/e6_efficiency.json`。
- **E7（可选鲁棒性小测，test 185 题，校准器/阈值不变）**：clean 错误率 0.3838、拒答率 0.3838、SelAcc 0.3772；正确段落挤出 top-k（gold_out，137 题证据被改）拒答率升至 0.5514、错误率降至 0.2973、强制准确率 0.3514→0.2595；非证据段落替换 top-1（wrong_top1，94 题被改）拒答率 0.6703、错误率 0.2162；对抗性错误证据注入（adversarial，185 题）错误率飙升至 0.7946、拒答率仅 0.0811（非否定题错误率 0.9265，否定题 0.4286）。误拒率（扰动后拒答且 clean 曾答对）：gold_out 0.3721、wrong_top1 0.4884、adversarial 0.0000。结果见 `results/e7_robustness.json`。
- **E8（LLM 零样本判题对照，deepseek-flash，test 185 题，仅作能力上界、不进入主系统）**：输入 Char-TFIDF top-5 证据 + 四选项，temperature=0，JSON 解析率 100%（185/185）。准确率 0.7946（147/185），否定题 0.8163、肯定题 0.7868，为字符链路 0.3514 的 2.26 倍（+44.3 个百分点）；对比字符匹配 Oracle 上界 0.3189，验证主瓶颈在选项—证据语义匹配。单题约 3.1 s，累计 API 成本约 ¥1.34。结果见 `results/e8_llm_judge.json`。
- 详见 `results/e0_oracle.json`、`results/e1_retrieval.json`、`results/e2_main.json`、`results/e3_ablation.json`、`results/e4_calibration.json`、`results/e5_review.json`、`results/e6_efficiency.json`、`results/e7_robustness.json`、`results/e8_llm_judge.json`。

## 说明

- 主实验纯 CPU、零 API、零 LLM；检索/路径/校准为毫秒至秒级（E8 为可选的 LLM 上界对照，仅用 API、不进入主系统）。
- 固定同一数据划分、同一 top-k、同一随机种子（见 `configs/base.yaml`）。
- 英语平行版仅用于 50 题人工错误审查，不进入主系统推理。
- `prompts/optional/` 为可选扩展（默认不启用），不进入主实验。

# 面向低资源语言的轻量检索增强推理系统

基于 Belebele 阿萨姆语（`asm_Beng`）平行评测的**检索增强四选一问答系统**，采用**轻量判别式**路线：BM25 / 字符 n-gram TF-IDF / RRF 混合检索 + 轻量 A* 路径搜索（非 LLM 启发式）+ 小样本逻辑回归校准 + 拒答与证据引用。**纯 CPU、零 API、零 LLM、零 GPU**，为课程论文（主线 C）提供可复现、可评估的完整闭环。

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
python experiments/e1_retrieval.py  # E1 检索对比（BM25 / Char-TFIDF / Hybrid / Dense）
```

## 说明

- 主实验纯 CPU、零 API、零 LLM；检索/路径/校准为毫秒至秒级。
- 固定同一数据划分、同一 top-k、同一随机种子（见 `configs/base.yaml`）。
- 英语平行版仅用于 50 题人工错误审查，不进入主系统推理。
- `prompts/optional/` 为可选扩展（默认不启用），不进入主实验。

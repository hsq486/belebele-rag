# 面向低资源语言的检索增强推理系统

基于 Belebele 阿萨姆语（`asm_Beng`）平行评测的**检索增强四选一问答系统**，实现「轻量 A* 路径搜索 + 小样本特征校准 + 拒答与证据引用」，为课程论文（主线 C）提供可复现、可评估的完整闭环。

## 项目结构

```
.
├── data/                 # 原始数据(raw)与处理后数据(processed)
├── src/                  # 核心代码
│   ├── data/             # 数据加载、校验、划分
│   ├── retrieval/        # BM25 / Dense / Hybrid 检索
│   ├── search/           # 轻量 A* 路径搜索（MCTS 可选）
│   ├── calibration/      # 特征提取与小样本校准
│   ├── decision/         # 拒答与证据引用决策
│   ├── eval/             # 指标计算与评估
│   └── llm/              # LLM 调用客户端与缓存
├── prompts/              # 提示词模板 P1_v1.0.txt ~ P7_v1.0.txt
├── configs/              # 实验配置
├── experiments/          # 实验脚本（E0~E7）
├── scripts/              # 数据下载、运行脚本
├── frontend/             # Streamlit DEMO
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

## 说明

- 主实验固定同一 LLM、同一 prompt 模板、同一 top-k、同一随机种子（见 `configs/base.yaml`）。
- 英语平行版仅用于人工错误审查与 LLM 辅助评审，不进入主系统推理。

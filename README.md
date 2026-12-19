# KG-HMAR: 融合启发式图谱搜索与对比检索增强的可信多跳推理框架

华南农业大学 2026 秋学期《人工智能》期末课程论文与系统实现项目。

## 项目简介

本项目围绕“知识图谱多跳推理的搜索效率、小样本噪声鲁棒性与生成幻觉抑制”这一核心科学问题，在中医脾胃辨证知识图谱（159 节点、296 条有向加权边、43 项症状、43 条产生式规则、10 种证型框架、99 条语义三元组）上设计并实现了端到端可信多跳推理框架 **KG-HMAR**，将五次课堂报告的核心技术统一为“问题—方法—验证”的完整闭环：

1. **知识图谱表示与冲突感知 (`src/kg_builder.py`)**：构建“症状 → 规则/病机 → 证型 → 治法 → 代表方”有向加权多跳图谱，结合症状 IDF 权重、字符 N-gram 与领域语义嵌入及寒热体征冲突检测。
2. **混合启发式多跳路径搜索 (`src/path_search.py`)**：融合语义引导 A* 启发式搜索（带 Noisy-OR 路径汇聚与目标剪枝）与 UCB1 蒙特卡洛树搜索（MCTS），兼顾搜索剪枝效率与噪声鲁棒性。
3. **小样本特征校准与遗传算法联合优化 (`src/ga_calibration.py`)**：提出融合图谱先验的自适应收缩协方差原型校准器，并在独立验证集上通过实数编码遗传算法联合优化五路融合权重与温度系数 $\tau$（适应度综合 Top-1、MRR 与期望校准误差 ECE）。
4. **对比式检索增强与三层幻觉抑制 (`src/contrastive_rag.py`)**：引入同症候混淆/寒热对立/远端背景三类难负例执行 InfoNCE 边际重排，并通过“图谱三元组锚定 + 语义一致性 + 寒热冲突与低置信安全拒答”三层护栏阻断高风险幻觉。
5. **前后端交互系统 (`web_app.py`, `web/index.html`)**：提供可视化症状录入、实时多跳证据链展示、声明级核验标签（已支持/无锚点拦截/寒热冲突）与基准实验看板。

## 快速运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行五组可复现实验（生成 results/experiment_results.json 及 5 份 CSV）
python src/experiments.py

# 3. 绘制 5 张 300-DPI 论文插图（输出至 figures/）
python src/plot_figures.py

# 4. 启动 Flask 交互式前后端系统（访问 http://127.0.0.1:5050）
python web_app.py
```

## 目录结构

```text
TCM-KG-Hybrid-RAG/
├── src/
│   ├── knowledge_base.py      # 冻结中医脾胃知识库（43症状/43规则/10证型/99三元组）
│   ├── case_generator.py      # 500例合成基准生成、多维噪声扰动与无泄漏分层划分
│   ├── kg_builder.py          # 多跳知识图谱构建、语义嵌入与寒热冲突检测
│   ├── path_search.py         # BFS / A*(语义启发) / MCTS(UCB1) 多跳搜索引擎
│   ├── ga_calibration.py      # 小样本原型校准与遗传算法权重/温度联合优化
│   ├── contrastive_rag.py     # 难负例对比重排与三层幻觉抑制护栏
│   ├── pipeline.py            # KG-HMAR 全流程封装与 6 种基线/消融模式
│   ├── experiments.py         # E1~E5 五组可复现对比与消融实验脚本
│   └── plot_figures.py        # 300-DPI 科研插图绘制脚本
├── web/
│   └── index.html             # 交互式前端界面
├── web_app.py                 # Flask 后端 API 服务
├── results/                   # 实验 JSON 与 CSV 原始记录
├── figures/                   # 5 张高清科研图表
└── requirements.txt
```

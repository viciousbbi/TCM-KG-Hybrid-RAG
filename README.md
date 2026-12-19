# KG-HMAR: 融合启发式图谱搜索与对比检索增强的可信多跳推理框架

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask Web Demo](https://img.shields.io/badge/Web%20Demo-Flask%20%2B%20SVG-1B365D)](web_app.py)
[![Reproducible](https://img.shields.io/badge/Experiments-100%25%20Reproducible-2E7D32)](src/experiments.py)

> 华南农业大学 2026 秋学期《人工智能》期末课程论文与独立系统实现项目  
> **作者**：许婧言（202414510225，数学与信息学院（软件学院）软件工程专业） | **指导教师**：王美华 副教授  
> **论文题目**：《融合启发式图谱搜索与对比检索增强的可信多跳推理方法研究》（拟投期刊：《模式识别与人工智能》）

---

## 一、研究背景与核心创新

围绕知识图谱多跳推理走向高风险真实场景时的三大瓶颈——**搜索空间爆炸、小样本概率过自信、高相似干扰与冲突诱发幻觉**，本项目构建了一套完整的“算法—数据—压力仿真—安全评测—交互落地”闭环框架 **KG-HMAR**：

1. **异构领域知识图谱与无泄漏评测基准（`src/knowledge_base.py`, `src/case_generator.py`, `src/kg_builder.py`）**：构建 159 个异构节点、296 条有向加权边、43 项标准症状、43 条产生式规则、10 类证型与 99 条核心语义三元组；生成 500 例严格分层无泄漏病历（训练 264 / 验证 113 → 增广 339 / 测试 123）及多级噪声/寒热对抗测试协议。
2. **语义引导 A* + UCB1-MCTS 双引擎多跳路径搜索（`src/path_search.py`）**：A* 引入余弦语义启发函数与 Noisy-OR 路径汇聚，将噪声场景节点扩展数较 BFS 削减 **40.4%**；MCTS 通过 UCB1 探索-利用平衡补充随机化支路发现。
3. **小样本原型校准与遗传算法多目标联合优化（`src/ga_calibration.py`）**：引入图谱先验正则化类别原型与单案例 Min-Max 信号尺度对齐，通过 35 代实数编码遗传算法联合优化五路融合权重与温度系数 $\tau$，将验证集 ECE 由 `0.03291` 降至 `0.01424`。
4. **对比式检索增强（C-RAG）与三层声明安全护栏（`src/contrastive_rag.py`）**：构造同脏腑易混、语义近邻干扰与寒热极性对立三类困难负样本执行 InfoNCE 重排，并以“实体锚定检验 + 语义蕴含打分 + 寒热极性冲突与低置信拒答”精准拦截虚假声明与高风险对抗样本。
5. **前后端一体化可信推理原型系统（`web_app.py`, `web/index.html`）**：实时展示五路融合证据分解、Top-K 多跳路径、声明级核验标签（已支持/无锚点拦截/安全拒答）与 E1~E5 实验基准看板。

![KG-HMAR 总体架构图](figures/fig1_architecture.png)

---

## 二、核心实测性能汇总（Seed=2026，独立测试集 N=123）

| 方法 | 干净 Top-1 | 混合噪 Top-1 | 混合噪作答准确率 ↑ | 混合噪 MRR ↑ | 混合噪 ECE ↓ | 混合噪幻觉率 ↓ | 高噪困难幻觉率 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-MYCIN | 100.0% | 79.19% | 79.19% | 87.89% | 0.4036 | 20.81% | 38.05% |
| BFS-KG | 100.0% | 85.69% | 85.69% | 91.43% | 0.5362 | 14.31% | 34.31% |
| A*-Sem | 100.0% | 85.53% | 85.53% | 91.32% | 0.5352 | 14.47% | 34.15% |
| MCTS-Only | 100.0% | 85.53% | 85.53% | 91.24% | 0.5015 | 14.47% | 32.68% |
| NaiveBayes | 100.0% | 82.60% | 82.60% | 89.18% | 0.1139 | 17.40% | 35.29% |
| FewShot-Proto | 100.0% | 81.14% | 81.14% | 88.48% | 0.3638 | 18.86% | 38.38% |
| **KG-HMAR (Full)** | **100.0%** | **84.23%** | **87.60%** | **90.45%** | **0.0764** | **10.41%** | **20.00%** |

- **极致校准与安全**：混合噪 ECE 较 Rule-MYCIN 降低 **81.1%**、较 NaiveBayes 降低 **32.9%**；混合噪幻觉率降低 **50.0%**；L4 极端复合扰动幻觉率压缩至 **23.58%**（对比基线 43.6%~45.0%）。
- **实时与低资源优势**：端到端单次推理延迟 **7.634 ms**（>130 qps）；1-shot 极小样本（仅 10 例训练病历）仍达到 **89.88%** 作答准确率与 **0.0648** ECE。

### 实验结果与系统运行界面一览

| 主对比与模块消融（E1 & E2） | 多级噪声与 L4 极限压力测试（E3） |
| :---: | :---: |
| ![E1 & E2](figures/fig2_main_ablation.png) | ![E3](figures/fig3_robustness_hallucination.png) |

| 搜索扩展效率与延迟（E4） | GA 收敛轨迹与小样本鲁棒性（E5） |
| :---: | :---: |
| ![E4](figures/fig4_search_efficiency.png) | ![E5](figures/fig5_ga_fewshot.png) |

![前后端交互式可信辨证系统运行界面](figures/fig6_web_system.png)

---

## 三、快速复现与启动系统

```bash
# 1. 克隆仓库并安装轻量级依赖
git clone https://github.com/viciousbbi/TCM-KG-Hybrid-RAG.git
cd TCM-KG-Hybrid-RAG
pip install -r requirements.txt

# 2. 一键复现 E1~E5 全量实验（输出至 results/experiment_results.json 及 5 份 CSV）
python src/experiments.py

# 3. 绘制全部 300-DPI 论文插图（输出至 figures/）
python src/plot_figures.py

# 4. 启动前后端交互式可信推理系统（浏览器访问 http://127.0.0.1:5050）
python web_app.py
```

---

## 四、项目目录结构

```text
TCM-KG-Hybrid-RAG/
├── src/
│   ├── knowledge_base.py      # 冻结中医脾胃知识库（43症状/43规则/10证型/99三元组）
│   ├── case_generator.py      # 500例分层无泄漏基准生成与多级噪声扰动器
│   ├── kg_builder.py          # 异构知识图谱构建、语义嵌入与寒热冲突感知
│   ├── path_search.py         # BFS / 语义引导 A*(Noisy-OR) / UCB1-MCTS 搜索引擎
│   ├── ga_calibration.py      # 小样本原型校准与 35 代遗传算法权重/温度联合优化
│   ├── contrastive_rag.py     # 三类困难负样本 InfoNCE 对比重排与三层声明安全核验
│   ├── pipeline.py            # KG-HMAR 完整推理流水线与 6 类基线/消融模式
│   ├── experiments.py         # E1~E5 五组可复现实验评测脚本
│   ├── plot_figures.py        # 300-DPI 期刊级实验插图绘制脚本
│   └── build_paper.py         # 课程论文 DOCX 自动构建脚本（动态绑定实验数据）
├── web/
│   └── index.html             # 交互式前端工作台与实验看板
├── web_app.py                 # Flask RESTful API 后端服务（端口 5050）
├── results/                   # 完整实验 JSON 与 5 份 CSV 原始数据
├── figures/                   # 6 张高清科研插图与系统运行截图
└── requirements.txt
```

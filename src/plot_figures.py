# -*- coding: utf-8 -*-
"""
论文高清科研插图生成脚本 (plot_figures.py)
==========================================
需使用含 matplotlib 的 Python 环境运行：
  D:\pyDocument\tcm-syndrome-reasoning\.venv\Scripts\python.exe src\plot_figures.py

严格基于 results/experiment_results.json 中的真实实验数据绘制 5 张 300-DPI 中文学术图：
  - figures/fig1_architecture.png          : KG-HMAR 混合多跳推理与幻觉抑制框架架构图
  - figures/fig2_main_ablation.png         : 主实验多基线对比与消融实验结果（Top-1 / Selective Acc / 幻觉率 / ECE）
  - figures/fig3_robustness_hallucination.png : 噪声鲁棒性（缺失率/误报率）与综合压力下幻觉抑制曲线
  - figures/fig4_search_efficiency.png     : 搜索效率对比（BFS vs A*-NoSem vs A*-Sem vs MCTS vs KG-HMAR）
  - figures/fig5_ga_fewshot.png            : 遗传算法 35 代适应度/ECE 收敛曲线 + 小样本原型校准增益曲线
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# 统一中文字体与学术风格设置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

ROOT = Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "results" / "experiment_results.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "navy": "#1B365D",
    "blue": "#2E6DB4",
    "teal": "#1F8A70",
    "amber": "#D97706",
    "red": "#C0392B",
    "slate": "#5B6B7C",
    "light_bg": "#F4F7FA",
    "purple": "#6C5CE7",
}


def draw_fig1_architecture(data: dict) -> None:
    """绘制系统架构图（4 层闭环：知识图谱表示 -> 混合启发式搜索 -> 遗传优化与小样本校准 -> 对比检索增强与三层护栏）。"""
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    kg_s = data["meta"]["kg_stats"]
    ga_w = data["meta"]["ga_best_weights"]

    # 标题
    ax.text(
        50, 59.3,
        "KG-HMAR：融合启发式图谱搜索、遗传优化与对比检索增强的可信多跳推理框架",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#111827",
    )

    def box(x, y, w, h, title, body, fc, ec, title_color="#FFFFFF", body_color="#1F2937"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                           facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(p)
        hdr_h = min(4.2, h * 0.34)
        p_hdr = FancyBboxPatch((x, y + h - hdr_h), w, hdr_h,
                               boxstyle="round,pad=0.6,rounding_size=1.0",
                               facecolor=ec, edgecolor=ec, linewidth=0.8)
        ax.add_patch(p_hdr)
        ax.text(x + w / 2, y + h - hdr_h / 2, title,
                ha="center", va="center", fontsize=9.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - hdr_h) / 2, body,
                ha="center", va="center", fontsize=8.0, color=body_color, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#374151"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                              linewidth=1.5, color=color, shrinkA=2, shrinkB=2)
        ax.add_patch(arr)

    # Layer 1: 输入与知识图谱层
    box(2, 41.5, 22, 13.5, "① 观测输入与冲突感知",
        "症状集合 S 与强度等级 (1~3)\n寒热对抗体征初筛\n症状 IDF 权重与稠密语义编码",
        "#EFF6FF", PALETTE["navy"])
    box(28, 41.5, 38, 13.5, "② 中医脾胃多跳知识图谱 (TCM-KG)",
        f"节点 {kg_s['num_nodes']} 个 · 有向加权边 {kg_s['num_edges']} 条 · 语义三元组 {kg_s['num_semantic_triples']} 条\n"
        f"{kg_s['num_symptoms']} 症状 → {kg_s['num_rules']} 产生式规则/病机 → {kg_s['num_syndromes']} 证型 → 治法 → 代表方\n"
        "显式符号约束 + 字符 N-gram 与领域语义稠密向量",
        "#ECFDF5", PALETTE["teal"])
    box(70, 41.5, 28, 13.5, "③ 小样本特征校准与贝叶斯",
        "自适应收缩协方差原型校准\n"
        "(融合 KG 先验防小样本方差奇异)\n"
        "拉普拉斯平滑朴素贝叶斯后验",
        "#F5F3FF", PALETTE["purple"])

    arrow(24.8, 48.2, 27.3, 48.2)
    arrow(66.8, 48.2, 69.3, 48.2)

    # Layer 2: 混合多跳路径搜索层
    box(2, 22.0, 44, 14.2, "④ A* 语义引导启发式多跳路径搜索",
        "代价函数 f(n) = g(n) + h_sem(n)，其中 g(n) = Σ -ln(w_e · α_str · β_idf)\n"
        "启发项 h_sem(n) 融合最小跳数下界与语义余弦距离\n"
        "按起点去重 + Noisy-OR 路径汇聚，显著剪枝无效扩展节点",
        "#EFF6FF", PALETTE["blue"])
    box(50, 22.0, 48, 14.2, "⑤ MCTS (UCB1 + 语义 Rollout) 路径探索",
        "树结构：Root → 观测症状 → 规则/病机中间节点 → 目标证型\n"
        "UCB1 平衡探索与利用，在症状缺失/误报噪声下避免单路径贪婪失效\n"
        "联合路径置信度、主症覆盖率与语义一致性回传期望回报",
        "#FFFBEB", PALETTE["amber"])

    arrow(41.0, 40.8, 25.0, 36.8)
    arrow(54.0, 40.8, 72.0, 36.8)

    # Layer 3: 遗传算法联合优化层
    w_str = (f"最优染色体: w_A*={ga_w['w_astar']:.2f}, w_MCTS={ga_w['w_mcts']:.2f}, "
             f"w_Proto={ga_w['w_proto']:.2f}, w_Bayes={ga_w['w_bayes']:.2f}, "
             f"w_Sem={ga_w['w_sem']:.2f}, τ={data['meta']['ga_best_temperature']:.2f}")
    box(2, 3.0, 44, 13.8, "⑥ 遗传算法 (GA) 权重与温度联合优化",
        "实数编码 + 锦标赛选择 + 算术交叉 + 退火高斯变异 + 精英保留\n"
        "适应度函数：F = 0.55·Top1 + 0.30·MRR − 0.15·ECE（独立验证集）\n" + w_str,
        "#F8FAFC", PALETTE["navy"])

    # Layer 4: 对比式检索增强与三层幻觉抑制层
    box(50, 3.0, 48, 13.8, "⑦ 对比式检索增强 (C-RAG) 与三层幻觉护栏",
        "难负例挖掘（同症候混淆 / 寒热对立 / 远端背景）+ InfoNCE 边际重排\n"
        "三层核验：L1 图谱三元组锚定 · L2 语义一致性 · L3 寒热冲突与低置信拒答\n"
        "输出：可解释多跳证据链 + 逐条核验标签 + 自修复可信辨证结论",
        "#FEF2F2", PALETTE["red"])

    arrow(24.0, 21.3, 24.0, 17.5)
    arrow(74.0, 21.3, 35.0, 17.5)
    arrow(84.0, 40.8, 30.0, 17.5, color=PALETTE["purple"])
    arrow(46.8, 9.9, 49.3, 9.9, color=PALETTE["red"])

    plt.tight_layout(pad=0.4)
    plt.savefig(FIG_DIR / "fig1_architecture.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_fig2_main_ablation(data: dict) -> None:
    """绘制主实验对比与消融实验双联图。"""
    e1 = data["e1_main"]
    e2 = data["e2_ablation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # (a) 主实验对比（混合噪声测试集：missing=25%, fp=10%, fuzz=40%）
    labels1 = [r["method"] for r in e1]
    x1 = np.arange(len(labels1))
    w = 0.25
    top1 = [r["noisy_top1"] * 100 for r in e1]
    ans_acc = [r["noisy_ans_acc"] * 100 for r in e1]
    halluc = [r["noisy_halluc"] * 100 for r in e1]

    b1 = ax1.bar(x1 - w, top1, width=w, label="整体 Top-1 (%)", color=PALETTE["blue"], edgecolor="white")
    b2 = ax1.bar(x1, ans_acc, width=w, label="输出精确率 AnsAcc (%)", color=PALETTE["teal"], edgecolor="white")
    b3 = ax1.bar(x1 + w, halluc, width=w, label="高风险幻觉率 (%) ↓", color=PALETTE["red"], edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.5, rotation=0)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, rotation=24, ha="right", fontsize=8.2)
    ax1.set_ylabel("百分比 (%)", fontsize=9.5)
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) 主实验多基线性能对比（混合噪声测试集）", fontsize=10.2, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)

    # (b) 消融实验对比（混合噪声 + 重噪声幻觉率）
    labels2 = [r["variant"].replace("KG-HMAR ", "").replace("Optimization", "Opt").replace("Contrastive-RAG", "C-RAG") for r in e2]
    x2 = np.arange(len(labels2))
    w2 = 0.25
    e2_ans = [r["noisy_ans_acc"] * 100 for r in e2]
    e2_ece = [r["noisy_ece"] * 100 for r in e2]
    e2_hard_h = [r["hard_halluc"] * 100 for r in e2]

    c1 = ax2.bar(x2 - w2, e2_ans, width=w2, label="输出精确率 AnsAcc (%)", color=PALETTE["teal"], edgecolor="white")
    c2 = ax2.bar(x2, e2_ece, width=w2, label="校准误差 ECE (%) ↓", color=PALETTE["amber"], edgecolor="white")
    c3 = ax2.bar(x2 + w2, e2_hard_h, width=w2, label="重噪声幻觉率 (%) ↓", color=PALETTE["red"], edgecolor="white")

    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.5)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, rotation=22, ha="right", fontsize=8.2)
    ax2.set_ylabel("百分比 (%)", fontsize=9.5)
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) 模块消融实验：各组件对精确率、校准与幻觉抑制的贡献", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True)

    plt.tight_layout(pad=1.0)
    plt.savefig(FIG_DIR / "fig2_main_ablation.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_fig3_robustness(data: dict) -> None:
    """绘制缺失率、误报率与综合噪声压力下的准确率及幻觉抑制曲线（3 子图）。"""
    e3 = data["e3_robustness"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    styles = {
        "Rule-MYCIN": ("o--", PALETTE["slate"]),
        "NaiveBayes": ("v--", PALETTE["purple"]),
        "A*-Sem": ("s-.", PALETTE["blue"]),
        "KG-HMAR w/o CRAG": ("^:", PALETTE["amber"]),
        "KG-HMAR (Full)": ("D-", PALETTE["red"]),
    }

    # 子图 1: 缺失率 vs 输出精确率 (AnsAcc)
    ax = axes[0]
    for m_name in ["Rule-MYCIN", "A*-Sem", "KG-HMAR w/o CRAG", "KG-HMAR (Full)"]:
        pts = sorted([r for r in e3 if r["sweep"] == "missing" and r["method"] == m_name], key=lambda x: x["level"])
        xs = [p["level"] * 100 for p in pts]
        ys = [p["answered_acc"] * 100 for p in pts]
        mk, col = styles[m_name]
        ax.plot(xs, ys, mk, color=col, linewidth=2.0, markersize=5.5, label=m_name)
    ax.set_xlabel("症状缺失率 (%)", fontsize=9)
    ax.set_ylabel("输出精确率 AnsAcc (%)", fontsize=9)
    ax.set_title("(a) 症状缺失扰动鲁棒性", fontsize=10, fontweight="bold")
    ax.set_ylim(68, 102)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="lower left")

    # 子图 2: 误报率 vs 输出精确率 (AnsAcc)
    ax = axes[1]
    for m_name in ["Rule-MYCIN", "A*-Sem", "KG-HMAR w/o CRAG", "KG-HMAR (Full)"]:
        pts = sorted([r for r in e3 if r["sweep"] == "false_positive" and r["method"] == m_name], key=lambda x: x["level"])
        xs = [p["level"] * 100 for p in pts]
        ys = [p["answered_acc"] * 100 for p in pts]
        mk, col = styles[m_name]
        ax.plot(xs, ys, mk, color=col, linewidth=2.0, markersize=5.5, label=m_name)
    ax.set_xlabel("症状误报率 (%)", fontsize=9)
    ax.set_ylabel("输出精确率 AnsAcc (%)", fontsize=9)
    ax.set_title("(b) 症状误报扰动鲁棒性", fontsize=10, fontweight="bold")
    ax.set_ylim(68, 102)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="lower left")

    # 子图 3: 综合噪声等级 L0~L4 vs 高风险幻觉率（越低越好）
    ax = axes[2]
    for m_name in ["Rule-MYCIN", "NaiveBayes", "KG-HMAR w/o CRAG", "KG-HMAR (Full)"]:
        pts = sorted([r for r in e3 if r["sweep"] == "combined" and r["method"] == m_name], key=lambda x: x["level"])
        xs = [int(p["level"]) for p in pts]
        ys = [p["hallucination_rate"] * 100 for p in pts]
        mk, col = styles[m_name]
        ax.plot(xs, ys, mk, color=col, linewidth=2.0, markersize=5.5, label=m_name)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["L0\n(无噪)", "L1\n(轻噪)", "L2\n(中噪)", "L3\n(较重)", "L4\n(极重)"], fontsize=8)
    ax.set_xlabel("综合噪声压力等级", fontsize=9)
    ax.set_ylabel("高风险幻觉率 (%) ↓", fontsize=9)
    ax.set_title("(c) 综合噪声下幻觉抑制效果", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="upper left")

    plt.tight_layout(pad=0.9)
    plt.savefig(FIG_DIR / "fig3_robustness_hallucination.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_fig4_search_efficiency(data: dict) -> None:
    """绘制搜索扩展节点数、延迟与准确率对比图。"""
    e4 = data["e4_efficiency"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    names = [r["method"] for r in e4]
    x = np.arange(len(names))
    w = 0.34
    clean_exp = [r["clean_expanded"] for r in e4]
    noisy_exp = [r["noisy_expanded"] for r in e4]

    b1 = ax1.bar(x - w / 2, clean_exp, width=w, label="干净测试集扩展节点数", color=PALETTE["blue"])
    b2 = ax1.bar(x + w / 2, noisy_exp, width=w, label="混合噪声扩展节点数", color=PALETTE["amber"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right", fontsize=8.8)
    ax1.set_ylabel("平均扩展节点/模拟步数", fontsize=9.5)
    ax1.set_title("(a) 图谱搜索空间扩展开销对比", fontsize=10.2, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.2)

    lat = [r["latency_ms"] for r in e4]
    mrr = [r["noisy_mrr"] * 100 for r in e4]
    bars = ax2.bar(x, lat, width=0.46, color=PALETTE["teal"], alpha=0.82, label="平均推理延迟 (ms)")
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}ms", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right", fontsize=8.8)
    ax2.set_ylabel("单病例平均延迟 (ms)", fontsize=9.5, color=PALETTE["teal"])
    ax2.set_ylim(0, max(lat) * 1.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, mrr, "D-", color=PALETTE["red"], linewidth=2.0, markersize=6, label="混合噪声 MRR (%)")
    for xi, yi in zip(x, mrr):
        ax2_r.text(xi, yi + 0.45, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.8, color=PALETTE["red"])
    ax2_r.set_ylabel("混合噪声 MRR (%)", fontsize=9.5, color=PALETTE["red"])
    ax2_r.set_ylim(min(mrr) - 4, 100.5)
    ax2.set_title("(b) 推理时延与排序质量（MRR）权衡", fontsize=10.2, fontweight="bold")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8.0)

    plt.tight_layout(pad=1.0)
    plt.savefig(FIG_DIR / "fig4_search_efficiency.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_fig5_ga_fewshot(data: dict) -> None:
    """绘制 GA 35 代进化收敛曲线 + 小样本特征校准增益曲线。"""
    hist = data["ga_history"]
    e5 = data["e5_fewshot"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))

    gens = [h["generation"] for h in hist]
    best_f = [h["best_fitness"] for h in hist]
    avg_f = [h["avg_fitness"] for h in hist]
    best_ece = [h["best_ece"] for h in hist]

    l1 = ax1.plot(gens, best_f, "-", color=PALETTE["navy"], linewidth=2.2, label="最优个体适应度")
    l2 = ax1.plot(gens, avg_f, "--", color=PALETTE["blue"], linewidth=1.6, label="种群平均适应度")
    ax1.set_xlabel("进化代数 (Generation)", fontsize=9.5)
    ax1.set_ylabel("复合适应度 Fitness", fontsize=9.5, color=PALETTE["navy"])
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax1_r = ax1.twinx()
    l3 = ax1_r.plot(gens, best_ece, "o-", color=PALETTE["red"], linewidth=1.6, markersize=3.5, label="最优个体校准误差 ECE ↓")
    ax1_r.set_ylabel("期望校准误差 ECE", fontsize=9.5, color=PALETTE["red"])
    ax1.set_title("(a) 遗传算法 35 代权重与温度联合收敛曲线", fontsize=10.2, fontweight="bold")

    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.0)

    # (b) 小样本（1/3/5/10/Full shot）对比
    x_labels = [f"{r['shots_per_syndrome']}-shot\n(N={r['train_size']})" for r in e5]
    x = np.arange(len(x_labels))
    nb = [r["bayes_top1"] * 100 for r in e5]
    pr = [r["proto_top1"] * 100 for r in e5]
    kg_t1 = [r["kghmar_top1"] * 100 for r in e5]
    kg_ans = [r["kghmar_ans_acc"] * 100 for r in e5]

    ax2.plot(x, nb, "v--", color=PALETTE["slate"], linewidth=1.8, markersize=6, label="NaiveBayes (Top-1)")
    ax2.plot(x, pr, "s-.", color=PALETTE["purple"], linewidth=1.8, markersize=6, label="小样本原型校准 (Top-1)")
    ax2.plot(x, kg_t1, "o-", color=PALETTE["blue"], linewidth=2.1, markersize=6, label="KG-HMAR 整体 Top-1")
    ax2.plot(x, kg_ans, "D-", color=PALETTE["teal"], linewidth=2.2, markersize=6, label="KG-HMAR 输出精确率 AnsAcc")
    for xi, yi in zip(x, kg_ans):
        ax2.text(xi, yi + 0.9, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.8, color=PALETTE["teal"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.3)
    ax2.set_xlabel("每类证型标注样本规模", fontsize=9.5)
    ax2.set_ylabel("准确率 (%)", fontsize=9.5)
    ax2.set_ylim(75, 100)
    ax2.set_title("(b) 小样本场景下原型特征校准与混合推理增益", fontsize=10.2, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=7.8)

    plt.tight_layout(pad=1.0)
    plt.savefig(FIG_DIR / "fig5_ga_fewshot.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    draw_fig1_architecture(data)
    draw_fig2_main_ablation(data)
    draw_fig3_robustness(data)
    draw_fig4_search_efficiency(data)
    draw_fig5_ga_fewshot(data)
    print("Generated 5 figures in:", FIG_DIR)


if __name__ == "__main__":
    main()

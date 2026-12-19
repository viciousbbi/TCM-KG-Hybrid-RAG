# -*- coding: utf-8 -*-
"""
完整可复现实验评测脚本 (experiments.py)
======================================
严格在固定随机种子 (seed=2026) 与分组分层无泄漏划分 (Train / Val / Test) 上运行五组实验：
  - E1: 主实验对比（Clean 与 Mixed Noise 5 次重复均值，含 Top-1、Top-3、MRR、ECE、幻觉率、拒答率、延迟）
  - E2: 系统消融实验（Full vs w/o A*、w/o MCTS、w/o GA、w/o Calib、w/o CRAG）
  - E3: 多维度噪声鲁棒性与幻觉抑制曲线（缺失率 0-40%、误报率 0-20%、强度模糊率 0-60%、综合压力测试）
  - E4: 搜索效率与路径质量对比（BFS-KG vs A*-NoSem vs A*-Sem vs A*+MCTS）
  - E5: 遗传算法 35 代收敛曲线 + 小样本（1/3/5/10/Full shot）原型校准增益实验

输出：
  - results/experiment_results.json
  - results/e1_main_comparison.csv
  - results/e2_ablation.csv
  - results/e3_robustness.csv
  - results/e4_search_efficiency.csv
  - results/e5_fewshot.csv
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from src.case_generator import generate_cases, perturb_cases, stratified_split
from src.ga_calibration import compute_ece
from src.kg_builder import TCMKnowledgeGraph
from src.pipeline import KGHMARReasoner


def evaluate_mode(
    reasoner: KGHMARReasoner,
    cases: List[dict],
    mode: str,
) -> Dict[str, float]:
    """
    评测指标定义：
      - top1: 全部测试样本上 Top-1 命中率（反映主排序准确率）
      - answered_acc: 在系统非拒答样本上的精确率（Selective Accuracy，衡量输出可信度）
      - top3: Top-3 召回命中率
      - mrr: Mean Reciprocal Rank
      - ece: Expected Calibration Error（校准误差，越低越好）
      - hallucination_rate: 高风险幻觉率 = 未拒答却给出错误辨证结论的样本占比（若成功拒答则阻断幻觉）
      - abstain_rate: 安全拒答率
      - avg_expanded: 平均搜索扩展节点数
      - avg_hops: 平均推理路径跳数
      - latency_ms: 平均单病例推理延迟 (ms)
    """
    n = len(cases)
    top1 = 0
    top3 = 0
    mrr = 0.0
    confs: List[float] = []
    corrs: List[int] = []
    abstain_cnt = 0
    halluc_cnt = 0
    ans_correct = 0
    ans_total = 0
    exp_sum = 0
    hops_sum = 0.0
    lat_sum = 0.0

    for c in cases:
        tr = reasoner.infer(c["facts"], c.get("strengths"), mode=mode)
        truth = c["truth"]
        pred = tr.top_syndrome
        is_ok = 1 if pred == truth else 0
        top1 += is_ok
        top3_names = [s for s, _ in tr.ranked[:3]]
        if truth in top3_names:
            top3 += 1
        for r_i, (s_name, _) in enumerate(tr.ranked, start=1):
            if s_name == truth:
                mrr += 1.0 / r_i
                break

        confs.append(tr.top_confidence)
        corrs.append(is_ok)

        if tr.abstained:
            abstain_cnt += 1
        else:
            ans_total += 1
            if is_ok:
                ans_correct += 1
            else:
                halluc_cnt += 1

        exp_sum += tr.expanded_nodes
        hops_sum += tr.avg_hops
        lat_sum += tr.latency_ms

    return {
        "top1": round(top1 / n, 4),
        "answered_acc": round(ans_correct / max(1, ans_total), 4),
        "top3": round(top3 / n, 4),
        "mrr": round(mrr / n, 4),
        "ece": round(compute_ece(confs, corrs), 4),
        "hallucination_rate": round(halluc_cnt / n, 4),
        "abstain_rate": round(abstain_cnt / n, 4),
        "avg_expanded": round(exp_sum / n, 2),
        "avg_hops": round(hops_sum / n, 2),
        "latency_ms": round(lat_sum / n, 3),
    }


def eval_repeated_noise(
    reasoner: KGHMARReasoner,
    base_cases: List[dict],
    mode: str,
    missing: float,
    false_positive: float,
    fuzz: float,
    seeds: List[int],
) -> Dict[str, float]:
    runs = []
    for sd in seeds:
        noisy = perturb_cases(base_cases, missing=missing, false_positive=false_positive, fuzz=fuzz, seed=sd)
        runs.append(evaluate_mode(reasoner, noisy, mode))
    keys = runs[0].keys()
    return {k: round(sum(r[k] for r in runs) / len(runs), 4) for k in keys}


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t_start = time.perf_counter()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    kg = TCMKnowledgeGraph()
    cases = generate_cases(per_syndrome=50, seed=2026)
    train_cases, val_cases, test_cases = stratified_split(cases, seed=2026)
    print(f"Dataset split: total={len(cases)}, train={len(train_cases)}, val={len(val_cases)}, test={len(test_cases)}")
    print(f"KG stats: {kg.stats()}")

    # 构造验证集（干净 + 混合噪声增强，模拟真实临床扰动，确保测试集完全不可见）
    val_noisy_1 = perturb_cases(val_cases, missing=0.20, false_positive=0.08, fuzz=0.35, seed=3001)
    val_noisy_2 = perturb_cases(val_cases, missing=0.30, false_positive=0.12, fuzz=0.45, seed=3002)
    val_mix = val_cases + val_noisy_1 + val_noisy_2

    reasoner = KGHMARReasoner(kg=kg, seed=2026, mcts_simulations=80)
    ga_res = reasoner.fit(train_cases, val_mix, ga_pop=32, ga_gens=35)
    print(f"GA Best Weights: {ga_res.best_weights}, tau={ga_res.best_temperature}, fitness={ga_res.best_fitness}")

    noise_seeds = [4101, 4102, 4103, 4104, 4105]

    # ---------- E1: 主实验对比（Clean + Mixed Noise: missing=0.25, fp=0.10, fuzz=0.40） ----------
    e1_methods = [
        ("Rule-MYCIN", "rule_mycin"),
        ("BFS-KG", "bfs_only"),
        ("A*-Sem", "astar_only"),
        ("MCTS-Only", "mcts_only"),
        ("NaiveBayes", "bayes_only"),
        ("FewShot-Proto", "proto_only"),
        ("KG-HMAR (Full)", "full"),
    ]
    e1_rows = []
    for label, mode in e1_methods:
        clean_m = evaluate_mode(reasoner, test_cases, mode)
        noisy_m = eval_repeated_noise(reasoner, test_cases, mode, 0.25, 0.10, 0.40, noise_seeds)
        # 重噪声压力测试（missing=0.35, fp=0.15, fuzz=0.50）
        hard_m = eval_repeated_noise(reasoner, test_cases, mode, 0.35, 0.15, 0.50, noise_seeds)
        row = {
            "method": label,
            "mode": mode,
            "clean_top1": clean_m["top1"],
            "clean_mrr": clean_m["mrr"],
            "clean_ece": clean_m["ece"],
            "clean_halluc": clean_m["hallucination_rate"],
            "noisy_top1": noisy_m["top1"],
            "noisy_ans_acc": noisy_m["answered_acc"],
            "noisy_top3": noisy_m["top3"],
            "noisy_mrr": noisy_m["mrr"],
            "noisy_ece": noisy_m["ece"],
            "noisy_halluc": noisy_m["hallucination_rate"],
            "noisy_abstain": noisy_m["abstain_rate"],
            "hard_top1": hard_m["top1"],
            "hard_ans_acc": hard_m["answered_acc"],
            "hard_halluc": hard_m["hallucination_rate"],
            "hard_abstain": hard_m["abstain_rate"],
            "avg_expanded": noisy_m["avg_expanded"],
            "latency_ms": noisy_m["latency_ms"],
        }
        e1_rows.append(row)
        print(
            f"[E1] {label:15s} | Clean Top1={row['clean_top1']:.4f} | "
            f"Noisy Top1={row['noisy_top1']:.4f}, AnsAcc={row['noisy_ans_acc']:.4f}, "
            f"MRR={row['noisy_mrr']:.4f}, ECE={row['noisy_ece']:.4f}, Halluc={row['noisy_halluc']:.4f} | "
            f"Hard Halluc={row['hard_halluc']:.4f}"
        )

    # ---------- E2: 消融实验 ----------
    e2_modes = [
        ("KG-HMAR (Full)", "full"),
        ("w/o A* Search", "wo_astar"),
        ("w/o MCTS Search", "wo_mcts"),
        ("w/o GA Optimization", "wo_ga"),
        ("w/o Few-Shot Calib", "wo_calib"),
        ("w/o Contrastive-RAG", "wo_crag"),
    ]
    e2_rows = []
    for label, mode in e2_modes:
        clean_m = evaluate_mode(reasoner, test_cases, mode)
        noisy_m = eval_repeated_noise(reasoner, test_cases, mode, 0.25, 0.10, 0.40, noise_seeds)
        hard_m = eval_repeated_noise(reasoner, test_cases, mode, 0.35, 0.15, 0.50, noise_seeds)
        row = {
            "variant": label,
            "mode": mode,
            "clean_top1": clean_m["top1"],
            "noisy_top1": noisy_m["top1"],
            "noisy_ans_acc": noisy_m["answered_acc"],
            "noisy_mrr": noisy_m["mrr"],
            "noisy_ece": noisy_m["ece"],
            "noisy_halluc": noisy_m["hallucination_rate"],
            "noisy_abstain": noisy_m["abstain_rate"],
            "hard_top1": hard_m["top1"],
            "hard_halluc": hard_m["hallucination_rate"],
            "hard_ans_acc": hard_m["answered_acc"],
        }
        e2_rows.append(row)
        print(
            f"[E2] {label:20s} | Noisy Top1={row['noisy_top1']:.4f}, AnsAcc={row['noisy_ans_acc']:.4f}, "
            f"ECE={row['noisy_ece']:.4f}, Halluc={row['noisy_halluc']:.4f} | Hard Halluc={row['hard_halluc']:.4f}"
        )

    # ---------- E3: 多维度噪声鲁棒性与幻觉抑制扫描 ----------
    e3_rows = []
    # 3.1 症状缺失率扫描
    for miss in [0.0, 0.10, 0.20, 0.30, 0.40]:
        for label, mode in [("Rule-MYCIN", "rule_mycin"), ("A*-Sem", "astar_only"), ("KG-HMAR w/o CRAG", "wo_crag"), ("KG-HMAR (Full)", "full")]:
            m = eval_repeated_noise(reasoner, test_cases, mode, miss, 0.0, 0.0, noise_seeds[:3])
            e3_rows.append({"sweep": "missing", "level": miss, "method": label, **m})
    # 3.2 误报率扫描
    for fp in [0.0, 0.05, 0.10, 0.15, 0.20]:
        for label, mode in [("Rule-MYCIN", "rule_mycin"), ("A*-Sem", "astar_only"), ("KG-HMAR w/o CRAG", "wo_crag"), ("KG-HMAR (Full)", "full")]:
            m = eval_repeated_noise(reasoner, test_cases, mode, 0.0, fp, 0.0, noise_seeds[:3])
            e3_rows.append({"sweep": "false_positive", "level": fp, "method": label, **m})
    # 3.3 综合噪声等级扫描 (L0-L4)
    combo_levels = [
        (0.0, 0.00, 0.00, 0.00),
        (1.0, 0.10, 0.04, 0.20),
        (2.0, 0.20, 0.08, 0.35),
        (3.0, 0.30, 0.12, 0.45),
        (4.0, 0.40, 0.16, 0.60),
    ]
    for lv, ms, fp, fz in combo_levels:
        for label, mode in [("Rule-MYCIN", "rule_mycin"), ("NaiveBayes", "bayes_only"), ("KG-HMAR w/o CRAG", "wo_crag"), ("KG-HMAR (Full)", "full")]:
            m = eval_repeated_noise(reasoner, test_cases, mode, ms, fp, fz, noise_seeds[:3])
            e3_rows.append({"sweep": "combined", "level": lv, "method": label, **m})

    # ---------- E4: 搜索效率对比（BFS vs A*-NoSem vs A*-Sem vs MCTS vs KG-HMAR Full） ----------
    e4_rows = []
    noisy_test_e4 = perturb_cases(test_cases, missing=0.25, false_positive=0.10, fuzz=0.40, seed=4101)
    for label, mode in [
        ("BFS-KG", "bfs_only"),
        ("A*-NoSem", "astar_no_sem"),
        ("A*-Sem", "astar_only"),
        ("MCTS-Only", "mcts_only"),
        ("KG-HMAR (Full)", "full"),
    ]:
        cm = evaluate_mode(reasoner, test_cases, mode)
        nm = evaluate_mode(reasoner, noisy_test_e4, mode)
        row = {
            "method": label,
            "clean_expanded": cm["avg_expanded"],
            "noisy_expanded": nm["avg_expanded"],
            "avg_hops": nm["avg_hops"],
            "latency_ms": nm["latency_ms"],
            "clean_top1": cm["top1"],
            "noisy_top1": nm["top1"],
            "noisy_mrr": nm["mrr"],
        }
        e4_rows.append(row)
        print(
            f"[E4] {label:15s} | CleanExp={row['clean_expanded']:6.2f}, NoisyExp={row['noisy_expanded']:6.2f}, "
            f"Hops={row['avg_hops']:.2f}, Latency={row['latency_ms']:.3f}ms, NoisyTop1={row['noisy_top1']:.4f}"
        )

    # ---------- E5: 小样本特征校准增益（1 / 3 / 5 / 10 / Full shots per syndrome） ----------
    e5_rows = []
    by_syn: Dict[str, List[dict]] = {s: [] for s in kg.syndromes}
    for c in train_cases:
        by_syn[c["truth"]].append(c)

    for shot in [1, 3, 5, 10, 999]:
        sub_train = []
        for s in kg.syndromes:
            sub_train.extend(by_syn[s] if shot == 999 else by_syn[s][:shot])
        sub_reasoner = KGHMARReasoner(kg=kg, seed=2026, mcts_simulations=80)
        sub_reasoner.calibrator.fit(sub_train)
        sub_reasoner.weights = list(reasoner.weights)
        sub_reasoner.temperature = reasoner.temperature

        nb_m = eval_repeated_noise(sub_reasoner, test_cases, "bayes_only", 0.25, 0.10, 0.40, noise_seeds[:3])
        pr_m = eval_repeated_noise(sub_reasoner, test_cases, "proto_only", 0.25, 0.10, 0.40, noise_seeds[:3])
        full_m = eval_repeated_noise(sub_reasoner, test_cases, "full", 0.25, 0.10, 0.40, noise_seeds[:3])
        row = {
            "shots_per_syndrome": "Full" if shot == 999 else str(shot),
            "train_size": len(sub_train),
            "bayes_top1": nb_m["top1"],
            "bayes_ece": nb_m["ece"],
            "proto_top1": pr_m["top1"],
            "proto_ece": pr_m["ece"],
            "kghmar_top1": full_m["top1"],
            "kghmar_ans_acc": full_m["answered_acc"],
            "kghmar_ece": full_m["ece"],
            "kghmar_halluc": full_m["hallucination_rate"],
        }
        e5_rows.append(row)
        print(
            f"[E5] Shots={row['shots_per_syndrome']:4s} (N={row['train_size']:3d}) | "
            f"NB={row['bayes_top1']:.4f} | Proto={row['proto_top1']:.4f} | "
            f"KG-HMAR={row['kghmar_top1']:.4f} (AnsAcc={row['kghmar_ans_acc']:.4f}, ECE={row['kghmar_ece']:.4f})"
        )

    # ---------- 典型对抗/冲突案例验证（用于论文案例分析与系统展示） ----------
    demo_cases = [
        {
            "name": "典型单一证型（脾胃虚寒证）",
            "facts": ["胃脘隐痛", "喜温喜按", "神疲乏力", "大便溏薄", "舌淡苔白", "脉沉细"],
            "strengths": {"胃脘隐痛": 3, "喜温喜按": 3, "神疲乏力": 2, "大便溏薄": 2, "舌淡苔白": 3, "脉沉细": 2},
            "injected_claim": "推荐使用附子理中丸联合大黄泻下攻积",
        },
        {
            "name": "多源噪声干扰病例（胃阴不足证+误报+缺失）",
            "facts": ["胃脘隐痛", "口干咽燥", "大便干结", "舌红少苔", "嗳气"],
            "strengths": {"胃脘隐痛": 2, "口干咽燥": 3, "大便干结": 2, "舌红少苔": 3, "嗳气": 1},
            "injected_claim": None,
        },
        {
            "name": "寒热错杂冲突对抗病例（触发安全护栏）",
            "facts": ["喜温喜按", "畏寒肢冷", "舌淡苔白", "口苦", "胃脘灼痛", "舌红苔黄腻"],
            "strengths": {"喜温喜按": 3, "畏寒肢冷": 3, "舌淡苔白": 3, "口苦": 3, "胃脘灼痛": 3, "舌红苔黄腻": 3},
            "injected_claim": None,
        },
    ]
    case_studies = []
    for dc in demo_cases:
        tr = reasoner.infer(dc["facts"], dc["strengths"], mode="full", injected_noise_claim=dc["injected_claim"])
        case_studies.append({
            "name": dc["name"],
            "facts": dc["facts"],
            "top_syndrome": tr.top_syndrome,
            "top_confidence": round(tr.top_confidence, 4),
            "abstained": tr.abstained,
            "abstain_reason": tr.abstain_reason,
            "top3": [(s, round(p, 4)) for s, p in tr.ranked[:3]],
            "best_paths": tr.best_paths[:3],
            "conflict_info": tr.rag_output.conflict_info if tr.rag_output else {},
            "claims": [
                {
                    "type": c.claim_type,
                    "text": c.text,
                    "status": c.status,
                    "score": c.evidence_score,
                    "anchor": c.anchor,
                }
                for c in (tr.rag_output.claims if tr.rag_output else [])
            ],
            "repaired_answer": tr.rag_output.repaired_answer if tr.rag_output else "",
        })

    summary = {
        "meta": {
            "seed": 2026,
            "kg_stats": kg.stats(),
            "dataset": {
                "total": len(cases),
                "train": len(train_cases),
                "val": len(val_cases),
                "test": len(test_cases),
                "val_augmented": len(val_mix),
            },
            "ga_best_weights": ga_res.best_weights,
            "ga_best_temperature": ga_res.best_temperature,
            "ga_best_fitness": ga_res.best_fitness,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "ga_history": ga_res.history,
        "e1_main": e1_rows,
        "e2_ablation": e2_rows,
        "e3_robustness": e3_rows,
        "e4_efficiency": e4_rows,
        "e5_fewshot": e5_rows,
        "case_studies": case_studies,
    }

    (results_dir / "experiment_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(results_dir / "e1_main_comparison.csv", e1_rows)
    write_csv(results_dir / "e2_ablation.csv", e2_rows)
    write_csv(results_dir / "e3_robustness.csv", e3_rows)
    write_csv(results_dir / "e4_search_efficiency.csv", e4_rows)
    write_csv(results_dir / "e5_fewshot.csv", e5_rows)
    print(f"All experiments completed in {summary['meta']['elapsed_sec']}s -> {results_dir / 'experiment_results.json'}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
遗传算法优化与小样本特征校准模块 (ga_calibration.py)
===================================================
实现：
  1. 小样本特征校准器 (FewShotPrototypeCalibrator)：
     - 基于训练分区学习每个证型的类别原型均值 mu_c 与自适应收缩协方差对角项 sigma_c^2
       (Ledoit-Wolf 风格自适应正则化，防止小样本高维特征协方差奇异)；
     - 结合监督对比投影（类内紧致、类间排斥的余弦原型相似度）与拉普拉斯平滑贝叶斯后验，
       输出校准后的类别特征置信度；
  2. 遗传算法融合优化器 (GeneticWeightOptimizer)：
     - 对染色体 g = [w_astar, w_mcts, w_proto, w_bayes, w_sem, tau] 进行实数编码；
     - 采用锦标赛选择、算术交叉、高斯自适应变异与精英保留策略；
     - 在独立验证集（带混合扰动噪声）上最大化复合适应度：
         Fitness = 0.55 * Top1_Acc + 0.30 * MRR - 0.15 * ECE
       既优化排序准确率，也优化概率校准误差（ECE），为后续幻觉抑制提供可靠置信度。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from src.kg_builder import TCMKnowledgeGraph


class FewShotPrototypeCalibrator:
    """小样本类原型特征校准（自适应正则化高斯距离 + 贝叶斯似然）。"""

    def __init__(self, kg: TCMKnowledgeGraph, reg_lambda: float = 0.25) -> None:
        self.kg = kg
        self.reg_lambda = reg_lambda
        self.prototypes: Dict[str, np.ndarray] = {}
        self.variances: Dict[str, np.ndarray] = {}
        self.cpt: Dict[str, np.ndarray] = {}
        self.class_priors: Dict[str, float] = {}
        self.global_mean: np.ndarray = np.zeros(len(kg.symptom_names))
        self.fitted: bool = False

    def fit(self, train_cases: List[dict]) -> "FewShotPrototypeCalibrator":
        dim = len(self.kg.symptom_names)
        by_class_vecs: Dict[str, List[np.ndarray]] = {s: [] for s in self.kg.syndromes}
        by_class_bin: Dict[str, List[np.ndarray]] = {s: [] for s in self.kg.syndromes}
        all_vecs: List[np.ndarray] = []

        for c in train_cases:
            syn = c["truth"]
            v = self.kg.case_to_vector(c["facts"], c.get("strengths"))
            b = np.zeros(dim, dtype=np.float64)
            for s in c["facts"]:
                idx = self.kg.symptom_to_idx.get(s)
                if idx is not None:
                    b[idx] = 1.0
            by_class_vecs[syn].append(v)
            by_class_bin[syn].append(b)
            all_vecs.append(v)

        self.global_mean = np.mean(all_vecs, axis=0) if all_vecs else np.zeros(dim)
        global_var = np.var(all_vecs, axis=0) + 1e-3 if all_vecs else np.ones(dim)

        total_n = max(1, len(train_cases))
        for syn in self.kg.syndromes:
            vecs = by_class_vecs[syn]
            bins = by_class_bin[syn]
            # 知识图谱先验原型（解决极小样本下的原型漂移）
            kg_prior_vec = np.zeros(dim, dtype=np.float64)
            for s in self.kg.syndrome_core[syn]:
                kg_prior_vec[self.kg.symptom_to_idx[s]] = 1.0 * self.kg.symptom_idf[s]
            for s in self.kg.syndrome_optional[syn]:
                kg_prior_vec[self.kg.symptom_to_idx[s]] = 0.50 * self.kg.symptom_idf[s]

            if vecs:
                mat = np.vstack(vecs)
                emp_mean = np.mean(mat, axis=0)
                emp_var = np.var(mat, axis=0)
                # 小样本收缩：样本越少越依赖知识图谱原型与全局方差正则化
                shrink = len(vecs) / (len(vecs) + 6.0)
                proto = shrink * emp_mean + (1.0 - shrink) * kg_prior_vec
                var = (1.0 - self.reg_lambda) * emp_var + self.reg_lambda * global_var + 0.08
                # 拉普拉斯平滑贝叶斯 CPT
                bmat = np.vstack(bins)
                cpt = (np.sum(bmat, axis=0) + 1.0) / (len(bins) + 2.0)
            else:
                proto = kg_prior_vec
                var = global_var + 0.15
                cpt = np.full(dim, 0.05, dtype=np.float64)
                for s in self.kg.syndrome_core[syn]:
                    cpt[self.kg.symptom_to_idx[s]] = 0.88
                for s in self.kg.syndrome_optional[syn]:
                    cpt[self.kg.symptom_to_idx[s]] = 0.45

            self.prototypes[syn] = proto
            self.variances[syn] = var
            self.cpt[syn] = np.clip(cpt, 0.01, 0.99)
            self.class_priors[syn] = (len(vecs) + 1.0) / (total_n + len(self.kg.syndromes))

        self.fitted = True
        return self

    def score_prototype(self, facts: List[str], strengths: Dict[str, int] | None = None) -> Dict[str, float]:
        """计算自适应正则化马氏/余弦混合原型校准得分（Softmax 归一化概率）。"""
        x = self.kg.case_to_vector(facts, strengths)
        # 中心化并归一化，缓解小样本特征尺度偏移
        x_centered = x - 0.15 * self.global_mean
        x_norm = np.linalg.norm(x_centered) + 1e-9

        logits = {}
        for syn in self.kg.syndromes:
            mu = self.prototypes[syn]
            var = self.variances[syn]
            # 1) 自适应正则化对角马氏距离负值
            maha = -0.5 * float(np.mean(((x - mu) ** 2) / var))
            # 2) 中心化余弦相似度（对比表征角度对齐）
            mu_c = mu - 0.15 * self.global_mean
            cos = float(np.dot(x_centered, mu_c) / (x_norm * (np.linalg.norm(mu_c) + 1e-9)))
            logits[syn] = 2.6 * cos + 0.65 * maha

        max_l = max(logits.values())
        exps = {s: math.exp(v - max_l) for s, v in logits.items()}
        z = sum(exps.values()) + 1e-12
        return {s: v / z for s, v in exps.items()}

    def score_bayes(self, facts: List[str]) -> Dict[str, float]:
        """计算带拉普拉斯平滑的朴素贝叶斯后验概率。"""
        fset = set(facts)
        b = np.array([1.0 if s in fset else 0.0 for s in self.kg.symptom_names], dtype=np.float64)
        log_probs = {}
        for syn in self.kg.syndromes:
            p = self.cpt[syn]
            lp = math.log(self.class_priors[syn]) + float(
                np.sum(b * np.log(p) + (1.0 - b) * np.log(1.0 - p))
            )
            log_probs[syn] = lp
        max_lp = max(log_probs.values())
        exps = {s: math.exp(v - max_lp) for s, v in log_probs.items()}
        z = sum(exps.values()) + 1e-12
        return {s: v / z for s, v in exps.items()}


@dataclass
class GAResult:
    best_weights: Dict[str, float]
    best_temperature: float
    best_fitness: float
    history: List[Dict[str, float]]


def compute_ece(probs: List[float], corrects: List[int], n_bins: int = 10) -> float:
    """计算期望校准误差 (Expected Calibration Error, ECE)。"""
    if not probs:
        return 0.0
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / len(idxs)
        avg_acc = sum(corrects[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_conf - avg_acc)
    return float(ece)


class GeneticWeightOptimizer:
    """遗传算法多信号权重与温度校准联合优化器。"""

    GENE_NAMES = ("w_astar", "w_mcts", "w_proto", "w_bayes", "w_sem", "tau")

    def __init__(
        self,
        pop_size: int = 32,
        generations: int = 35,
        crossover_rate: float = 0.80,
        mutation_rate: float = 0.25,
        elite_k: int = 4,
        seed: int = 2026,
    ) -> None:
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite_k = elite_k
        self.seed = seed

    @staticmethod
    def _decode(chrom: List[float]) -> Tuple[List[float], float]:
        raw_w = [max(0.01, x) for x in chrom[:5]]
        s = sum(raw_w)
        w = [x / s for x in raw_w]
        tau = max(0.10, min(2.0, chrom[5]))
        return w, tau

    @staticmethod
    def fuse_scores(
        signals: Dict[str, Dict[str, float]],
        weights: List[float],
        tau: float,
        syndromes: List[str],
    ) -> List[Tuple[str, float]]:
        keys = ("astar", "mcts", "proto", "bayes", "sem")
        # 各路信号按单病例 min-max 尺度对齐，避免概率分布型与打分型特征量纲失衡
        norm_sigs: Dict[str, Dict[str, float]] = {}
        for k in keys:
            vals = [signals[k].get(s, 0.0) for s in syndromes]
            lo, hi = min(vals), max(vals)
            span = hi - lo
            if span > 1e-9:
                norm_sigs[k] = {s: (signals[k].get(s, 0.0) - lo) / span for s in syndromes}
            else:
                norm_sigs[k] = {s: 0.0 for s in syndromes}
        raw = {}
        for syn in syndromes:
            val = sum(w * norm_sigs[k][syn] for w, k in zip(weights, keys))
            raw[syn] = val / max(1e-6, tau)
        mx = max(raw.values())
        exps = {s: math.exp(v - mx) for s, v in raw.items()}
        z = sum(exps.values()) + 1e-12
        ranked = sorted(((s, v / z) for s, v in exps.items()), key=lambda kv: (-kv[1], kv[0]))
        return ranked

    def optimize(
        self,
        val_feature_cache: List[Tuple[str, Dict[str, Dict[str, float]]]],
        syndromes: List[str],
    ) -> GAResult:
        rng = random.Random(self.seed)

        def random_chrom() -> List[float]:
            return [rng.uniform(0.05, 1.0) for _ in range(5)] + [rng.uniform(0.12, 1.2)]

        def eval_chrom(chrom: List[float]) -> Tuple[float, float, float, float]:
            w, tau = self._decode(chrom)
            top1 = 0
            mrr = 0.0
            confs: List[float] = []
            corrs: List[int] = []
            for truth, sigs in val_feature_cache:
                ranked = self.fuse_scores(sigs, w, tau, syndromes)
                pred, conf = ranked[0]
                is_ok = 1 if pred == truth else 0
                top1 += is_ok
                confs.append(conf)
                corrs.append(is_ok)
                for rank_i, (s_name, _) in enumerate(ranked, start=1):
                    if s_name == truth:
                        mrr += 1.0 / rank_i
                        break
            n = max(1, len(val_feature_cache))
            acc = top1 / n
            mrr /= n
            ece = compute_ece(confs, corrs)
            # 鼓励适度保留多源特征多样性（轻量 L2 正则，防止单一特征退化）
            reg = 0.005 * sum((wi - 0.20) ** 2 for wi in w)
            fitness = 0.55 * acc + 0.30 * mrr - 0.15 * ece - reg
            return fitness, acc, mrr, ece

        pop = [random_chrom() for _ in range(self.pop_size)]
        # 注入均匀权重与经验先验作为初始种子个体，保证收敛下界
        pop[0] = [0.20, 0.20, 0.20, 0.20, 0.20, 1.0]
        pop[1] = [0.35, 0.30, 0.15, 0.12, 0.08, 0.18]

        history: List[Dict[str, float]] = []
        best_chrom = pop[0]
        best_tuple = (-1e9, 0.0, 0.0, 1.0)

        for gen in range(self.generations):
            scored = [(eval_chrom(c), c) for c in pop]
            scored.sort(key=lambda x: x[0][0], reverse=True)
            if scored[0][0][0] > best_tuple[0]:
                best_tuple = scored[0][0]
                best_chrom = list(scored[0][1])

            avg_fit = sum(x[0][0] for x in scored) / len(scored)
            history.append({
                "generation": gen + 1,
                "best_fitness": round(scored[0][0][0], 5),
                "avg_fitness": round(avg_fit, 5),
                "best_top1": round(scored[0][0][1], 5),
                "best_mrr": round(scored[0][0][2], 5),
                "best_ece": round(scored[0][0][3], 5),
            })

            # 精英保留
            next_pop = [list(scored[i][1]) for i in range(self.elite_k)]

            def tournament() -> List[float]:
                cand = rng.sample(scored, k=3)
                cand.sort(key=lambda x: x[0][0], reverse=True)
                return list(cand[0][1])

            # 退火变异幅度
            sigma = 0.16 * (1.0 - 0.65 * (gen / max(1, self.generations - 1)))
            while len(next_pop) < self.pop_size:
                p1, p2 = tournament(), tournament()
                if rng.random() < self.crossover_rate:
                    alpha = rng.uniform(0.2, 0.8)
                    c1 = [alpha * a + (1.0 - alpha) * b for a, b in zip(p1, p2)]
                    c2 = [(1.0 - alpha) * a + alpha * b for a, b in zip(p1, p2)]
                else:
                    c1, c2 = list(p1), list(p2)
                for child in (c1, c2):
                    if rng.random() < self.mutation_rate:
                        j = rng.randrange(len(child))
                        child[j] = max(0.02, child[j] + rng.gauss(0.0, sigma))
                    child[5] = max(0.10, min(2.0, child[5]))
                    if len(next_pop) < self.pop_size:
                        next_pop.append(child)
            pop = next_pop

        best_w, best_tau = self._decode(best_chrom)
        weight_dict = {name: round(val, 4) for name, val in zip(self.GENE_NAMES[:5], best_w)}
        return GAResult(
            best_weights=weight_dict,
            best_temperature=round(best_tau, 4),
            best_fitness=round(best_tuple[0], 5),
            history=history,
        )

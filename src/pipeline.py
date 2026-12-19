# -*- coding: utf-8 -*-
"""
端到端混合知识图谱多跳推理流水线与基线对照封装 (pipeline.py)
============================================================
统一封装：
  1. KGHMARReasoner（完整方法：A* 语义启发多跳搜索 + MCTS 路径探索 + 小样本原型校准
     + 贝叶斯似然 + 遗传算法权重/温度联合优化 + 对比式检索重排与三层幻觉抑制）；
  2. 可控消融开关（w/o A*, w/o MCTS, w/o GA, w/o Few-Shot Calib, w/o Contrastive-RAG）；
  3. 六种经典与单一策略对照基线：
     - Rule-MYCIN（确定性/不确定性规则推理基线，对应前期产生式规则方法）
     - BFS-KG（无启发广度优先图谱搜索）
     - A*-Only（仅 A* 语义多跳搜索）
     - MCTS-Only（仅蒙特卡洛树搜索）
     - NaiveBayes（拉普拉斯平滑朴素贝叶斯）
     - Proto-Only（仅小样本原型特征校准）
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.contrastive_rag import (
    ContrastiveEvidenceReranker,
    ContrastiveRAGOutput,
    ThreeLayerHallucinationGuard,
)
from src.ga_calibration import FewShotPrototypeCalibrator, GAResult, GeneticWeightOptimizer
from src.kg_builder import TCMKnowledgeGraph
from src.knowledge_base import RULES, SYMPTOMS
from src.path_search import HybridKGPathSearcher, SearchPathResult


@dataclass
class ReasoningTrace:
    method: str
    ranked: List[Tuple[str, float]]
    top_syndrome: str
    top_confidence: float
    abstained: bool
    abstain_reason: str
    expanded_nodes: int
    avg_hops: float
    latency_ms: float
    signal_breakdown: Dict[str, Dict[str, float]]
    best_paths: List[List[Tuple[str, str, str]]]
    rag_output: Optional[ContrastiveRAGOutput] = None


def _normalize_scores(raw: Dict[str, float], temperature: float = 0.45) -> List[Tuple[str, float]]:
    if not raw:
        return []
    mx = max(raw.values())
    exps = {k: math.exp((v - mx) / max(1e-6, temperature)) for k, v in raw.items()}
    z = sum(exps.values()) + 1e-12
    return sorted(((k, v / z) for k, v in exps.items()), key=lambda kv: (-kv[1], kv[0]))


class RuleMYCINBaseline:
    """经典产生式规则 + MYCIN 可信度因子（CF）前向推理基线。"""

    def __init__(self, kg: TCMKnowledgeGraph) -> None:
        self.kg = kg

    def infer(self, facts: List[str], strengths: Optional[Dict[str, int]] = None) -> ReasoningTrace:
        t0 = time.perf_counter()
        fset = set(facts)
        cf_map: Dict[str, float] = {syn: 0.0 for syn in self.kg.syndromes}
        matched_paths: Dict[str, List[List[Tuple[str, str, str]]]] = {syn: [] for syn in self.kg.syndromes}
        expanded = 0

        for rule in RULES:
            expanded += 1
            premises = [SYMPTOMS[p] for p in rule["premises"] if p in SYMPTOMS]
            if not premises:
                continue
            hits = [s for s in premises if s in fset]
            if len(hits) == len(premises):
                # 全部满足，结合症状强度计算证据 CF
                st_vals = [
                    {1: 0.72, 2: 0.88, 3: 1.0}.get(int((strengths or {}).get(s, 3)), 0.9)
                    for s in hits
                ]
                rule_cf = float(rule["cf"]) * min(st_vals)
                syn = rule["conclusion"]
                old = cf_map[syn]
                cf_map[syn] = old + rule_cf * (1.0 - old)
                matched_paths[syn].append([(hits[0], f"规则{rule['id']}全满足", syn)])
            elif len(hits) > 0:
                # 部分满足给弱折扣（模拟不完备症状下的软规则匹配）
                ratio = len(hits) / len(premises)
                rule_cf = float(rule["cf"]) * 0.35 * ratio
                syn = rule["conclusion"]
                old = cf_map[syn]
                cf_map[syn] = old + rule_cf * (1.0 - old)

        ranked = _normalize_scores(cf_map, temperature=0.35)
        dt = (time.perf_counter() - t0) * 1000.0
        top_syn, top_conf = ranked[0]
        return ReasoningTrace(
            method="Rule-MYCIN",
            ranked=ranked,
            top_syndrome=top_syn,
            top_confidence=top_conf,
            abstained=False,
            abstain_reason="",
            expanded_nodes=expanded,
            avg_hops=1.0,
            latency_ms=dt,
            signal_breakdown={"rule_cf": cf_map},
            best_paths=matched_paths[top_syn][:3],
        )


class KGHMARReasoner:
    """
    KG-HMAR: 面向知识图谱多跳推理的混合启发式搜索、遗传优化与对比检索增强框架。
    """

    def __init__(
        self,
        kg: Optional[TCMKnowledgeGraph] = None,
        seed: int = 2026,
        mcts_simulations: int = 80,
    ) -> None:
        self.kg = kg or TCMKnowledgeGraph()
        self.seed = seed
        self.mcts_simulations = mcts_simulations
        self.searcher = HybridKGPathSearcher(self.kg, seed=seed)
        self.calibrator = FewShotPrototypeCalibrator(self.kg)
        self.reranker = ContrastiveEvidenceReranker(self.kg)
        self.guard = ThreeLayerHallucinationGuard(self.kg)
        self.rule_baseline = RuleMYCINBaseline(self.kg)

        # 默认均匀权重（在调用 fit_ga 后替换为 GA 优化权重与校准温度）
        self.weights: List[float] = [0.22, 0.18, 0.22, 0.26, 0.12]
        self.temperature: float = 0.45
        self.ga_result: Optional[GAResult] = None

    def extract_signals(
        self,
        facts: List[str],
        strengths: Optional[Dict[str, int]] = None,
        use_astar: bool = True,
        use_mcts: bool = True,
        use_semantic_h: bool = True,
        mcts_seed: Optional[int] = None,
    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[List[Tuple[str, str, str]]]], int, float]:
        """抽取五路多源推理信号与多跳证据路径。"""
        astar_scores: Dict[str, float] = {s: 0.0 for s in self.kg.syndromes}
        evidence_paths: Dict[str, List[List[Tuple[str, str, str]]]] = {s: [] for s in self.kg.syndromes}
        expanded_total = 0
        hops_list: List[float] = []

        if use_astar:
            for syn in self.kg.syndromes:
                res: SearchPathResult = self.searcher.search_astar_to_syndrome(
                    facts, syn, use_semantic=use_semantic_h, strengths=strengths
                )
                astar_scores[syn] = res.score
                evidence_paths[syn].extend(res.evidence_paths)
                expanded_total += res.expanded_nodes
                if res.avg_hops > 0:
                    hops_list.append(res.avg_hops)

        mcts_scores: Dict[str, float] = {s: 0.0 for s in self.kg.syndromes}
        if use_mcts:
            mres = self.searcher.search_mcts(
                facts,
                strengths=strengths,
                n_simulations=self.mcts_simulations,
                seed=self.seed if mcts_seed is None else mcts_seed,
            )
            for syn, info in mres.items():
                mcts_scores[syn] = float(info["score"])
                bp = info["best_path"]
                if bp and bp not in evidence_paths[syn]:
                    evidence_paths[syn].append(bp)
            expanded_total += self.mcts_simulations

        proto_scores = self.calibrator.score_prototype(facts, strengths) if self.calibrator.fitted else {
            s: 1.0 / len(self.kg.syndromes) for s in self.kg.syndromes
        }
        bayes_scores = self.calibrator.score_bayes(facts) if self.calibrator.fitted else {
            s: 1.0 / len(self.kg.syndromes) for s in self.kg.syndromes
        }

        case_text = " ".join(facts)
        sem_scores = {
            syn: self.kg.semantic_similarity(case_text, syn)
            for syn in self.kg.syndromes
        }

        signals = {
            "astar": astar_scores,
            "mcts": mcts_scores,
            "proto": proto_scores,
            "bayes": bayes_scores,
            "sem": sem_scores,
        }
        avg_hops = sum(hops_list) / len(hops_list) if hops_list else 2.0
        return signals, evidence_paths, expanded_total, avg_hops

    def fit(
        self,
        train_cases: List[dict],
        val_cases: List[dict],
        ga_pop: int = 32,
        ga_gens: int = 35,
    ) -> GAResult:
        """训练小样本原型校准器与贝叶斯似然，并在独立验证集上用遗传算法联合优化融合权重与温度。"""
        self.calibrator.fit(train_cases)

        val_cache: List[Tuple[str, Dict[str, Dict[str, float]]]] = []
        for idx, c in enumerate(val_cases):
            sigs, _, _, _ = self.extract_signals(
                c["facts"], c.get("strengths"), use_astar=True, use_mcts=True, mcts_seed=self.seed + idx
            )
            val_cache.append((c["truth"], sigs))

        ga = GeneticWeightOptimizer(
            pop_size=ga_pop,
            generations=ga_gens,
            seed=self.seed,
        )
        res = ga.optimize(val_cache, self.kg.syndromes)
        self.ga_result = res
        self.weights = [
            res.best_weights["w_astar"],
            res.best_weights["w_mcts"],
            res.best_weights["w_proto"],
            res.best_weights["w_bayes"],
            res.best_weights["w_sem"],
        ]
        self.temperature = res.best_temperature
        return res

    def infer(
        self,
        facts: List[str],
        strengths: Optional[Dict[str, int]] = None,
        mode: str = "full",
        injected_noise_claim: Optional[str] = None,
    ) -> ReasoningTrace:
        """
        执行推理，支持多种对比基线与消融模式：
          - full: 完整 KG-HMAR
          - wo_astar: 消融 A* 搜索
          - wo_mcts: 消融 MCTS 搜索
          - wo_ga: 消融 GA 优化（使用均匀权重 + 默认温度 0.45）
          - wo_calib: 消融小样本原型特征校准
          - wo_crag: 消融对比检索重排与三层幻觉护栏
          - bfs_only: 无启发 BFS 基线
          - astar_only: 仅 A* 语义搜索基线
          - astar_no_sem: 仅 A* 无语义启发对照
          - mcts_only: 仅 MCTS 搜索基线
          - bayes_only: 仅朴素贝叶斯基线
          - proto_only: 仅原型特征校准基线
          - rule_mycin: 经典规则 CF 基线
        """
        if mode == "rule_mycin":
            return self.rule_baseline.infer(facts, strengths)

        t0 = time.perf_counter()

        if mode == "bfs_only":
            scores = {}
            paths = {}
            exp_n = 0
            hops = []
            for syn in self.kg.syndromes:
                r = self.searcher.search_bfs_to_syndrome(facts, syn, strengths=strengths)
                scores[syn] = r.score
                paths[syn] = r.evidence_paths
                exp_n += r.expanded_nodes
                if r.avg_hops > 0:
                    hops.append(r.avg_hops)
            ranked = _normalize_scores(scores, temperature=0.35)
            dt = (time.perf_counter() - t0) * 1000.0
            return ReasoningTrace(
                method="BFS-KG",
                ranked=ranked,
                top_syndrome=ranked[0][0],
                top_confidence=ranked[0][1],
                abstained=False,
                abstain_reason="",
                expanded_nodes=exp_n,
                avg_hops=sum(hops) / max(1, len(hops)),
                latency_ms=dt,
                signal_breakdown={"bfs": scores},
                best_paths=paths[ranked[0][0]][:3],
            )

        if mode in ("astar_only", "astar_no_sem"):
            use_sem = (mode == "astar_only")
            scores = {}
            paths = {}
            exp_n = 0
            hops = []
            for syn in self.kg.syndromes:
                r = self.searcher.search_astar_to_syndrome(facts, syn, use_semantic=use_sem, strengths=strengths)
                scores[syn] = r.score
                paths[syn] = r.evidence_paths
                exp_n += r.expanded_nodes
                if r.avg_hops > 0:
                    hops.append(r.avg_hops)
            ranked = _normalize_scores(scores, temperature=0.35)
            dt = (time.perf_counter() - t0) * 1000.0
            return ReasoningTrace(
                method="A*-Sem" if use_sem else "A*-NoSem",
                ranked=ranked,
                top_syndrome=ranked[0][0],
                top_confidence=ranked[0][1],
                abstained=False,
                abstain_reason="",
                expanded_nodes=exp_n,
                avg_hops=sum(hops) / max(1, len(hops)),
                latency_ms=dt,
                signal_breakdown={"astar": scores},
                best_paths=paths[ranked[0][0]][:3],
            )

        if mode == "mcts_only":
            mres = self.searcher.search_mcts(facts, strengths=strengths, n_simulations=self.mcts_simulations)
            scores = {syn: float(info["score"]) for syn, info in mres.items()}
            ranked = _normalize_scores(scores, temperature=0.35)
            dt = (time.perf_counter() - t0) * 1000.0
            bp = mres[ranked[0][0]]["best_path"]
            return ReasoningTrace(
                method="MCTS-Only",
                ranked=ranked,
                top_syndrome=ranked[0][0],
                top_confidence=ranked[0][1],
                abstained=False,
                abstain_reason="",
                expanded_nodes=self.mcts_simulations,
                avg_hops=len(bp) if bp else 2.0,
                latency_ms=dt,
                signal_breakdown={"mcts": scores},
                best_paths=[bp] if bp else [],
            )

        if mode == "bayes_only":
            b_scores = self.calibrator.score_bayes(facts)
            ranked = sorted(b_scores.items(), key=lambda kv: (-kv[1], kv[0]))
            dt = (time.perf_counter() - t0) * 1000.0
            return ReasoningTrace(
                method="NaiveBayes",
                ranked=ranked,
                top_syndrome=ranked[0][0],
                top_confidence=ranked[0][1],
                abstained=False,
                abstain_reason="",
                expanded_nodes=len(self.kg.syndromes),
                avg_hops=1.0,
                latency_ms=dt,
                signal_breakdown={"bayes": b_scores},
                best_paths=[],
            )

        if mode == "proto_only":
            p_scores = self.calibrator.score_prototype(facts, strengths)
            ranked = sorted(p_scores.items(), key=lambda kv: (-kv[1], kv[0]))
            dt = (time.perf_counter() - t0) * 1000.0
            return ReasoningTrace(
                method="FewShot-Proto",
                ranked=ranked,
                top_syndrome=ranked[0][0],
                top_confidence=ranked[0][1],
                abstained=False,
                abstain_reason="",
                expanded_nodes=len(self.kg.syndromes),
                avg_hops=1.0,
                latency_ms=dt,
                signal_breakdown={"proto": p_scores},
                best_paths=[],
            )

        # 完整 KG-HMAR 及各类消融变体
        use_astar = (mode != "wo_astar")
        use_mcts = (mode != "wo_mcts")
        signals, ev_paths, exp_n, avg_hops = self.extract_signals(
            facts, strengths, use_astar=use_astar, use_mcts=use_mcts
        )

        w = list(self.weights)
        tau = self.temperature
        if mode == "wo_ga":
            w = [0.20, 0.20, 0.20, 0.20, 0.20]
            tau = 0.35
        elif mode == "wo_astar":
            w[0] = 0.0
        elif mode == "wo_mcts":
            w[1] = 0.0
        elif mode == "wo_calib":
            w[2] = 0.0

        s_w = sum(w)
        if s_w <= 1e-9:
            w = [0.2] * 5
        else:
            w = [x / s_w for x in w]

        base_ranked = GeneticWeightOptimizer.fuse_scores(signals, w, tau, self.kg.syndromes)

        if mode == "wo_crag":
            rag_out = self.guard.verify_and_generate(
                facts=facts,
                reranked=base_ranked,
                evidence_paths=ev_paths.get(base_ranked[0][0], []),
                hard_negatives=[],
                enable_guardrail=False,
                injected_noise_claim=injected_noise_claim,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            return ReasoningTrace(
                method="KG-HMAR w/o CRAG",
                ranked=base_ranked,
                top_syndrome=base_ranked[0][0],
                top_confidence=base_ranked[0][1],
                abstained=False,
                abstain_reason="",
                expanded_nodes=exp_n,
                avg_hops=avg_hops,
                latency_ms=dt,
                signal_breakdown=signals,
                best_paths=ev_paths.get(base_ranked[0][0], [])[:5],
                rag_output=rag_out,
            )

        reranked, hard_negs = self.reranker.rerank(
            facts=facts,
            base_ranked=base_ranked,
            evidence_paths_by_syn=ev_paths,
            strengths=strengths,
        )
        top_syn = reranked[0][0]
        rag_out = self.guard.verify_and_generate(
            facts=facts,
            reranked=reranked,
            evidence_paths=ev_paths.get(top_syn, []),
            hard_negatives=hard_negs,
            enable_guardrail=True,
            injected_noise_claim=injected_noise_claim,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        return ReasoningTrace(
            method=f"KG-HMAR ({mode})",
            ranked=reranked,
            top_syndrome=rag_out.top_syndrome,
            top_confidence=rag_out.top_confidence,
            abstained=rag_out.abstained,
            abstain_reason=rag_out.abstain_reason,
            expanded_nodes=exp_n,
            avg_hops=avg_hops,
            latency_ms=dt,
            signal_breakdown=signals,
            best_paths=ev_paths.get(top_syn, [])[:5],
            rag_output=rag_out,
        )

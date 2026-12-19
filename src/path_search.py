# -*- coding: utf-8 -*-
"""
混合知识图谱多跳路径搜索模块 (path_search.py)
=============================================
实现面向知识图谱多跳推理的多种搜索策略及统一评估接口：
  1. BFS 无启发图谱路径搜索（基线对照）；
  2. A* 启发式语义引导路径搜索：
       f(n) = g(n) + w_h * h(n)
       其中 g(n) = sum(-log(edge_weight)) 为路径负对数可信代价，
            h(n) = (1 - sem_sim(n, target)) * lambda_sem + hop_lower_bound
       引入语义引导距离与目标导向剪枝，快速找到高可信度多跳证据链；
  3. MCTS（蒙特卡洛树搜索 + UCB1 + 语义引导 Rollout）：
       在噪声（缺失/误报/强度模糊）条件下对候选多跳路径进行随机探索与期望回报聚合，
       避免 A* 单路径贪婪搜索陷入局部误报噪声。
"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.kg_builder import KGEdge, TCMKnowledgeGraph


@dataclass
class SearchPathResult:
    syndrome: str
    best_path: List[Tuple[str, str, str]]
    score: float
    expanded_nodes: int
    avg_hops: float
    evidence_paths: List[List[Tuple[str, str, str]]] = field(default_factory=list)


class HybridKGPathSearcher:
    """支持 BFS、A* 语义启发搜索与 MCTS 路径探索的多跳推理搜索引擎。"""

    def __init__(self, kg: TCMKnowledgeGraph, seed: int = 2026) -> None:
        self.kg = kg
        self.seed = seed

    def _edge_cost(self, edge: KGEdge, facts_set: set, strengths: Optional[Dict[str, int]]) -> float:
        w = max(0.05, min(0.99, edge.weight))
        # 若从症状出发，融入症状强度与 IDF 信息增益调节
        if edge.src in facts_set:
            st = 3 if strengths is None else strengths.get(edge.src, 3)
            st_factor = {1: 0.72, 2: 0.88, 3: 1.00}.get(int(st), 0.90)
            idf_boost = min(1.25, 0.75 + 0.20 * self.kg.symptom_idf.get(edge.src, 1.0))
            w = max(0.05, min(0.99, w * st_factor * idf_boost))
        # 规则节点额外评估规则前件满足度（支持部分满足软衰减）
        if edge.rel == "规则推出":
            # 统计进入该规则的所有症状边，计算前件覆盖率
            in_edges = [e for e in self.kg.rev_adj.get(edge.src, []) if e.rel == "触发规则"]
            if in_edges:
                hit = sum(1 for e in in_edges if e.src in facts_set)
                ratio = hit / len(in_edges)
                w = max(0.05, min(0.99, w * (0.25 + 0.75 * ratio)))
        return -math.log(w)

    def _heuristic(self, node: str, target_syndrome: str, use_semantic: bool = True) -> float:
        if node == target_syndrome:
            return 0.0
        ntype = self.kg.node_types.get(node, "")
        # 最小剩余跳数下界估计
        min_hops = {"symptom": 1.0, "rule": 1.0, "pathogenesis": 1.0, "chain_rule": 1.0}.get(ntype, 2.0)
        base_h = 0.08 * min_hops
        if not use_semantic:
            return base_h
        sem = self.kg.semantic_similarity(node, target_syndrome)
        # 语义越相近，启发估计代价越小（保持可采纳/近可采纳性）
        return base_h + 0.35 * (1.0 - max(0.0, min(1.0, sem)))

    def search_bfs_to_syndrome(
        self,
        facts: List[str],
        target_syndrome: str,
        max_depth: int = 3,
        max_expansions: int = 240,
        strengths: Optional[Dict[str, int]] = None,
    ) -> SearchPathResult:
        """无启发广度优先多跳路径搜索（用于效率对照基线）。"""
        facts_set = set(facts)
        queue: List[Tuple[str, List[Tuple[str, str, str]], float]] = [(s, [], 0.0) for s in facts if s in self.kg.adj]
        visited_best: Dict[str, int] = {s: 0 for s in facts}
        found_paths: List[Tuple[float, List[Tuple[str, str, str]]]] = []
        expanded = 0

        idx = 0
        while idx < len(queue) and expanded < max_expansions:
            node, path, cost = queue[idx]
            idx += 1
            expanded += 1
            if len(path) >= max_depth:
                continue
            for edge in self.kg.adj.get(node, []):
                if edge.dst in ("", None):
                    continue
                # 防止回环，且不越过其他非目标证型（除链式规则）
                if any(step[0] == edge.dst for step in path):
                    continue
                if self.kg.node_types.get(edge.dst) in ("treatment", "formula", "herb", "care"):
                    continue
                new_cost = cost + self._edge_cost(edge, facts_set, strengths)
                new_path = path + [(edge.src, edge.rel, edge.dst)]
                if edge.dst == target_syndrome:
                    found_paths.append((new_cost, new_path))
                else:
                    depth = len(new_path)
                    if depth < max_depth and (edge.dst not in visited_best or depth <= visited_best[edge.dst]):
                        visited_best[edge.dst] = depth
                        queue.append((edge.dst, new_path, new_cost))

        return self._aggregate_paths(target_syndrome, found_paths, expanded, facts_set)

    def search_astar_to_syndrome(
        self,
        facts: List[str],
        target_syndrome: str,
        max_depth: int = 3,
        max_expansions: int = 120,
        use_semantic: bool = True,
        strengths: Optional[Dict[str, int]] = None,
    ) -> SearchPathResult:
        """A* 启发式 + 语义引导多跳路径搜索。"""
        facts_set = set(facts)
        pq: List[Tuple[float, float, int, str, List[Tuple[str, str, str]]]] = []
        counter = 0
        for s in facts:
            if s in self.kg.adj:
                h = self._heuristic(s, target_syndrome, use_semantic=use_semantic)
                heapq.heappush(pq, (h, 0.0, counter, s, []))
                counter += 1

        best_g: Dict[Tuple[str, int], float] = {}
        found_paths: List[Tuple[float, List[Tuple[str, str, str]]]] = []
        expanded = 0

        while pq and expanded < max_expansions:
            f_val, g_val, _, node, path = heapq.heappop(pq)
            depth = len(path)
            if depth >= max_depth:
                continue
            state_key = (node, depth)
            if state_key in best_g and g_val > best_g[state_key] + 1e-9:
                continue
            best_g[state_key] = g_val
            expanded += 1

            for edge in self.kg.adj.get(node, []):
                dst = edge.dst
                ntype = self.kg.node_types.get(dst, "")
                if ntype in ("treatment", "formula", "herb", "care"):
                    continue
                if ntype == "syndrome" and dst != target_syndrome:
                    continue
                if any(step[0] == dst for step in path):
                    continue
                new_g = g_val + self._edge_cost(edge, facts_set, strengths)
                new_path = path + [(edge.src, edge.rel, dst)]
                if dst == target_syndrome:
                    found_paths.append((new_g, new_path))
                    if len(found_paths) >= 12:
                        break
                elif depth + 1 < max_depth:
                    new_f = new_g + self._heuristic(dst, target_syndrome, use_semantic=use_semantic)
                    heapq.heappush(pq, (new_f, new_g, counter, dst, new_path))
                    counter += 1
            if len(found_paths) >= 12:
                break

        return self._aggregate_paths(target_syndrome, found_paths, expanded, facts_set)

    def _aggregate_paths(
        self,
        target_syndrome: str,
        found_paths: List[Tuple[float, List[Tuple[str, str, str]]]],
        expanded: int,
        facts_set: set,
    ) -> SearchPathResult:
        if not found_paths:
            return SearchPathResult(
                syndrome=target_syndrome,
                best_path=[],
                score=0.0,
                expanded_nodes=expanded,
                avg_hops=0.0,
                evidence_paths=[],
            )
        found_paths.sort(key=lambda x: x[0])
        # 按起点症状去重保留最优证据链，防止单一症状通过多条冗余边虚高得分
        per_symptom_best: Dict[str, Tuple[float, List[Tuple[str, str, str]]]] = {}
        for cost, p in found_paths:
            src_sym = p[0][0]
            if src_sym not in per_symptom_best or cost < per_symptom_best[src_sym][0]:
                per_symptom_best[src_sym] = (cost, p)

        # 用“证据覆盖率 × 路径平均置信度 × 语义对齐”计算综合 A* 路径分数
        core = self.kg.syndrome_core[target_syndrome]
        opt = self.kg.syndrome_optional[target_syndrome]
        core_hits = len(core & facts_set)
        opt_hits = len(opt & facts_set)
        core_cov = core_hits / max(1, len(core))
        opt_cov = opt_hits / max(1, len(opt))

        path_confs = [math.exp(-c) for c, _ in per_symptom_best.values()]
        # 概率噪声或融合（Noisy-OR 路径汇聚）
        noisy_or = 1.0
        for pc in path_confs[:8]:
            noisy_or *= (1.0 - min(0.92, pc * 0.72))
        agg_path_conf = 1.0 - noisy_or

        # 精确度惩罚：输入中不相关症状越多，单靠广撒网得到的虚高分数应受抑制
        unrelated = len(facts_set - core - opt)
        precision_term = len(per_symptom_best) / max(1.0, len(facts_set) + 0.5 * unrelated)

        score = 0.45 * agg_path_conf + 0.35 * core_cov + 0.12 * opt_cov + 0.08 * precision_term
        top_paths = [p for _, p in sorted(per_symptom_best.values(), key=lambda x: x[0])[:5]]
        avg_hops = sum(len(p) for p in top_paths) / max(1, len(top_paths))
        return SearchPathResult(
            syndrome=target_syndrome,
            best_path=top_paths[0],
            score=float(score),
            expanded_nodes=expanded,
            avg_hops=float(avg_hops),
            evidence_paths=top_paths,
        )

    def search_mcts(
        self,
        facts: List[str],
        strengths: Optional[Dict[str, int]] = None,
        n_simulations: int = 80,
        exploration_c: float = 1.15,
        seed: Optional[int] = None,
    ) -> Dict[str, Dict[str, object]]:
        """
        基于 UCB1 与语义引导 Rollout 的蒙特卡洛树搜索（MCTS）：
        树结构为：Root -> 观测症状节点 -> (规则/病机中间节点) -> 目标证型节点。
        返回各证型的 MCTS 访问统计、期望回报与代表性多跳推理路径。
        """
        rng = random.Random(self.seed if seed is None else seed)
        facts_set = set(facts)
        valid_facts = [s for s in facts if s in self.kg.adj]
        if not valid_facts:
            return {
                syn: {"score": 0.0, "visits": 0, "best_path": []}
                for syn in self.kg.syndromes
            }

        # 树节点统计：state_path_tuple -> [visits, total_reward]
        visits: Dict[Tuple[str, ...], int] = {("ROOT",): 0}
        rewards: Dict[Tuple[str, ...], float] = {("ROOT",): 0.0}
        syndrome_visits: Dict[str, int] = {syn: 0 for syn in self.kg.syndromes}
        syndrome_rewards: Dict[str, float] = {syn: 0.0 for syn in self.kg.syndromes}
        syndrome_best_path: Dict[str, Tuple[float, List[Tuple[str, str, str]]]] = {}

        def get_children(node: str) -> List[KGEdge]:
            if node == "ROOT":
                return [
                    KGEdge("ROOT", "观测症状", s, 0.90)
                    for s in valid_facts
                ]
            res = []
            for e in self.kg.adj.get(node, []):
                nt = self.kg.node_types.get(e.dst, "")
                if nt in ("rule", "pathogenesis", "syndrome", "chain_rule"):
                    res.append(e)
            return res

        for _ in range(n_simulations):
            cur = "ROOT"
            state_seq = ("ROOT",)
            path_edges: List[Tuple[str, str, str]] = []
            visited_states = [state_seq]
            reached_syn: Optional[str] = None

            # Selection + Expansion (最多 3 跳到达证型)
            for _depth in range(3):
                children = get_children(cur)
                if not children:
                    break
                # 避免回到已访问节点
                seen_nodes = set(state_seq)
                children = [e for e in children if e.dst not in seen_nodes]
                if not children:
                    break

                parent_v = max(1, visits.get(state_seq, 0))
                best_ucb = -1e9
                chosen_edge = None
                unvisited = [e for e in children if (state_seq + (e.dst,)) not in visits]
                if unvisited:
                    # 语义与边权引导的先验展开选择
                    weights = []
                    for e in unvisited:
                        w = max(0.05, e.weight)
                        if e.src in facts_set:
                            st = 3 if strengths is None else strengths.get(e.src, 3)
                            w *= {1: 0.70, 2: 0.86, 3: 1.00}.get(int(st), 0.90) * self.kg.symptom_idf.get(e.src, 1.0)
                        weights.append(w)
                    tot_w = sum(weights)
                    r_pick = rng.random() * tot_w
                    acc = 0.0
                    chosen_edge = unvisited[-1]
                    for e, w in zip(unvisited, weights):
                        acc += w
                        if r_pick <= acc:
                            chosen_edge = e
                            break
                else:
                    for e in children:
                        child_state = state_seq + (e.dst,)
                        cv = visits[child_state]
                        q = rewards[child_state] / cv
                        ucb = q + exploration_c * math.sqrt(math.log(parent_v + 1.0) / cv)
                        if ucb > best_ucb:
                            best_ucb = ucb
                            chosen_edge = e

                if chosen_edge is None:
                    break
                if chosen_edge.src != "ROOT":
                    path_edges.append((chosen_edge.src, chosen_edge.rel, chosen_edge.dst))
                cur = chosen_edge.dst
                state_seq = state_seq + (cur,)
                visited_states.append(state_seq)
                if self.kg.node_types.get(cur) == "syndrome":
                    reached_syn = cur
                    break

            # Simulation / Evaluation Reward
            reward = 0.0
            if reached_syn is not None:
                core = self.kg.syndrome_core[reached_syn]
                opt = self.kg.syndrome_optional[reached_syn]
                all_syn_syms = core | opt
                core_cov = len(core & facts_set) / max(1, len(core))
                opt_cov = len(opt & facts_set) / max(1, len(opt))
                prec = len(all_syn_syms & facts_set) / max(1, len(facts_set))
                # 语义引导一致性打分
                case_text = " ".join(facts)
                sem = self.kg.semantic_similarity(case_text, reached_syn)
                # 路径置信度
                p_conf = 1.0
                for s_n, r_n, d_n in path_edges:
                    # 查找对应边权
                    ew = 0.75
                    for cand_e in self.kg.adj.get(s_n, []):
                        if cand_e.rel == r_n and cand_e.dst == d_n:
                            ew = cand_e.weight
                            break
                    p_conf *= ew
                reward = 0.42 * core_cov + 0.18 * opt_cov + 0.18 * prec + 0.12 * sem + 0.10 * p_conf

                syndrome_visits[reached_syn] += 1
                syndrome_rewards[reached_syn] += reward
                prev = syndrome_best_path.get(reached_syn)
                if prev is None or reward > prev[0]:
                    syndrome_best_path[reached_syn] = (reward, list(path_edges))

            # Backpropagation
            for st_key in visited_states:
                visits[st_key] = visits.get(st_key, 0) + 1
                rewards[st_key] = rewards.get(st_key, 0.0) + reward

        # 汇总各证型的 MCTS 得分（结合访问频率与平均期望回报）
        total_syn_visits = max(1, sum(syndrome_visits.values()))
        out: Dict[str, Dict[str, object]] = {}
        for syn in self.kg.syndromes:
            v = syndrome_visits[syn]
            mean_r = (syndrome_rewards[syn] / v) if v > 0 else 0.0
            visit_ratio = v / total_syn_visits
            # 融合平均回报与归一化访问置信度
            score = 0.65 * mean_r + 0.35 * min(1.0, visit_ratio * 3.0)
            out[syn] = {
                "score": float(score),
                "visits": int(v),
                "mean_reward": float(mean_r),
                "best_path": syndrome_best_path[syn][1] if syn in syndrome_best_path else [],
            }
        return out

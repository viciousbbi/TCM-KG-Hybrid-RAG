# -*- coding: utf-8 -*-
"""
多跳知识图谱构建与语义表征模块 (kg_builder.py)
================================================
基于冻结的中医脾胃领域知识库（43 症状、43 规则、10 证型框架、99 条语义三元组），
构建带权有向多跳知识图谱 G=(V, E, W)，并提供：
  1. 症状 -> 规则/病机 -> 证型 -> 治法 -> 代表方 -> 药材 的 4-5 跳结构化图谱；
  2. 基于字符 n-gram + 领域语义属性融合的轻量级稠密语义向量（L2 归一化），
     用于在无外部大模型 API 时实现确定性可复现的语义引导计算；
  3. 寒/热/虚/实/湿/瘀等中医核心证素冲突检测矩阵。
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from src.knowledge_base import (
    CHAIN_RULES,
    FEATURE_RULES,
    FRAMES,
    RULES,
    SEMANTIC_NETWORK,
    SYMPTOMS,
)

# 寒热冲突语义集合（用于冲突感知与安全护栏）
COLD_SYMPTOMS = {
    "畏寒怕冷", "四肢不温", "舌淡苔白", "胃脘冷痛",
    "喜温喜按", "脉沉迟", "得温痛减", "遇寒加重", "口淡不渴", "苔白腻",
}
HEAT_SYMPTOMS = {
    "口干舌燥", "舌红少苔", "脉细数", "大便干结",
    "舌红苔黄腻", "脉滑数", "胃脘灼痛", "口苦", "烦躁易怒",
}
COLD_SYNDROMES = {"脾胃虚寒证", "寒邪客胃证", "寒湿困脾证"}
HEAT_SYNDROMES = {"胃阴不足证", "脾胃湿热证", "肝胃郁热证"}

# 每个证型的中医证素语义标签（用于跨节点语义引导）
SYNDROME_SEMANTIC_TAGS: Dict[str, List[str]] = {
    "脾胃虚寒证": ["虚", "寒", "脾阳不足", "冷痛", "温中健脾", "喜温喜按"],
    "脾气虚证": ["虚", "气虚", "运化无力", "乏力", "健脾益气", "便溏"],
    "胃阴不足证": ["虚", "热", "阴虚", "口干", "养阴益胃", "舌红少苔"],
    "脾胃湿热证": ["实", "热", "湿热", "黄腻", "清热化湿", "痞闷"],
    "食滞胃脘证": ["实", "积滞", "食积", "嗳腐", "消食导滞", "腹胀"],
    "寒邪客胃证": ["实", "寒", "外寒", "暴痛", "散寒止痛", "遇寒加重"],
    "肝气犯胃证": ["实", "气滞", "情志", "胀痛连胁", "疏肝理气", "脉弦"],
    "肝胃郁热证": ["实", "热", "郁热", "灼痛", "疏肝泄热", "口苦易怒"],
    "瘀血停胃证": ["实", "血瘀", "刺痛", "定处", "活血化瘀", "脉涩"],
    "寒湿困脾证": ["实", "寒", "湿", "寒湿", "温化寒湿", "苔白腻"],
}


@dataclass(frozen=True)
class KGEdge:
    src: str
    rel: str
    dst: str
    weight: float
    meta: str = ""


class TCMKnowledgeGraph:
    """中医脾胃多跳知识图谱及语义索引。"""

    def __init__(self) -> None:
        self.symptom_names: List[str] = sorted(SYMPTOMS.values())
        self.symptom_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.symptom_names)}
        self.syndromes: List[str] = sorted(FRAMES.keys())
        self.syndrome_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.syndromes)}

        self.adj: Dict[str, List[KGEdge]] = defaultdict(list)
        self.rev_adj: Dict[str, List[KGEdge]] = defaultdict(list)
        self.node_types: Dict[str, str] = {}
        self.triples: List[Tuple[str, str, str, float]] = []

        # 证型主症、次症与规则映射
        self.syndrome_core: Dict[str, Set[str]] = {}
        self.syndrome_optional: Dict[str, Set[str]] = {}
        self.syndrome_rules: Dict[str, List[dict]] = defaultdict(list)
        self.symptom_idf: Dict[str, float] = {}

        self._build_graph()
        self._build_semantic_embeddings()

    def _add_edge(self, src: str, rel: str, dst: str, weight: float, src_type: str, dst_type: str, meta: str = "") -> None:
        self.node_types.setdefault(src, src_type)
        self.node_types.setdefault(dst, dst_type)
        edge = KGEdge(src=src, rel=rel, dst=dst, weight=float(weight), meta=meta)
        self.adj[src].append(edge)
        self.rev_adj[dst].append(edge)
        self.triples.append((src, rel, dst, float(weight)))

    def _build_graph(self) -> None:
        # 1. 症状节点与证型框架
        for syn, frame in FRAMES.items():
            core = set(frame.get("主症", ())) & set(self.symptom_names)
            opt = set(frame.get("兼症", ())) & set(self.symptom_names)
            for k in ("舌象", "脉象"):
                if frame.get(k) in self.symptom_to_idx:
                    opt.add(frame[k])
            self.syndrome_core[syn] = core
            self.syndrome_optional[syn] = opt - core

            # 框架直连：症状 -> 证型（主症权重 0.88，次症/舌脉权重 0.62）
            for s in sorted(core):
                self._add_edge(s, "主症指向", syn, 0.88, "symptom", "syndrome", meta="core")
            for s in sorted(opt - core):
                self._add_edge(s, "次症支持", syn, 0.62, "symptom", "syndrome", meta="optional")

            # 病机节点（中间跳）
            patho = frame.get("病机", f"{syn}病机")
            self._add_edge(syn, "核心病机", patho, 0.95, "syndrome", "pathogenesis")
            for s in sorted(core):
                self._add_edge(s, "反映病机", patho, 0.82, "symptom", "pathogenesis")
            self._add_edge(patho, "辨证归属", syn, 0.92, "pathogenesis", "syndrome")

            # 调护建议
            care = frame.get("调护", "")
            if care:
                self._add_edge(syn, "调护建议", care, 0.90, "syndrome", "care")

        # 2. 产生式规则节点（多跳：症状 -> 规则证据节点 -> 证型）
        all_rules = list(RULES) + list(FEATURE_RULES)
        for r in all_rules:
            rid = r["id"]
            syn = r["conclusion"]
            cf = float(r.get("cf", 0.75))
            prems = [SYMPTOMS[p] for p in r["premises"] if p in SYMPTOMS]
            if syn in self.syndrome_to_idx:
                self.syndrome_rules[syn].append({"id": rid, "premises": prems, "cf": cf, "desc": r.get("desc", "")})
                for s in prems:
                    if s not in self.syndrome_core[syn]:
                        self.syndrome_optional[syn].add(s)
                    self._add_edge(s, "触发规则", rid, min(0.95, cf + 0.05), "symptom", "rule", meta=r.get("desc", ""))
                self._add_edge(rid, "规则推出", syn, cf, "rule", "syndrome", meta=r.get("desc", ""))

        # 3. 链式规则（证型 -> 证型转归/兼夹）
        for cr in CHAIN_RULES:
            cid = cr["id"]
            cf = float(cr.get("cf", 0.75))
            prems = cr["premises"]
            concl = cr["conclusion"]
            for p in prems:
                p_name = SYMPTOMS.get(p, p)
                p_type = "symptom" if p in SYMPTOMS else "syndrome"
                self._add_edge(p_name, "链式前件", cid, cf, p_type, "chain_rule", meta=cr.get("desc", ""))
            self._add_edge(cid, "链式推出", concl, cf, "chain_rule", "syndrome", meta=cr.get("desc", ""))

        # 4. 语义网络（证型 -> 治法 -> 代表方 -> 组成药材）
        for h, rel, t in SEMANTIC_NETWORK:
            h_type = "syndrome" if h in FRAMES else ("formula" if rel == "组成" else "entity")
            t_type = "herb" if rel == "组成" else ("treatment" if rel == "治法" else "formula")
            self._add_edge(h, rel, t, 0.94, h_type, t_type)

        # 5. 计算症状的 IDF 信息增益（区分高鉴别度特异性症状与泛化症状）
        num_syn = len(self.syndromes)
        for s in self.symptom_names:
            df = sum(1 for syn in self.syndromes if s in self.syndrome_core[syn] or s in self.syndrome_optional[syn])
            self.symptom_idf[s] = math.log((num_syn + 1.0) / (df + 0.5)) + 1.0

    def _build_semantic_embeddings(self) -> None:
        """构建字符 1-gram/2-gram + 领域属性融合的稠密向量（供语义引导与对比检索）。"""
        vocab: Dict[str, int] = {}

        def tokenize(text: str) -> List[str]:
            toks = list(text)
            for i in range(len(text) - 1):
                toks.append(text[i : i + 2])
            return toks

        corpus_texts: Dict[str, str] = {}
        for s in self.symptom_names:
            extra = "寒" if s in COLD_SYMPTOMS else ("热" if s in HEAT_SYMPTOMS else "")
            corpus_texts[s] = f"{s} {extra}"
        for syn in self.syndromes:
            frame = FRAMES[syn]
            tags = " ".join(SYNDROME_SEMANTIC_TAGS.get(syn, []))
            core_str = " ".join(sorted(self.syndrome_core[syn]))
            opt_str = " ".join(sorted(self.syndrome_optional[syn]))
            corpus_texts[syn] = (
                f"{syn} {tags} {frame.get('病机', '')} {frame.get('治法', '')} "
                f"{frame.get('代表方', '')} {core_str} {opt_str}"
            )
        for node, ntype in self.node_types.items():
            if node not in corpus_texts:
                corpus_texts[node] = node

        for text in corpus_texts.values():
            for tok in tokenize(text):
                if tok.strip() and tok not in vocab:
                    vocab[tok] = len(vocab)

        self.vocab = vocab
        self.emb_dim = len(vocab)
        self.embeddings: Dict[str, np.ndarray] = {}
        for node, text in corpus_texts.items():
            vec = np.zeros(self.emb_dim, dtype=np.float64)
            for tok in tokenize(text):
                idx = vocab.get(tok)
                if idx is not None:
                    vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            self.embeddings[node] = vec

    def encode_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.emb_dim, dtype=np.float64)
        toks = list(text) + [text[i : i + 2] for i in range(max(0, len(text) - 1))]
        for tok in toks:
            idx = self.vocab.get(tok)
            if idx is not None:
                vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def semantic_similarity(self, a: str, b: str) -> float:
        va = self.embeddings.get(a)
        if va is None:
            va = self.encode_text(a)
        vb = self.embeddings.get(b)
        if vb is None:
            vb = self.encode_text(b)
        return float(np.dot(va, vb))

    def case_to_vector(self, facts: List[str], strengths: Dict[str, int] | None = None) -> np.ndarray:
        """将病例症状及强度（1/2/3）编码为 43 维带 IDF 加权的归一化特征向量。"""
        vec = np.zeros(len(self.symptom_names), dtype=np.float64)
        for s in facts:
            idx = self.symptom_to_idx.get(s)
            if idx is not None:
                st = 3 if strengths is None else strengths.get(s, 3)
                weight = {1: 0.55, 2: 0.80, 3: 1.00}.get(int(st), 0.85)
                vec[idx] = weight * self.symptom_idf[s]
        return vec

    def detect_conflict(self, facts: List[str]) -> Dict[str, object]:
        """检测寒热证素并存冲突。"""
        fset = set(facts)
        cold_hits = sorted(fset & COLD_SYMPTOMS)
        heat_hits = sorted(fset & HEAT_SYMPTOMS)
        has_conflict = len(cold_hits) >= 1 and len(heat_hits) >= 1
        # 严重冲突：寒热各有至少 2 个独立体征，或舌脉直接对立
        severe = (len(cold_hits) >= 2 and len(heat_hits) >= 2) or (
            "舌淡苔白" in fset and ("舌红少苔" in fset or "舌红苔黄腻" in fset)
        )
        return {
            "has_conflict": has_conflict,
            "severe": severe,
            "cold_hits": cold_hits,
            "heat_hits": heat_hits,
            "conflict_ratio": min(len(cold_hits), len(heat_hits)) / max(1, len(cold_hits) + len(heat_hits)),
        }

    def get_treatment_chain(self, syndrome: str) -> Dict[str, object]:
        """沿着知识图谱多跳检索：证型 -> 治法 -> 代表方 -> 组成药材。"""
        frame = FRAMES.get(syndrome, {})
        treatments = [e.dst for e in self.adj.get(syndrome, []) if e.rel == "治法"]
        formulas = [e.dst for e in self.adj.get(syndrome, []) if e.rel == "代表方"]
        herbs: List[str] = []
        for f in formulas:
            herbs.extend([e.dst for e in self.adj.get(f, []) if e.rel == "组成"])
        return {
            "syndrome": syndrome,
            "pathogenesis": frame.get("病机", ""),
            "treatments": treatments or ([frame["治法"]] if "治法" in frame else []),
            "formulas": formulas or ([frame["代表方"]] if "代表方" in frame else []),
            "herbs": herbs,
            "care": frame.get("调护", ""),
        }

    def stats(self) -> Dict[str, int]:
        return {
            "num_nodes": len(self.node_types),
            "num_edges": len(self.triples),
            "num_symptoms": len(self.symptom_names),
            "num_syndromes": len(self.syndromes),
            "num_rules": len(RULES) + len(FEATURE_RULES) + len(CHAIN_RULES),
            "num_semantic_triples": len(SEMANTIC_NETWORK),
        }

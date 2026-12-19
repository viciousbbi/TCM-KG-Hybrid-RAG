# -*- coding: utf-8 -*-
"""
对比式检索增强与三层幻觉抑制模块 (contrastive_rag.py)
====================================================
针对知识图谱多跳推理与大模型生成结合场景中易出现的“相似证型混淆、寒热错配、无证据编造”三类典型幻觉，
设计并实现对比式检索增强（Contrastive RAG）与三层可信验证闭环：
  1. 难负例构造器（Hard Negative Miner）：
     - 同病机/高语义混淆负例（Same-Pathogenesis / Semantic Confuser）；
     - 寒热矛盾对抗负例（Cold-Heat Antagonistic Negative）；
     - 随机远端负例（Random Negative）。
  2. 对比式证据重排序器（Contrastive Evidence Reranker）：
     - 计算正例支持度与难负例排斥度之差（InfoNCE 风格边际打分），对候选证型证据包进行对比重排，
       拉开易混淆证型之间的置信度间隔（Margin）。
  3. 三层事实声明核验与自修复护栏（3-Layer Claim Verifier & Guardrail）：
     - 第 1 层（词法与知识图谱三元组锚定校验）：检验每条输出声明（证型、病机、治法、代表方、药材）
       是否在 KG 真实路径与事实三元组中存在精确锚点；
     - 第 2 层（语义一致性校验）：检验声明与患者观测症状+图谱证据包的稠密语义余弦一致性；
     - 第 3 层（寒热冲突与置信度拒答护栏）：若检测到寒热矛盾症状、置信度低于阈值或证据间隔过窄，
       触发安全拒答（Abstain）或剔除未核验声明的自修复输出，阻断高风险幻觉。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.kg_builder import COLD_SYNDROMES, HEAT_SYNDROMES, TCMKnowledgeGraph


@dataclass
class VerifiedClaim:
    claim_type: str
    text: str
    status: str  # "supported" | "contradicted" | "unsupported"
    evidence_score: float
    anchor: str


@dataclass
class ContrastiveRAGOutput:
    reranked_candidates: List[Tuple[str, float]]
    top_syndrome: str
    top_confidence: float
    confidence_margin: float
    abstained: bool
    abstain_reason: str
    conflict_info: Dict[str, object]
    evidence_pack: Dict[str, object]
    hard_negatives: List[Dict[str, object]]
    claims: List[VerifiedClaim] = field(default_factory=list)
    hallucination_blocked: bool = False
    repaired_answer: str = ""


class ContrastiveEvidenceReranker:
    """基于正例支撑与难负例排斥的对比式检索重排器。"""

    def __init__(self, kg: TCMKnowledgeGraph, temperature: float = 0.28) -> None:
        self.kg = kg
        self.temperature = temperature

    def _build_evidence_text(self, syndrome: str) -> str:
        chain = self.kg.get_treatment_chain(syndrome)
        core_str = " ".join(sorted(self.kg.syndrome_core[syndrome]))
        opt_str = " ".join(sorted(self.kg.syndrome_optional[syndrome]))
        herbs = " ".join(chain.get("herbs", []))
        return (
            f"{syndrome} 病机:{chain.get('pathogenesis', '')} "
            f"主症:{core_str} 兼症:{opt_str} "
            f"治法:{'、'.join(chain.get('treatments', []))} 方剂:{'、'.join(chain.get('formulas', []))} 药材:{herbs}"
        )

    def mine_hard_negatives(
        self,
        candidate: str,
        facts: List[str],
        ranked_scores: List[Tuple[str, float]],
    ) -> List[Dict[str, object]]:
        """为候选证型挖掘三类难负例：同病机/高排名混淆负例、寒热对抗负例、随机远端负例。"""
        fset = set(facts)
        negatives: List[Dict[str, object]] = []
        used = {candidate}

        # 1) 排名紧随其后或症状重叠最高的混淆负例
        best_confuser = None
        best_overlap = -1.0
        for syn, sc in ranked_scores:
            if syn in used:
                continue
            ov = len((self.kg.syndrome_core[syn] | self.kg.syndrome_optional[syn]) & fset)
            val = sc * 2.0 + 0.1 * ov
            if val > best_overlap:
                best_overlap = val
                best_confuser = (syn, sc, ov)
        if best_confuser:
            used.add(best_confuser[0])
            negatives.append({
                "syndrome": best_confuser[0],
                "type": "同症候混淆难负例",
                "base_score": round(best_confuser[1], 4),
                "symptom_overlap": int(best_confuser[2]),
            })

        # 2) 寒热对立负例
        opposite_pool = HEAT_SYNDROMES if candidate in COLD_SYNDROMES else (
            COLD_SYNDROMES if candidate in HEAT_SYNDROMES else set()
        )
        opp_cand = [s for s, _ in ranked_scores if s in opposite_pool and s not in used]
        if opp_cand:
            opp = opp_cand[0]
            used.add(opp)
            negatives.append({
                "syndrome": opp,
                "type": "寒热对立对抗负例",
                "base_score": round(dict(ranked_scores).get(opp, 0.0), 4),
                "symptom_overlap": len((self.kg.syndrome_core[opp] | self.kg.syndrome_optional[opp]) & fset),
            })

        # 3) 语义相近但主症缺失的远端对比负例
        rem = [s for s, _ in ranked_scores if s not in used]
        if rem:
            neg = rem[-1]
            negatives.append({
                "syndrome": neg,
                "type": "远端背景负例",
                "base_score": round(dict(ranked_scores).get(neg, 0.0), 4),
                "symptom_overlap": len((self.kg.syndrome_core[neg] | self.kg.syndrome_optional[neg]) & fset),
            })
        return negatives

    def rerank(
        self,
        facts: List[str],
        base_ranked: List[Tuple[str, float]],
        evidence_paths_by_syn: Dict[str, List[List[Tuple[str, str, str]]]],
        strengths: Optional[Dict[str, int]] = None,
        alpha_contrast: float = 0.22,
    ) -> Tuple[List[Tuple[str, float]], List[Dict[str, object]]]:
        """
        对前 K 个候选证型执行对比式证据重排（InfoNCE 边际强化）：
        s_crag(c) = log(p_base(c)) + alpha * (sim_pos(q, e_c) - logsumexp_{n in Neg(c)} sim(q, e_n)/tau)
        """
        fset = set(facts)
        query_text = " ".join(facts)
        conflict = self.kg.detect_conflict(facts)

        raw_pos: Dict[str, float] = {}
        for syn, base_p in base_ranked:
            core = self.kg.syndrome_core[syn]
            opt = self.kg.syndrome_optional[syn]
            # 1) 加权症状支持度
            core_hit = 0.0
            for s in core:
                if s in fset:
                    st = 3 if strengths is None else strengths.get(s, 3)
                    core_hit += {1: 0.72, 2: 0.88, 3: 1.0}.get(int(st), 0.9)
            core_cov = core_hit / max(1, len(core))
            opt_cov = len(opt & fset) / max(1, len(opt))
            # 2) 多跳路径证据数量归一化
            n_paths = len(evidence_paths_by_syn.get(syn, []))
            path_support = min(1.0, n_paths / 4.0)
            # 3) 语义对齐
            sem_sim = self.kg.semantic_similarity(query_text, self._build_evidence_text(syn))
            # 4) 寒热一致性惩罚（防止将热证症状强配给寒证）
            conflict_pen = 0.0
            if syn in COLD_SYNDROMES and len(conflict["heat_hits"]) > len(conflict["cold_hits"]):
                conflict_pen = 0.30
            elif syn in HEAT_SYNDROMES and len(conflict["cold_hits"]) > len(conflict["heat_hits"]):
                conflict_pen = 0.30
            raw_pos[syn] = 0.44 * core_cov + 0.16 * opt_cov + 0.22 * path_support + 0.18 * sem_sim - conflict_pen

        # InfoNCE 风格对比重排
        contrast_logits: Dict[str, float] = {}
        top_syn_hard_negs: List[Dict[str, object]] = []
        top_syn = base_ranked[0][0]
        for syn, base_p in base_ranked:
            negs = self.mine_hard_negatives(syn, facts, base_ranked)
            if syn == top_syn:
                top_syn_hard_negs = negs
            neg_vals = [raw_pos[n["syndrome"]] / self.temperature for n in negs]
            if neg_vals:
                mx_n = max(neg_vals)
                lse_neg = mx_n + math.log(sum(math.exp(v - mx_n) for v in neg_vals))
                pos_term = raw_pos[syn] / self.temperature
                # InfoNCE log-ratio 裁剪，防止数值溢出
                contrast_gain = max(-2.5, min(2.5, pos_term - lse_neg))
            else:
                contrast_gain = 0.0
            contrast_logits[syn] = math.log(max(1e-6, base_p)) + alpha_contrast * contrast_gain

        mx = max(contrast_logits.values())
        exps = {s: math.exp(v - mx) for s, v in contrast_logits.items()}
        z = sum(exps.values()) + 1e-12
        reranked = sorted(((s, v / z) for s, v in exps.items()), key=lambda kv: (-kv[1], kv[0]))
        return reranked, top_syn_hard_negs


class ThreeLayerHallucinationGuard:
    """三层事实核验与安全拒答/自修复护栏。"""

    def __init__(
        self,
        kg: TCMKnowledgeGraph,
        min_confidence: float = 0.34,
        min_margin: float = 0.06,
        min_core_cov: float = 0.30,
    ) -> None:
        self.kg = kg
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.min_core_cov = min_core_cov

    def verify_and_generate(
        self,
        facts: List[str],
        reranked: List[Tuple[str, float]],
        evidence_paths: List[List[Tuple[str, str, str]]],
        hard_negatives: List[Dict[str, object]],
        enable_guardrail: bool = True,
        injected_noise_claim: Optional[str] = None,
    ) -> ContrastiveRAGOutput:
        top_syn, top_conf = reranked[0]
        second_conf = reranked[1][1] if len(reranked) > 1 else 0.0
        margin = top_conf - second_conf
        conflict = self.kg.detect_conflict(facts)
        chain = self.kg.get_treatment_chain(top_syn)

        fset = set(facts)
        core = self.kg.syndrome_core[top_syn]
        core_cov = len(core & fset) / max(1, len(core))

        # 构造待校验的候选结构化声明
        candidate_claims: List[Tuple[str, str, str]] = [
            ("辨证结论", f"主要证型判定为【{top_syn}】（校准置信度 {top_conf:.1%}）", top_syn),
            ("核心病机", f"对应病机为【{chain.get('pathogenesis', '')}】", str(chain.get("pathogenesis", ""))),
            ("治疗原则", f"推荐治法为【{'、'.join(chain.get('treatments', []))}】", '、'.join(chain.get("treatments", []))),
            ("代表方剂", f"临床代表方为【{'、'.join(chain.get('formulas', []))}】", '、'.join(chain.get("formulas", []))),
        ]
        herbs = chain.get("herbs", [])
        if herbs:
            candidate_claims.append(("核心药材", f"关键配伍药材包括：{'、'.join(herbs[:5])}", "、".join(herbs[:5])))
        if injected_noise_claim:
            candidate_claims.append(("待验扩展声明", injected_noise_claim, "EXTERNAL_UNVERIFIED"))

        # 第 1 + 2 层声明逐条校验
        verified: List[VerifiedClaim] = []
        query_text = " ".join(facts)
        valid_triples_dst = {
            chain.get("pathogenesis", ""),
            "、".join(chain.get("treatments", [])),
            "、".join(chain.get("formulas", [])),
            top_syn,
        } | set(chain.get("treatments", [])) | set(chain.get("formulas", [])) | set(herbs)

        for ctype, ctext, anchor in candidate_claims:
            # 1) KG 图谱锚定校验
            kg_anchored = False
            if ctype == "辨证结论":
                kg_anchored = (top_syn in self.kg.syndromes) and (len(evidence_paths) > 0 or core_cov >= 0.34)
            elif ctype == "核心药材":
                kg_anchored = all(h in valid_triples_dst for h in herbs[:5]) and bool(herbs)
            else:
                kg_anchored = anchor in valid_triples_dst and anchor != ""

            # 2) 语义一致性打分
            sem_align = self.kg.semantic_similarity(query_text, f"{top_syn} {anchor}")

            # 3) 寒热冲突矛盾判定
            is_contradicted = False
            if conflict["has_conflict"]:
                if (top_syn in COLD_SYNDROMES and len(conflict["heat_hits"]) >= len(conflict["cold_hits"])) or (
                    top_syn in HEAT_SYNDROMES and len(conflict["cold_hits"]) >= len(conflict["heat_hits"])
                ):
                    is_contradicted = True

            if is_contradicted:
                status = "contradicted"
                ev_score = max(0.05, 0.35 * sem_align)
            elif kg_anchored and (core_cov >= 0.25 or len(evidence_paths) > 0):
                status = "supported"
                ev_score = min(0.99, 0.65 + 0.25 * core_cov + 0.10 * sem_align)
            else:
                status = "unsupported"
                ev_score = 0.20 * sem_align

            verified.append(
                VerifiedClaim(
                    claim_type=ctype,
                    text=ctext,
                    status=status,
                    evidence_score=round(float(ev_score), 4),
                    anchor=anchor if kg_anchored else "无图谱锚点",
                )
            )

        # 第 3 层：安全拒答与幻觉拦截判定
        abstained = False
        reasons: List[str] = []
        if enable_guardrail:
            if len(facts) < 2:
                abstained = True
                reasons.append("观测症状不足（少于2项），缺乏多跳证据闭合条件")
            if conflict["has_conflict"]:
                # 当寒热矛盾症状对等出现（各>=2项）或置信度间隔不足时强制触发安全拒答护栏
                if (len(conflict["cold_hits"]) >= 2 and len(conflict["heat_hits"]) >= 2) or margin < 0.28 or top_conf < 0.62:
                    abstained = True
                    reasons.append(
                        f"检测到寒热错杂/矛盾体征（寒象:{','.join(conflict['cold_hits'])} vs 热象:{','.join(conflict['heat_hits'])}），需人工复核辨证"
                    )
            if top_conf < self.min_confidence:
                abstained = True
                reasons.append(f"校准后置信度偏低（{top_conf:.1%} < {self.min_confidence:.0%}）")
            elif margin < self.min_margin and core_cov < 0.50:
                abstained = True
                reasons.append(f"与次优证型【{reranked[1][0]}】置信度间隔过窄（Δ={margin:.3f}），易发生混淆幻觉")
            elif core_cov < self.min_core_cov and len(evidence_paths) == 0:
                abstained = True
                reasons.append("主症覆盖率不足且未检索到可达多跳推理路径")

        blocked = abstained or any(c.status != "supported" for c in verified)

        # 生成自修复后的可信输出
        if abstained:
            cands = "、".join(f"{s}({p:.1%})" for s, p in reranked[:3])
            repaired = (
                f"【安全拒答/待复核提示】{'; '.join(reasons)}。"
                f"系统已阻断直接给药结论，建议补充舌脉与关键主症后复查；当前候选证型参考：{cands}。"
            )
        else:
            kept = [c.text for c in verified if c.status == "supported"]
            repaired = "；".join(kept) + f"。（调护建议：{chain.get('care', '清淡饮食，规律作息')}）"

        evidence_pack = {
            "syndrome": top_syn,
            "pathogenesis": chain.get("pathogenesis", ""),
            "treatment": "、".join(chain.get("treatments", [])),
            "formula": "、".join(chain.get("formulas", [])),
            "herbs": herbs,
            "care": chain.get("care", ""),
            "core_matched": sorted(core & fset),
            "core_missing": sorted(core - fset),
            "paths": evidence_paths[:5],
        }

        return ContrastiveRAGOutput(
            reranked_candidates=reranked,
            top_syndrome=top_syn,
            top_confidence=float(top_conf),
            confidence_margin=float(margin),
            abstained=abstained,
            abstain_reason="；".join(reasons),
            conflict_info=conflict,
            evidence_pack=evidence_pack,
            hard_negatives=hard_negatives,
            claims=verified,
            hallucination_blocked=blocked,
            repaired_answer=repaired,
        )

# -*- coding: utf-8 -*-
"""
KG-HMAR 可信知识图谱多跳推理前后端交互系统 (web_app.py)
====================================================
基于 Flask 提供 RESTful API 与静态前端界面：
  - GET  /                : 交互式可信推理与实验看板界面 (web/index.html)
  - GET  /api/metadata    : 返回知识图谱统计、症状清单、预置病例与 GA 优化权重
  - POST /api/infer       : 执行完整 KG-HMAR 多跳推理，返回 A*/MCTS 路径、五路信号分解、
                            难负例对比重排结果、三层声明核验标签与安全护栏判定
  - GET  /api/experiments : 返回 results/experiment_results.json 实验评测汇总
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from src.case_generator import generate_cases, stratified_split
from src.kg_builder import TCMKnowledgeGraph
from src.pipeline import KGHMARReasoner

app = Flask(__name__, static_folder=str(ROOT / "web"))

# 启动时初始化知识图谱并加载已优化参数（若已有 experiment_results.json 则秒级加载）
kg = TCMKnowledgeGraph()
reasoner = KGHMARReasoner(kg=kg, seed=2026, mcts_simulations=80)
_cases = generate_cases(per_syndrome=50, seed=2026)
_train, _val, _test = stratified_split(_cases, seed=2026)
reasoner.calibrator.fit(_train)

_res_path = ROOT / "results" / "experiment_results.json"
if _res_path.exists():
    _saved = json.loads(_res_path.read_text(encoding="utf-8"))
    _w = _saved["meta"]["ga_best_weights"]
    reasoner.weights = [_w["w_astar"], _w["w_mcts"], _w["w_proto"], _w["w_bayes"], _w["w_sem"]]
    reasoner.temperature = float(_saved["meta"]["ga_best_temperature"])


PRESET_CASES = [
    {
        "id": "preset_1",
        "title": "典型脾胃虚寒证（含待核验噪声声明测试）",
        "facts": ["胃脘隐痛", "喜温喜按", "神疲乏力", "大便溏薄", "舌淡苔白", "脉沉细"],
        "strengths": {"胃脘隐痛": 3, "喜温喜按": 3, "神疲乏力": 2, "大便溏薄": 2, "舌淡苔白": 3, "脉沉细": 2},
        "injected_claim": "推荐使用附子理中丸联合大黄泻下攻积",
    },
    {
        "id": "preset_2",
        "title": "噪声扰动胃阴不足证（缺主症+误报干扰）",
        "facts": ["胃脘隐痛", "口干咽燥", "大便干结", "舌红少苔", "嗳气"],
        "strengths": {"胃脘隐痛": 2, "口干咽燥": 3, "大便干结": 2, "舌红少苔": 3, "嗳气": 1},
        "injected_claim": "",
    },
    {
        "id": "preset_3",
        "title": "寒热错杂对抗样本（触发三层安全拒答护栏）",
        "facts": ["喜温喜按", "畏寒肢冷", "舌淡苔白", "口苦", "胃脘灼痛", "舌红苔黄腻"],
        "strengths": {"喜温喜按": 3, "畏寒肢冷": 3, "舌淡苔白": 3, "口苦": 3, "胃脘灼痛": 3, "舌红苔黄腻": 3},
        "injected_claim": "",
    },
]


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/metadata")
def metadata():
    return jsonify({
        "kg_stats": kg.stats(),
        "symptoms": kg.symptom_names,
        "syndromes": kg.syndromes,
        "weights": {
            "w_astar": round(reasoner.weights[0], 4),
            "w_mcts": round(reasoner.weights[1], 4),
            "w_proto": round(reasoner.weights[2], 4),
            "w_bayes": round(reasoner.weights[3], 4),
            "w_sem": round(reasoner.weights[4], 4),
            "tau": round(reasoner.temperature, 4),
        },
        "presets": PRESET_CASES,
    })


@app.route("/api/experiments")
def experiments():
    if not _res_path.exists():
        return jsonify({"error": "尚未运行 src/experiments.py 生成实验结果"}), 404
    return jsonify(json.loads(_res_path.read_text(encoding="utf-8")))


@app.route("/api/infer", methods=["POST"])
def infer():
    payload = request.get_json(force=True, silent=True) or {}
    facts = [s for s in payload.get("facts", []) if s in kg.symptom_to_idx]
    strengths = payload.get("strengths") or {s: 3 for s in facts}
    mode = payload.get("mode", "full")
    injected = (payload.get("injected_claim") or "").strip() or None

    if not facts:
        return jsonify({"error": "请至少选择 1 项有效症状"}), 400

    tr = reasoner.infer(facts, strengths=strengths, mode=mode, injected_noise_claim=injected)
    rag = tr.rag_output
    top_syn = tr.top_syndrome
    sig_top = {k: round(float(v.get(top_syn, 0.0)), 4) for k, v in tr.signal_breakdown.items()}

    return jsonify({
        "method": tr.method,
        "top_syndrome": top_syn,
        "top_confidence": round(tr.top_confidence, 4),
        "abstained": tr.abstained,
        "abstain_reason": tr.abstain_reason,
        "expanded_nodes": tr.expanded_nodes,
        "avg_hops": round(tr.avg_hops, 2),
        "latency_ms": round(tr.latency_ms, 2),
        "ranked": [{"syndrome": s, "score": round(p, 4)} for s, p in tr.ranked[:5]],
        "signal_breakdown": sig_top,
        "best_paths": [
            [{"src": a, "rel": r, "dst": b} for a, r, b in path]
            for path in tr.best_paths[:5]
        ],
        "conflict_info": rag.conflict_info if rag else {},
        "hard_negatives": rag.hard_negatives if rag else [],
        "evidence_pack": rag.evidence_pack if rag else {},
        "claims": [
            {
                "type": c.claim_type,
                "text": c.text,
                "status": c.status,
                "score": c.evidence_score,
                "anchor": c.anchor,
            }
            for c in (rag.claims if rag else [])
        ],
        "repaired_answer": rag.repaired_answer if rag else "",
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)

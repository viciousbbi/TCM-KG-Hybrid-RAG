"""知识库合成病例；标签是生成来源，不是临床金标准。"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from knowledge_base import FRAMES, RULES, SYMPTOMS

NAMES = tuple(sorted(SYMPTOMS.values()))


def symptom_profiles():
    """只读取冻结知识库：主症必选，其余框架/规则症状作为次症。"""
    profiles = {}
    for syndrome, frame in FRAMES.items():
        core = set(frame["主症"]) & set(NAMES)
        optional = set(frame.get("兼症", ())) & set(NAMES)
        optional.update(frame[k] for k in ("舌象", "脉象") if frame.get(k) in NAMES)
        for rule in RULES:
            if rule["conclusion"] == syndrome:
                optional.update(SYMPTOMS[p] for p in rule["premises"] if p in SYMPTOMS)
        profiles[syndrome] = (tuple(sorted(core)), tuple(sorted(optional - core)))
    return profiles


def generate_cases(per_syndrome=50, seed=2026, prefix="C"):
    if per_syndrome < 1:
        raise ValueError("每证型病例数必须为正整数")
    rng = random.Random(seed)
    cases = []
    for syndrome, (core, optional) in symptom_profiles().items():
        for _ in range(per_syndrome):
            facts = sorted(set(core) | {s for s in optional if rng.random() < .5})
            cases.append({"id": f"{prefix}{len(cases)+1:04d}", "facts": facts,
                          "strengths": {s: 3 for s in facts}, "truth": syndrome})
    return cases


def perturb_cases(cases, missing=0., false_positive=0., fuzz=0., seed=2026):
    """缺失率按已有症状、误报率按原本没有的症状独立 Bernoulli 采样。

    强度模糊化按 fuzz 的概率将存在症状从重改为轻/中，缺失症状不复活。
    原病例 ID 保留，便于配对分析；输入不修改。随机数消耗不依赖噪声率。
    """
    if not all(0 <= x <= 1 for x in (missing, false_positive, fuzz)):
        raise ValueError("噪声率必须在 [0,1]")
    rng, out = random.Random(seed), []
    for case in cases:
        original = set(case["facts"])
        facts, strengths = [], {}
        for s in NAMES:
            drop, add, blur, level = rng.random(), rng.random(), rng.random(), rng.choice((1, 2))
            present = (drop >= missing) if s in original else (add < false_positive)
            if present:
                facts.append(s)
                strengths[s] = level if blur < fuzz else case.get("strengths", {}).get(s, 3)
        out.append({**case, "facts": facts, "strengths": strengths,
                    "noise": {"missing": missing, "false_positive": false_positive, "fuzz": fuzz}})
    return out


def stratified_split(cases, seed=2026):
    """按完整症状模式分组后分层划分，重复模式不跨分区。比例为近似值。"""
    rng, groups = random.Random(seed), {}
    for c in cases:
        pattern = tuple(sorted(set(c["facts"])))
        groups.setdefault(c["truth"], {}).setdefault(pattern, []).append(c)
    train, validation, test = [], [], []
    for label in sorted(groups):
        buckets = list(groups[label].values())
        if len(buckets) < 2:
            raise ValueError("每证型至少需要两个不同症状模式才能分组划分")
        rng.shuffle(buckets)
        n = len(buckets)
        n_test = max(1, round(n*.2))
        n_valid = max(1, round(n*.2)) if n >= 3 else 0
        for bucket in buckets[:n_test]:
            test.extend(bucket)
        for bucket in buckets[n_test:n_test+n_valid]:
            validation.extend(bucket)
        for bucket in buckets[n_test+n_valid:]:
            train.extend(bucket)
    patterns = [{tuple(sorted(set(c["facts"]))) for c in part} for part in (train, validation, test)]
    if any(patterns[i] & patterns[j] for i in range(3) for j in range(i)):
        raise ValueError("不同标签存在相同症状模式，需先解决跨标签歧义再划分")
    return train, validation, test


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-syndrome", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path, default=Path("eval/results/cases.json"))
    args = p.parse_args()
    cases = generate_cases(args.per_syndrome, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已生成 {len(cases)} 例：{args.output}")


if __name__ == "__main__":
    main()

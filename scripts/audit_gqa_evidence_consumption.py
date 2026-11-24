#!/usr/bin/env python3
"""Audit the nine frozen E6 errors without running any additional model calls."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

CASES = {
    "06111367": {
        "category": "attribute_verification_consumption",
        "high_level": "positive_evidence_not_consumed",
        "observed": "目标 bread (852370) 带 square，且位于参考 bread 右侧。",
        "rationale": "证据与关系均明确，模型仍从 yes 回归为 no；归为属性验证消费失败。",
    },
    "09270883": {
        "category": "conjunctive_existence_consumption",
        "high_level": "positive_evidence_not_consumed",
        "observed": "fruit (2766437) 与 bag (3003719) 两个节点同时存在。",
        "rationale": "两个合取分支都有节点，模型仍回答 no；归为合取存在性消费失败。",
    },
    "12985086": {
        "category": "negative_relation_representation",
        "high_level": "evidence_representation_gap",
        "observed": "只有 racket 节点；fence 关系操作返回空节点与空边。",
        "rationale": "文本没有显式说明检索范围内未发现该关系，不能直接把省略边当作模型可消费的否定证据。",
    },
    "19815807": {
        "category": "disjunction_with_unresolved_branch",
        "high_level": "positive_evidence_not_consumed",
        "observed": "red train 节点及其 exist 分支已映射；truck 分支无候选并导致 OR 状态未解析。",
        "rationale": "正向分支足以支持问题语义，但模型回答 no；主因归为析取消费，unresolved 传播为次要表示因素。",
    },
    "0693888": {
        "category": "query_target_consumption",
        "high_level": "positive_evidence_not_consumed",
        "observed": "查询终点为 figure (2743845)，关系为 figure --riding--> motorcycle。",
        "rationale": "模型输出 woman riding motorcycle，未保持查询终点的场景图标签；归为目标与标签消费失败。",
    },
    "04250828": {
        "category": "query_target_consumption",
        "high_level": "positive_evidence_not_consumed",
        "observed": "查询终点为 coat (2119909)，关系为 man --wearing--> coat。",
        "rationale": "模型输出了关系主语 man 而不是查询终点 coat；归为终端目标选择失败。",
    },
    "02827082": {
        "category": "scene_annotation_missing",
        "high_level": "source_annotation_gap",
        "observed": "scene 查询仅得到 width／height，location=None、weather=None。",
        "rationale": "场景图不含 place 答案所需的非空标注，不能归为最终消费失败。",
    },
    "09993428": {
        "category": "source_execution_timeout",
        "high_level": "preserved_execution_error",
        "observed": "Oracle 证据包含 woman --wearing--> shirt，但按协议保留源超时与空预测。",
        "rationale": "本轮没有 Oracle 模型输出，不能评价其证据消费；归为独立运行时预算问题。",
    },
    "00352660": {
        "category": "query_target_consumption",
        "high_level": "positive_evidence_not_consumed",
        "observed": "查询终点为 game controller (1296622)，关系为 man --holding--> game controller。",
        "rationale": "模型输出了关系主语 man 而不是查询终点；归为终端目标选择失败。",
    },
}

CATEGORY_LABELS = {
    "attribute_verification_consumption": "属性验证消费",
    "conjunctive_existence_consumption": "合取存在性消费",
    "negative_relation_representation": "否定关系表示",
    "disjunction_with_unresolved_branch": "析取与未解析分支",
    "query_target_consumption": "查询终端目标选择",
    "scene_annotation_missing": "场景标注缺失",
    "source_execution_timeout": "源执行超时",
}


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transitions", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ledger = json.loads(args.transitions.read_text(encoding="utf-8"))
    errors = {row["question_id"]: row for row in ledger["remaining_errors"]}
    if set(errors) != set(CASES):
        raise ValueError(f"Audit cases do not match frozen E6 errors: {sorted(errors)}")
    evidence = {row["question_id"]: row for row in _jsonl(args.evidence)}
    records = []
    for question_id in [row["question_id"] for row in ledger["remaining_errors"]]:
        error = errors[question_id]
        annotation = CASES[question_id]
        records.append({
            "question_id": question_id,
            "gold": error["gold"],
            "prediction": error["prediction"],
            "error": error["error"],
            **annotation,
            "evidence_sha256": evidence[question_id]["evidence_sha256"],
            "evidence_text": evidence[question_id]["evidence_text"],
            "operations": evidence[question_id]["operations"],
        })
    high_level = Counter(record["high_level"] for record in records)
    categories = Counter(record["category"] for record in records)
    protocol = {
        "name": "e8_oracle_target_order",
        "status": "proposed_not_run",
        "purpose": "隔离开放查询中的终端目标选择，不增加任何视觉或场景图事实",
        "change": "仅按语义程序的终端查询依赖重排相同节点与关系文本，使查询目标先出现",
        "unchanged": [
            "32 题与图像", "Oracle 节点和边的事实集合", "E7 答案接口",
            "max_new_tokens=16", "num_beams=1", "归一化", "源超时与失败分母",
        ],
        "primary_case_ids": ["0693888", "04250828", "00352660"],
        "required_regression_cases": ["06111367", "09270883", "00754835", "03680627"],
        "expected_effect": "unmeasured_no_EM_claim",
        "not_a_fix_for": ["12985086", "19815807", "02827082", "09993428"],
    }
    audit = {
        "schema_version": 1,
        "scope": "frozen_e6_remaining_errors_offline_audit_no_model_calls",
        "sample_count": len(records),
        "high_level_counts": dict(sorted(high_level.items())),
        "category_counts": dict(sorted(categories.items())),
        "records": records,
        "minimal_next_protocol": protocol,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "evidence_consumption_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# E6 剩余 9 题：证据消费专项审计",
        "",
        "本审计只读取冻结的 Oracle 证据、预测、实际提示与执行记录，没有新增模型调用。每题按主要机制互斥归类，次要因素不重复计数。",
        "",
        "## 1. 总结",
        "",
        f"- 正向证据已存在但未正确消费：{high_level['positive_evidence_not_consumed']}／9。",
        f"- 否定关系表示缺口：{high_level['evidence_representation_gap']}／9。",
        f"- 源场景标注缺失：{high_level['source_annotation_gap']}／9。",
        f"- 保留的源执行错误：{high_level['preserved_execution_error']}／9。",
        "",
        "因此不能把 9 个剩余错误统一解释为工具证据不足，也不能把源超时纳入模型消费失败率。",
        "",
        "## 2. 逐题互斥归因",
        "",
        "| Question | Gold / Prediction | 主要机制 | 冻结证据观察 | 判定 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for record in records:
        prediction = record["prediction"] or "∅"
        lines.append(
            f"| {record['question_id']} | {record['gold']} / {prediction} | "
            f"{CATEGORY_LABELS[record['category']]} | {record['observed']} | {record['rationale']} |"
        )
    lines.extend([
        "",
        "## 3. 最小后续对照：E8 Target Order（仅提案，未运行）",
        "",
        "开放查询中有 3 题直接把查询终点写在证据里，却输出关系主语或改写标签：`0693888`、`04250828`、`00352660`。当前文本按对象 ID 排序，未按终端查询目标排序。",
        "",
        "最小对照只改变一个变量：**按语义程序的终端查询依赖重排同一组节点与关系，使查询目标先出现**。不增加 Target 答案、不补充新事实、不改变题型提示、图像、生成参数或归一化。这样测的是证据顺序与目标显著性，而不是新的 Oracle 信息。",
        "",
        "必须仍跑完整 32 题并保留源超时与所有回归，尤其 `06111367`、`09270883`、`00754835`、`03680627`。该对照不用于解决否定关系、析取未解析、场景标注缺失或运行时超时，也不预先宣称 EM 改善。",
        "",
        "若目标顺序仍不能修复主语／宾语混淆，再考虑显式操作感知序列化；否定关系与逻辑分支应分别做后续单变量对照，避免一次改动混合多种机制。",
        "",
    ])
    (args.output / "evidence_consumption_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Audited {len(records)} frozen errors; no model calls executed")


if __name__ == "__main__":
    main()

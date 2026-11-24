#!/usr/bin/env python3
"""Build and audit answer-free Oracle Evidence for a frozen GQA question set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from florence_forge.evaluation.gqa_oracle_evidence import build_oracle_evidence_dataset


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--scene-graphs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    scene_graphs = json.loads(args.scene_graphs.read_text(encoding="utf-8"))
    if not isinstance(questions, dict) or not isinstance(scene_graphs, dict):
        raise ValueError("Questions and scene graphs must be JSON objects")
    records, coverage = build_oracle_evidence_dataset(questions, scene_graphs)
    coverage["inputs"] = {
        "questions_path": str(args.questions.resolve()),
        "questions_sha256": _sha256(args.questions),
        "scene_graphs_path": str(args.scene_graphs.resolve()),
        "scene_graphs_sha256": _sha256(args.scene_graphs),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    evidence_path = args.output / "evidence.jsonl"
    evidence_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    coverage_path = args.output / "coverage.json"
    coverage_path.write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# E6 Oracle Evidence 覆盖审计",
        "",
        "本产物只使用 `imageId`、语义程序与场景图；不使用答案或答案注释，不运行模型，也不报告 EM。",
        "无显式 ID 的对象仅允许精确名称候选集；关系仅保留场景图真实有向边；不使用整图回退。",
        "",
        f"- 问题／图像：{coverage['question_count']}／{coverage['image_count']}",
        f"- 操作：{coverage['operation_count']}",
        f"- 已映射：{coverage['mapped_operation_count']}",
        f"- 未解析：{coverage['unresolved_operation_count']}（根因 {coverage['root_unresolved_operation_count']}，依赖级联 {coverage['propagated_unresolved_operation_count']}）",
        f"- 含未解析操作的问题：{len(coverage['questions_with_unresolved'])}",
        "",
        "| Question | Image | Mapped / Ops | Unresolved | Nodes | Edges | 未解析原因 |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in coverage["per_question"]:
        reasons = "; ".join(
            f"{entry['operation_index']}:{entry['operation']}={entry['reason']}"
            for entry in item["unresolved_operations"]
        ) or "—"
        lines.append(
            f"| {item['question_id']} | {item['image_id']} | "
            f"{item['mapped_operation_count']} / {item['operation_count']} | "
            f"{item['unresolved_operation_count']} | {item['node_count']} | "
            f"{item['edge_count']} | {reasons} |"
        )
    lines.extend([
        "",
        "未解析计数只表示程序到场景图的映射失败，不表示语义条件为假；属性过滤或关系查询的空结果仍可为已映射操作。",
        "Oracle Evidence 是诊断上界输入，不是可部署方法。",
        "",
    ])
    (args.output / "coverage_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Built {len(records)} evidence records: "
        f"{coverage['mapped_operation_count']}/{coverage['operation_count']} operations mapped; "
        f"{coverage['unresolved_operation_count']} unresolved"
    )


if __name__ == "__main__":
    main()

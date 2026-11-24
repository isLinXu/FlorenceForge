#!/usr/bin/env python3
"""Create the paired transition ledger and Markdown report for the frozen E6 run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--interface-metrics", type=Path, required=True)
    parser.add_argument("--cost-events", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = _jsonl(args.baseline)
    candidate = _jsonl(args.candidate)
    if [row["question_id"] for row in baseline] != [row["question_id"] for row in candidate]:
        raise ValueError("E6 baseline and candidate question IDs differ")
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    interface = json.loads(args.interface_metrics.read_text(encoding="utf-8"))
    coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
    events = _jsonl(args.cost_events)
    pair = comparison["comparisons"][0]
    base_metrics = interface["baseline_e7_question_type"]
    candidate_metrics = interface["candidate_oracle_full"]

    transitions = []
    for before, after in zip(baseline, candidate):
        if before["prediction"] == after["prediction"]:
            continue
        transitions.append({
            "question_id": before["question_id"],
            "question": before["question"],
            "gold": before["gold"],
            "e7_prediction": before["prediction"],
            "oracle_prediction": after["prediction"],
            "e7_correct": before["correct"],
            "oracle_correct": after["correct"],
            "transition": (
                "candidate_only_correct" if after["correct"] and not before["correct"]
                else "baseline_only_correct" if before["correct"] and not after["correct"]
                else "changed_but_incorrect"
            ),
            "unresolved_operation_count": after["oracle_evidence"]["unresolved_operation_count"],
        })
    remaining = [{
        "question_id": row["question_id"],
        "question": row["question"],
        "gold": row["gold"],
        "prediction": row["prediction"],
        "unresolved_operation_count": row["oracle_evidence"]["unresolved_operation_count"],
        "node_count": row["oracle_evidence"]["node_count"],
        "edge_count": row["oracle_evidence"]["edge_count"],
        "error": row["error"],
    } for row in candidate if not row["correct"]]
    cost = {
        "scope": "final_vqa_replay_only_not_end_to_end",
        "actual_model_forward_calls": len(events),
        "event_error_count": sum(event.get("error") is not None for event in events),
        "generated_tokens_actual": sum(event["generated_tokens_actual"] for event in events),
        "generation_latency_seconds": sum(event["latency_seconds"] for event in events),
        "peak_memory_bytes": max(event["peak_memory_bytes"] for event in events),
        "peak_memory_scopes": sorted({event["peak_memory_scope"] for event in events}),
        "source_errors_preserved_count": interface["source_errors_preserved_count"],
    }
    ledger = {
        "schema_version": 1,
        "baseline": "e7_question_type_raw_evidence",
        "candidate": "oracle_full",
        "sample_count": len(candidate),
        "paired_comparison": pair,
        "changed_prediction_count": len(transitions),
        "transitions": transitions,
        "remaining_errors": remaining,
        "cost": cost,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "transition_cases.json").write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    pp = pair["delta_percentage_points"]
    ci = pair["delta_exact_match_ci"]
    lines = [
        "# E6 Oracle Evidence：32 题固定 E7 轨迹重放报告",
        "",
        "## 1. 对照边界",
        "",
        "- 基线为冻结 E7 的原始工具证据重放；候选只把最终 VQA 上下文替换为 `oracle_full` 场景图证据。",
        "- 两臂共享 32 张图像、题型答案接口、`max_new_tokens=16`、`num_beams=1`、答案归一化与每题最多一次重放。工具轨迹不重新执行。",
        "- `09993428` 保持源超时，不重新调用；其余 31 题各进行一次真实最终 VQA。",
        "- 本轮未做 Detection-only／Caption-only 单项替换，因此结果只对应全量证据替换，不能归因于某一个工具。",
        "- Oracle Evidence 是诊断输入而非可部署方法；成本仅为最终 VQA 重放成本，不是完整 Pipeline 成本。",
        "",
        "## 2. 主要结果",
        "",
        "| 指标 | E7 原始证据 | Oracle Full | 变化 |",
        "| --- | ---: | ---: | ---: |",
        f"| 原始 EM | {base_metrics['correct_count']}／32（{base_metrics['exact_match']:.2%}） | {candidate_metrics['correct_count']}／32（{candidate_metrics['exact_match']:.2%}） | {pp:+.2f} pp |",
        f"| 格式合法 | {base_metrics['format_valid_count']}／32 | {candidate_metrics['format_valid_count']}／32 | {candidate_metrics['format_valid_count'] - base_metrics['format_valid_count']:+d} |",
        f"| 空预测 | {base_metrics['empty_prediction_count']} | {candidate_metrics['empty_prediction_count']} | 0 |",
        f"| 执行错误 | {base_metrics['execution_error_count']} | {candidate_metrics['execution_error_count']} | 0 |",
        f"| 预测文本改变 | — | {len(transitions)}／32 | — |",
        "",
        f"配对 percentile bootstrap 使用 2000 次重采样、seed 42。EM 差为 {pp:+.2f} pp，95% CI 为 `[{ci['lower'] * 100:+.2f}, {ci['upper'] * 100:+.2f}]`；新增答对 {pair['candidate_only_correct']} 题、回归 {pair['baseline_only_correct']} 题。该区间描述本开发集抽样不确定性，不等于独立 holdout 验证或部署收益。",
        "",
        "### 全部预测变化",
        "",
        "| Question | Gold | E7 | Oracle | 转移 |",
        "| --- | --- | --- | --- | --- |",
    ]
    labels = {
        "candidate_only_correct": "新增答对",
        "baseline_only_correct": "回归",
        "changed_but_incorrect": "仍未答对",
    }
    for item in transitions:
        lines.append(
            f"| {item['question_id']} | {item['gold']} | {item['e7_prediction'] or '∅'} | "
            f"{item['oracle_prediction'] or '∅'} | {labels[item['transition']]} |"
        )
    lines.extend([
        "",
        "E7 的三个回归案例中，`00754835` 与 `03680627` 被 Oracle 修复，`09270883` 仍为 `no`。E6 新增回归为 `06111367`：`yes → no`，尽管证据明确包含右侧面包的 `square` 属性。",
        "",
        "## 3. 剩余错误与证据消费",
        "",
        "| Question | Gold | Oracle 预测 | 未解析操作 | 节点／边 | 执行错误 |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ])
    for item in remaining:
        lines.append(
            f"| {item['question_id']} | {item['gold']} | {item['prediction'] or '∅'} | "
            f"{item['unresolved_operation_count']} | {item['node_count']}／{item['edge_count']} | "
            f"{'yes' if item['error'] else 'no'} |"
        )
    lines.extend([
        "",
        "关键反例表明 Oracle 并未消除最终证据消费问题：",
        "",
        "- `04250828` 的证据明确包含 `man --wearing--> coat`，模型却输出 `man`。",
        "- `00352660` 的证据明确包含 `man --holding--> game controller`，模型却输出 `man`。",
        "- `19815807` 已提供红色 train 节点，模型仍输出 `no`。",
        "- `09270883` 同时提供 bag 与 fruit 节点，模型仍输出 `no`。",
        "- `12985086` 没有 fence 边，模型却输出 `yes`，说明“缺少边”不会自动被消费为否定证据。",
        "- `06111367` 的目标 bread 明确带 `square`，仍发生新增回归。",
        "",
        "因此，本轮结果支持“工具证据质量是重要瓶颈”，但也直接否定“只要替换证据就能解决剩余错误”。后续应优先研究结构化证据到最终答案的消费，而不是盲目增加重试。",
        "",
        "## 4. 未解析覆盖的实际结果",
        "",
        f"覆盖审计中 4 题含未解析操作：`{'`、`'.join(coverage['questions_with_unresolved'])}`。其中 `0974902`、`08681695`、`05199603` 答对，`19815807` 答错。未解析计数是映射覆盖指标，不应直接当作错误数或语义真值。",
        "",
        "## 5. 重放成本",
        "",
        f"- 真实最终 VQA 前向：{cost['actual_model_forward_calls']} 次；成本事件错误：{cost['event_error_count']}。",
        f"- 实际生成 token：{cost['generated_tokens_actual']}。",
        f"- 生成事件延迟合计：{cost['generation_latency_seconds']:.2f} 秒。",
        f"- 峰值内存：{cost['peak_memory_bytes']} bytes，范围为 `{', '.join(cost['peak_memory_scopes'])}`。",
        "- 源超时没有重放成本；这些数字不能用于端到端 Pipeline 成本差结论。",
        "",
        "## 6. 决策",
        "",
        "保留当前 E7 与 E6 全部预测、回归和失败分母，不在同一 32 题上继续调提示追逐分数。下一阶段若要继续方法研究，应优先隔离最终 VQA 的证据消费与目标选择；是否扩样需在独立协议下另行决策。",
        "",
    ])
    (args.output / "e6_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(transitions)} transitions and {len(remaining)} remaining errors")


if __name__ == "__main__":
    main()

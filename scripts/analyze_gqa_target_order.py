#!/usr/bin/env python3
"""Create the paired transition ledger and Markdown report for the frozen E8 run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PRIMARY = ("0693888", "04250828", "00352660")
WATCH = ("06111367", "09270883", "00754835", "03680627")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--interface-metrics", type=Path, required=True)
    parser.add_argument("--cost-events", type=Path, required=True)
    parser.add_argument("--target-order-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = _jsonl(args.baseline)
    candidate = _jsonl(args.candidate)
    if [row["question_id"] for row in baseline] != [row["question_id"] for row in candidate]:
        raise ValueError("E8 baseline and candidate question IDs differ")
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    interface = json.loads(args.interface_metrics.read_text(encoding="utf-8"))
    order = json.loads(args.target_order_manifest.read_text(encoding="utf-8"))
    events = _jsonl(args.cost_events)
    pair = comparison["comparisons"][0]
    base_metrics = interface["baseline_oracle_full"]
    candidate_metrics = interface["candidate_oracle_target_order"]
    order_by_id = {item["question_id"]: item for item in order["per_question"]}
    candidate_by_id = {row["question_id"]: row for row in candidate}
    baseline_by_id = {row["question_id"]: row for row in baseline}

    transitions = []
    for before, after in zip(baseline, candidate):
        if before["prediction"] == after["prediction"]:
            continue
        transitions.append({
            "question_id": before["question_id"],
            "question": before["question"],
            "gold": before["gold"],
            "oracle_full_prediction": before["prediction"],
            "target_order_prediction": after["prediction"],
            "oracle_full_correct": before["correct"],
            "target_order_correct": after["correct"],
            "transition": (
                "candidate_only_correct" if after["correct"] and not before["correct"]
                else "baseline_only_correct" if before["correct"] and not after["correct"]
                else "changed_but_incorrect"
            ),
            "evidence_text_changed": order_by_id[before["question_id"]]["evidence_text_changed"],
        })

    def observation(question_id: str) -> dict[str, Any]:
        before = baseline_by_id[question_id]
        after = candidate_by_id[question_id]
        return {
            "question_id": question_id,
            "question": after["question"],
            "gold": after["gold"],
            "oracle_full_prediction": before["prediction"],
            "target_order_prediction": after["prediction"],
            "oracle_full_correct": before["correct"],
            "target_order_correct": after["correct"],
            "evidence_text_changed": order_by_id[question_id]["evidence_text_changed"],
            "terminal_query_object_ids": order_by_id[question_id]["terminal_query_object_ids"],
        }

    primary_cases = [observation(question_id) for question_id in PRIMARY]
    regression_watch = [observation(question_id) for question_id in WATCH]
    remaining = [{
        "question_id": row["question_id"],
        "question": row["question"],
        "gold": row["gold"],
        "prediction": row["prediction"],
        "evidence_text_changed": order_by_id[row["question_id"]]["evidence_text_changed"],
        "error": row["error"],
    } for row in candidate if not row["correct"]]
    changed_ids = {
        item["question_id"] for item in order["per_question"] if item["evidence_text_changed"]
    }
    replayed_changed_text_count = sum(
        row["question_id"] in changed_ids and not row["error"] for row in candidate
    )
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
        "baseline": "oracle_full",
        "candidate": "oracle_target_order",
        "sample_count": len(candidate),
        "targeted_question_count": order["targeted_question_count"],
        "text_changed_question_count": order["text_changed_question_count"],
        "replayed_changed_text_count": replayed_changed_text_count,
        "paired_comparison": pair,
        "changed_prediction_count": len(transitions),
        "transitions": transitions,
        "primary_cases": primary_cases,
        "regression_watch": regression_watch,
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
        "# E8 Target Order：32 题固定 E6 证据重放报告",
        "",
        "## 1. 单变量对照边界",
        "",
        "- 基线为冻结 E6 `oracle_full`，候选为 E8 `oracle_target_order`；唯一变化是终端 `query` 目标节点优先、与目标相连的关系优先，其余相对顺序稳定。",
        "- 节点、关系、属性、bbox、场景字段与全部 `operations` 的事实多重集不变；未读取 gold answer 来构造证据，未添加目标答案或其他新事实。",
        f"- 完整 32 题均保留；{order['targeted_question_count']} 题有非空终端查询目标，{order['text_changed_question_count']} 题证据文本实际改变，其中 {replayed_changed_text_count} 题执行了真实重放，另 1 题为保留的源超时。",
        "- 两臂共享图像、E7 题型答案接口、`max_new_tokens=16`、`num_beams=1`、seed 42 与归一化。`09993428` 不重新调用，其余 31 题各最多一次最终 VQA。",
        "",
        "## 2. 主要结果",
        "",
        "| 指标 | E6 Oracle Full | E8 Target Order | 变化 |",
        "| --- | ---: | ---: | ---: |",
        f"| 原始 EM | {base_metrics['correct_count']}／32（{base_metrics['exact_match']:.2%}） | {candidate_metrics['correct_count']}／32（{candidate_metrics['exact_match']:.2%}） | {pp:+.2f} pp |",
        f"| 格式合法 | {base_metrics['format_valid_count']}／32 | {candidate_metrics['format_valid_count']}／32 | {candidate_metrics['format_valid_count'] - base_metrics['format_valid_count']:+d} |",
        f"| 执行错误 | {base_metrics['execution_error_count']} | {candidate_metrics['execution_error_count']} | 0 |",
        f"| 预测文本改变 | — | {len(transitions)}／32 | — |",
        "",
        f"配对 percentile bootstrap 使用 2000 次重采样、seed 42。EM 差为 {pp:+.2f} pp，95% CI 为 `[{ci['lower'] * 100:+.2f}, {ci['upper'] * 100:+.2f}]`；新增答对 {pair['candidate_only_correct']} 题、回归 {pair['baseline_only_correct']} 题。区间包含 0；本开发集小样本结果不支持目标优先重排带来收益，也不能据此断言顺序在所有数据与模型上无效。",
        "",
        "## 3. 三个主要诊断案例",
        "",
        "| Question | Gold | E6 | E8 | 文本实际改变 | 观察 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in primary_cases:
        if not item["evidence_text_changed"]:
            note = "原本已是目标优先，未构成顺序干预"
        elif item["target_order_correct"]:
            note = "答对"
        else:
            note = "重排后仍未答对"
        lines.append(
            f"| {item['question_id']} | {item['gold']} | {item['oracle_full_prediction'] or '∅'} | "
            f"{item['target_order_prediction'] or '∅'} | "
            f"{'yes' if item['evidence_text_changed'] else 'no'} | {note} |"
        )
    lines.extend([
        "",
        "`04250828` 将 `man --wearing--> coat` 提前后仍输出 `man`；`00352660` 将 game controller 节点提前后仍输出 `man`。`0693888` 的 figure 原本就是首节点且只有一条关系，因此其预测不变不能用于判断重排效果。",
        "",
        "## 4. 全部预测变化与回归观察",
        "",
        "| Question | Gold | E6 | E8 | 转移 |",
        "| --- | --- | --- | --- | --- |",
    ])
    labels = {
        "candidate_only_correct": "新增答对",
        "baseline_only_correct": "回归",
        "changed_but_incorrect": "仍未答对",
    }
    for item in transitions:
        lines.append(
            f"| {item['question_id']} | {item['gold']} | {item['oracle_full_prediction'] or '∅'} | "
            f"{item['target_order_prediction'] or '∅'} | {labels[item['transition']]} |"
        )
    lines.extend([
        "",
        "唯一变化为 `12802120`：E6 的 `end table` 在目标节点提前后退化为 `couch`。没有新增答对。既有观察案例保持不变：`06111367=no`、`09270883=no` 均仍错误，`00754835=glove`、`03680627=yes` 均仍正确。",
        "",
        "### 回归观察清单",
        "",
        "| Question | Gold | E6 | E8 | E8 正确 |",
        "| --- | --- | --- | --- | --- |",
    ])
    for item in regression_watch:
        lines.append(
            f"| {item['question_id']} | {item['gold']} | {item['oracle_full_prediction'] or '∅'} | "
            f"{item['target_order_prediction'] or '∅'} | {'yes' if item['target_order_correct'] else 'no'} |"
        )
    lines.extend([
        "",
        "## 5. 剩余错误",
        "",
        "| Question | Gold | E8 预测 | 文本改变 | 执行错误 |",
        "| --- | --- | --- | --- | --- |",
    ])
    for item in remaining:
        lines.append(
            f"| {item['question_id']} | {item['gold']} | {item['prediction'] or '∅'} | "
            f"{'yes' if item['evidence_text_changed'] else 'no'} | {'yes' if item['error'] else 'no'} |"
        )
    lines.extend([
        "",
        "## 6. 重放成本",
        "",
        f"- 真实最终 VQA 前向：{cost['actual_model_forward_calls']} 次；成本事件错误：{cost['event_error_count']}。",
        f"- 实际生成 token：{cost['generated_tokens_actual']}。",
        f"- 生成事件延迟合计：{cost['generation_latency_seconds']:.2f} 秒。",
        f"- 峰值内存：{cost['peak_memory_bytes']} bytes，测量范围为 `{', '.join(cost['peak_memory_scopes'])}`。",
        "- 内存是采样到的进程 RSS 峰值，不是统一设备显存；成本只覆盖最终 VQA 重放，不是完整 Pipeline 成本。",
        "",
        "## 7. 决策",
        "",
        "E8 按冻结协议完整执行并保留负结果。当前 32 题上，简单目标优先重排未解决主要证据消费错误，且引入一个回归；不在同一 32 题上继续调提示或顺序追逐分数。",
        "",
    ])
    (args.output / "e8_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(transitions)} transitions and {len(remaining)} remaining errors")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

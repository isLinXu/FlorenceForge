"""R1 / E9 6-arm executable semantic state evaluation matrix.

Evaluates E9-A through E9-F on aligned frozen GQA records with **zero new
visual model calls**:

- **E9-A**: Raw tool evidence + frozen final VQA (baseline)
- **E9-B**: Oracle Full evidence + frozen prompted VQA (strongest same-evidence prompt baseline)
- **E9-C**: Oracle Full evidence + predicted program parser + deterministic executor (no fallback)
- **E9-D**: Oracle Full evidence + predicted program + executor + controlled VLM fallback (deployable)
- **E9-E**: Oracle Full evidence + Oracle GQA program + deterministic executor (upper bound, non-deployable)
- **E9-F**: Raw tool evidence + predicted program + executor + controlled VLM fallback (end-to-end)

Every sample stays in the denominator (including source timeouts / empty
predictions).  All mechanism metrics (executable coverage, parse accuracy,
evidence citation rate, fallback rate, executor-attributed vs fallback-attributed
gains, and Go/No-Go diagnostics) are emitted in both JSON and Markdown.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .dataset import normalize_gqa_answer
from .program_parser import compare_programs, parse_gqa_question
from .semantic_state import (
    ExecutionResult,
    SemanticState,
    execute_semantic_program,
    state_from_oracle_evidence,
    state_from_raw_observation,
)

E9_ARM_ORDER = ("E9-A", "E9-B", "E9-C", "E9-D", "E9-E", "E9-F")


def _paired_bootstrap_em(
    candidate_correct: Sequence[bool],
    baseline_correct: Sequence[bool],
    *,
    num_samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 20261126,
) -> dict[str, Any]:
    n = len(candidate_correct)
    if n == 0 or n != len(baseline_correct):
        return {
            "n": n,
            "delta_em": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "repaired": 0,
            "regressed": 0,
            "both_correct": 0,
            "both_wrong": 0,
        }
    diffs = [int(c) - int(b) for c, b in zip(candidate_correct, baseline_correct)]
    point = sum(diffs) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(num_samples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, min(num_samples - 1, int(alpha * num_samples)))
    hi_idx = max(0, min(num_samples - 1, int((1.0 - alpha) * num_samples)))
    return {
        "n": n,
        "candidate_em": sum(int(c) for c in candidate_correct) / n,
        "baseline_em": sum(int(b) for b in baseline_correct) / n,
        "delta_em": point,
        "ci_low": means[lo_idx],
        "ci_high": means[hi_idx],
        "repaired": sum(1 for c, b in zip(candidate_correct, baseline_correct) if c and not b),
        "regressed": sum(1 for c, b in zip(candidate_correct, baseline_correct) if not c and b),
        "both_correct": sum(1 for c, b in zip(candidate_correct, baseline_correct) if c and b),
        "both_wrong": sum(1 for c, b in zip(candidate_correct, baseline_correct) if not c and not b),
    }


def _score_answer(prediction: str | None, gold: str) -> bool:
    if prediction is None:
        return False
    return normalize_gqa_answer(prediction) == normalize_gqa_answer(gold)


def _run_arm_hybrid(
    state: SemanticState,
    program: Sequence[Mapping[str, Any]],
    parse_status: str,
    parse_reason: str | None,
    *,
    fallback_prediction: str | None,
    allow_fallback: bool,
    source_error: str | None = None,
) -> dict[str, Any]:
    """Execute one arm (pure or executor + controlled VLM fallback) on one question."""
    if source_error:
        # Preserve source execution errors in the denominator (protocol rule).
        return {
            "prediction": "",
            "answer_source": "source_error_preserved",
            "execution_status": "source_error",
            "fallback_used": False,
            "fallback_reason": source_error,
            "evidence_refs": [],
            "negation_basis": None,
            "terminal_operation": None,
        }

    if parse_status != "parsed":
        if allow_fallback:
            return {
                "prediction": fallback_prediction or "",
                "answer_source": "vlm_fallback",
                "execution_status": "unparseable",
                "fallback_used": True,
                "fallback_reason": parse_reason or "unparseable",
                "evidence_refs": [],
                "negation_basis": None,
                "terminal_operation": None,
            }
        return {
            "prediction": "",
            "answer_source": "executor_abstained",
            "execution_status": "unparseable",
            "fallback_used": False,
            "fallback_reason": parse_reason or "unparseable",
            "evidence_refs": [],
            "negation_basis": None,
            "terminal_operation": None,
        }

    exec_res: ExecutionResult = execute_semantic_program(state, program)
    if exec_res.status == "executed" and exec_res.answer is not None:
        return {
            "prediction": exec_res.answer,
            "answer_source": "executor",
            "execution_status": "executed",
            "fallback_used": False,
            "fallback_reason": None,
            "evidence_refs": list(exec_res.evidence_refs),
            "negation_basis": exec_res.negation_basis,
            "terminal_operation": exec_res.terminal_operation,
        }

    if allow_fallback:
        return {
            "prediction": fallback_prediction or "",
            "answer_source": "vlm_fallback",
            "execution_status": exec_res.status,
            "fallback_used": True,
            "fallback_reason": exec_res.fallback_reason,
            "evidence_refs": list(exec_res.evidence_refs),
            "negation_basis": exec_res.negation_basis,
            "terminal_operation": exec_res.terminal_operation,
        }

    return {
        "prediction": "",
        "answer_source": "executor_abstained",
        "execution_status": exec_res.status,
        "fallback_used": False,
        "fallback_reason": exec_res.fallback_reason,
        "evidence_refs": list(exec_res.evidence_refs),
        "negation_basis": exec_res.negation_basis,
        "terminal_operation": exec_res.terminal_operation,
    }


def evaluate_e9_matrix(
    *,
    questions: Mapping[str, Mapping[str, Any]],
    e9a_predictions: Sequence[Mapping[str, Any]],
    e9b_predictions: Sequence[Mapping[str, Any]],
    oracle_evidences: Sequence[Mapping[str, Any]],
    raw_observations: Sequence[Mapping[str, Any]],
    unconsumed_audit_ids: Sequence[str] | None = None,
    oracle_closed_world: bool = False,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 20261126,
) -> dict[str, Any]:
    """Run all 6 E9 arms on aligned question IDs with zero new visual calls."""
    e9a_by_id = {str(r["question_id"]): r for r in e9a_predictions}
    e9b_by_id = {str(r["question_id"]): r for r in e9b_predictions}
    oracle_by_id = {str(r["question_id"]): r for r in oracle_evidences}
    raw_by_id = {str(r["question_id"]): r for r in raw_observations}

    ordered_ids = [str(r["question_id"]) for r in e9b_predictions]
    if not ordered_ids:
        raise ValueError("e9b_predictions must not be empty")

    missing = {
        "questions": [q for q in ordered_ids if q not in questions],
        "e9a": [q for q in ordered_ids if q not in e9a_by_id],
        "oracle_evidence": [q for q in ordered_ids if q not in oracle_by_id],
        "raw_observations": [q for q in ordered_ids if q not in raw_by_id],
    }
    missing = {k: v for k, v in missing.items() if v}
    if missing:
        raise ValueError(f"Mismatched question IDs across E9 inputs: {missing}")

    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in E9_ARM_ORDER}
    parse_stats: Counter[str] = Counter()
    parse_agreement_counts: Counter[str] = Counter()

    for qid in ordered_ids:
        q_meta = questions[qid]
        q_text = str(q_meta.get("question") or e9b_by_id[qid].get("question") or "")
        gold = str(q_meta.get("answer") or e9b_by_id[qid].get("gold") or "")
        oracle_prog = list(q_meta.get("semantic") or [])

        rec_a = e9a_by_id[qid]
        rec_b = e9b_by_id[qid]
        src_err_a = rec_a.get("error") or (
            "source_error" if rec_a.get("replay_status") == "preserved_source_error" else None
        )
        src_err_b = rec_b.get("error") or (
            "source_error" if rec_b.get("replay_status") == "preserved_source_error" else None
        )

        oracle_state = state_from_oracle_evidence(
            oracle_by_id[qid], closed_world=oracle_closed_world
        )
        raw_state = state_from_raw_observation(raw_by_id[qid])

        parsed = parse_gqa_question(q_text)
        parse_stats[parsed.status] += 1
        if parsed.status == "parsed":
            cmp_prog = compare_programs(parsed.program, oracle_prog)
            if cmp_prog["exact_match"]:
                parse_agreement_counts["exact_match"] += 1
            if cmp_prog["op_sequence_match"]:
                parse_agreement_counts["op_sequence_match"] += 1
            if cmp_prog["terminal_match"]:
                parse_agreement_counts["terminal_match"] += 1
        else:
            cmp_prog = None

        # E9-A: Frozen Raw VQA baseline
        pred_a = str(rec_a.get("prediction") or "")
        corr_a = bool(rec_a.get("correct")) if "correct" in rec_a else _score_answer(pred_a, gold)
        per_arm_rows["E9-A"].append({
            "question_id": qid,
            "question": q_text,
            "gold": gold,
            "prediction": pred_a,
            "correct": corr_a,
            "answer_source": "vlm_raw",
            "execution_status": "source_error" if src_err_a else "vlm_direct",
            "fallback_used": False,
            "evidence_refs": [],
            "negation_basis": None,
            "terminal_operation": None,
        })

        # E9-B: Frozen Oracle Prompted VQA baseline
        pred_b = str(rec_b.get("prediction") or "")
        corr_b = bool(rec_b.get("correct")) if "correct" in rec_b else _score_answer(pred_b, gold)
        per_arm_rows["E9-B"].append({
            "question_id": qid,
            "question": q_text,
            "gold": gold,
            "prediction": pred_b,
            "correct": corr_b,
            "answer_source": "vlm_oracle_prompt",
            "execution_status": "source_error" if src_err_b else "vlm_prompted",
            "fallback_used": False,
            "evidence_refs": [],
            "negation_basis": None,
            "terminal_operation": None,
        })

        # E9-C: Oracle Full + Predicted Program + Pure Executor (no fallback)
        res_c = _run_arm_hybrid(
            oracle_state,
            parsed.program,
            parsed.status,
            parsed.reason,
            fallback_prediction=None,
            allow_fallback=False,
            source_error=src_err_b,
        )
        per_arm_rows["E9-C"].append({
            "question_id": qid,
            "question": q_text,
            "gold": gold,
            "correct": _score_answer(res_c["prediction"], gold) if res_c["answer_source"] == "executor" else False,
            "parse_template": parsed.template,
            "program_comparison": cmp_prog,
            **res_c,
        })

        # E9-D: Oracle Full + Predicted Program + Executor + Controlled VLM Fallback
        res_d = _run_arm_hybrid(
            oracle_state,
            parsed.program,
            parsed.status,
            parsed.reason,
            fallback_prediction=pred_b,
            allow_fallback=True,
            source_error=src_err_b,
        )
        per_arm_rows["E9-D"].append({
            "question_id": qid,
            "question": q_text,
            "gold": gold,
            "correct": (
                corr_b
                if res_d["answer_source"] == "vlm_fallback"
                else (_score_answer(res_d["prediction"], gold) if res_d["answer_source"] == "executor" else False)
            ),
            "parse_template": parsed.template,
            "program_comparison": cmp_prog,
            **res_d,
        })

        # E9-E: Oracle Full + Oracle GQA Program + Deterministic Executor (upper bound, non-deployable)
        res_e = _run_arm_hybrid(
            oracle_state,
            oracle_prog,
            "parsed" if oracle_prog else "unparseable",
            None if oracle_prog else "missing_oracle_program",
            fallback_prediction=None,
            allow_fallback=False,
            source_error=src_err_b,
        )
        per_arm_rows["E9-E"].append({
            "question_id": qid,
            "question": q_text,
            "gold": gold,
            "correct": _score_answer(res_e["prediction"], gold) if res_e["answer_source"] == "executor" else False,
            **res_e,
        })

        # E9-F: Raw Tool Evidence + Predicted Program + Executor + Controlled VLM Fallback
        res_f = _run_arm_hybrid(
            raw_state,
            parsed.program,
            parsed.status,
            parsed.reason,
            fallback_prediction=pred_a,
            allow_fallback=True,
            source_error=src_err_a,
        )
        per_arm_rows["E9-F"].append({
            "question_id": qid,
            "question": q_text,
            "gold": gold,
            "correct": (
                corr_a
                if res_f["answer_source"] == "vlm_fallback"
                else (_score_answer(res_f["prediction"], gold) if res_f["answer_source"] == "executor" else False)
            ),
            "parse_template": parsed.template,
            **res_f,
        })

    # Aggregate per-arm metrics
    arm_summaries: dict[str, dict[str, Any]] = {}
    total = len(ordered_ids)
    for arm in E9_ARM_ORDER:
        rows = per_arm_rows[arm]
        correct_count = sum(1 for r in rows if r["correct"])
        exec_rows = [r for r in rows if r["answer_source"] == "executor"]
        fb_rows = [r for r in rows if r["answer_source"] == "vlm_fallback"]
        status_counts = Counter(r["execution_status"] for r in rows)
        citation_count = sum(1 for r in exec_rows if r.get("evidence_refs"))
        arm_summaries[arm] = {
            "total": total,
            "correct": correct_count,
            "em": correct_count / total,
            "executor_answered": len(exec_rows),
            "executor_coverage": len(exec_rows) / total,
            "executor_em_on_answered": (
                sum(1 for r in exec_rows if r["correct"]) / len(exec_rows) if exec_rows else None
            ),
            "fallback_count": len(fb_rows),
            "fallback_rate": len(fb_rows) / total,
            "fallback_em_on_fallback": (
                sum(1 for r in fb_rows if r["correct"]) / len(fb_rows) if fb_rows else None
            ),
            "evidence_citation_rate": (
                citation_count / len(exec_rows) if exec_rows else None
            ),
            "status_counts": dict(status_counts),
        }

    def _pair(cand: str, base: str, subset_ids: set[str] | None = None) -> dict[str, Any]:
        c_rows = [r for r in per_arm_rows[cand] if subset_ids is None or r["question_id"] in subset_ids]
        b_rows = [r for r in per_arm_rows[base] if subset_ids is None or r["question_id"] in subset_ids]
        return _paired_bootstrap_em(
            [bool(r["correct"]) for r in c_rows],
            [bool(r["correct"]) for r in b_rows],
            num_samples=bootstrap_samples,
            seed=bootstrap_seed,
        )

    exec_c_ids = {r["question_id"] for r in per_arm_rows["E9-C"] if r["answer_source"] == "executor"}
    exec_e_ids = {r["question_id"] for r in per_arm_rows["E9-E"] if r["answer_source"] == "executor"}

    paired_comparisons = {
        "E9-D_vs_E9-B_full": _pair("E9-D", "E9-B"),
        "E9-D_vs_E9-B_executable_subset": _pair("E9-D", "E9-B", exec_c_ids),
        "E9-E_vs_E9-B_full_upper_bound": _pair("E9-E", "E9-B"),
        "E9-E_vs_E9-B_executable_subset": _pair("E9-E", "E9-B", exec_e_ids),
        "E9-C_vs_E9-E_parse_gap": _pair("E9-C", "E9-E"),
        "E9-F_vs_E9-A_raw_end_to_end": _pair("E9-F", "E9-A"),
    }

    # Audit specific "evidence present but unconsumed" cases if supplied
    unconsumed_repairs: dict[str, Any] = {}
    if unconsumed_audit_ids:
        target_set = set(unconsumed_audit_ids)
        for arm in ("E9-C", "E9-D", "E9-E", "E9-F"):
            repaired_ids = [
                r["question_id"]
                for r in per_arm_rows[arm]
                if r["question_id"] in target_set and r["correct"]
            ]
            unconsumed_repairs[arm] = {
                "target_count": len(target_set),
                "repaired_count": len(repaired_ids),
                "repaired_ids": repaired_ids,
            }

    # Oracle vs Predicted execution agreement on questions where both executed
    both_exec = [
        (rc, re_)
        for rc, re_ in zip(per_arm_rows["E9-C"], per_arm_rows["E9-E"])
        if rc["answer_source"] == "executor" and re_["answer_source"] == "executor"
    ]
    pred_oracle_agreement = (
        sum(
            1
            for rc, re_ in both_exec
            if normalize_gqa_answer(rc["prediction"]) == normalize_gqa_answer(re_["prediction"])
        )
        / len(both_exec)
        if both_exec
        else None
    )

    # Automated Go / No-Go diagnostic checklist (Section 5.5)
    d_vs_b = paired_comparisons["E9-D_vs_E9-B_full"]
    f_vs_a = paired_comparisons["E9-F_vs_E9-A_raw_end_to_end"]
    e_vs_b_sub = paired_comparisons["E9-E_vs_E9-B_executable_subset"]
    go_nogo_flags: list[str] = []
    if arm_summaries["E9-E"]["em"] > arm_summaries["E9-B"]["em"] and arm_summaries["E9-C"]["em"] <= arm_summaries["E9-B"]["em"]:
        go_nogo_flags.append("program_parsing_is_primary_bottleneck")
    if d_vs_b["delta_em"] > 0 and f_vs_a["delta_em"] <= 0:
        go_nogo_flags.append("raw_evidence_acquisition_remains_bottleneck")
    if arm_summaries["E9-C"]["executor_coverage"] < 0.30:
        go_nogo_flags.append("low_predicted_program_coverage_limit_claims_to_executable_subset")
    if d_vs_b["repaired"] > 0 and d_vs_b["regressed"] == 0 and e_vs_b_sub["delta_em"] >= 0:
        go_nogo_flags.append("executor_shows_clean_mechanism_signal_on_dev")

    return {
        "total_questions": total,
        "oracle_closed_world": oracle_closed_world,
        "new_visual_calls": 0,
        "arm_summaries": arm_summaries,
        "paired_comparisons": paired_comparisons,
        "parser_diagnostics": {
            "parse_status_counts": dict(parse_stats),
            "parse_rate": parse_stats["parsed"] / total,
            "oracle_agreement_counts": dict(parse_agreement_counts),
            "pred_vs_oracle_execution_agreement": pred_oracle_agreement,
            "both_executed_count": len(both_exec),
        },
        "unconsumed_failure_repairs": unconsumed_repairs,
        "go_nogo_flags": go_nogo_flags,
        "per_arm_predictions": per_arm_rows,
    }


def render_e9_markdown(report: Mapping[str, Any]) -> str:
    """Render an auditable Markdown summary of the E9 6-arm experiment matrix."""
    lines = [
        "# GQA R1 / E9 六臂可执行语义状态评测报告",
        "",
        f"- 样本总数：**{report['total_questions']}**（保留全部源错误与回退在分母中）",
        f"- 新增视觉模型调用：**{report['new_visual_calls']}**（严格零新增调用）",
        f"- Oracle 封闭世界开关：`closed_world={report['oracle_closed_world']}`",
        "",
        "## 一、六臂核心结果",
        "",
        "| 臂 | 说明 | 正确 / 总数 | EM | 执行器覆盖率 | 执行器内 EM | VLM 回退率 | 证据引用率 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    descriptions = {
        "E9-A": "原始工具证据 + 当前最终 VQA（基线）",
        "E9-B": "Oracle Full + 提示式 VQA（最强同证据提示基线）",
        "E9-C": "Oracle Full + 预测程序 + 纯确定性执行",
        "E9-D": "Oracle Full + 预测程序 + 执行器 + 受控 VLM 回退（可部署候选）",
        "E9-E": "Oracle Full + Oracle 程序 + 确定性执行（不可部署上界）",
        "E9-F": "原始工具证据 + 预测程序 + 执行器 + 受控 VLM 回退（端到端）",
    }
    for arm in E9_ARM_ORDER:
        s = report["arm_summaries"][arm]
        exec_em = f"{s['executor_em_on_answered'] * 100:.1f}%" if s["executor_em_on_answered"] is not None else "—"
        cite = f"{s['evidence_citation_rate'] * 100:.1f}%" if s["evidence_citation_rate"] is not None else "—"
        lines.append(
            f"| **{arm}** | {descriptions[arm]} | {s['correct']} / {s['total']} | "
            f"**{s['em'] * 100:.2f}%** | {s['executor_coverage'] * 100:.1f}% | "
            f"{exec_em} | {s['fallback_rate'] * 100:.1f}% | {cite} |"
        )

    lines += [
        "",
        "## 二、关键配对比较（Paired Bootstrap 95% CI）",
        "",
        "| 比较项 | N | ΔEM (pp) | 95% CI (pp) | 修复数 | 回归数 |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for name, cmp_data in report["paired_comparisons"].items():
        lines.append(
            f"| `{name}` | {cmp_data['n']} | {cmp_data['delta_em'] * 100:+.2f} | "
            f"[{cmp_data['ci_low'] * 100:+.2f}, {cmp_data['ci_high'] * 100:+.2f}] | "
            f"{cmp_data['repaired']} | {cmp_data['regressed']} |"
        )

    pd = report["parser_diagnostics"]
    agree = (
        f"{pd['pred_vs_oracle_execution_agreement'] * 100:.1f}% ({pd['both_executed_count']} 题)"
        if pd["pred_vs_oracle_execution_agreement"] is not None
        else "N/A"
    )
    lines += [
        "",
        "## 三、机制指标与程序解析诊断",
        "",
        f"- 规则程序解析覆盖率：**{pd['parse_rate'] * 100:.1f}%**（{pd['parse_status_counts']}）",
        f"- 与 Oracle 语义程序一致性：{pd['oracle_agreement_counts']}",
        f"- 双双执行成功子集上预测程序 vs Oracle 程序答案一致率：**{agree}**",
    ]

    if report.get("unconsumed_failure_repairs"):
        lines += ["", "## 四、「证据存在但未消费」专项错误修复统计", ""]
        for arm, info in report["unconsumed_failure_repairs"].items():
            lines.append(
                f"- **{arm}**：修复 **{info['repaired_count']} / {info['target_count']}** "
                f"（IDs: `{info['repaired_ids']}`）"
            )

    lines += [
        "",
        "## 五、Go / No-Go 自动诊断标记（对照路线图 5.5 节）",
        "",
    ]
    for flag in report.get("go_nogo_flags") or ["none"]:
        lines.append(f"- `{flag}`")
    lines.append("")
    return "\n".join(lines)


def write_e9_report(report: Mapping[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Write ``e9_summary.json`` and ``e9_report.md`` into ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "e9_summary.json"
    md_path = out / "e9_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_e9_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}

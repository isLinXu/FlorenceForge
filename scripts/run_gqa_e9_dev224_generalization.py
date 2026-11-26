#!/usr/bin/env python3
"""Evaluate frozen R1 parser (v2) + deterministic semantic executor on unseen GQA dev-224.

Strictly excludes ``smoke_seed42_n32`` from ``val_balanced_dev_seed20261028_n256``
to measure true out-of-sample generalization of ``gqa_rule_parser_v2`` and
``execute_semantic_program`` (E9-C vs E9-E) with zero visual model calls and
zero peeking at gold answers during parsing or execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer
from florence_forge.evaluation.gqa.oracle_evidence import build_oracle_evidence
from florence_forge.evaluation.gqa.program_parser import (
    PARSER_VERSION,
    compare_programs,
    parse_gqa_question,
)
from florence_forge.evaluation.gqa.semantic_state import (
    execute_semantic_program,
    state_from_oracle_evidence,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_scene_graphs_for_images(parquet_path: Path, image_ids: set[str]) -> dict[str, dict[str, Any]]:
    df = pd.read_parquet(parquet_path)
    df["imageId"] = df["imageId"].astype(str)
    sub = df[df["imageId"].isin(image_ids)]
    graphs: dict[str, dict[str, Any]] = {}
    for row in sub.to_dict(orient="records"):
        img_id = str(row["imageId"])
        raw_objs = row["objects"]
        objects = json.loads(raw_objs) if isinstance(raw_objs, str) else raw_objs
        graphs[img_id] = {
            "width": int(row["width"]) if str(row["width"]).isdigit() else None,
            "height": int(row["height"]) if str(row["height"]).isdigit() else None,
            "location": None if str(row.get("location")) in {"None", "nan", ""} else row.get("location"),
            "weather": None if str(row.get("weather")) in {"None", "nan", ""} else row.get("weather"),
            "objects": objects,
        }
    return graphs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run frozen R1 parser v2 + semantic executor generalization check on unseen dev-224."
    )
    parser.add_argument(
        "--questions",
        default="data/gqa/val_balanced_dev_seed20261028_n256/questions.json",
    )
    parser.add_argument(
        "--exclude-manifest",
        default="data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32/subset_manifest.json",
    )
    parser.add_argument(
        "--scene-graphs-parquet",
        default="data/gqa/mirrors/alexwww94_gqa/val_all_scene_graphs.parquet",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/gqa_e9_dev224_generalization",
    )
    args = parser.parse_args()

    q_path = Path(args.questions)
    excl_path = Path(args.exclude_manifest)
    sg_path = Path(args.scene_graphs_parquet)

    all_questions: dict[str, dict[str, Any]] = json.loads(q_path.read_text(encoding="utf-8"))
    excl_manifest = json.loads(excl_path.read_text(encoding="utf-8"))
    excluded_ids = {str(qid) for qid in excl_manifest.get("question_ids", [])}

    unseen_ids = [qid for qid in all_questions if str(qid) not in excluded_ids]
    assert not (set(unseen_ids) & excluded_ids), "Leakage detected between unseen dev and excluded smoke set!"

    needed_images = {str(all_questions[qid]["imageId"]) for qid in unseen_ids}
    scene_graphs = _load_scene_graphs_for_images(sg_path, needed_images)

    results_by_mode: dict[str, dict[str, Any]] = {}

    for closed_world in (False, True):
        mode_key = "closed_world" if closed_world else "open_world"
        parse_counts: Counter[str] = Counter()
        template_counts: Counter[str] = Counter()
        c_status: Counter[str] = Counter()
        e_status: Counter[str] = Counter()
        c_correct = 0
        c_exec = 0
        e_correct = 0
        e_exec = 0
        both_exec = 0
        both_agree = 0
        op_seq_match = 0
        term_match = 0
        exact_match = 0
        structural_breakdown: dict[str, Counter[str]] = {}
        records: list[dict[str, Any]] = []

        for qid in unseen_ids:
            q = all_questions[qid]
            q_text = str(q["question"])
            gold = str(q["answer"])
            oracle_prog = list(q.get("semantic") or [])
            struct_type = str((q.get("types") or {}).get("structural") or "unknown")
            structural_breakdown.setdefault(struct_type, Counter())
            structural_breakdown[struct_type]["total"] += 1

            ev = build_oracle_evidence(qid, q, scene_graphs)
            img_sg = scene_graphs[str(q["imageId"])]
            state = state_from_oracle_evidence(
                ev,
                closed_world=closed_world,
                image_width=img_sg.get("width"),
                image_height=img_sg.get("height"),
            )

            parsed = parse_gqa_question(q_text)
            parse_counts[parsed.status] += 1
            if parsed.template:
                template_counts[parsed.template] += 1

            if parsed.status == "parsed":
                structural_breakdown[struct_type]["parsed"] += 1
                cmp_p = compare_programs(parsed.program, oracle_prog)
                op_seq_match += int(cmp_p["op_sequence_match"])
                term_match += int(cmp_p["terminal_match"])
                exact_match += int(cmp_p["exact_match"])
                res_c = execute_semantic_program(state, parsed.program)
            else:
                res_c = None

            res_e = execute_semantic_program(state, oracle_prog)

            c_st = res_c.status if res_c is not None else "unparseable"
            c_status[c_st] += 1
            e_status[res_e.status] += 1

            c_ans = res_c.answer if (res_c is not None and res_c.status == "executed") else None
            e_ans = res_e.answer if res_e.status == "executed" else None

            c_ok = c_ans is not None and normalize_gqa_answer(c_ans) == normalize_gqa_answer(gold)
            e_ok = e_ans is not None and normalize_gqa_answer(e_ans) == normalize_gqa_answer(gold)

            if c_ans is not None:
                c_exec += 1
                c_correct += int(c_ok)
                structural_breakdown[struct_type]["c_exec"] += 1
                structural_breakdown[struct_type]["c_correct"] += int(c_ok)
            if e_ans is not None:
                e_exec += 1
                e_correct += int(e_ok)
                structural_breakdown[struct_type]["e_exec"] += 1
                structural_breakdown[struct_type]["e_correct"] += int(e_ok)
            if c_ans is not None and e_ans is not None:
                both_exec += 1
                if normalize_gqa_answer(c_ans) == normalize_gqa_answer(e_ans):
                    both_agree += 1

            records.append({
                "question_id": qid,
                "structural_type": struct_type,
                "question": q_text,
                "gold": gold,
                "parse_status": parsed.status,
                "parse_template": parsed.template,
                "c_status": c_st,
                "c_answer": c_ans,
                "c_correct": c_ok,
                "e_status": res_e.status,
                "e_answer": e_ans,
                "e_correct": e_ok,
            })

        total = len(unseen_ids)
        results_by_mode[mode_key] = {
            "total": total,
            "parse_rate": parse_counts["parsed"] / total,
            "parse_counts": dict(parse_counts),
            "template_counts": dict(template_counts),
            "program_agreement": {
                "exact_match": exact_match,
                "op_sequence_match": op_seq_match,
                "terminal_match": term_match,
            },
            "e9_c": {
                "executed": c_exec,
                "coverage": c_exec / total,
                "correct": c_correct,
                "full_em": c_correct / total,
                "precision_on_executed": (c_correct / c_exec) if c_exec else None,
                "status_counts": dict(c_status),
            },
            "e9_e": {
                "executed": e_exec,
                "coverage": e_exec / total,
                "correct": e_correct,
                "full_em": e_correct / total,
                "precision_on_executed": (e_correct / e_exec) if e_exec else None,
                "status_counts": dict(e_status),
            },
            "both_executed": both_exec,
            "pred_vs_oracle_agreement": (both_agree / both_exec) if both_exec else None,
            "structural_breakdown": {k: dict(v) for k, v in sorted(structural_breakdown.items())},
            "records": records,
        }

    summary = {
        "parser_version": PARSER_VERSION,
        "questions_path": str(q_path),
        "questions_sha256": _sha256_file(q_path),
        "excluded_manifest": str(excl_path),
        "excluded_count": len(excluded_ids),
        "unseen_question_count": len(unseen_ids),
        "unseen_image_count": len(needed_images),
        "new_visual_calls": 0,
        "modes": {k: {mk: mv for mk, mv in v.items() if mk != "records"} for k, v in results_by_mode.items()},
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "open_world_records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results_by_mode["open_world"]["records"]) + "\n",
        encoding="utf-8",
    )

    ow = results_by_mode["open_world"]
    cw = results_by_mode["closed_world"]
    md_lines = [
        "# GQA R1 / E9 未见 224 题开发集泛化验证报告（Frozen Parser v2）",
        "",
        f"- 解析器版本：`{PARSER_VERSION}`（在 `smoke_seed42_n32` 调试后冻结，**未接触 224 题任何问题或金标准**）",
        f"- 未见样本数：**{len(unseen_ids)} 题 / {len(needed_images)} 图**（严格排除 `smoke_seed42_n32` 共 {len(excluded_ids)} 题）",
        "- 新增视觉模型调用：**0**",
        "",
        "## 一、总体泛化指标（E9-C 预测程序 vs E9-E Oracle 程序）",
        "",
        "| 世界假设 | 规则解析率 | E9-C 执行覆盖率 | E9-C 执行内准确率 | E9-C 全样本 EM | E9-E 执行覆盖率 | E9-E 执行内准确率 | E9-E 全样本 EM | 双双执行一致率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Open-World（主口径）** | {ow['parse_rate']*100:.1f}% | {ow['e9_c']['coverage']*100:.1f}% ({ow['e9_c']['executed']}/{ow['total']}) | **{ow['e9_c']['precision_on_executed']*100:.1f}%** | {ow['e9_c']['full_em']*100:.1f}% | {ow['e9_e']['coverage']*100:.1f}% ({ow['e9_e']['executed']}/{ow['total']}) | **{ow['e9_e']['precision_on_executed']*100:.1f}%** | {ow['e9_e']['full_em']*100:.1f}% | **{ow['pred_vs_oracle_agreement']*100:.1f}%** ({ow['both_executed']} 题) |",
        f"| **Closed-World（诊断上界）** | {cw['parse_rate']*100:.1f}% | {cw['e9_c']['coverage']*100:.1f}% ({cw['e9_c']['executed']}/{cw['total']}) | **{cw['e9_c']['precision_on_executed']*100:.1f}%** | {cw['e9_c']['full_em']*100:.1f}% | {cw['e9_e']['coverage']*100:.1f}% ({cw['e9_e']['executed']}/{cw['total']}) | **{cw['e9_e']['precision_on_executed']*100:.1f}%** | {cw['e9_e']['full_em']*100:.1f}% | **{cw['pred_vs_oracle_agreement']*100:.1f}%** ({cw['both_executed']} 题) |",
        "",
        "## 二、按 GQA 问题结构类型分层（Open-World 主口径）",
        "",
        "| 结构类型 | 总题数 | 解析数 | E9-C 执行数 | E9-C 正确数（执行内准确率） | E9-E 执行数 | E9-E 正确数（执行内准确率） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st, stats in ow["structural_breakdown"].items():
        c_ex = stats.get("c_exec", 0)
        c_ok = stats.get("c_correct", 0)
        e_ex = stats.get("e_exec", 0)
        e_ok = stats.get("e_correct", 0)
        c_prec = f"{c_ok/c_ex*100:.1f}%" if c_ex else "—"
        e_prec = f"{e_ok/e_ex*100:.1f}%" if e_ex else "—"
        md_lines.append(
            f"| `{st}` | {stats['total']} | {stats.get('parsed', 0)} | {c_ex} | {c_ok} ({c_prec}) | {e_ex} | {e_ok} ({e_prec}) |"
        )
    md_lines.append("")

    md_path = out_dir / "report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run R1 Program Baseline Comparison (VisProg / ViperGPT vs R1 Open-World) on Dev-224
AND Raw Evidence v1 vs v2 End-to-End E9-F Comparison on Smoke-32 (0 new visual calls)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer
from florence_forge.evaluation.gqa.e9_matrix import evaluate_e9_matrix
from florence_forge.evaluation.gqa.oracle_evidence import build_oracle_evidence
from florence_forge.evaluation.gqa.program_baselines import (
    run_vipergpt_style,
    run_visprog_style,
)
from florence_forge.evaluation.gqa.program_parser import PARSER_VERSION, parse_gqa_question
from florence_forge.evaluation.gqa.raw_evidence_v2 import build_raw_faithful_observation_v2
from florence_forge.evaluation.gqa.semantic_state import (
    execute_semantic_program,
    state_from_oracle_evidence,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_scene_graphs(parquet_path: Path, image_ids: set[str]) -> dict[str, dict[str, Any]]:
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
            "objects": objects,
        }
    return graphs


def run_dev224_program_baseline_comparison() -> dict[str, Any]:
    all_q = json.loads(Path("data/gqa/val_balanced_dev_seed20261028_n256/questions.json").read_text())
    excl = set(
        str(q)
        for q in json.loads(
            Path("data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32/subset_manifest.json").read_text()
        ).get("question_ids", [])
    )
    unseen_ids = [qid for qid in all_q if str(qid) not in excl]
    imgs = {str(all_q[qid]["imageId"]) for qid in unseen_ids}
    sgs = _load_scene_graphs(Path("data/gqa/mirrors/alexwww94_gqa/val_all_scene_graphs.parquet"), imgs)

    stats: dict[str, Counter[str]] = {
        "r1_open_world": Counter(),
        "visprog_style": Counter(),
        "vipergpt_style": Counter(),
    }

    for qid in unseen_ids:
        q = all_q[qid]
        gold = str(q["answer"])
        parsed = parse_gqa_question(str(q["question"]))
        ev = build_oracle_evidence(qid, q, sgs)
        sg = sgs[str(q["imageId"])]
        state = state_from_oracle_evidence(
            ev, closed_world=False, image_width=sg.get("width"), image_height=sg.get("height")
        )

        if parsed.status != "parsed":
            for k in stats:
                stats[k]["unparseable"] += 1
            continue

        r1 = execute_semantic_program(state, parsed.program)
        vp = run_visprog_style(state, parsed.program)
        vg = run_vipergpt_style(state, parsed.program)

        for key, status, ans in (
            ("r1_open_world", r1.status, r1.answer),
            ("visprog_style", vp.status, vp.answer),
            ("vipergpt_style", vg.status, vg.answer),
        ):
            if status == "executed" and ans is not None:
                stats[key]["executed"] += 1
                if normalize_gqa_answer(ans) == normalize_gqa_answer(gold):
                    stats[key]["correct"] += 1
                else:
                    stats[key]["wrong"] += 1
            else:
                stats[key]["abstained"] += 1

    total = len(unseen_ids)
    out: dict[str, Any] = {"total": total, "parser_version": PARSER_VERSION, "paradigms": {}}
    for key, c in stats.items():
        ex = c["executed"]
        corr = c["correct"]
        out["paradigms"][key] = {
            "executed": ex,
            "coverage": ex / total,
            "correct": corr,
            "wrong": c["wrong"],
            "precision_on_executed": (corr / ex) if ex else None,
            "full_em_no_fallback": corr / total,
            "abstained": c["abstained"],
            "unparseable": c["unparseable"],
        }
    return out


def run_smoke32_raw_v1_vs_v2() -> dict[str, Any]:
    questions = json.loads(
        Path("data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32/questions.json").read_text()
    )
    e9a_preds = _load_jsonl(
        Path("runs/gqa_diagnostic_dev_v1_smoke_n32/e7_answer_replay/shards/fixed_retry/predictions.jsonl")
    )
    e9b_preds = _load_jsonl(
        Path("runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/shards/fixed_retry/predictions.jsonl")
    )
    oracle_ev = _load_jsonl(Path("runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/evidence.jsonl"))
    raw_v1 = _load_jsonl(Path("runs/gqa_e10_raw_audit_smoke32/observations.jsonl"))
    raw_v2 = [
        build_raw_faithful_observation_v2(pred, questions[str(pred["question_id"])])
        for pred in e9a_preds
    ]

    def _obs_stats(obs_list: list[dict[str, Any]]) -> dict[str, int]:
        fields = sum(len(o.get("fields") or []) for o in obs_list)
        mentions = sum(
            1 for o in obs_list for f in (o.get("fields") or []) if "/mentions/" in f.get("field_path", "")
        )
        attrs = sum(
            1 for o in obs_list for f in (o.get("fields") or []) if "/attributes/" in f.get("field_path", "")
        )
        rels = sum(
            1 for o in obs_list for f in (o.get("fields") or []) if "/relations/" in f.get("field_path", "")
        )
        dets = sum(
            1 for o in obs_list for f in (o.get("fields") or []) if f.get("field_path", "").endswith("/label")
        )
        return {
            "total_fields": fields,
            "mentions": mentions,
            "typed_attributes": attrs,
            "directed_relations": rels,
            "detections": dets,
        }

    rep_v1 = evaluate_e9_matrix(
        questions=questions,
        e9a_predictions=e9a_preds,
        e9b_predictions=e9b_preds,
        oracle_evidences=oracle_ev,
        raw_observations=raw_v1,
    )
    rep_v2 = evaluate_e9_matrix(
        questions=questions,
        e9a_predictions=e9a_preds,
        e9b_predictions=e9b_preds,
        oracle_evidences=oracle_ev,
        raw_observations=raw_v2,
    )
    return {
        "raw_v1_extraction": _obs_stats(raw_v1),
        "raw_v2_extraction": _obs_stats(raw_v2),
        "e9_a_baseline": rep_v1["arm_summaries"]["E9-A"],
        "e9_f_raw_v1": rep_v1["arm_summaries"]["E9-F"],
        "e9_f_raw_v2": rep_v2["arm_summaries"]["E9-F"],
        "e9_f_v1_vs_e9_a": rep_v1["paired_comparisons"]["E9-F_vs_E9-A_raw_end_to_end"],
        "e9_f_v2_vs_e9_a": rep_v2["paired_comparisons"]["E9-F_vs_E9-A_raw_end_to_end"],
        "raw_v2_observations": raw_v2,
    }


def main() -> None:
    out_dir = Path("runs/gqa_r1_baselines_and_raw_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    dev224 = run_dev224_program_baseline_comparison()
    raw_cmp = run_smoke32_raw_v1_vs_v2()

    (out_dir / "raw_v2_observations_smoke32.jsonl").write_text(
        "\n".join(json.dumps(o, ensure_ascii=False) for o in raw_cmp.pop("raw_v2_observations")) + "\n",
        encoding="utf-8",
    )
    payload = {"dev224_program_baselines": dev224, "smoke32_raw_v1_vs_v2": raw_cmp}
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# R1 程序基线对照（Dev-224）与真实工具证据升级（Raw v1 → v2）实验报告",
        "",
        "## 一、VisProg / ViperGPT 风格基线 vs R1 Open-World 语义状态（未见 224 题，零新增调用）",
        "",
        "| 执行范式 | 执行覆盖率 | 执行内准确率（Precision） | 错答数（False Positives） | 全样本纯执行 EM | 显式弃答数（送入 VLM 回退） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "r1_open_world": "**R1 Open-World Semantic State**",
        "visprog_style": "VisProg-style Flat Module Interpreter",
        "vipergpt_style": "ViperGPT-style ImagePatch Python Sandbox",
    }
    for k in ("r1_open_world", "visprog_style", "vipergpt_style"):
        p = dev224["paradigms"][k]
        md.append(
            f"| {labels[k]} | {p['coverage']*100:.1f}% ({p['executed']}/{dev224['total']}) | "
            f"**{p['precision_on_executed']*100:.1f}%** ({p['correct']}/{p['executed']}) | "
            f"{p['wrong']} | {p['full_em_no_fallback']*100:.1f}% | {p['abstained']} |"
        )

    v1x = raw_cmp["raw_v1_extraction"]
    v2x = raw_cmp["raw_v2_extraction"]
    fa = raw_cmp["e9_a_baseline"]
    f1 = raw_cmp["e9_f_raw_v1"]
    f2 = raw_cmp["e9_f_raw_v2"]
    c1 = raw_cmp["e9_f_v1_vs_e9_a"]
    c2 = raw_cmp["e9_f_v2_vs_e9_a"]
    md += [
        "",
        "## 二、真实工具结构化证据升级：Raw v1 vs Raw v2（Smoke-32 冻结轨迹，100% Provenance 验证）",
        "",
        "| 指标 | Raw v1 (`e10_raw_evidence`) | Raw v2 (`raw_evidence_v2`) | 变化 |",
        "| --- | ---: | ---: | ---: |",
        f"| 结构化字段总数 | {v1x['total_fields']} | **{v2x['total_fields']}** | +{v2x['total_fields'] - v1x['total_fields']} |",
        f"| 实体提及（Mentions） | {v1x['mentions']} | **{v2x['mentions']}** | +{v2x['mentions'] - v1x['mentions']} |",
        f"| 类型化属性（Typed Attrs） | {v1x['typed_attributes']} | **{v2x['typed_attributes']}** | +{v2x['typed_attributes'] - v1x['typed_attributes']} |",
        f"| 有向关系（Directed Relations） | {v1x['directed_relations']} | **{v2x['directed_relations']}** | +{v2x['directed_relations'] - v1x['directed_relations']} |",
        f"| 检测框标签（Detections） | {v1x['detections']} | **{v2x['detections']}** | +{v2x['detections'] - v1x['detections']} |",
        "",
        "### E9-F 真实证据端到端结果对比（Smoke-32）",
        "",
        "| 臂 | 正确 / 总数 | EM | 执行器覆盖率 | 执行器内准确率 | 相对 E9-A ΔEM（修复 / 回归） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| **E9-A**（原始 VQA 基线） | {fa['correct']} / {fa['total']} | {fa['em']*100:.2f}% | 0.0% | — | — |",
        f"| **E9-F (Raw v1)** | {f1['correct']} / {f1['total']} | {f1['em']*100:.2f}% | {f1['executor_coverage']*100:.1f}% ({f1['executor_answered']}/32) | {(f1['executor_em_on_answered'] or 0)*100:.1f}% | {c1['delta_em']*100:+.2f} pp (+{c1['repaired']} / -{c1['regressed']}) |",
        f"| **E9-F (Raw v2)** | {f2['correct']} / {f2['total']} | {f2['em']*100:.2f}% | {f2['executor_coverage']*100:.1f}% ({f2['executor_answered']}/32) | {(f2['executor_em_on_answered'] or 0)*100:.1f}% | {c2['delta_em']*100:+.2f} pp (+{c2['repaired']} / -{c2['regressed']}) |",
        "",
    ]

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

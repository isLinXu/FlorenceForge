#!/usr/bin/env python3
"""Run R1 Component Ablation (Open-World Abstention vs Kleene 3-Valued Logic)
and Controlled Perception-Noise Stress Test (Incompleteness p_drop & Hallucination p_corrupt)
on the frozen confirm-256 split (zero extra visual calls)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em
from florence_forge.evaluation.gqa.oracle_evidence import build_oracle_evidence
from florence_forge.evaluation.gqa.program_baselines import run_visprog_style
from florence_forge.evaluation.gqa.program_parser import parse_gqa_question
from florence_forge.evaluation.gqa.semantic_state import (
    ATTRIBUTE_LEXICONS,
    SemanticObject,
    SemanticState,
    execute_semantic_program,
    state_from_oracle_evidence,
)

_ALL_ATTR_POOL = sorted({w for words in ATTRIBUTE_LEXICONS.values() for w in words})


def _load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(rec["question_id"]): rec
        for rec in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    }


def _execute_open_world_no_kleene(state: SemanticState, program: list[dict[str, Any]]) -> tuple[str, str | None]:
    """Ablation: open-world abstention on missing objects/edges, but strict (non-Kleene) and/or."""
    res = execute_semantic_program(state, program)
    if res.status != "executed":
        return res.status, None
    # Check if any `and`/`or` step succeeded via Kleene short-circuit despite an unknown branch
    trace_by_idx = {step["operation_index"]: step for step in res.trace}
    for step in res.trace:
        if step["operation"] in {"and", "or"}:
            for dep in step["dependencies"]:
                dep_step = trace_by_idx.get(dep)
                if dep_step is not None and dep_step.get("answer") is None:
                    return "insufficient_evidence", None
    return "executed", res.answer


def _perturb_state_incompleteness(state: SemanticState, p_drop: float, rng: random.Random) -> SemanticState:
    """Drop each object/attribute/relation independently with probability ``p_drop`` (false negatives)."""
    if p_drop <= 0.0:
        return state
    kept_objs: dict[str, SemanticObject] = {}
    surviving_ids = {oid for oid in state.objects if rng.random() >= p_drop}
    for oid in sorted(surviving_ids):
        obj = state.objects[oid]
        attrs = tuple(a for a in obj.attributes if rng.random() >= p_drop)
        rels = tuple(
            r for r in obj.relations
            if str(r.get("object")) in surviving_ids and rng.random() >= p_drop
        )
        kept_objs[oid] = SemanticObject(
            object_id=obj.object_id,
            name=obj.name,
            attributes=attrs,
            typed_attributes=obj.typed_attributes,
            relations=rels,
            bbox=obj.bbox,
            source_step_ids=obj.source_step_ids,
            field_paths=obj.field_paths,
        )
    return SemanticState(
        objects=kept_objs,
        width=state.width,
        height=state.height,
        closed_world=state.closed_world,
        source_kind=f"{state.source_kind}_drop_{p_drop}",
        source_sha256=state.source_sha256,
    )


def _perturb_state_hallucination(state: SemanticState, p_corrupt: float, rng: random.Random) -> SemanticState:
    """Corrupt existing object names/attributes with probability ``p_corrupt`` (false positives / hallucinations)."""
    if p_corrupt <= 0.0:
        return state
    new_objs: dict[str, SemanticObject] = {}
    for oid, obj in state.objects.items():
        new_name = f"hallucinated_{oid}" if rng.random() < p_corrupt else obj.name
        new_attrs = tuple(
            rng.choice(_ALL_ATTR_POOL) if rng.random() < p_corrupt else a
            for a in obj.attributes
        )
        new_objs[oid] = SemanticObject(
            object_id=obj.object_id,
            name=new_name,
            attributes=new_attrs,
            typed_attributes=obj.typed_attributes,
            relations=obj.relations,
            bbox=obj.bbox,
            source_step_ids=obj.source_step_ids,
            field_paths=obj.field_paths,
        )
    return SemanticState(
        objects=new_objs,
        width=state.width,
        height=state.height,
        closed_world=state.closed_world,
        source_kind=f"{state.source_kind}_corrupt_{p_corrupt}",
        source_sha256=state.source_sha256,
    )


def main() -> None:
    qs = json.loads(Path("data/gqa/val_balanced_confirm_seed20261127_n256/questions.json").read_text())
    ordered_ids = list(qs.keys())
    e9b = _load_jsonl(Path("runs/gqa_r1_confirm_seed20261127_n256/e9b_predictions.jsonl"))
    direct = _load_jsonl(Path("runs/gqa_r1_confirm_seed20261127_n256/direct_predictions.jsonl"))

    df = pd.read_parquet("data/gqa/mirrors/alexwww94_gqa/val_all_scene_graphs.parquet")
    df["imageId"] = df["imageId"].astype(str)
    sgs = {
        str(row["imageId"]): {
            "width": int(row["width"]) if str(row["width"]).isdigit() else None,
            "height": int(row["height"]) if str(row["height"]).isdigit() else None,
            "objects": json.loads(row["objects"]) if isinstance(row["objects"], str) else row["objects"],
        }
        for row in df[df["imageId"].isin({str(q["imageId"]) for q in qs.values()})].to_dict(orient="records")
    }

    base_states: dict[str, SemanticState] = {}
    parsed_progs: dict[str, list[dict[str, Any]] | None] = {}
    for qid in ordered_ids:
        q = qs[qid]
        ev = build_oracle_evidence(qid, q, sgs)
        sg = sgs[str(q["imageId"])]
        base_states[qid] = state_from_oracle_evidence(
            ev, closed_world=False, image_width=sg.get("width"), image_height=sg.get("height")
        )
        p = parse_gqa_question(str(q["question"]))
        parsed_progs[qid] = p.program if p.status == "parsed" else None

    b_flags = [bool(e9b[qid]["correct"]) for qid in ordered_ids]
    dir_flags = [bool(direct[qid]["correct"]) for qid in ordered_ids]

    # 1. Component Ablation on confirm-256
    ablation_variants = {
        "Direct VQA (No Evidence)": dir_flags,
        "E9-B (Prompted VQA)": b_flags,
        "Closed-World 2-Valued + FB (VisProg/ViperGPT)": [],
        "Open-World (No Kleene) + FB": [],
        "Full R1 (Open-World + Kleene 3-Valued) + FB": [],
    }
    exec_counts = {k: 0 for k in ablation_variants}
    exec_correct = {k: 0 for k in ablation_variants}

    for qid in ordered_ids:
        gold = str(qs[qid]["answer"])
        b_ok = bool(e9b[qid]["correct"])
        prog = parsed_progs[qid]
        st = base_states[qid]

        if prog is None:
            for k in (
                "Closed-World 2-Valued + FB (VisProg/ViperGPT)",
                "Open-World (No Kleene) + FB",
                "Full R1 (Open-World + Kleene 3-Valued) + FB",
            ):
                ablation_variants[k].append(b_ok)
            continue

        vp = run_visprog_style(st, prog)
        nk_st, nk_ans = _execute_open_world_no_kleene(st, prog)
        r1 = execute_semantic_program(st, prog)

        for k, status, ans in (
            ("Closed-World 2-Valued + FB (VisProg/ViperGPT)", vp.status, vp.answer),
            ("Open-World (No Kleene) + FB", nk_st, nk_ans),
            ("Full R1 (Open-World + Kleene 3-Valued) + FB", r1.status, r1.answer),
        ):
            if status == "executed" and ans is not None:
                ok = normalize_gqa_answer(ans) == normalize_gqa_answer(gold)
                ablation_variants[k].append(ok)
                exec_counts[k] += 1
                exec_correct[k] += int(ok)
            else:
                ablation_variants[k].append(b_ok)

    # 2. Controlled Incompleteness Stress Test (p_drop in 0.0, 0.2, 0.4, 0.6; averaged over 5 seeds)
    incompleteness_rows = []
    for p_drop in (0.0, 0.2, 0.4, 0.6):
        r1_ems, vp_ems, r1_precs, vp_precs, r1_covs = [], [], [], [], []
        for seed in (11, 22, 33, 44, 55):
            rng = random.Random(seed * 100 + int(p_drop * 100))
            r1_ok_c = vp_ok_c = r1_ex = r1_ex_ok = vp_ex = vp_ex_ok = 0
            for qid in ordered_ids:
                gold = str(qs[qid]["answer"])
                b_ok = bool(e9b[qid]["correct"])
                prog = parsed_progs[qid]
                if prog is None:
                    r1_ok_c += int(b_ok)
                    vp_ok_c += int(b_ok)
                    continue
                pst = _perturb_state_incompleteness(base_states[qid], p_drop, rng)
                r1 = execute_semantic_program(pst, prog)
                vp = run_visprog_style(pst, prog)
                if r1.status == "executed" and r1.answer is not None:
                    ok = normalize_gqa_answer(r1.answer) == normalize_gqa_answer(gold)
                    r1_ok_c += int(ok)
                    r1_ex += 1
                    r1_ex_ok += int(ok)
                else:
                    r1_ok_c += int(b_ok)
                if vp.status == "executed" and vp.answer is not None:
                    ok = normalize_gqa_answer(vp.answer) == normalize_gqa_answer(gold)
                    vp_ok_c += int(ok)
                    vp_ex += 1
                    vp_ex_ok += int(ok)
                else:
                    vp_ok_c += int(b_ok)
            n = len(ordered_ids)
            r1_ems.append(r1_ok_c / n)
            vp_ems.append(vp_ok_c / n)
            r1_precs.append(r1_ex_ok / r1_ex if r1_ex else 1.0)
            vp_precs.append(vp_ex_ok / vp_ex if vp_ex else 1.0)
            r1_covs.append(r1_ex / n)
        incompleteness_rows.append({
            "p_drop": p_drop,
            "r1_em": sum(r1_ems) / len(r1_ems),
            "visprog_em": sum(vp_ems) / len(vp_ems),
            "e9b_em": sum(b_flags) / len(b_flags),
            "r1_precision": sum(r1_precs) / len(r1_precs),
            "visprog_precision": sum(vp_precs) / len(vp_precs),
            "r1_coverage": sum(r1_covs) / len(r1_covs),
        })

    # 3. Controlled Hallucination Stress Test (p_corrupt in 0.0, 0.1, 0.2, 0.3; averaged over 5 seeds)
    hallucination_rows = []
    for p_corrupt in (0.0, 0.1, 0.2, 0.3):
        r1_ems, vp_ems, r1_precs, vp_precs = [], [], [], []
        for seed in (11, 22, 33, 44, 55):
            rng = random.Random(seed * 1000 + int(p_corrupt * 100))
            r1_ok_c = vp_ok_c = r1_ex = r1_ex_ok = vp_ex = vp_ex_ok = 0
            for qid in ordered_ids:
                gold = str(qs[qid]["answer"])
                b_ok = bool(e9b[qid]["correct"])
                prog = parsed_progs[qid]
                if prog is None:
                    r1_ok_c += int(b_ok)
                    vp_ok_c += int(b_ok)
                    continue
                pst = _perturb_state_hallucination(base_states[qid], p_corrupt, rng)
                r1 = execute_semantic_program(pst, prog)
                vp = run_visprog_style(pst, prog)
                if r1.status == "executed" and r1.answer is not None:
                    ok = normalize_gqa_answer(r1.answer) == normalize_gqa_answer(gold)
                    r1_ok_c += int(ok)
                    r1_ex += 1
                    r1_ex_ok += int(ok)
                else:
                    r1_ok_c += int(b_ok)
                if vp.status == "executed" and vp.answer is not None:
                    ok = normalize_gqa_answer(vp.answer) == normalize_gqa_answer(gold)
                    vp_ok_c += int(ok)
                    vp_ex += 1
                    vp_ex_ok += int(ok)
                else:
                    vp_ok_c += int(b_ok)
            n = len(ordered_ids)
            r1_ems.append(r1_ok_c / n)
            vp_ems.append(vp_ok_c / n)
            r1_precs.append(r1_ex_ok / r1_ex if r1_ex else 1.0)
            vp_precs.append(vp_ex_ok / vp_ex if vp_ex else 1.0)
        hallucination_rows.append({
            "p_corrupt": p_corrupt,
            "r1_em": sum(r1_ems) / len(r1_ems),
            "visprog_em": sum(vp_ems) / len(vp_ems),
            "e9b_em": sum(b_flags) / len(b_flags),
            "r1_precision": sum(r1_precs) / len(r1_precs),
            "visprog_precision": sum(vp_precs) / len(vp_precs),
        })

    out_dir = Path("runs/gqa_r1_confirm_seed20261127_n256")
    payload = {
        "component_ablation": {
            k: {
                "correct": sum(v),
                "total": len(v),
                "em": sum(v) / len(v),
                "exec_count": exec_counts[k],
                "exec_precision": (exec_correct[k] / exec_counts[k]) if exec_counts[k] else None,
                "vs_e9b": _paired_bootstrap_em(v, b_flags),
                "vs_direct": _paired_bootstrap_em(v, dir_flags),
            }
            for k, v in ablation_variants.items()
        },
        "incompleteness_curve": incompleteness_rows,
        "hallucination_curve": hallucination_rows,
    }
    (out_dir / "ablation_and_noise_curve.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# Confirm-256 组件消融与感知噪声相图（0 新增视觉调用）",
        "",
        "## 一、组件逐项消融（N=256）",
        "",
        "| 变体 | 全样本 EM | 执行覆盖 | 执行内精度 | vs E9-B ΔEM (95% CI) | vs Direct ΔEM (95% CI) |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for k, m in payload["component_ablation"].items():
        prec = f"{m['exec_precision']*100:.1f}%" if m["exec_precision"] is not None else "—"
        cb = m["vs_e9b"]
        cd = m["vs_direct"]
        md.append(
            f"| {k} | **{m['em']*100:.2f}%** ({m['correct']}/256) | {m['exec_count']} | {prec} | "
            f"{cb['delta_em']*100:+.2f} [{cb['ci_low']*100:+.2f}, {cb['ci_high']*100:+.2f}] | "
            f"{cd['delta_em']*100:+.2f} [{cd['ci_low']*100:+.2f}, {cd['ci_high']*100:+.2f}] |"
        )

    md += [
        "",
        "## 二、感知缺失压力测试（Incompleteness Curve，5 种子均值）",
        "",
        "| 缺失率 $p_{\\text{drop}}$ | R1 Open-World+FB EM | VisProg/ViperGPT+FB EM | E9-B 基准 EM | R1 执行精度 | VisProg 执行精度 | R1 覆盖率 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in incompleteness_rows:
        md.append(
            f"| {row['p_drop']*100:.0f}% | **{row['r1_em']*100:.2f}%** | {row['visprog_em']*100:.2f}% | "
            f"{row['e9b_em']*100:.2f}% | **{row['r1_precision']*100:.1f}%** | {row['visprog_precision']*100:.1f}% | "
            f"{row['r1_coverage']*100:.1f}% |"
        )

    md += [
        "",
        "## 三、感知幻觉压力测试（Hallucination Curve，5 种子均值）",
        "",
        "| 幻觉腐败率 $p_{\\text{corrupt}}$ | R1 Open-World+FB EM | VisProg/ViperGPT+FB EM | E9-B 基准 EM | R1 执行精度 | VisProg 执行精度 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in hallucination_rows:
        md.append(
            f"| {row['p_corrupt']*100:.0f}% | **{row['r1_em']*100:.2f}%** | {row['visprog_em']*100:.2f}% | "
            f"{row['e9b_em']*100:.2f}% | **{row['r1_precision']*100:.1f}%** | {row['visprog_precision']*100:.1f}% |"
        )
    md.append("")
    md_path = out_dir / "ablation_and_noise_curve.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

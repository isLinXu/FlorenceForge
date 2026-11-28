#!/usr/bin/env python3
"""Run Upgrade 3 (Rule-First + LLM-Fallback Cascade Parser, 0 VLM calls)
AND Upgrade 1 (Active U-Guided Verification + Non-Oracle Verification Gate on Confirm-256).

Resumable line-by-line via ``active_u_verifications.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from florence_forge.evaluation.gqa.active_verification import (
    apply_verification_to_state,
    build_verification_gate_prompt,
    extract_evidence_gap,
)
from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em
from florence_forge.evaluation.gqa.oracle_evidence import build_oracle_evidence
from florence_forge.evaluation.gqa.program_baselines import run_visprog_style
from florence_forge.evaluation.gqa.program_parser import parse_gqa_question
from florence_forge.evaluation.gqa.semantic_state import (
    SemanticObject,
    SemanticState,
    execute_semantic_program,
    state_from_oracle_evidence,
)


def _load_jsonl_map(path: Path, key: str = "question_id") -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rec = json.loads(line)
            out[str(rec[key])] = rec
    return out


def _find_image_path(image_root: Path, image_id: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png"):
        cand = image_root / f"{image_id}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Image not found for {image_id}")


def _state_from_vlm_sgg(sgg: dict[str, Any]) -> SemanticState:
    by_name: dict[str, dict[str, Any]] = {}

    def _ensure(name: str) -> dict[str, Any]:
        k = " ".join(str(name or "").strip().lower().split())
        if k not in by_name:
            by_name[k] = {
                "object_id": f"vlm:{k}",
                "name": k,
                "attributes": set(),
                "relations": [],
                "bbox": None,
            }
        return by_name[k]

    for item in sgg.get("objects") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        entry = _ensure(name)
        raw_attrs = item.get("attributes") or []
        attr_iter = list(raw_attrs.values()) if isinstance(raw_attrs, dict) else (raw_attrs if isinstance(raw_attrs, list) else [])
        for attr in attr_iter:
            val = " ".join(str(attr or "").strip().lower().split())
            if val and val not in {"none", "null", "unknown"}:
                entry["attributes"].add(val)
        hpos = str(item.get("hposition") or "").strip().lower()
        if hpos == "left" and entry["bbox"] is None:
            entry["bbox"] = (100.0, 400.0, 200.0, 200.0)
        elif hpos == "right" and entry["bbox"] is None:
            entry["bbox"] = (700.0, 400.0, 200.0, 200.0)

    for rel in sgg.get("relations") or []:
        if not isinstance(rel, dict):
            continue
        s = str(rel.get("subject") or "").strip()
        r = " ".join(str(rel.get("relation") or "").strip().lower().split())
        o = str(rel.get("object") or "").strip()
        if s and r and o:
            s_entry = _ensure(s)
            o_entry = _ensure(o)
            s_entry["relations"].append({"name": r, "object": o_entry["object_id"]})

    objects = {
        e["object_id"]: SemanticObject(
            object_id=e["object_id"],
            name=e["name"],
            attributes=tuple(sorted(e["attributes"])),
            relations=tuple(e["relations"]),
            bbox=e["bbox"],
            source_step_ids=("vlm_sgg_extract",),
            field_paths=(f"/vlm_sgg/objects/{e['name']}",),
        )
        for e in by_name.values()
        if e["name"]
    }
    return SemanticState(objects=objects, width=1000.0, height=1000.0, closed_world=False, source_kind="real_vlm_sgg")


def run_upgrade3_cascade(questions: dict[str, dict[str, Any]], sgs: dict[str, dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Upgrade 3: Rule-First + LLM-Fallback Cascade Parser across all 4 VLM backbones (0 extra calls)."""
    ordered_ids = list(questions.keys())
    llm_progs = _load_jsonl_map(Path("runs/gqa_r1_confirm_llm_parser_n256/llm_programs.jsonl"))

    cascade_exec: dict[str, tuple[str, str | None, str]] = {}
    vp_cascade_exec: dict[str, tuple[str, str | None]] = {}
    type_cov = Counter()

    for qid in ordered_ids:
        q = questions[qid]
        ev = build_oracle_evidence(qid, q, sgs)
        sg = sgs[str(q["imageId"])]
        state = state_from_oracle_evidence(
            ev, closed_world=False, image_width=sg.get("width"), image_height=sg.get("height")
        )
        rule_p = parse_gqa_question(str(q["question"]))
        llm_rec = llm_progs.get(qid, {})

        # Rule-first, LLM-fallback when rule is unparseable or hits U
        chosen_prog = None
        source = "none"
        if rule_p.status == "parsed":
            r_res = execute_semantic_program(state, rule_p.program)
            if r_res.status == "executed" and r_res.answer is not None:
                cascade_exec[qid] = ("executed", r_res.answer, "rule")
                chosen_prog = rule_p.program
                source = "rule"
        if source == "none" and llm_rec.get("status") == "parsed":
            l_res = execute_semantic_program(state, llm_rec["program"])
            if l_res.status == "executed" and l_res.answer is not None:
                cascade_exec[qid] = ("executed", l_res.answer, "llm")
                chosen_prog = llm_rec["program"]
                source = "llm"
            else:
                cascade_exec[qid] = (l_res.status, None, "llm_abstain")
                chosen_prog = llm_rec["program"]
        elif source == "none":
            cascade_exec[qid] = ("abstained", None, "none")
            chosen_prog = rule_p.program if rule_p.status == "parsed" else None

        if cascade_exec[qid][0] == "executed":
            st_type = (q.get("types") or {}).get("structural", "unknown")
            type_cov[st_type] += 1

        if chosen_prog:
            vp = run_visprog_style(state, chosen_prog)
            vp_cascade_exec[qid] = (vp.status, vp.answer)
        else:
            vp_cascade_exec[qid] = ("unparseable", None)

    n = len(ordered_ids)
    cov = sum(1 for q in ordered_ids if cascade_exec[q][0] == "executed")
    ok = sum(
        1 for q in ordered_ids
        if cascade_exec[q][0] == "executed"
        and normalize_gqa_answer(cascade_exec[q][1]) == normalize_gqa_answer(questions[q]["answer"])
    )

    backbones = {
        "PaliGemma-3B": Path("runs/gqa_r1_confirm_seed20261127_n256/e9b_predictions.jsonl"),
        "Qwen2.5-VL-3B": Path("runs/gqa_r1_confirm_qwen25vl_3b_n256/e9b_predictions.jsonl"),
        "Qwen3.5-2B": Path("runs/gqa_r1_confirm_qwen35_2b_n256/e9b_predictions.jsonl"),
        "Qwen3.5-4B": Path("runs/gqa_r1_confirm_qwen35_4b_n256/e9b_predictions.jsonl"),
    }
    res_by_model = {}
    for bname, bpath in backbones.items():
        e9b = _load_jsonl_map(bpath)
        b_flags, c_flags, vp_flags = [], [], []
        for qid in ordered_ids:
            gold = str(questions[qid]["answer"])
            b_ok = bool(e9b[qid]["correct"])
            b_flags.append(b_ok)
            st, ans, _ = cascade_exec[qid]
            c_flags.append(normalize_gqa_answer(ans) == normalize_gqa_answer(gold) if st == "executed" else b_ok)
            vst, vans = vp_cascade_exec[qid]
            vp_flags.append(normalize_gqa_answer(vans) == normalize_gqa_answer(gold) if (vst == "executed" and vans is not None) else b_ok)
        res_by_model[bname] = {
            "e9b_em": sum(b_flags) / n,
            "cascade_r1_em": sum(c_flags) / n,
            "cascade_vs_e9b": _paired_bootstrap_em(c_flags, b_flags),
            "cascade_vs_visprog": _paired_bootstrap_em(c_flags, vp_flags),
        }

    out = {
        "total": n,
        "cascade_executed": cov,
        "cascade_coverage": cov / n,
        "cascade_precision": ok / cov if cov else None,
        "coverage_by_structural_type": dict(sorted(type_cov.items())),
        "models": res_by_model,
    }
    (out_dir / "upgrade3_cascade_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/linxu/models/models/Qwen--Qwen2.5-VL-3B-Instruct/snapshots/master"),
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/gqa/val_balanced_confirm_seed20261127_n256/questions.json"),
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("data/gqa/val_balanced_confirm_seed20261127_n256/images"),
    )
    parser.add_argument(
        "--scene-graphs-json",
        type=Path,
        default=Path("data/gqa/val_balanced_confirm_seed20261127_n256/scene_graphs.json"),
    )
    parser.add_argument(
        "--non-oracle-sgg",
        type=Path,
        default=Path("runs/gqa_r1_confirm_non_oracle_sgg_v2_n256/extracted_scene_graphs.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/gqa_r1_confirm_active_u_n256"),
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions: dict[str, dict[str, Any]] = json.loads(args.questions.read_text(encoding="utf-8"))
    sgs: dict[str, dict[str, Any]] = json.loads(args.scene_graphs_json.read_text(encoding="utf-8"))
    ordered_ids = list(questions.keys())

    # --- PART A: Upgrade 3 (Instant Cascade Parser) ---
    u3 = run_upgrade3_cascade(questions, sgs, args.output_dir)
    print(
        f"\n=== Upgrade 3 (Rule+LLM Cascade Parser on Confirm-256) ===\n"
        f"Coverage: {u3['cascade_executed']}/256 ({u3['cascade_coverage']*100:.1f}%) | "
        f"Precision: {u3['cascade_precision']*100:.1f}% | By type: {u3['coverage_by_structural_type']}",
        flush=True,
    )
    for m, d in u3["models"].items():
        c = d["cascade_vs_e9b"]
        print(
            f"  {m:14s}: E9-B={d['e9b_em']*100:.2f}% -> Cascade-R1={d['cascade_r1_em']*100:.2f}% "
            f"(+{c['delta_em']*100:.2f} pp [{c['ci_low']*100:+.2f}, {c['ci_high']*100:+.2f}], +{c['repaired']}/-{c['regressed']})",
            flush=True,
        )

    # --- PART B: Upgrade 1 (Active U-Guided Verification + Non-Oracle Verification Gate) ---
    non_oracle_sggs = _load_jsonl_map(args.non_oracle_sgg)
    ver_path = args.output_dir / "active_u_verifications.jsonl"
    existing_ver = _load_jsonl_map(ver_path)

    # Identify which parsed questions need EITHER:
    # (1) Active U-guided gap query (when passive execution returned insufficient_evidence with actionable gap)
    # (2) Verification gate check (when passive execution returned a candidate answer on noisy non-Oracle SGG)
    tasks: list[tuple[str, str, str, Any]] = []
    for qid in ordered_ids:
        if qid in existing_ver:
            continue
        p = parse_gqa_question(str(questions[qid]["question"]))
        if p.status != "parsed" or qid not in non_oracle_sggs:
            continue
        st = _state_from_vlm_sgg(non_oracle_sggs[qid]["sgg"])
        res = execute_semantic_program(st, p.program)
        if res.status == "executed" and res.answer is not None:
            gate_prompt = build_verification_gate_prompt(str(questions[qid]["question"]), res.answer)
            tasks.append((qid, "verify_gate", gate_prompt, {"candidate": res.answer}))
        elif res.status == "insufficient_evidence":
            gap = extract_evidence_gap(res, p.program, st)
            if gap is not None:
                tasks.append((qid, "active_u_gap", gap.prompt, gap.to_dict()))

    print(
        f"\n=== Upgrade 1 (Active U-Guided Verification + Non-Oracle Gate) ===\n"
        f"Already verified: {len(existing_ver)} | Remaining micro-queries: {len(tasks)}",
        flush=True,
    )

    if tasks:
        t_load = time.perf_counter()
        processor = AutoProcessor.from_pretrained(
            str(args.model_dir), min_pixels=128 * 28 * 28, max_pixels=256 * 28 * 28
        )
        model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(args.model_dir), dtype=torch.float16
            )
            .to(args.device)
            .eval()
        )
        print(f"Loaded Qwen2.5-VL-3B verifier in {time.perf_counter() - t_load:.2f}s", flush=True)

        t0 = time.perf_counter()
        with ver_path.open("a", encoding="utf-8") as handle:
            for idx, (qid, action, prompt_text, meta) in enumerate(tasks, start=1):
                q = questions[qid]
                img_path = _find_image_path(args.image_root, str(q["imageId"]))
                started = time.perf_counter()
                with Image.open(img_path) as opened:
                    img = opened.convert("RGB")
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": prompt_text},
                            ],
                        }
                    ]
                    chat_text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    inputs = processor(text=[chat_text], images=[img], return_tensors="pt").to(args.device)
                    with torch.inference_mode():
                        out_ids = model.generate(
                            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False
                        )
                    gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
                    raw = processor.decode(gen_ids, skip_special_tokens=True).strip()
                    raw = raw.splitlines()[0].strip() if raw else ""
                rec = {
                    "question_id": qid,
                    "action": action,
                    "prompt": prompt_text,
                    "response": raw,
                    "meta": meta,
                    "latency_seconds": time.perf_counter() - started,
                }
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()
                existing_ver[qid] = rec
                if idx % 20 == 0 or idx == len(tasks):
                    avg_s = (time.perf_counter() - t0) / idx
                    print(
                        f"[Active-U {idx}/{len(tasks)}] avg {avg_s:.2f}s/q | ETA {(len(tasks)-idx)*avg_s:.0f}s",
                        flush=True,
                    )

    # Evaluate Active Open-World K3 vs Passive Open-World K3 vs VisProg vs Direct on ALL 4 VLM backbones!
    passive_res: dict[str, tuple[str, str | None]] = {}
    active_res: dict[str, tuple[str, str | None]] = {}
    vp_res: dict[str, tuple[str, str | None]] = {}

    for qid in ordered_ids:
        p = parse_gqa_question(str(questions[qid]["question"]))
        if p.status != "parsed" or qid not in non_oracle_sggs:
            passive_res[qid] = active_res[qid] = vp_res[qid] = ("unparseable", None)
            continue
        st = _state_from_vlm_sgg(non_oracle_sggs[qid]["sgg"])
        p_exec = execute_semantic_program(st, p.program)
        vp_exec = run_visprog_style(st, p.program)
        passive_res[qid] = (p_exec.status, p_exec.answer)
        vp_res[qid] = (vp_exec.status, vp_exec.answer)

        vrec = existing_ver.get(qid)
        if vrec is None:
            active_res[qid] = (p_exec.status, p_exec.answer)
        elif vrec["action"] == "verify_gate":
            # Only commit noisy non-Oracle SGG answer if verification gate confirms "yes"
            if normalize_gqa_answer(vrec["response"]).startswith("yes"):
                active_res[qid] = ("executed", p_exec.answer)
            else:
                active_res[qid] = ("insufficient_evidence", None)
        elif vrec["action"] == "active_u_gap":
            gap = extract_evidence_gap(p_exec, p.program, st)
            if gap is not None:
                patched_st, ok_patch = apply_verification_to_state(st, gap, vrec["response"])
                if ok_patch:
                    re_exec = execute_semantic_program(patched_st, p.program)
                    active_res[qid] = (re_exec.status, re_exec.answer)
                else:
                    active_res[qid] = ("insufficient_evidence", None)
            else:
                active_res[qid] = ("insufficient_evidence", None)
        else:
            active_res[qid] = (p_exec.status, p_exec.answer)

    n = len(ordered_ids)
    a_cov = sum(1 for q in ordered_ids if active_res[q][0] == "executed" and active_res[q][1] is not None)
    a_ok = sum(
        1 for q in ordered_ids
        if active_res[q][0] == "executed" and active_res[q][1] is not None
        and normalize_gqa_answer(active_res[q][1]) == normalize_gqa_answer(questions[q]["answer"])
    )
    p_cov = sum(1 for q in ordered_ids if passive_res[q][0] == "executed" and passive_res[q][1] is not None)
    p_ok = sum(
        1 for q in ordered_ids
        if passive_res[q][0] == "executed" and passive_res[q][1] is not None
        and normalize_gqa_answer(passive_res[q][1]) == normalize_gqa_answer(questions[q]["answer"])
    )

    direct_files = {
        "PaliGemma-3B": Path("runs/gqa_r1_confirm_seed20261127_n256/direct_predictions.jsonl"),
        "Qwen2.5-VL-3B": Path("runs/gqa_r1_confirm_qwen25vl_3b_n256/direct_predictions.jsonl"),
        "Qwen3.5-2B": Path("runs/gqa_r1_confirm_qwen35_2b_n256/direct_predictions.jsonl"),
        "Qwen3.5-4B": Path("runs/gqa_r1_confirm_qwen35_4b_n256/direct_predictions.jsonl"),
    }
    active_by_model = {}
    for bname, dpath in direct_files.items():
        direct = _load_jsonl_map(dpath)
        dir_f, pas_f, act_f, vp_f = [], [], [], []
        for qid in ordered_ids:
            gold = str(questions[qid]["answer"])
            d_ok = bool(direct[qid]["correct"])
            dir_f.append(d_ok)
            for store, flags in ((passive_res, pas_f), (active_res, act_f), (vp_res, vp_f)):
                st, ans = store[qid]
                flags.append(
                    normalize_gqa_answer(ans) == normalize_gqa_answer(gold)
                    if (st == "executed" and ans is not None)
                    else d_ok
                )
        active_by_model[bname] = {
            "direct_em": sum(dir_f) / n,
            "visprog_em": sum(vp_f) / n,
            "passive_r1_em": sum(pas_f) / n,
            "active_r1_em": sum(act_f) / n,
            "active_vs_direct": _paired_bootstrap_em(act_f, dir_f),
            "active_vs_passive": _paired_bootstrap_em(act_f, pas_f),
            "active_vs_visprog": _paired_bootstrap_em(act_f, vp_f),
        }

    summary = {
        "upgrade3_cascade": u3,
        "upgrade1_active_u": {
            "passive_executed": p_cov,
            "passive_precision": p_ok / p_cov if p_cov else None,
            "active_executed": a_cov,
            "active_precision": a_ok / a_cov if a_cov else None,
            "total_verifications": len(existing_ver),
            "models": active_by_model,
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Upgrade 1 (Active U-Guided Verification) & Upgrade 3 (Cascade Parser) 报告（Confirm-256）",
        "",
        "## 一、Upgrade 3：Rule-First + LLM-Fallback 级联解析器（Oracle 证据，0 额外调用）",
        f"- 执行覆盖率：**{u3['cascade_executed']}/256 ({u3['cascade_coverage']*100:.1f}%)**，执行内精度 **{u3['cascade_precision']*100:.1f}%**",
        f"- 题型覆盖分布：`{u3['coverage_by_structural_type']}`",
        "",
        "| VLM 基座 | E9-B | Cascade-R1 | $\\Delta$(Cascade vs E9-B) |",
        "| --- | ---: | ---: | --- |",
    ]
    for m, d in u3["models"].items():
        c = d["cascade_vs_e9b"]
        md.append(
            f"| **{m}** | {d['e9b_em']*100:.2f}% | **{d['cascade_r1_em']*100:.2f}%** | "
            f"**{c['delta_em']*100:+.2f}** [{c['ci_low']*100:+.2f}, {c['ci_high']*100:+.2f}] (+{c['repaired']}/-{c['regressed']}) |"
        )

    md += [
        "",
        "## 二、Upgrade 1：Active U-Guided Verification + 非 Oracle 门控（真实图像 SGG，零 Oracle）",
        f"- 被动 R1（无主动求证）：覆盖 **{p_cov}/256**，执行内精度 **{(p_ok/p_cov*100 if p_cov else 0):.1f}%**",
        f"- **主动 Active-U R1（U-Guided 求证 + 门控）**：覆盖 **{a_cov}/256 ({a_cov/n*100:.1f}%)**，执行内精度 **{(a_ok/a_cov*100 if a_cov else 0):.1f}% ({a_ok}/{a_cov})**",
        "",
        "| VLM 基座 | Direct VQA | VisProg (Real SGG) | Passive R1 | **Active-U R1 (Ours)** | $\\Delta$(Active vs Direct) | $\\Delta$(Active vs Passive) |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for m, d in active_by_model.items():
        cd = d["active_vs_direct"]
        cp = d["active_vs_passive"]
        md.append(
            f"| **{m}** | {d['direct_em']*100:.2f}% | {d['visprog_em']*100:.2f}% | {d['passive_r1_em']*100:.2f}% | "
            f"**{d['active_r1_em']*100:.2f}%** | "
            f"**{cd['delta_em']*100:+.2f}** [{cd['ci_low']*100:+.2f}, {cd['ci_high']*100:+.2f}] (+{cd['repaired']}/-{cd['regressed']}) | "
            f"**{cp['delta_em']*100:+.2f}** [{cp['ci_low']*100:+.2f}, {cp['ci_high']*100:+.2f}] |"
        )
    md.append("")
    rep = args.output_dir / "report.md"
    rep.write_text("\n".join(md), encoding="utf-8")
    print("\n" + rep.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

"""Stage B: Rex-Omni (CVPR 2026) Open-Vocabulary Grounding + Active-U Zoom-in Evaluation.

Evaluates a real dedicated grounding foundation model (``IDEA-Research/Rex-Omni``) on
GQA Confirm-256 across 4 heterogeneous VLM backbones (PaliGemma-3B, Qwen2.5-VL-3B,
Qwen3.5-2B, Qwen3.5-4B), comparing:
  1. Direct VQA (tool-free baseline)
  2. Rex-Omni + Closed-World VisProg (omission -> false negative)
  3. Rex-Omni + Passive Open-World R1 (omission -> U -> global Direct VQA fallback)
  4. Rex-Omni + Active-U Zoom-in R1 (U -> crop detected bbox -> focused micro-VQA ->
     patch SemanticState -> deterministic re-execution -> fallback if still U)

Resumable line-by-line via JSONL caches. Strictly zero-leakage: gold answers are NEVER
exposed to program parsing, Rex-Omni grounding, or Zoom-in micro-VQA.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from florence_forge.evaluation.gqa.active_verification import (  # noqa: E402
    apply_verification_to_state,
    extract_evidence_gap,
)
from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer  # noqa: E402
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em  # noqa: E402
from florence_forge.evaluation.gqa.program_baselines import run_visprog_style  # noqa: E402
from florence_forge.evaluation.gqa.program_parser import parse_gqa_question  # noqa: E402
from florence_forge.evaluation.gqa.rex_omni_grounder import (  # noqa: E402
    DEFAULT_REX_OMNI_PATH,
    GroundedBox,
    RexOmniGrounder,
    build_semantic_state_from_boxes,
    crop_box_with_context,
    extract_program_target_categories,
)
from florence_forge.evaluation.gqa.semantic_state import execute_semantic_program  # noqa: E402

CONFIRM_DIR = REPO_ROOT / "data" / "gqa" / "val_balanced_confirm_seed20261127_n256"
LLM_PROGRAMS_PATH = (
    REPO_ROOT / "runs" / "gqa_r1_confirm_llm_parser_n256" / "llm_programs.jsonl"
)
DEFAULT_QWEN_PATH = Path(
    "/Users/linxu/models/models/Qwen--Qwen2.5-VL-3B-Instruct/snapshots/master"
)
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "gqa_r1_confirm_rex_omni_n256"

MODEL_RUNS = {
    "PaliGemma-3B": REPO_ROOT / "runs" / "gqa_r1_confirm_seed20261127_n256",
    "Qwen2.5-VL-3B": REPO_ROOT / "runs" / "gqa_r1_confirm_qwen25vl_3b_n256",
    "Qwen3.5-2B": REPO_ROOT / "runs" / "gqa_r1_confirm_qwen35_2b_n256",
    "Qwen3.5-4B": REPO_ROOT / "runs" / "gqa_r1_confirm_qwen35_4b_n256",
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    return {str(r["question_id"]): r for r in _load_jsonl(path)}


def _load_confirm_questions() -> list[dict[str, Any]]:
    meta = json.loads((CONFIRM_DIR / "questions.json").read_text(encoding="utf-8"))
    if isinstance(meta, dict):
        return [dict(v, question_id=str(k)) for k, v in meta.items()]
    return [dict(r, question_id=str(r["question_id"])) for r in meta]


def _get_program(
    question: str,
    qid: str,
    llm_programs: dict[str, list[dict[str, Any]]],
    parser_mode: str,
) -> tuple[list[dict[str, Any]] | None, str]:
    rule_res = parse_gqa_question(question)
    if rule_res.status == "parsed" and rule_res.program:
        return rule_res.program, "rule_v2"
    if parser_mode == "cascade" and qid in llm_programs and llm_programs[qid]:
        return llm_programs[qid], "llm_8shot"
    return None, "unparsed"


def _run_qwen_micro_vqa(
    model: Any,
    processor: Any,
    device: str,
    image: Image.Image,
    prompt: str,
    max_new_tokens: int = 16,
) -> str:
    import torch

    rgb = image.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": rgb},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=[rgb], return_tensors="pt", padding=True).to(
        device
    )
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


def _metrics_row(
    name: str,
    preds: dict[str, str],
    base_preds: dict[str, str],
    golds: dict[str, str],
    executed_qids: set[str],
) -> dict[str, Any]:
    qids = sorted(golds.keys())
    hits = [normalize_gqa_answer(preds[q]) == normalize_gqa_answer(golds[q]) for q in qids]
    base_hits = [normalize_gqa_answer(base_preds[q]) == normalize_gqa_answer(golds[q]) for q in qids]
    em = sum(hits) / len(qids)
    boot = _paired_bootstrap_em(hits, base_hits)

    exec_hits = [
        1
        for q in executed_qids
        if q in golds and normalize_gqa_answer(preds[q]) == normalize_gqa_answer(golds[q])
    ]
    exec_prec = (len(exec_hits) / len(executed_qids)) if executed_qids else 0.0
    return {
        "arm": name,
        "em": round(em * 100.0, 2),
        "delta_vs_base_pp": round(float(boot["delta_em"]) * 100.0, 2),
        "ci_low_pp": round(float(boot["ci_low"]) * 100.0, 2),
        "ci_high_pp": round(float(boot["ci_high"]) * 100.0, 2),
        "repairs": int(boot["repaired"]),
        "regressions": int(boot["regressed"]),
        "executed": len(executed_qids),
        "exec_prec": round(exec_prec * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rex-Omni Grounding + Active-U Zoom-in Eval")
    parser.add_argument(
        "--parser-mode",
        choices=["rule", "cascade"],
        default="rule",
        help="Program parser mode: rule (136 parseable, apples-to-apples with SGG) or cascade (247).",
    )
    parser.add_argument(
        "--rex-omni-path",
        type=Path,
        default=DEFAULT_REX_OMNI_PATH,
    )
    parser.add_argument(
        "--verifier-path",
        type=Path,
        default=DEFAULT_QWEN_PATH,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    questions = _load_confirm_questions()
    golds = {str(q["question_id"]): str(q["answer"]) for q in questions}
    llm_programs = {
        str(r["question_id"]): r["program"]
        for r in _load_jsonl(LLM_PROGRAMS_PATH)
        if r.get("valid_json") and isinstance(r.get("program"), list)
    }

    # Prepare programs and target categories
    parsed_items: list[dict[str, Any]] = []
    for q in questions:
        qid = str(q["question_id"])
        prog, src = _get_program(str(q["question"]), qid, llm_programs, args.parser_mode)
        cats = extract_program_target_categories(prog) if prog else []
        parsed_items.append(
            {
                "question_id": qid,
                "image_id": str(q.get("imageId") or q.get("image_id")),
                "question": str(q["question"]),
                "program": prog,
                "parser_source": src,
                "categories": cats,
            }
        )

    n_parsed = sum(1 for it in parsed_items if it["program"] is not None)
    n_with_cats = sum(1 for it in parsed_items if it["categories"])
    print(
        f"[Stage B] mode={args.parser_mode} | total={len(questions)} | "
        f"parsed={n_parsed} | need_grounding={n_with_cats}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 1: Rex-Omni Open-Vocabulary Grounding (resumable cache)
    # ------------------------------------------------------------------
    det_cache_path = args.out_dir / f"rex_omni_detections_{args.parser_mode}.jsonl"
    det_by_qid: dict[str, dict[str, Any]] = {
        str(r["question_id"]): r for r in _load_jsonl(det_cache_path)
    }
    todo_det = [
        it for it in parsed_items if it["categories"] and it["question_id"] not in det_by_qid
    ]
    if todo_det:
        print(f"[Phase 1] Loading Rex-Omni from {args.rex_omni_path} ({len(todo_det)} pending)...", flush=True)
        grounder = RexOmniGrounder(args.rex_omni_path, max_new_tokens=192)
        t0 = time.time()
        with det_cache_path.open("a", encoding="utf-8") as fh:
            for idx, it in enumerate(todo_det, 1):
                img_path = CONFIRM_DIR / "images" / f"{it['image_id']}.jpg"
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    boxes, raw_text = grounder.detect(rgb, it["categories"])
                rec = {
                    "question_id": it["question_id"],
                    "image_id": it["image_id"],
                    "width": w,
                    "height": h,
                    "categories": it["categories"],
                    "boxes": [b.to_dict() for b in boxes],
                    "raw_text": raw_text,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                det_by_qid[it["question_id"]] = rec
                if idx % 10 == 0 or idx == len(todo_det):
                    elapsed = time.time() - t0
                    print(
                        f"  [Rex-Omni {idx}/{len(todo_det)}] boxes={len(boxes)} "
                        f"avg={elapsed / idx:.2f}s/q",
                        flush=True,
                    )
        del grounder
        gc.collect()
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    # Build SemanticStates & find Active-U gaps
    states_open: dict[str, Any] = {}
    states_closed: dict[str, Any] = {}
    boxes_by_qid: dict[str, list[GroundedBox]] = {}
    passive_results: dict[str, Any] = {}
    gaps_by_qid: dict[str, Any] = {}

    for it in parsed_items:
        qid = it["question_id"]
        prog = it["program"]
        det = det_by_qid.get(qid)
        if not prog or not det:
            continue
        gboxes = [
            GroundedBox(
                label=str(b["label"]),
                x0=int(b["bbox"][0]),
                y0=int(b["bbox"][1]),
                x1=int(b["bbox"][2]),
                y1=int(b["bbox"][3]),
            )
            for b in det.get("boxes", [])
        ]
        boxes_by_qid[qid] = gboxes
        st_open = build_semantic_state_from_boxes(
            gboxes,
            width=int(det["width"]),
            height=int(det["height"]),
            closed_world=False,
            source_kind="rex_omni_grounding",
        )
        st_closed = build_semantic_state_from_boxes(
            gboxes,
            width=int(det["width"]),
            height=int(det["height"]),
            closed_world=True,
            source_kind="rex_omni_grounding",
        )
        states_open[qid] = st_open
        states_closed[qid] = st_closed

        res = execute_semantic_program(st_open, prog)
        passive_results[qid] = res
        if res.status == "insufficient_evidence":
            gap = extract_evidence_gap(res, prog, st_open)
            if gap is not None:
                gaps_by_qid[qid] = gap

    n_passive_exec = sum(1 for r in passive_results.values() if r.status == "executed")
    print(
        f"[Phase 1 Done] states={len(states_open)} | passive_executed={n_passive_exec} | "
        f"active_u_gaps={len(gaps_by_qid)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 2: Active-U Zoom-in Micro-VQA (resumable cache)
    # ------------------------------------------------------------------
    zoom_cache_path = args.out_dir / f"rex_omni_zoom_verifications_{args.parser_mode}.jsonl"
    zoom_by_qid: dict[str, dict[str, Any]] = {
        str(r["question_id"]): r for r in _load_jsonl(zoom_cache_path)
    }
    todo_zoom = [qid for qid in gaps_by_qid if qid not in zoom_by_qid]
    if todo_zoom:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        print(
            f"[Phase 2] Loading Qwen2.5-VL-3B verifier for {len(todo_zoom)} Active-U Zoom-in queries...",
            flush=True,
        )
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        processor = AutoProcessor.from_pretrained(str(args.verifier_path), local_files_only=True)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(args.verifier_path), dtype=dtype, local_files_only=True
        ).to(device)
        model.eval()

        item_map = {it["question_id"]: it for it in parsed_items}
        t0 = time.time()
        with zoom_cache_path.open("a", encoding="utf-8") as fh:
            for idx, qid in enumerate(todo_zoom, 1):
                it = item_map[qid]
                gap = gaps_by_qid[qid]
                img_path = CONFIRM_DIR / "images" / f"{it['image_id']}.jpg"
                used_crop = False
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    query_img = rgb
                    # If Rex-Omni localized the target object, zoom in on its bbox!
                    target_lbl = " ".join(gap.target_label.strip().lower().split())
                    gboxes = boxes_by_qid.get(qid, [])
                    matched_boxes = [b for b in gboxes if b.label == target_lbl]
                    if matched_boxes:
                        # Take the bounding union of matched boxes (or single box if 1)
                        ux0 = min(b.x0 for b in matched_boxes)
                        uy0 = min(b.y0 for b in matched_boxes)
                        ux1 = max(b.x1 for b in matched_boxes)
                        uy1 = max(b.y1 for b in matched_boxes)
                        union_box = GroundedBox(target_lbl, ux0, uy0, ux1, uy1)
                        query_img = crop_box_with_context(rgb, union_box, pad_ratio=0.25)
                        used_crop = True
                    ans = _run_qwen_micro_vqa(
                        model, processor, device, query_img, gap.prompt, max_new_tokens=16
                    )
                rec = {
                    "question_id": qid,
                    "gap_type": gap.gap_type,
                    "target_label": gap.target_label,
                    "used_zoom_crop": used_crop,
                    "prompt": gap.prompt,
                    "micro_answer": ans,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                zoom_by_qid[qid] = rec
                if idx % 10 == 0 or idx == len(todo_zoom):
                    elapsed = time.time() - t0
                    print(
                        f"  [Zoom-VQA {idx}/{len(todo_zoom)}] crop={used_crop} "
                        f"ans={ans!r} avg={elapsed / idx:.2f}s/q",
                        flush=True,
                    )
        del model, processor
        gc.collect()

    # Re-execute after Active-U patching
    active_results: dict[str, Any] = dict(passive_results)
    n_zoom_crops = 0
    n_patched_resolved = 0
    for it in parsed_items:
        qid = it["question_id"]
        if qid not in gaps_by_qid or qid not in zoom_by_qid:
            continue
        zrec = zoom_by_qid[qid]
        if zrec.get("used_zoom_crop"):
            n_zoom_crops += 1
        patched_state, changed = apply_verification_to_state(
            states_open[qid], gaps_by_qid[qid], str(zrec["micro_answer"])
        )
        if changed:
            res2 = execute_semantic_program(patched_state, it["program"])
            if res2.status == "executed" and res2.answer:
                active_results[qid] = res2
                n_patched_resolved += 1

    print(
        f"[Phase 2 Done] zoom_crops={n_zoom_crops}/{len(gaps_by_qid)} | "
        f"resolved_after_patch={n_patched_resolved}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 3: Evaluate across all 4 VLM backbones
    # ------------------------------------------------------------------
    summary: dict[str, Any] = {
        "parser_mode": args.parser_mode,
        "total_questions": len(questions),
        "parsed_questions": n_parsed,
        "grounded_states": len(states_open),
        "passive_executed": n_passive_exec,
        "active_u_gaps": len(gaps_by_qid),
        "zoom_crops_used": n_zoom_crops,
        "active_resolved": n_patched_resolved,
        "models": {},
    }

    md_lines = [
        f"# Stage B: Rex-Omni (CVPR 2026) Grounding + Active-U Zoom-in ({args.parser_mode})",
        "",
        f"- Total questions: {len(questions)} | Parsed: {n_parsed} | Grounded: {len(states_open)}",
        f"- Passive Open-World executed: {n_passive_exec} | Active-U gaps: {len(gaps_by_qid)} | "
        f"Zoom-in crops used: {n_zoom_crops} | Newly resolved: {n_patched_resolved}",
        "",
        "| Backbone | Direct VQA | Rex-Omni + VisProg (CW) | Rex-Omni + Passive R1 | **Rex-Omni + Active-U Zoom R1** | Δ Active-U vs Direct (95% CI) | Δ Active-U vs VisProg (95% CI) | Active Exec (Prec) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for model_name, run_dir in MODEL_RUNS.items():
        direct_map = _load_predictions(run_dir / "direct_predictions.jsonl")
        direct_preds = {qid: str(direct_map[qid]["prediction"]) for qid in golds}

        cw_preds = dict(direct_preds)
        cw_exec: set[str] = set()
        passive_preds = dict(direct_preds)
        passive_exec: set[str] = set()
        active_preds = dict(direct_preds)
        active_exec: set[str] = set()

        for it in parsed_items:
            qid = it["question_id"]
            prog = it["program"]
            if not prog or qid not in states_closed:
                continue
            # Closed-world VisProg baseline on Rex-Omni boxes
            vp_res = run_visprog_style(states_closed[qid], prog)
            if vp_res.status == "executed" and vp_res.answer:
                cw_preds[qid] = str(vp_res.answer)
                cw_exec.add(qid)
            # Passive Open-World R1
            pr = passive_results.get(qid)
            if pr is not None and pr.status == "executed" and pr.answer:
                passive_preds[qid] = str(pr.answer)
                passive_exec.add(qid)
            # Active-U Zoom-in R1
            ar = active_results.get(qid)
            if ar is not None and ar.status == "executed" and ar.answer:
                active_preds[qid] = str(ar.answer)
                active_exec.add(qid)

        m_direct = _metrics_row("Direct", direct_preds, direct_preds, golds, set())
        m_cw = _metrics_row("Rex-Omni+VisProg", cw_preds, direct_preds, golds, cw_exec)
        m_pass = _metrics_row("Rex-Omni+PassiveR1", passive_preds, direct_preds, golds, passive_exec)
        m_act = _metrics_row("Rex-Omni+ActiveU-Zoom", active_preds, direct_preds, golds, active_exec)
        m_act_vs_cw = _metrics_row("ActiveU_vs_VisProg", active_preds, cw_preds, golds, active_exec)

        summary["models"][model_name] = {
            "direct": m_direct,
            "rex_omni_visprog": m_cw,
            "rex_omni_passive_r1": m_pass,
            "rex_omni_active_u_zoom": m_act,
            "active_u_vs_visprog": m_act_vs_cw,
        }
        md_lines.append(
            f"| {model_name} | {m_direct['em']:.2f}% | {m_cw['em']:.2f}% ({m_cw['exec_prec']:.1f}%) | "
            f"{m_pass['em']:.2f}% ({m_pass['exec_prec']:.1f}%) | "
            f"**{m_act['em']:.2f}%** | "
            f"{m_act['delta_vs_base_pp']:+.2f} pp [{m_act['ci_low_pp']:+.2f}, {m_act['ci_high_pp']:+.2f}] "
            f"({m_act['repairs']}/{m_act['regressions']}) | "
            f"{m_act_vs_cw['delta_vs_base_pp']:+.2f} pp [{m_act_vs_cw['ci_low_pp']:+.2f}, {m_act_vs_cw['ci_high_pp']:+.2f}] | "
            f"{m_act['executed']} ({m_act['exec_prec']:.1f}%) |"
        )

    out_json = args.out_dir / f"summary_{args.parser_mode}.json"
    out_md = args.out_dir / f"report_{args.parser_mode}.md"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines), flush=True)


if __name__ == "__main__":
    main()

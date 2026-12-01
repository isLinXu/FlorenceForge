"""Third Real Perception Frontend Evaluation: Florence-2-large (0.77B) across GQA + COCO-2017.

Evaluates ``microsoft/Florence-2-large`` (<OPEN_VOCABULARY_DETECTION>) as a lightweight,
encoder-decoder perception frontend alongside generic VLM JSON SGG (Qwen2.5-VL-3B) and
Rex-Omni (CVPR 2026) on:
  1. GQA Confirm-256 (N=256, 4 heterogeneous VLM backbones)
  2. COCO-Spatial (N=120, PaliGemma-3B & Qwen2.5-VL-3B)
  3. POPE-COCO2017 (N=180, PaliGemma-3B & Qwen2.5-VL-3B, including Active Zoom-in Gate)

100% resumable via JSONL caches. Strictly zero-Oracle and zero-leakage.
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer  # noqa: E402
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em  # noqa: E402
from florence_forge.evaluation.gqa.florence2_grounder import (  # noqa: E402
    DEFAULT_FLORENCE2_PATH,
    Florence2Grounder,
)
from florence_forge.evaluation.gqa.program_baselines import run_visprog_style  # noqa: E402
from florence_forge.evaluation.gqa.program_parser import parse_gqa_question  # noqa: E402
from florence_forge.evaluation.gqa.rex_omni_grounder import (  # noqa: E402
    GroundedBox,
    build_semantic_state_from_boxes,
    crop_box_with_context,
    extract_program_target_categories,
)
from florence_forge.evaluation.gqa.semantic_state import execute_semantic_program  # noqa: E402

CONFIRM_DIR = REPO_ROOT / "data" / "gqa" / "val_balanced_confirm_seed20261127_n256"
COCO_RUN_DIR = REPO_ROOT / "runs" / "coco_natural_r1_n300"
PALIGEMMA_PATH = REPO_ROOT / "models" / "paligemma-3b-mix-224"
OUT_DIR = REPO_ROOT / "runs" / "florence2_cross_frontend"

MODEL_RUNS = {
    "PaliGemma-3B": REPO_ROOT / "runs" / "gqa_r1_confirm_seed20261127_n256",
    "Qwen2.5-VL-3B": REPO_ROOT / "runs" / "gqa_r1_confirm_qwen25vl_3b_n256",
    "Qwen3.5-2B": REPO_ROOT / "runs" / "gqa_r1_confirm_qwen35_2b_n256",
    "Qwen3.5-4B": REPO_ROOT / "runs" / "gqa_r1_confirm_qwen35_4b_n256",
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm_yn(raw: str) -> str:
    toks = re.sub(r"[^a-z\s]", " ", raw.strip().lower()).split()
    if not toks:
        return ""
    if toks[0] in {"yes", "true", "yeah"}:
        return "yes"
    if toks[0] in {"no", "false", "nope"}:
        return "no"
    return toks[0]


def _eval_spatial(item: dict[str, Any], det: dict[str, Any], *, closed_world: bool, margin_ratio: float = 0.05) -> tuple[str, str | None]:
    boxes = [GroundedBox(str(b["label"]), *[int(v) for v in b["bbox"]]) for b in det.get("boxes", [])]
    a_lbl, b_lbl, rel = item["obj_a"], item["obj_b"], item["relation"]
    w, h = float(det["width"]), float(det["height"])
    ba_list = [b for b in boxes if b.label == a_lbl]
    bb_list = [b for b in boxes if b.label == b_lbl]
    if not ba_list or not bb_list:
        return ("executed", "no") if closed_world else ("insufficient_evidence", None)
    ba = max(ba_list, key=lambda b: b.area)
    bb = max(bb_list, key=lambda b: b.area)
    mx = 0.0 if closed_world else margin_ratio * w
    my = 0.0 if closed_world else margin_ratio * h
    if rel == "to the left of":
        return ("executed", "yes") if ba.cx + mx < bb.cx else (("executed", "no") if ba.cx > bb.cx + mx else ("insufficient_evidence", None))
    if rel == "to the right of":
        return ("executed", "yes") if ba.cx > bb.cx + mx else (("executed", "no") if ba.cx + mx < bb.cx else ("insufficient_evidence", None))
    if rel == "above":
        return ("executed", "yes") if ba.cy + my < bb.cy else (("executed", "no") if ba.cy > bb.cy + my else ("insufficient_evidence", None))
    if rel == "below":
        return ("executed", "yes") if ba.cy > bb.cy + my else (("executed", "no") if ba.cy + my < bb.cy else ("insufficient_evidence", None))
    return "insufficient_evidence", None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gqa_qs = json.loads((CONFIRM_DIR / "questions.json").read_text(encoding="utf-8"))
    coco_items = _load_jsonl(COCO_RUN_DIR / "benchmark.jsonl")

    # Prepare GQA items needing Florence-2 grounding (131 rule-parseable with categories)
    gqa_progs: dict[str, list[dict[str, Any]]] = {}
    gqa_cats: dict[str, list[str]] = {}
    for qid, q in gqa_qs.items():
        res = parse_gqa_question(str(q["question"]))
        if res.status == "parsed" and res.program:
            gqa_progs[qid] = res.program
            cats = extract_program_target_categories(res.program)
            if cats:
                gqa_cats[qid] = cats

    gqa_cache_path = OUT_DIR / "florence2_gqa_detections.jsonl"
    coco_cache_path = OUT_DIR / "florence2_coco_detections.jsonl"
    gqa_dets = {str(r["question_id"]): r for r in _load_jsonl(gqa_cache_path)}
    coco_dets = {str(r["question_id"]): r for r in _load_jsonl(coco_cache_path)}

    todo_gqa = [qid for qid in sorted(gqa_cats.keys()) if qid not in gqa_dets]
    todo_coco = [it for it in coco_items if it["question_id"] not in coco_dets]

    if todo_gqa or todo_coco:
        print(
            f"[Florence-2-large] Loading from {DEFAULT_FLORENCE2_PATH} "
            f"(GQA pending={len(todo_gqa)}, COCO pending={len(todo_coco)})...",
            flush=True,
        )
        grounder = Florence2Grounder(DEFAULT_FLORENCE2_PATH)

        if todo_gqa:
            t0 = time.time()
            with gqa_cache_path.open("a", encoding="utf-8") as fh:
                for idx, qid in enumerate(todo_gqa, 1):
                    q = gqa_qs[qid]
                    with Image.open(CONFIRM_DIR / "images" / f"{q['imageId']}.jpg") as im:
                        rgb = im.convert("RGB")
                        w, h = rgb.size
                        boxes, _ = grounder.detect(rgb, gqa_cats[qid])
                    rec = {
                        "question_id": qid,
                        "width": w,
                        "height": h,
                        "categories": gqa_cats[qid],
                        "boxes": [b.to_dict() for b in boxes],
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    gqa_dets[qid] = rec
                    if idx % 25 == 0 or idx == len(todo_gqa):
                        print(f"  [Florence-2 GQA {idx}/{len(todo_gqa)}] boxes={len(boxes)} avg={(time.time()-t0)/idx:.2f}s/q", flush=True)

        if todo_coco:
            t0 = time.time()
            with coco_cache_path.open("a", encoding="utf-8") as fh:
                for idx, it in enumerate(todo_coco, 1):
                    with Image.open(it["image_path"]) as im:
                        rgb = im.convert("RGB")
                        w, h = rgb.size
                        boxes, _ = grounder.detect(rgb, it["categories"])
                    rec = {
                        "question_id": it["question_id"],
                        "width": w,
                        "height": h,
                        "categories": it["categories"],
                        "boxes": [b.to_dict() for b in boxes],
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    coco_dets[it["question_id"]] = rec
                    if idx % 30 == 0 or idx == len(todo_coco):
                        print(f"  [Florence-2 COCO {idx}/{len(todo_coco)}] boxes={len(boxes)} avg={(time.time()-t0)/idx:.2f}s/q", flush=True)

        del grounder
        gc.collect()

    # Phase 2: Active Zoom-in Box Gate on Florence-2 POPE positive detections
    pope_items = [it for it in coco_items if it["benchmark"] == "pope_coco"]
    gate_cache_path = OUT_DIR / "florence2_pope_zoom_gate.jsonl"
    gate_cached = {str(r["question_id"]): r for r in _load_jsonl(gate_cache_path)}
    todo_gate = []
    for it in pope_items:
        qid = it["question_id"]
        if qid in gate_cached:
            continue
        target = it["target_object"]
        boxes = [
            GroundedBox(target, *[int(v) for v in b["bbox"]])
            for b in coco_dets[qid].get("boxes", [])
            if str(b["label"]).strip().lower() == target
        ]
        if boxes:
            todo_gate.append((it, max(boxes, key=lambda b: b.area)))

    if todo_gate:
        import torch
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        print(f"[Florence-2 POPE Zoom Gate] Verifying {len(todo_gate)} boxes with PaliGemma-3B...", flush=True)
        processor = AutoProcessor.from_pretrained(str(PALIGEMMA_PATH), local_files_only=True)
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            str(PALIGEMMA_PATH), dtype=dtype, local_files_only=True
        ).to(device)
        model.eval()
        t0 = time.time()
        with gate_cache_path.open("a", encoding="utf-8") as fh:
            for idx, (it, box) in enumerate(todo_gate, 1):
                with Image.open(it["image_path"]) as im:
                    crop = crop_box_with_context(im.convert("RGB"), box, pad_ratio=0.25)
                prompt = f"<image>answer en Is there a {it['target_object']} here? Answer yes or no."
                inputs = processor(text=prompt, images=crop, return_tensors="pt").to(device)
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, max_new_tokens=6, do_sample=False)
                raw = processor.batch_decode(
                    out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )[0].strip()
                rec = {"question_id": it["question_id"], "verdict": _norm_yn(raw), "raw": raw}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                gate_cached[it["question_id"]] = rec
                if idx % 40 == 0 or idx == len(todo_gate):
                    print(f"  [Zoom Gate {idx}/{len(todo_gate)}] avg={(time.time()-t0)/idx:.2f}s/q", flush=True)

    # ------------------------------------------------------------------
    # Phase 3: Compute all metrics (GQA Confirm-256 + COCO-Spatial + POPE)
    # ------------------------------------------------------------------
    ordered_gqa = sorted(gqa_qs.keys())
    gqa_cw_ans: dict[str, str | None] = {}
    gqa_ow_ans: dict[str, str | None] = {}
    for qid in ordered_gqa:
        if qid not in gqa_progs or qid not in gqa_dets:
            gqa_cw_ans[qid] = None
            gqa_ow_ans[qid] = None
            continue
        det = gqa_dets[qid]
        gboxes = [GroundedBox(str(b["label"]), *[int(v) for v in b["bbox"]]) for b in det["boxes"]]
        st_cw = build_semantic_state_from_boxes(gboxes, det["width"], det["height"], closed_world=True)
        st_ow = build_semantic_state_from_boxes(gboxes, det["width"], det["height"], closed_world=False)
        vp = run_visprog_style(st_cw, gqa_progs[qid])
        ow = execute_semantic_program(st_ow, gqa_progs[qid])
        gqa_cw_ans[qid] = vp.answer if (vp.status == "executed" and vp.answer) else None
        gqa_ow_ans[qid] = ow.answer if (ow.status == "executed" and ow.answer) else None

    md = ["# Third Perception Frontend: Florence-2-large (0.77B) Across GQA & COCO-2017", ""]
    summary: dict[str, Any] = {"gqa_confirm256": {}, "coco_spatial": {}, "pope_coco": {}}

    md.append("## 1. GQA Confirm-256 (N=256, 4 VLM Backbones)")
    md.append("| Backbone | Direct VQA | Florence-2 + CW-Prog | **Florence-2 + OW-K3 (Ours)** | Δ(OW − CW) (95% CI) | OW Exec (Prec) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for mname, rdir in MODEL_RUNS.items():
        dmap = {str(r["question_id"]): r for r in _load_jsonl(rdir / "direct_predictions.jsonl")}
        d_f, cw_f, ow_f = [], [], []
        ow_exec = ow_ok = 0
        for qid in ordered_gqa:
            gold = normalize_gqa_answer(gqa_qs[qid]["answer"])
            dok = bool(dmap[qid]["correct"])
            d_f.append(dok)
            cw_f.append(normalize_gqa_answer(gqa_cw_ans[qid]) == gold if gqa_cw_ans[qid] is not None else dok)
            if gqa_ow_ans[qid] is not None:
                ow_exec += 1
                ok = normalize_gqa_answer(gqa_ow_ans[qid]) == gold
                ow_ok += int(ok)
                ow_f.append(ok)
            else:
                ow_f.append(dok)
        b_ow_cw = _paired_bootstrap_em(ow_f, cw_f)
        summary["gqa_confirm256"][mname] = {
            "direct_em": round(100 * sum(d_f) / len(ordered_gqa), 2),
            "cw_em": round(100 * sum(cw_f) / len(ordered_gqa), 2),
            "ow_em": round(100 * sum(ow_f) / len(ordered_gqa), 2),
            "ow_exec": ow_exec,
            "ow_prec": round(100 * ow_ok / ow_exec, 2) if ow_exec else 0.0,
            "ow_vs_cw": b_ow_cw,
        }
        md.append(
            f"| {mname} | {100*sum(d_f)/256:.2f}% | {100*sum(cw_f)/256:.2f}% | **{100*sum(ow_f)/256:.2f}%** | "
            f"**{b_ow_cw['delta_em']*100:+.2f} pp** [{b_ow_cw['ci_low']*100:+.2f}, {b_ow_cw['ci_high']*100:+.2f}] | "
            f"{ow_exec} ({(100*ow_ok/ow_exec if ow_exec else 0):.1f}%) |"
        )

    # COCO-Spatial & POPE-COCO2017
    coco_direct = {
        "PaliGemma-3B": {str(r["question_id"]): str(r["prediction"]) for r in _load_jsonl(COCO_RUN_DIR / "direct_paligemma.jsonl")},
        "Qwen2.5-VL-3B": {str(r["question_id"]): str(r["prediction"]) for r in _load_jsonl(COCO_RUN_DIR / "direct_qwen25vl.jsonl")},
    }
    spatial_items = [it for it in coco_items if it["benchmark"] == "coco_spatial"]
    md.extend(["", "## 2. COCO-Spatial (N=120, Zero-Oracle)", "| Backbone | Direct | Florence-2 CW | **Florence-2 OW-K3** | Δ(OW vs Direct) (95% CI) | OW Exec (Prec) |", "| :--- | :---: | :---: | :---: | :---: | :---: |"])
    for mname, dpreds in coco_direct.items():
        d_f, cw_f, ow_f = [], [], []
        ow_exec = ow_ok = 0
        for it in spatial_items:
            qid, gold = it["question_id"], it["answer"]
            dok = dpreds[qid] == gold
            d_f.append(dok)
            cst, cans = _eval_spatial(it, coco_dets[qid], closed_world=True)
            cw_f.append((cans == gold) if (cst == "executed" and cans) else dok)
            ost, oans = _eval_spatial(it, coco_dets[qid], closed_world=False)
            if ost == "executed" and oans:
                ow_exec += 1
                ok = oans == gold
                ow_ok += int(ok)
                ow_f.append(ok)
            else:
                ow_f.append(dok)
        b_dir = _paired_bootstrap_em(ow_f, d_f)
        summary["coco_spatial"][mname] = {
            "direct_em": round(100 * sum(d_f) / len(spatial_items), 2),
            "cw_em": round(100 * sum(cw_f) / len(spatial_items), 2),
            "ow_em": round(100 * sum(ow_f) / len(spatial_items), 2),
            "ow_exec": ow_exec,
            "ow_prec": round(100 * ow_ok / ow_exec, 2) if ow_exec else 0.0,
            "ow_vs_direct": b_dir,
        }
        md.append(
            f"| {mname} | {100*sum(d_f)/120:.2f}% | {100*sum(cw_f)/120:.2f}% | **{100*sum(ow_f)/120:.2f}%** | "
            f"**{b_dir['delta_em']*100:+.2f} pp** [{b_dir['ci_low']*100:+.2f}, {b_dir['ci_high']*100:+.2f}] (+{b_dir['repaired']}/-{b_dir['regressed']}) | "
            f"{ow_exec}/120 ({(100*ow_ok/ow_exec if ow_exec else 0):.1f}%) |"
        )

    md.extend(["", "## 3. POPE-COCO2017 (N=180, Zero-Oracle)", "| Backbone | Direct | Florence-2 CW | Florence-2 OW-K3 | **Florence-2 OW+Gate** | Δ(Gate vs Direct) | Exec (Prec: OW -> Gate) |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"])
    for mname, dpreds in coco_direct.items():
        d_f, cw_f, ow_f, gt_f = [], [], [], []
        ow_e = ow_ok = gt_e = gt_ok = 0
        for it in pope_items:
            qid, gold = it["question_id"], it["answer"]
            dok = dpreds[qid] == gold
            d_f.append(dok)
            has_box = any(str(b["label"]).strip().lower() == it["target_object"] for b in coco_dets[qid].get("boxes", []))
            cw_f.append(("yes" if has_box else "no") == gold)
            if has_box:
                ow_e += 1
                ow_ok += int(gold == "yes")
                ow_f.append(gold == "yes")
            else:
                ow_f.append(dok)
            if has_box and gate_cached.get(qid, {}).get("verdict") == "yes":
                gt_e += 1
                gt_ok += int(gold == "yes")
                gt_f.append(gold == "yes")
            else:
                gt_f.append(dok)
        b_gt = _paired_bootstrap_em(gt_f, d_f)
        summary["pope_coco"][mname] = {
            "direct_em": round(100 * sum(d_f) / 180, 2),
            "cw_em": round(100 * sum(cw_f) / 180, 2),
            "ow_em": round(100 * sum(ow_f) / 180, 2),
            "gate_em": round(100 * sum(gt_f) / 180, 2),
            "ow_prec": round(100 * ow_ok / ow_e, 2) if ow_e else 0.0,
            "gate_prec": round(100 * gt_ok / gt_e, 2) if gt_e else 0.0,
            "gate_vs_direct": b_gt,
        }
        md.append(
            f"| {mname} | {100*sum(d_f)/180:.2f}% | {100*sum(cw_f)/180:.2f}% | {100*sum(ow_f)/180:.2f}% | "
            f"**{100*sum(gt_f)/180:.2f}%** | {b_gt['delta_em']*100:+.2f} pp [{b_gt['ci_low']*100:+.2f}, {b_gt['ci_high']*100:+.2f}] | "
            f"{ow_e}({100*ow_ok/ow_e if ow_e else 0:.1f}%) -> {gt_e}({100*gt_ok/gt_e if gt_e else 0:.1f}%) |"
        )

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = "\n".join(md) + "\n"
    (OUT_DIR / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()

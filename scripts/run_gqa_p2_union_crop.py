"""P2-1: Relation-Aware Multi-Box Union Cropping ablation on GQA Confirm-256 (Rex-Omni).

Directly tests our Section 5.6 diagnostic: single-object cropping on ``missing_relation``
gaps dropped precision to 41.4% (12/29) by cutting off the partner object. Here we
replace single-box cropping on ``missing_relation`` gaps with:
  - Union Bounding Box of (target_label, other_label) + 25% context padding when both
    objects are detected by Rex-Omni;
  - Full-image context when the partner object is not localized (e.g., open-ended
    ``other_label == "_"``).

Resumable via ``runs/gqa_r1_confirm_rex_omni_n256/union_crop_verifications.jsonl``.
"""

from __future__ import annotations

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
from florence_forge.evaluation.gqa.program_parser import parse_gqa_question  # noqa: E402
from florence_forge.evaluation.gqa.rex_omni_grounder import (  # noqa: E402
    GroundedBox,
    build_semantic_state_from_boxes,
    crop_box_with_context,
)
from florence_forge.evaluation.gqa.semantic_state import execute_semantic_program  # noqa: E402

CONFIRM_DIR = REPO_ROOT / "data" / "gqa" / "val_balanced_confirm_seed20261127_n256"
REX_DIR = REPO_ROOT / "runs" / "gqa_r1_confirm_rex_omni_n256"
QWEN_PATH = Path("/Users/linxu/models/models/Qwen--Qwen2.5-VL-3B-Instruct/snapshots/master")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    qs = json.loads((CONFIRM_DIR / "questions.json").read_text(encoding="utf-8"))
    dets = {str(r["question_id"]): r for r in _load_jsonl(REX_DIR / "rex_omni_detections_rule.jsonl")}
    old_zoom = {str(r["question_id"]): r for r in _load_jsonl(REX_DIR / "rex_omni_zoom_verifications_rule.jsonl")}

    union_cache = REX_DIR / "union_crop_verifications.jsonl"
    cached = {str(r["question_id"]): r for r in _load_jsonl(union_cache)}

    # Identify all missing_relation gaps
    rel_gaps: list[tuple[str, Any, Any, list[GroundedBox], Any]] = []
    states_open: dict[str, Any] = {}
    progs: dict[str, Any] = {}
    for qid, det in dets.items():
        q = qs[qid]
        prog = parse_gqa_question(str(q["question"])).program
        if not prog:
            continue
        progs[qid] = prog
        boxes = [GroundedBox(str(b["label"]), *[int(v) for v in b["bbox"]]) for b in det["boxes"]]
        st = build_semantic_state_from_boxes(boxes, int(det["width"]), int(det["height"]), closed_world=False)
        states_open[qid] = st
        res = execute_semantic_program(st, prog)
        if res.status == "insufficient_evidence":
            gap = extract_evidence_gap(res, prog, st)
            if gap is not None and gap.gap_type == "missing_relation":
                rel_gaps.append((qid, q, gap, boxes, st))

    todo = [item for item in rel_gaps if item[0] not in cached]
    print(f"[P2-1 Union-Crop] total missing_relation gaps={len(rel_gaps)} | pending={len(todo)}", flush=True)

    if todo:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        processor = AutoProcessor.from_pretrained(str(QWEN_PATH), local_files_only=True, max_pixels=448 * 448)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(QWEN_PATH), dtype=dtype, local_files_only=True
        ).to(device)
        model.eval()

        t0 = time.time()
        with union_cache.open("a", encoding="utf-8") as fh:
            for idx, (qid, q, gap, boxes, _st) in enumerate(todo, 1):
                img_path = CONFIRM_DIR / "images" / f"{q['imageId']}.jpg"
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    t_lbl = " ".join(gap.target_label.strip().lower().split())
                    o_lbl = " ".join((gap.other_label or "").strip().lower().split())
                    t_boxes = [b for b in boxes if b.label == t_lbl]
                    o_boxes = [b for b in boxes if o_lbl and o_lbl != "_" and b.label == o_lbl]
                    if t_boxes and o_boxes:
                        # Relation-aware multi-box union crop!
                        all_b = t_boxes + o_boxes
                        ubox = GroundedBox(
                            f"{t_lbl}+{o_lbl}",
                            min(b.x0 for b in all_b),
                            min(b.y0 for b in all_b),
                            max(b.x1 for b in all_b),
                            max(b.y1 for b in all_b),
                        )
                        query_img = crop_box_with_context(rgb, ubox, pad_ratio=0.25)
                        crop_mode = "union_box"
                    else:
                        # Partner object missing -> preserve full-image relational context!
                        query_img = rgb
                        crop_mode = "full_context"

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": query_img},
                            {"type": "text", "text": gap.prompt},
                        ],
                    }
                ]
                chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[chat], images=[query_img], return_tensors="pt", padding=True).to(device)
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, max_new_tokens=16, do_sample=False)
                ans = processor.batch_decode(
                    out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )[0].strip()
                rec = {
                    "question_id": qid,
                    "crop_mode": crop_mode,
                    "prompt": gap.prompt,
                    "micro_answer": ans,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                cached[qid] = rec
                if idx % 10 == 0 or idx == len(todo):
                    print(
                        f"  [Union-Crop {idx}/{len(todo)}] mode={crop_mode} ans={ans!r} "
                        f"avg={(time.time() - t0) / idx:.2f}s/q",
                        flush=True,
                    )

    # Compare single-box crop vs relation-aware union/context crop on missing_relation gaps
    old_ok = old_tot = new_ok = new_tot = 0
    by_mode: dict[str, list[int]] = {"union_box": [0, 0], "full_context": [0, 0]}
    for qid, q, gap, _boxes, st in rel_gaps:
        gold = str(q["answer"])
        prog = progs[qid]
        if qid in old_zoom:
            ps, ch = apply_verification_to_state(st, gap, str(old_zoom[qid]["micro_answer"]))
            if ch:
                r = execute_semantic_program(ps, prog)
                if r.status == "executed" and r.answer:
                    old_tot += 1
                    old_ok += int(normalize_gqa_answer(r.answer) == normalize_gqa_answer(gold))
        if qid in cached:
            ps2, ch2 = apply_verification_to_state(st, gap, str(cached[qid]["micro_answer"]))
            if ch2:
                r2 = execute_semantic_program(ps2, prog)
                if r2.status == "executed" and r2.answer:
                    ok = int(normalize_gqa_answer(r2.answer) == normalize_gqa_answer(gold))
                    new_tot += 1
                    new_ok += ok
                    m = cached[qid]["crop_mode"]
                    by_mode[m][0] += ok
                    by_mode[m][1] += 1

    old_prec = (100.0 * old_ok / old_tot) if old_tot else 0.0
    new_prec = (100.0 * new_ok / new_tot) if new_tot else 0.0
    summary = {
        "single_box_rel_exec": old_tot,
        "single_box_rel_ok": old_ok,
        "single_box_rel_prec": round(old_prec, 2),
        "union_context_rel_exec": new_tot,
        "union_context_rel_ok": new_ok,
        "union_context_rel_prec": round(new_prec, 2),
        "delta_prec_pp": round(new_prec - old_prec, 2),
        "by_mode": by_mode,
    }
    (REX_DIR / "p2_union_crop_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[P2-1 RESULT] missing_relation precision: "
        f"Single-Box Crop = {old_ok}/{old_tot} ({old_prec:.1f}%) -> "
        f"Relation-Aware Union/Context = {new_ok}/{new_tot} ({new_prec:.1f}%) "
        f"({new_prec - old_prec:+.1f} pp) | by_mode={by_mode}",
        flush=True,
    )


if __name__ == "__main__":
    main()

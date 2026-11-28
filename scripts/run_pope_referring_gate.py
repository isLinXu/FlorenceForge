"""Active Zoom-in Box Verification Gate on POPE-COCO2017 (35s on MPS).

When Rex-Omni emits candidate boxes on POPE-COCO2017 (88/90 recall but 25 false-positive
hallucination boxes), this gate crops the largest detected box (25% context padding) and
asks a lightweight crop verifier (PaliGemma-3B) whether the cropped region truly depicts
the queried object. Rejected boxes revert from ``T`` to ``U`` (controlled fallback),
testing our Proposition 3.1 precision-gating condition on natural COCO-2017 images.
"""

from __future__ import annotations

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

from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em  # noqa: E402
from florence_forge.evaluation.gqa.rex_omni_grounder import (  # noqa: E402
    GroundedBox,
    crop_box_with_context,
)

PALIGEMMA_PATH = REPO_ROOT / "models" / "paligemma-3b-mix-224"
OUT_DIR = REPO_ROOT / "runs" / "coco_natural_r1_n300"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _norm_yn(raw: str) -> str:
    toks = re.sub(r"[^a-z\s]", " ", raw.strip().lower()).split()
    if not toks:
        return ""
    if toks[0] in {"yes", "true", "yeah"}:
        return "yes"
    if toks[0] in {"no", "false", "nope"}:
        return "no"
    return toks[0]


def main() -> None:
    items = [
        r for r in _load_jsonl(OUT_DIR / "benchmark.jsonl") if r["benchmark"] == "pope_coco"
    ]
    dets = {
        str(r["question_id"]): r
        for r in _load_jsonl(OUT_DIR / "rex_omni_detections.jsonl")
    }
    pali = {
        str(r["question_id"]): str(r["prediction"])
        for r in _load_jsonl(OUT_DIR / "direct_paligemma.jsonl")
    }
    qwen = {
        str(r["question_id"]): str(r["prediction"])
        for r in _load_jsonl(OUT_DIR / "direct_qwen25vl.jsonl")
    }

    gate_cache = OUT_DIR / "pope_zoom_gate.jsonl"
    cached = {str(r["question_id"]): r for r in _load_jsonl(gate_cache)}

    todo = []
    for it in items:
        qid = it["question_id"]
        if qid in cached:
            continue
        target = it["target_object"]
        boxes = [
            GroundedBox(target, *[int(v) for v in b["bbox"]])
            for b in dets[qid].get("boxes", [])
            if str(b["label"]).strip().lower() == target
        ]
        if boxes:
            todo.append((it, max(boxes, key=lambda b: b.area)))

    if todo:
        import torch
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        print(f"[Zoom Gate] Verifying {len(todo)} Rex-Omni POPE boxes with PaliGemma-3B on {device}...", flush=True)
        processor = AutoProcessor.from_pretrained(str(PALIGEMMA_PATH), local_files_only=True)
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            str(PALIGEMMA_PATH), dtype=dtype, local_files_only=True
        ).to(device)
        model.eval()

        t0 = time.time()
        with gate_cache.open("a", encoding="utf-8") as fh:
            for idx, (it, box) in enumerate(todo, 1):
                with Image.open(it["image_path"]) as im:
                    crop = crop_box_with_context(im.convert("RGB"), box, pad_ratio=0.25)
                prompt = f"answer en Is there a {it['target_object']} here? Answer yes or no."
                inputs = processor(text=prompt, images=crop, return_tensors="pt").to(device)
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, max_new_tokens=6, do_sample=False)
                raw = processor.batch_decode(
                    out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )[0].strip()
                verdict = _norm_yn(raw)
                rec = {
                    "question_id": it["question_id"],
                    "target_object": it["target_object"],
                    "bbox": [box.x0, box.y0, box.x1, box.y1],
                    "raw": raw,
                    "verdict": verdict,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                cached[it["question_id"]] = rec
                if idx % 30 == 0 or idx == len(todo):
                    print(
                        f"  [Zoom Gate {idx}/{len(todo)}] avg={(time.time() - t0) / idx:.2f}s/q",
                        flush=True,
                    )

    # Evaluate Ungated vs Zoom-Gated Open-World R1 on both backbones
    out_summary: dict[str, Any] = {}
    md = [
        "# POPE-COCO2017 (N=180): Active Zoom-in Box Verification Gate",
        "",
        "| Variant | Exec (Prec) | PaliGemma-3B EM (Δ vs Direct 93.33%) | Qwen2.5-VL-3B EM (Δ vs Direct 88.33%) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for mode in ("ungated", "zoom_gated"):
        exec_cnt = exec_ok = 0
        pali_d, pali_m, qwen_d, qwen_m = [], [], [], []
        for it in items:
            qid = it["question_id"]
            gold = it["answer"]
            pd_ok = pali[qid] == gold
            qd_ok = qwen[qid] == gold
            pali_d.append(pd_ok)
            qwen_d.append(qd_ok)
            rec = cached.get(qid)
            passed = (rec is not None) if mode == "ungated" else (rec is not None and rec["verdict"] == "yes")
            if passed:
                exec_cnt += 1
                ok = gold == "yes"
                exec_ok += int(ok)
                pali_m.append(ok)
                qwen_m.append(ok)
            else:
                pali_m.append(pd_ok)
                qwen_m.append(qd_ok)
        bp = _paired_bootstrap_em(pali_m, pali_d)
        bq = _paired_bootstrap_em(qwen_m, qwen_d)
        prec = (100.0 * exec_ok / exec_cnt) if exec_cnt else 0.0
        pem = 100.0 * sum(pali_m) / len(items)
        qem = 100.0 * sum(qwen_m) / len(items)
        out_summary[mode] = {
            "exec": exec_cnt,
            "prec": round(prec, 2),
            "paligemma_em": round(pem, 2),
            "paligemma_delta_pp": round(bp["delta_em"] * 100.0, 2),
            "paligemma_ci": [round(bp["ci_low"] * 100.0, 2), round(bp["ci_high"] * 100.0, 2)],
            "paligemma_rr": [bp["repaired"], bp["regressed"]],
            "qwen25vl_em": round(qem, 2),
            "qwen25vl_delta_pp": round(bq["delta_em"] * 100.0, 2),
            "qwen25vl_ci": [round(bq["ci_low"] * 100.0, 2), round(bq["ci_high"] * 100.0, 2)],
            "qwen25vl_rr": [bq["repaired"], bq["regressed"]],
        }
        md.append(
            f"| {mode} | {exec_cnt}/180 ({prec:.1f}%) | "
            f"**{pem:.2f}%** ({bp['delta_em']*100:+.2f} pp [{bp['ci_low']*100:+.2f}, {bp['ci_high']*100:+.2f}], +{bp['repaired']}/-{bp['regressed']}) | "
            f"**{qem:.2f}%** ({bq['delta_em']*100:+.2f} pp [{bq['ci_low']*100:+.2f}, {bq['ci_high']*100:+.2f}], +{bq['repaired']}/-{bq['regressed']}) |"
        )

    (OUT_DIR / "pope_zoom_gate_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    report = "\n".join(md) + "\n"
    (OUT_DIR / "pope_zoom_gate_report.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()

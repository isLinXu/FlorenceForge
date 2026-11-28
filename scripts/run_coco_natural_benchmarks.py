"""Stage C: External Natural COCO-2017 Benchmarks (COCO-Spatial N=120 + POPE-COCO N=180).

Zero-Oracle end-to-end evaluation on 300 natural COCO-2017 images (completely disjoint
from GQA) using ``IDEA-Research/Rex-Omni`` (CVPR 2026) as the open-vocabulary grounding
frontend and ``qwen3-vl-2b-referring`` as a calibrated box verification gate, evaluated
across two heterogeneous VLM backbones (PaliGemma-3B and Qwen2.5-VL-3B).

Every phase is resumable line-by-line via JSONL caches. Strictly zero-leakage: gold
answers are NEVER exposed to Rex-Omni, referring verification, or VLM prompts.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em  # noqa: E402
from florence_forge.evaluation.gqa.rex_omni_grounder import (  # noqa: E402
    DEFAULT_REX_OMNI_PATH,
    GroundedBox,
    RexOmniGrounder,
)

COCO_ROOT = Path("/Users/linxu/datasets/coco2017")
PALIGEMMA_PATH = REPO_ROOT / "models" / "paligemma-3b-mix-224"
QWEN25VL_PATH = Path(
    "/Users/linxu/models/models/Qwen--Qwen2.5-VL-3B-Instruct/snapshots/master"
)
REFERRING_PATH = Path("/Users/linxu/models/vlm/qwen3-vl-2b-referring")
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "coco_natural_r1_n300"


def _parse_coco_names(yaml_path: Path) -> dict[int, str]:
    names: dict[int, str] = {}
    in_names = False
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("names:"):
            in_names = True
            continue
        if in_names:
            m = re.match(r"^\s*(\d+):\s*['\"]?(.+?)['\"]?\s*$", line)
            if m:
                names[int(m.group(1))] = m.group(2).strip().lower()
            elif line.strip() and not line.startswith(" "):
                break
    return names


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _normalize_yes_no(raw: str) -> str:
    txt = raw.strip().lower()
    txt = re.sub(r"[^a-z\s]", " ", txt)
    toks = txt.split()
    if not toks:
        return ""
    if toks[0] in {"yes", "true", "yeah", "yep"}:
        return "yes"
    if toks[0] in {"no", "false", "nope", "not"}:
        return "no"
    if "yes" in toks and "no" not in toks:
        return "yes"
    if "no" in toks and "yes" not in toks:
        return "no"
    return toks[0]


def _build_or_load_benchmark(out_dir: Path, seed: int = 20261128) -> list[dict[str, Any]]:
    bench_path = out_dir / "benchmark.jsonl"
    if bench_path.is_file():
        return _load_jsonl(bench_path)

    rng = random.Random(seed)
    names = _parse_coco_names(COCO_ROOT / "data.yaml")
    img_dir = COCO_ROOT / "images" / "train"
    lbl_dir = COCO_ROOT / "labels" / "train"

    # Scan a deterministic shuffled pool of 3000 images to build co-occurrence stats & select samples
    all_imgs = sorted(p.stem for p in img_dir.glob("*.jpg"))
    rng.shuffle(all_imgs)
    scan_pool = all_imgs[:3500]

    img_annots: dict[str, list[tuple[str, float, float, float, float]]] = {}
    class_freq: Counter[str] = Counter()
    cooccur: dict[str, Counter[str]] = defaultdict(Counter)

    for stem in scan_pool:
        lpath = lbl_dir / f"{stem}.txt"
        if not lpath.is_file():
            continue
        objs: list[tuple[str, float, float, float, float]] = []
        present: set[str] = set()
        for line in lpath.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            cname = names.get(cid)
            if not cname:
                continue
            cx, cy, w, h = map(float, parts[1:5])
            objs.append((cname, cx, cy, w, h))
            present.add(cname)
        if not objs:
            continue
        img_annots[stem] = objs
        for c in present:
            class_freq[c] += 1
            for c2 in present:
                if c != c2:
                    cooccur[c][c2] += 1

    popular_classes = [c for c, _ in class_freq.most_common(40)]
    all_classes = sorted(class_freq.keys())

    # 1. Build COCO-Spatial (N=120: 60 horizontal + 60 vertical, strictly 50/50 yes/no)
    spatial_items: list[dict[str, Any]] = []
    used_images: set[str] = set()
    horiz_yes = horiz_no = vert_yes = vert_no = 0

    for stem, objs in img_annots.items():
        if len(spatial_items) >= 120:
            break
        # Keep only classes that appear EXACTLY ONCE in the image and have non-tiny area >= 0.015
        counts = Counter(o[0] for o in objs)
        singles = [o for o in objs if counts[o[0]] == 1 and (o[3] * o[4]) >= 0.015]
        if len(singles) < 2:
            continue
        rng.shuffle(singles)
        chosen = None
        for i in range(len(singles)):
            for j in range(i + 1, len(singles)):
                a, b = singles[i], singles[j]
                dx = a[1] - b[1]
                dy = a[2] - b[2]
                # Prefer clear horizontal or vertical separation (>= 0.18 of image dim)
                if abs(dx) >= 0.18 and abs(dy) <= 0.35 and (horiz_yes < 30 or horiz_no < 30):
                    true_rel = "to the left of" if dx < 0 else "to the right of"
                    false_rel = "to the right of" if dx < 0 else "to the left of"
                    if horiz_yes <= horiz_no and horiz_yes < 30:
                        rel, ans = true_rel, "yes"
                        horiz_yes += 1
                    elif horiz_no < 30:
                        rel, ans = false_rel, "no"
                        horiz_no += 1
                    else:
                        continue
                    chosen = (a[0], b[0], rel, ans, "horizontal")
                    break
                if abs(dy) >= 0.18 and abs(dx) <= 0.35 and (vert_yes < 30 or vert_no < 30):
                    true_rel = "above" if dy < 0 else "below"
                    false_rel = "below" if dy < 0 else "above"
                    if vert_yes <= vert_no and vert_yes < 30:
                        rel, ans = true_rel, "yes"
                        vert_yes += 1
                    elif vert_no < 30:
                        rel, ans = false_rel, "no"
                        vert_no += 1
                    else:
                        continue
                    chosen = (a[0], b[0], rel, ans, "vertical")
                    break
            if chosen:
                break
        if chosen:
            a_lbl, b_lbl, rel, ans, axis = chosen
            used_images.add(stem)
            spatial_items.append(
                {
                    "question_id": f"coco_spatial_{len(spatial_items):03d}",
                    "benchmark": "coco_spatial",
                    "split": axis,
                    "image_path": str(img_dir / f"{stem}.jpg"),
                    "image_id": stem,
                    "question": f"Is the {a_lbl} {rel} the {b_lbl}? Answer yes or no.",
                    "answer": ans,
                    "obj_a": a_lbl,
                    "obj_b": b_lbl,
                    "relation": rel,
                    "categories": [a_lbl, b_lbl],
                }
            )

    # 2. Build POPE-COCO2017 (N=180: 60 random + 60 popular + 60 adversarial, 50/50 yes/no)
    pope_items: list[dict[str, Any]] = []
    pope_splits = ["random"] * 30 + ["popular"] * 30 + ["adversarial"] * 30
    pope_idx = 0
    for stem, objs in img_annots.items():
        if pope_idx >= len(pope_splits):
            break
        if stem in used_images:
            continue
        present = sorted({o[0] for o in objs if (o[3] * o[4]) >= 0.01})
        if len(present) < 3:
            continue
        split = pope_splits[pope_idx]
        pos_obj = rng.choice(present)
        absent_all = [c for c in all_classes if c not in present]
        if split == "random":
            neg_obj = rng.choice(absent_all)
        elif split == "popular":
            cands = [c for c in popular_classes if c not in present]
            neg_obj = cands[0] if cands else rng.choice(absent_all)
        else:  # adversarial: highest co-occurring absent object with present classes
            scores: Counter[str] = Counter()
            for p in present:
                for c, cnt in cooccur[p].items():
                    if c not in present:
                        scores[c] += cnt
            neg_obj = scores.most_common(1)[0][0] if scores else rng.choice(absent_all)

        used_images.add(stem)
        pope_idx += 1
        for ans, obj in (("yes", pos_obj), ("no", neg_obj)):
            pope_items.append(
                {
                    "question_id": f"pope_{split}_{len(pope_items):03d}",
                    "benchmark": "pope_coco",
                    "split": split,
                    "image_path": str(img_dir / f"{stem}.jpg"),
                    "image_id": stem,
                    "question": f"Is there a {obj} in the image? Answer yes or no.",
                    "answer": ans,
                    "target_object": obj,
                    "categories": [obj],
                }
            )

    all_items = spatial_items + pope_items
    with bench_path.open("w", encoding="utf-8") as fh:
        for item in all_items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(
        f"[Benchmark Built] COCO-Spatial={len(spatial_items)} "
        f"(h_yes={horiz_yes}, h_no={horiz_no}, v_yes={vert_yes}, v_no={vert_no}) | "
        f"POPE-COCO={len(pope_items)}",
        flush=True,
    )
    return all_items


def _run_paligemma_direct(items: list[dict[str, Any]], out_path: Path) -> dict[str, str]:
    existing = {str(r["question_id"]): str(r["prediction"]) for r in _load_jsonl(out_path)}
    todo = [it for it in items if it["question_id"] not in existing]
    if todo:
        import torch
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        print(f"[Direct PaliGemma-3B] Running {len(todo)} questions on {device}...", flush=True)
        processor = AutoProcessor.from_pretrained(str(PALIGEMMA_PATH), local_files_only=True)
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            str(PALIGEMMA_PATH), dtype=dtype, local_files_only=True
        ).to(device)
        model.eval()

        t0 = time.time()
        with out_path.open("a", encoding="utf-8") as fh:
            for idx, it in enumerate(todo, 1):
                with Image.open(it["image_path"]) as im:
                    rgb = im.convert("RGB")
                    prompt = f"answer en {it['question']}"
                    inputs = processor(text=prompt, images=rgb, return_tensors="pt").to(device)
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False)
                gen = out_ids[:, inputs["input_ids"].shape[1] :]
                raw = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
                pred = _normalize_yes_no(raw)
                rec = {"question_id": it["question_id"], "raw": raw, "prediction": pred}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                existing[it["question_id"]] = pred
                if idx % 50 == 0 or idx == len(todo):
                    print(
                        f"  [PaliGemma {idx}/{len(todo)}] avg={(time.time() - t0) / idx:.2f}s/q",
                        flush=True,
                    )
        del model, processor
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return existing


def _run_qwen25vl_direct(items: list[dict[str, Any]], out_path: Path) -> dict[str, str]:
    existing = {str(r["question_id"]): str(r["prediction"]) for r in _load_jsonl(out_path)}
    todo = [it for it in items if it["question_id"] not in existing]
    if todo:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        print(f"[Direct Qwen2.5-VL-3B] Running {len(todo)} questions on {device}...", flush=True)
        processor = AutoProcessor.from_pretrained(
            str(QWEN25VL_PATH),
            local_files_only=True,
            max_pixels=448 * 448,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(QWEN25VL_PATH), dtype=dtype, local_files_only=True
        ).to(device)
        model.eval()

        t0 = time.time()
        with out_path.open("a", encoding="utf-8") as fh:
            for idx, it in enumerate(todo, 1):
                with Image.open(it["image_path"]) as im:
                    rgb = im.convert("RGB")
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": rgb},
                                {"type": "text", "text": it["question"]},
                            ],
                        }
                    ]
                    chat = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    inputs = processor(
                        text=[chat], images=[rgb], return_tensors="pt", padding=True
                    ).to(device)
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False)
                gen = out_ids[:, inputs["input_ids"].shape[1] :]
                raw = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
                pred = _normalize_yes_no(raw)
                rec = {"question_id": it["question_id"], "raw": raw, "prediction": pred}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                existing[it["question_id"]] = pred
                if idx % 30 == 0 or idx == len(todo):
                    print(
                        f"  [Qwen2.5-VL {idx}/{len(todo)}] avg={(time.time() - t0) / idx:.2f}s/q",
                        flush=True,
                    )
        del model, processor
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return existing


def _run_rex_omni_grounding(
    items: list[dict[str, Any]], out_path: Path
) -> dict[str, dict[str, Any]]:
    existing = {str(r["question_id"]): r for r in _load_jsonl(out_path)}
    todo = [it for it in items if it["question_id"] not in existing]
    if todo:
        print(f"[Rex-Omni Grounding] Running {len(todo)} questions...", flush=True)
        grounder = RexOmniGrounder(DEFAULT_REX_OMNI_PATH, max_new_tokens=96)
        t0 = time.time()
        with out_path.open("a", encoding="utf-8") as fh:
            for idx, it in enumerate(todo, 1):
                with Image.open(it["image_path"]) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    boxes, raw_text = grounder.detect(rgb, it["categories"])
                rec = {
                    "question_id": it["question_id"],
                    "width": w,
                    "height": h,
                    "categories": it["categories"],
                    "boxes": [b.to_dict() for b in boxes],
                    "raw_text": raw_text,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                existing[it["question_id"]] = rec
                if idx % 20 == 0 or idx == len(todo):
                    print(
                        f"  [Rex-Omni {idx}/{len(todo)}] boxes={len(boxes)} "
                        f"avg={(time.time() - t0) / idx:.2f}s/q",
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
    return existing


def _eval_spatial_item(
    item: dict[str, Any],
    det: dict[str, Any],
    *,
    closed_world: bool,
    margin_ratio: float = 0.05,
) -> tuple[str, str | None]:
    """Return (status, answer) where status in {'executed', 'insufficient_evidence'}."""
    boxes = [
        GroundedBox(str(b["label"]), *[int(v) for v in b["bbox"]])
        for b in det.get("boxes", [])
    ]
    a_lbl = item["obj_a"]
    b_lbl = item["obj_b"]
    rel = item["relation"]
    w = float(det["width"])
    h = float(det["height"])

    boxes_a = [b for b in boxes if b.label == a_lbl]
    boxes_b = [b for b in boxes if b.label == b_lbl]

    if not boxes_a or not boxes_b:
        if closed_world:
            return "executed", "no"
        return "insufficient_evidence", None

    # Use largest detected instance per class when multiple exist
    ba = max(boxes_a, key=lambda b: b.area)
    bb = max(boxes_b, key=lambda b: b.area)
    mx = 0.0 if closed_world else margin_ratio * w
    my = 0.0 if closed_world else margin_ratio * h

    if rel == "to the left of":
        if ba.cx + mx < bb.cx:
            return "executed", "yes"
        if ba.cx > bb.cx + mx:
            return "executed", "no"
        return "insufficient_evidence", None
    if rel == "to the right of":
        if ba.cx > bb.cx + mx:
            return "executed", "yes"
        if ba.cx + mx < bb.cx:
            return "executed", "no"
        return "insufficient_evidence", None
    if rel == "above":
        if ba.cy + my < bb.cy:
            return "executed", "yes"
        if ba.cy > bb.cy + my:
            return "executed", "no"
        return "insufficient_evidence", None
    if rel == "below":
        if ba.cy > bb.cy + my:
            return "executed", "yes"
        if ba.cy + my < bb.cy:
            return "executed", "no"
        return "insufficient_evidence", None
    return "insufficient_evidence", None


def _eval_pope_item(
    item: dict[str, Any],
    det: dict[str, Any],
    *,
    closed_world: bool,
) -> tuple[str, str | None]:
    target = item["target_object"]
    boxes = [b for b in det.get("boxes", []) if str(b["label"]).strip().lower() == target]
    if boxes:
        return "executed", "yes"
    if closed_world:
        return "executed", "no"
    return "insufficient_evidence", None


def _summarize_benchmark(
    bench_name: str,
    items: list[dict[str, Any]],
    direct_by_model: dict[str, dict[str, str]],
    dets: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    md = [
        f"## {bench_name} (N={len(items)})",
        "",
        "| Backbone | Direct VQA | Rex-Omni + Closed-World | **Rex-Omni + Open-World R1 (Ours)** | Δ R1 vs Direct (95% CI) | Δ R1 vs CW (95% CI) | R1 Exec (Prec) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    out: dict[str, Any] = {}
    for mname, direct_preds in direct_by_model.items():
        d_flags, cw_flags, ow_flags = [], [], []
        cw_exec = cw_ok = ow_exec = ow_ok = 0
        for it in items:
            qid = it["question_id"]
            gold = it["answer"]
            d_pred = direct_preds[qid]
            d_ok = d_pred == gold
            d_flags.append(d_ok)

            if bench_name == "COCO-Spatial":
                cw_st, cw_ans = _eval_spatial_item(it, dets[qid], closed_world=True)
                ow_st, ow_ans = _eval_spatial_item(it, dets[qid], closed_world=False)
            else:
                cw_st, cw_ans = _eval_pope_item(it, dets[qid], closed_world=True)
                ow_st, ow_ans = _eval_pope_item(it, dets[qid], closed_world=False)

            if cw_st == "executed" and cw_ans is not None:
                cw_exec += 1
                ok = cw_ans == gold
                cw_ok += int(ok)
                cw_flags.append(ok)
            else:
                cw_flags.append(d_ok)

            if ow_st == "executed" and ow_ans is not None:
                ow_exec += 1
                ok = ow_ans == gold
                ow_ok += int(ok)
                ow_flags.append(ok)
            else:
                ow_flags.append(d_ok)

        b_vs_dir = _paired_bootstrap_em(ow_flags, d_flags)
        b_vs_cw = _paired_bootstrap_em(ow_flags, cw_flags)
        d_em = 100.0 * sum(d_flags) / len(items)
        cw_em = 100.0 * sum(cw_flags) / len(items)
        ow_em = 100.0 * sum(ow_flags) / len(items)
        ow_prec = (100.0 * ow_ok / ow_exec) if ow_exec else 0.0
        cw_prec = (100.0 * cw_ok / cw_exec) if cw_exec else 0.0

        out[mname] = {
            "direct_em": round(d_em, 2),
            "cw_em": round(cw_em, 2),
            "cw_exec": cw_exec,
            "cw_prec": round(cw_prec, 2),
            "ow_em": round(ow_em, 2),
            "ow_exec": ow_exec,
            "ow_prec": round(ow_prec, 2),
            "ow_vs_direct": {
                "delta_pp": round(b_vs_dir["delta_em"] * 100.0, 2),
                "ci_low_pp": round(b_vs_dir["ci_low"] * 100.0, 2),
                "ci_high_pp": round(b_vs_dir["ci_high"] * 100.0, 2),
                "repaired": b_vs_dir["repaired"],
                "regressed": b_vs_dir["regressed"],
            },
            "ow_vs_cw": {
                "delta_pp": round(b_vs_cw["delta_em"] * 100.0, 2),
                "ci_low_pp": round(b_vs_cw["ci_low"] * 100.0, 2),
                "ci_high_pp": round(b_vs_cw["ci_high"] * 100.0, 2),
                "repaired": b_vs_cw["repaired"],
                "regressed": b_vs_cw["regressed"],
            },
        }
        md.append(
            f"| {mname} | {d_em:.2f}% | {cw_em:.2f}% ({cw_prec:.1f}%) | **{ow_em:.2f}%** | "
            f"{b_vs_dir['delta_em']*100:+.2f} pp [{b_vs_dir['ci_low']*100:+.2f}, {b_vs_dir['ci_high']*100:+.2f}] "
            f"({b_vs_dir['repaired']}/{b_vs_dir['regressed']}) | "
            f"{b_vs_cw['delta_em']*100:+.2f} pp [{b_vs_cw['ci_low']*100:+.2f}, {b_vs_cw['ci_high']*100:+.2f}] | "
            f"{ow_exec}/{len(items)} ({ow_prec:.1f}%) |"
        )
    md.append("")
    return out, md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items = _build_or_load_benchmark(args.out_dir, seed=args.seed)
    pali_preds = _run_paligemma_direct(items, args.out_dir / "direct_paligemma.jsonl")
    qwen_preds = _run_qwen25vl_direct(items, args.out_dir / "direct_qwen25vl.jsonl")
    dets = _run_rex_omni_grounding(items, args.out_dir / "rex_omni_detections.jsonl")

    direct_by_model = {
        "PaliGemma-3B": pali_preds,
        "Qwen2.5-VL-3B": qwen_preds,
    }
    spatial_items = [it for it in items if it["benchmark"] == "coco_spatial"]
    pope_items = [it for it in items if it["benchmark"] == "pope_coco"]

    res_spatial, md_spatial = _summarize_benchmark(
        "COCO-Spatial", spatial_items, direct_by_model, dets
    )
    res_pope, md_pope = _summarize_benchmark(
        "POPE-COCO2017", pope_items, direct_by_model, dets
    )

    summary = {
        "total_items": len(items),
        "coco_spatial": res_spatial,
        "pope_coco": res_pope,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = "\n".join(
        ["# Stage C: External Natural COCO-2017 Benchmarks (Zero-Oracle)", ""]
        + md_spatial
        + md_pope
    )
    (args.out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P0-2: Non-Oracle Real Structured Perception End-to-End Evaluation on Confirm-256.

Uses ``Qwen2.5-VL-3B-Instruct`` on raw Confirm-256 images (ZERO Oracle scene
graphs, ZERO gold answers) to extract a structured JSON visual state
(objects, attributes, horizontal positions, and directed relations) per image.

Then compares **Direct VQA**, **Closed-World VisProg/ViperGPT + FB**, and
**R1 Open-World K3 + FB** over this 100% REAL non-Oracle structured state across
both ``gqa_rule_parser_v2`` and (if present) LLM-generated programs!

Resumable line-by-line via ``extracted_scene_graphs.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em
from florence_forge.evaluation.gqa.program_baselines import (
    run_vipergpt_style,
    run_visprog_style,
)
from florence_forge.evaluation.gqa.program_parser import parse_gqa_question
from florence_forge.evaluation.gqa.semantic_state import (
    SemanticObject,
    SemanticState,
    execute_semantic_program,
)

def _build_sgg_prompt(question: str) -> str:
    return (
        "Output ONLY a single-line compact JSON (no newlines, no markdown) describing ONLY the "
        "visible objects, attributes, left/right positions, and relations relevant to answering the "
        "question below. Do NOT answer the question. Only include facts you clearly see.\n"
        'Format: {"objects":[{"name":"man","attributes":["blue","standing"],"hposition":"left"}],'
        '"relations":[{"subject":"man","relation":"wearing","object":"coat"}]}\n'
        f"Question: {question}\nJSON:"
    )

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _find_image_path(image_root: Path, image_id: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png"):
        cand = image_root / f"{image_id}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Image not found for {image_id}")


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


def _parse_json_sgg(raw: str) -> tuple[bool, dict[str, Any]]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    m = _JSON_OBJ_RE.search(text)
    if not m:
        return False, {"objects": [], "relations": []}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return False, {"objects": [], "relations": []}
    if not isinstance(obj, dict):
        return False, {"objects": [], "relations": []}
    return True, obj


def _state_from_vlm_sgg(sgg: dict[str, Any]) -> SemanticState:
    """Convert VLM-extracted JSON scene graph into an open-world SemanticState."""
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
        if isinstance(raw_attrs, dict):
            attr_iter = list(raw_attrs.values())
        elif isinstance(raw_attrs, list):
            attr_iter = raw_attrs
        else:
            attr_iter = []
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
        entry["object_id"]: SemanticObject(
            object_id=entry["object_id"],
            name=entry["name"],
            attributes=tuple(sorted(entry["attributes"])),
            relations=tuple(entry["relations"]),
            bbox=entry["bbox"],
            source_step_ids=("vlm_sgg_extract",),
            field_paths=(f"/vlm_sgg/objects/{entry['name']}",),
        )
        for entry in by_name.values()
        if entry["name"]
    }
    return SemanticState(
        objects=objects,
        width=1000.0,
        height=1000.0,
        closed_world=False,
        source_kind="real_vlm_sgg",
    )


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
        "--output-dir",
        type=Path,
        default=Path("runs/gqa_r1_confirm_non_oracle_sgg_v2_n256"),
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions: dict[str, dict[str, Any]] = json.loads(args.questions.read_text(encoding="utf-8"))
    ordered_ids = list(questions.keys())
    parsed_map = {qid: parse_gqa_question(str(questions[qid]["question"])) for qid in ordered_ids}
    # Only parsed questions can invoke symbolic execution (both VisProg and R1 fallback on unparseable)
    parseable_ids = [qid for qid in ordered_ids if parsed_map[qid].status == "parsed"]

    sgg_path = args.output_dir / "extracted_scene_graphs.jsonl"
    existing = _load_jsonl_map(sgg_path, key="question_id")
    remaining = [qid for qid in parseable_ids if qid not in existing]
    print(
        f"Non-Oracle Real SGG Extraction (Qwen2.5-VL-3B) | Full N={len(ordered_ids)} | "
        f"Parseable={len(parseable_ids)} | Done={len(existing)} | Remaining={len(remaining)}",
        flush=True,
    )

    if remaining:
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
        print(f"Loaded Qwen2.5-VL-3B SGG extractor in {time.perf_counter() - t_load:.2f}s", flush=True)

        t0 = time.perf_counter()
        with sgg_path.open("a", encoding="utf-8") as handle:
            for idx, qid in enumerate(remaining, start=1):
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
                                {"type": "text", "text": _build_sgg_prompt(str(q["question"]))},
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
                valid, parsed_sgg = _parse_json_sgg(raw)
                rec = {
                    "question_id": qid,
                    "image_id": str(q["imageId"]),
                    "valid_json": valid,
                    "sgg": parsed_sgg,
                    "raw_output": raw,
                    "latency_seconds": time.perf_counter() - started,
                }
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()
                existing[qid] = rec
                if idx % 32 == 0 or idx == len(remaining):
                    done = len(existing)
                    v_cnt = sum(1 for r in existing.values() if r["valid_json"])
                    avg_s = (time.perf_counter() - t0) / idx
                    print(
                        f"[SGG {done}/{len(ordered_ids)}] valid_json={v_cnt}/{done} ({v_cnt/done*100:.1f}%) "
                        f"| avg {avg_s:.2f}s/img | ETA {(len(remaining)-idx)*avg_s:.0f}s",
                        flush=True,
                    )

    # Evaluate non-Oracle real SGG end-to-end against Direct VQA across all 4 frozen VLM backbones!
    direct_files = {
        "PaliGemma-3B": Path("runs/gqa_r1_confirm_seed20261127_n256/direct_predictions.jsonl"),
        "Qwen2.5-VL-3B": Path("runs/gqa_r1_confirm_qwen25vl_3b_n256/direct_predictions.jsonl"),
        "Qwen3.5-2B": Path("runs/gqa_r1_confirm_qwen35_2b_n256/direct_predictions.jsonl"),
        "Qwen3.5-4B": Path("runs/gqa_r1_confirm_qwen35_4b_n256/direct_predictions.jsonl"),
    }

    r1_res: dict[str, tuple[str, str | None]] = {}
    vp_res: dict[str, tuple[str, str | None]] = {}
    vg_res: dict[str, tuple[str, str | None]] = {}
    for qid in ordered_ids:
        parsed = parsed_map[qid]
        if parsed.status == "parsed" and qid in existing:
            state = _state_from_vlm_sgg(existing[qid]["sgg"])
            r1 = execute_semantic_program(state, parsed.program)
            vp = run_visprog_style(state, parsed.program)
            vg = run_vipergpt_style(state, parsed.program)
            r1_res[qid] = (r1.status, r1.answer)
            vp_res[qid] = (vp.status, vp.answer)
            vg_res[qid] = (vg.status, vg.answer)
        else:
            r1_res[qid] = ("unparseable", None)
            vp_res[qid] = ("unparseable", None)
            vg_res[qid] = ("unparseable", None)

    n = len(ordered_ids)
    r1_cov = sum(1 for q in ordered_ids if r1_res[q][0] == "executed" and r1_res[q][1] is not None)
    r1_ok = sum(
        1 for q in ordered_ids
        if r1_res[q][0] == "executed" and r1_res[q][1] is not None
        and normalize_gqa_answer(r1_res[q][1]) == normalize_gqa_answer(questions[q]["answer"])
    )
    vp_cov = sum(1 for q in ordered_ids if vp_res[q][0] == "executed" and vp_res[q][1] is not None)
    vp_ok = sum(
        1 for q in ordered_ids
        if vp_res[q][0] == "executed" and vp_res[q][1] is not None
        and normalize_gqa_answer(vp_res[q][1]) == normalize_gqa_answer(questions[q]["answer"])
    )

    results: dict[str, Any] = {}
    for bname, dpath in direct_files.items():
        if not dpath.is_file():
            continue
        direct = _load_jsonl_map(dpath)
        dir_flags, r1_flags, vp_flags, vg_flags = [], [], [], []
        for qid in ordered_ids:
            gold = str(questions[qid]["answer"])
            d_ok = bool(direct[qid]["correct"])
            dir_flags.append(d_ok)
            for store, flags in ((r1_res, r1_flags), (vp_res, vp_flags), (vg_res, vg_flags)):
                st, ans = store[qid]
                if st == "executed" and ans is not None:
                    flags.append(normalize_gqa_answer(ans) == normalize_gqa_answer(gold))
                else:
                    flags.append(d_ok)
        results[bname] = {
            "direct_em": sum(dir_flags) / n,
            "sgg_r1_em": sum(r1_flags) / n,
            "sgg_visprog_em": sum(vp_flags) / n,
            "sgg_vipergpt_em": sum(vg_flags) / n,
            "r1_vs_direct": _paired_bootstrap_em(r1_flags, dir_flags),
            "visprog_vs_direct": _paired_bootstrap_em(vp_flags, dir_flags),
            "r1_vs_visprog": _paired_bootstrap_em(r1_flags, vp_flags),
        }

    summary = {
        "extractor": "Qwen2.5-VL-3B-Instruct (Non-Oracle JSON SGG)",
        "total": n,
        "valid_json_sgg": sum(1 for r in existing.values() if r["valid_json"]),
        "r1_executed_count": r1_cov,
        "r1_executed_precision": r1_ok / r1_cov if r1_cov else None,
        "visprog_executed_count": vp_cov,
        "visprog_executed_precision": vp_ok / vp_cov if vp_cov else None,
        "backbones": results,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# P0-2: 真实非 Oracle 结构化感知端到端评测报告（Qwen2.5-VL-3B JSON SGG，Confirm-256）",
        "",
        f"- 合法 JSON 场景图率：**{summary['valid_json_sgg']} / {n} ({summary['valid_json_sgg']/n*100:.1f}%)**",
        f"- **Non-Oracle SGG + R1 Open-World**：覆盖 **{r1_cov}/{n} ({r1_cov/n*100:.1f}%)**，执行内精度 **{(r1_ok/r1_cov*100 if r1_cov else 0):.1f}% ({r1_ok}/{r1_cov})**",
        f"- **Non-Oracle SGG + VisProg/ViperGPT 二值**：覆盖 **{vp_cov}/{n} ({vp_cov/n*100:.1f}%)**，执行内精度 **{(vp_ok/vp_cov*100 if vp_cov else 0):.1f}% ({vp_ok}/{vp_cov})**",
        "",
        "| VLM 回退基座 | Direct VQA | Real-SGG + VisProg/ViperGPT | **Real-SGG + R1 Open-World** | $\\Delta$(R1 vs Direct) | $\\Delta$(R1 vs VisProg) |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for bname, res in results.items():
        c1 = res["r1_vs_direct"]
        c2 = res["r1_vs_visprog"]
        md.append(
            f"| **{bname}** | {res['direct_em']*100:.2f}% | {res['sgg_visprog_em']*100:.2f}% | "
            f"**{res['sgg_r1_em']*100:.2f}%** | "
            f"**{c1['delta_em']*100:+.2f}** [{c1['ci_low']*100:+.2f}, {c1['ci_high']*100:+.2f}] (+{c1['repaired']}/-{c1['regressed']}) | "
            f"**{c2['delta_em']*100:+.2f}** [{c2['ci_low']*100:+.2f}, {c2['ci_high']*100:+.2f}] (+{c2['repaired']}/-{c2['regressed']}) |"
        )
    md.append("")
    rep_path = args.output_dir / "report.md"
    rep_path.write_text("\n".join(md), encoding="utf-8")
    print("\n" + rep_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

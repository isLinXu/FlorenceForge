#!/usr/bin/env python3
"""Run Direct VQA baseline (no tool/Oracle evidence) on the frozen confirm-256 split
and compute paired bootstrap comparisons against E9-B, E9-D, VisProg+FB, ViperGPT+FB,
and E9-E+FB.

Resumable line-by-line via ``direct_predictions.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image

from florence_forge.core.config import ModelConfig
from florence_forge.core.model import Florence2MultiTaskModel
from florence_forge.evaluation.agentic_gqa_benchmark import (
    ModelTaskAdapter,
    default_gqa_vqa_predict,
)
from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em


def _find_image_path(image_root: Path, image_id: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png"):
        cand = image_root / f"{image_id}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Image not found for image_id={image_id} under {image_root}")


def _load_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rec = json.loads(line)
            out[str(rec["question_id"])] = rec
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/paligemma-3b-mix-224"))
    parser.add_argument("--backend-name", default="paligemma")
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
        "--hybrid-dir",
        type=Path,
        default=Path("runs/gqa_r1_confirm_seed20261127_n256"),
        help="Directory containing e9b_predictions.jsonl and summary.json",
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    args = parser.parse_args()

    questions: dict[str, dict[str, Any]] = json.loads(args.questions.read_text(encoding="utf-8"))
    ordered_ids = list(questions.keys())

    direct_path = args.hybrid_dir / "direct_predictions.jsonl"
    existing = _load_existing(direct_path)
    remaining = [qid for qid in ordered_ids if qid not in existing]
    print(
        f"Confirm questions: {len(ordered_ids)} | Completed Direct: {len(existing)} | Remaining: {len(remaining)}",
        flush=True,
    )

    if remaining:
        model = Florence2MultiTaskModel(
            ModelConfig(
                model_name=str(args.model.expanduser().resolve()),
                backend_name=args.backend_name,
                device=args.device,
                use_lora=False,
            )
        )
        model.load()
        backend = ModelTaskAdapter(model)

        t0 = time.perf_counter()
        with direct_path.open("a", encoding="utf-8") as handle:
            for idx, qid in enumerate(remaining, start=1):
                q = questions[qid]
                img_path = _find_image_path(args.image_root, str(q["imageId"]))
                started = time.perf_counter()
                error = None
                prediction = ""
                try:
                    with Image.open(img_path) as opened:
                        image = opened.convert("RGB")
                        prediction = default_gqa_vqa_predict(
                            backend,
                            image,
                            str(q["question"]),
                            None,  # Strictly Direct VQA: NO tool / Oracle context
                            max_new_tokens=args.max_new_tokens,
                            num_beams=args.num_beams,
                            answer_interface="question_type",
                            question_metadata=q,
                        )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                elapsed = time.perf_counter() - started
                gold = str(q["answer"])
                rec = {
                    "question_id": qid,
                    "image_id": str(q["imageId"]),
                    "question": str(q["question"]),
                    "gold": gold,
                    "prediction": prediction,
                    "normalized_gold": normalize_gqa_answer(gold),
                    "normalized_prediction": normalize_gqa_answer(prediction),
                    "correct": (normalize_gqa_answer(prediction) == normalize_gqa_answer(gold)) and not error,
                    "error": error,
                    "latency_seconds": elapsed,
                }
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()
                existing[qid] = rec
                if idx % 32 == 0 or idx == len(remaining):
                    done = len(existing)
                    avg_s = (time.perf_counter() - t0) / idx
                    corr = sum(1 for r in existing.values() if r["correct"])
                    print(
                        f"[{done}/{len(ordered_ids)}] Direct EM={corr/done*100:.2f}% "
                        f"| avg {avg_s:.2f}s/q | ETA {(len(remaining)-idx)*avg_s:.0f}s",
                        flush=True,
                    )

    # Recompute E9-B, E9-D, VisProg+FB, ViperGPT+FB, E9-E+FB vs Direct on the exact same 256 IDs
    e9b_by_id = _load_existing(args.hybrid_dir / "e9b_predictions.jsonl")
    if len(e9b_by_id) != len(ordered_ids):
        raise RuntimeError(f"Expected {len(ordered_ids)} E9-B predictions, found {len(e9b_by_id)}")

    import pandas as pd

    from florence_forge.evaluation.gqa.oracle_evidence import build_oracle_evidence
    from florence_forge.evaluation.gqa.program_baselines import run_vipergpt_style, run_visprog_style
    from florence_forge.evaluation.gqa.program_parser import parse_gqa_question
    from florence_forge.evaluation.gqa.semantic_state import (
        execute_semantic_program,
        state_from_oracle_evidence,
    )

    df = pd.read_parquet("data/gqa/mirrors/alexwww94_gqa/val_all_scene_graphs.parquet")
    df["imageId"] = df["imageId"].astype(str)
    sgs = {
        str(row["imageId"]): {
            "width": int(row["width"]) if str(row["width"]).isdigit() else None,
            "height": int(row["height"]) if str(row["height"]).isdigit() else None,
            "objects": json.loads(row["objects"]) if isinstance(row["objects"], str) else row["objects"],
        }
        for row in df[df["imageId"].isin({str(q["imageId"]) for q in questions.values()})].to_dict(orient="records")
    }

    direct_flags: list[bool] = []
    e9b_flags: list[bool] = []
    e9d_flags: list[bool] = []
    vp_flags: list[bool] = []
    vg_flags: list[bool] = []
    e9e_flags: list[bool] = []

    for qid in ordered_ids:
        q = questions[qid]
        gold = str(q["answer"])
        dir_ok = bool(existing[qid]["correct"])
        b_ok = bool(e9b_by_id[qid]["correct"])
        direct_flags.append(dir_ok)
        e9b_flags.append(b_ok)

        ev = build_oracle_evidence(qid, q, sgs)
        sg = sgs[str(q["imageId"])]
        state = state_from_oracle_evidence(
            ev, closed_world=False, image_width=sg.get("width"), image_height=sg.get("height")
        )
        parsed = parse_gqa_question(str(q["question"]))
        if parsed.status == "parsed":
            r1 = execute_semantic_program(state, parsed.program)
            vp = run_visprog_style(state, parsed.program)
            vg = run_vipergpt_style(state, parsed.program)
        else:
            r1 = vp = vg = None

        e9d_flags.append(
            normalize_gqa_answer(r1.answer) == normalize_gqa_answer(gold)
            if (r1 is not None and r1.status == "executed" and r1.answer is not None)
            else b_ok
        )
        vp_flags.append(
            normalize_gqa_answer(vp.answer) == normalize_gqa_answer(gold)
            if (vp is not None and vp.status == "executed" and vp.answer is not None)
            else b_ok
        )
        vg_flags.append(
            normalize_gqa_answer(vg.answer) == normalize_gqa_answer(gold)
            if (vg is not None and vg.status == "executed" and vg.answer is not None)
            else b_ok
        )
        oracle_prog = list(q.get("semantic") or [])
        er = execute_semantic_program(state, oracle_prog) if oracle_prog else None
        e9e_flags.append(
            normalize_gqa_answer(er.answer) == normalize_gqa_answer(gold)
            if (er is not None and er.status == "executed" and er.answer is not None)
            else b_ok
        )

    comparisons = {
        "E9-B_vs_Direct": _paired_bootstrap_em(e9b_flags, direct_flags),
        "E9-D_vs_Direct": _paired_bootstrap_em(e9d_flags, direct_flags),
        "VisProg+FB_vs_Direct": _paired_bootstrap_em(vp_flags, direct_flags),
        "ViperGPT+FB_vs_Direct": _paired_bootstrap_em(vg_flags, direct_flags),
        "E9-E+FB_vs_Direct": _paired_bootstrap_em(e9e_flags, direct_flags),
    }

    n = len(ordered_ids)
    direct_corr = sum(direct_flags)
    payload = {
        "total": n,
        "direct_correct": direct_corr,
        "direct_em": direct_corr / n,
        "comparisons_vs_direct": comparisons,
    }
    (args.hybrid_dir / "direct_vs_hybrid_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# 独立确认集（N=256）Direct VQA 基线对照报告",
        "",
        f"- **Direct VQA（无工具 / 无证据直答）**：**{direct_corr} / {n} ({direct_corr/n*100:.2f}%)**",
        "",
        "| 比较项（vs Direct VQA） | 候选 EM | Direct EM | ΔEM (pp) | 95% CI (pp) | 修复数 | 回归数 |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for name, c in comparisons.items():
        md.append(
            f"| `{name}` | {c['candidate_em']*100:.2f}% | {c['baseline_em']*100:.2f}% | "
            f"**{c['delta_em']*100:+.2f}** | [{c['ci_low']*100:+.2f}, {c['ci_high']*100:+.2f}] | "
            f"{c['repaired']} | {c['regressed']} |"
        )
    md.append("")
    out_md = args.hybrid_dir / "direct_vs_hybrid_report.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + out_md.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

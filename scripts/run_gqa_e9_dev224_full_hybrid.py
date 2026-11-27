#!/usr/bin/env python3
"""Run full 224-question unseen dev hybrid benchmark:
E9-B (real PaliGemma Oracle-prompted VQA) vs E9-D (R1 Open-World + VLM fallback)
vs VisProg-style + VLM fallback vs ViperGPT-style + VLM fallback.

Resumable line-by-line: completed E9-B predictions are appended to
``e9b_predictions.jsonl`` with immediate flush so interrupted runs resume cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from florence_forge.core.config import ModelConfig
from florence_forge.core.model import Florence2MultiTaskModel
from florence_forge.evaluation.agentic_gqa_benchmark import (
    ModelTaskAdapter,
    default_gqa_vqa_predict,
)
from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em
from florence_forge.evaluation.gqa.oracle_evidence import build_oracle_evidence
from florence_forge.evaluation.gqa.program_baselines import (
    run_vipergpt_style,
    run_visprog_style,
)
from florence_forge.evaluation.gqa.program_parser import PARSER_VERSION, parse_gqa_question
from florence_forge.evaluation.gqa.semantic_state import (
    execute_semantic_program,
    state_from_oracle_evidence,
)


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
            "location": None if str(row.get("location")) in {"None", "nan", ""} else row.get("location"),
            "weather": None if str(row.get("weather")) in {"None", "nan", ""} else row.get("weather"),
            "objects": objects,
        }
    return graphs


def _find_image_path(image_root: Path, image_id: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png"):
        cand = image_root / f"{image_id}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Image not found for image_id={image_id} under {image_root}")


def _load_existing_predictions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    existing: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        existing[str(rec["question_id"])] = rec
    return existing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/paligemma-3b-mix-224"))
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/gqa/val_balanced_dev_seed20261028_n256/questions.json"),
    )
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        default=Path("data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32/subset_manifest.json"),
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("data/gqa/val_balanced_dev_seed20261028_n256/images"),
    )
    parser.add_argument(
        "--scene-graphs-parquet",
        type=Path,
        default=Path("data/gqa/mirrors/alexwww94_gqa/val_all_scene_graphs.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/gqa_e9_dev224_full_hybrid"),
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--backend-name", default="paligemma")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_questions: dict[str, dict[str, Any]] = json.loads(args.questions.read_text(encoding="utf-8"))
    excl_manifest = json.loads(args.exclude_manifest.read_text(encoding="utf-8"))
    excluded_ids = {str(q) for q in excl_manifest.get("question_ids", [])}
    unseen_ids = [qid for qid in all_questions if str(qid) not in excluded_ids]
    assert not (set(unseen_ids) & excluded_ids), "Data leakage detected!"

    needed_images = {str(all_questions[qid]["imageId"]) for qid in unseen_ids}
    scene_graphs = _load_scene_graphs(args.scene_graphs_parquet, needed_images)

    # Pre-build answer-free Oracle evidence for all 224 questions
    oracle_by_id: dict[str, dict[str, Any]] = {}
    for qid in unseen_ids:
        oracle_by_id[qid] = build_oracle_evidence(qid, all_questions[qid], scene_graphs)

    e9b_path = args.output_dir / "e9b_predictions.jsonl"
    existing = _load_existing_predictions(e9b_path)
    remaining = [qid for qid in unseen_ids if qid not in existing]
    print(f"Unseen dev questions: {len(unseen_ids)} | Already completed E9-B: {len(existing)} | Remaining: {len(remaining)}", flush=True)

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
        with e9b_path.open("a", encoding="utf-8") as handle:
            for idx, qid in enumerate(remaining, start=1):
                q = all_questions[qid]
                ev = oracle_by_id[qid]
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
                            str(ev["evidence_text"]),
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
                    "evidence_sha256": ev["evidence_sha256"],
                }
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()
                existing[qid] = rec
                if idx % 20 == 0 or idx == len(remaining):
                    done_total = len(existing)
                    avg_s = (time.perf_counter() - t0) / idx
                    corr_so_far = sum(1 for r in existing.values() if r["correct"])
                    print(
                        f"[{done_total}/{len(unseen_ids)}] E9-B EM={corr_so_far/done_total*100:.2f}% "
                        f"| avg {avg_s:.2f}s/q | ETA {(len(remaining)-idx)*avg_s:.0f}s",
                        flush=True,
                    )

    # Now evaluate all hybrid arms with ZERO additional visual calls!
    arms: dict[str, list[dict[str, Any]]] = {
        "E9-B (Oracle Prompted VQA)": [],
        "E9-D (R1 Open-World + VLM Fallback)": [],
        "VisProg-style + VLM Fallback": [],
        "ViperGPT-style + VLM Fallback": [],
        "E9-E+FB (Oracle Prog + Open-World + Fallback, Upper Bound)": [],
    }

    for qid in unseen_ids:
        q = all_questions[qid]
        gold = str(q["answer"])
        b_rec = existing[qid]
        b_pred = str(b_rec["prediction"])
        b_ok = bool(b_rec["correct"])
        ev = oracle_by_id[qid]
        sg = scene_graphs[str(q["imageId"])]
        state = state_from_oracle_evidence(
            ev, closed_world=False, image_width=sg.get("width"), image_height=sg.get("height")
        )
        parsed = parse_gqa_question(str(q["question"]))
        oracle_prog = list(q.get("semantic") or [])

        arms["E9-B (Oracle Prompted VQA)"].append({
            "question_id": qid, "correct": b_ok, "source": "vlm", "prediction": b_pred
        })

        # E9-D (R1 Open-World + VLM Fallback)
        if parsed.status == "parsed":
            r1 = execute_semantic_program(state, parsed.program)
            vp = run_visprog_style(state, parsed.program)
            vg = run_vipergpt_style(state, parsed.program)
        else:
            r1 = vp = vg = None

        for arm_name, res_obj in (
            ("E9-D (R1 Open-World + VLM Fallback)", r1),
            ("VisProg-style + VLM Fallback", vp),
            ("ViperGPT-style + VLM Fallback", vg),
        ):
            if res_obj is not None and res_obj.status == "executed" and res_obj.answer is not None:
                ok = normalize_gqa_answer(res_obj.answer) == normalize_gqa_answer(gold)
                arms[arm_name].append({
                    "question_id": qid, "correct": ok, "source": "executor", "prediction": res_obj.answer
                })
            else:
                arms[arm_name].append({
                    "question_id": qid, "correct": b_ok, "source": "vlm_fallback", "prediction": b_pred
                })

        # E9-E + Fallback (non-deployable upper bound)
        e_res = execute_semantic_program(state, oracle_prog) if oracle_prog else None
        if e_res is not None and e_res.status == "executed" and e_res.answer is not None:
            e_ok = normalize_gqa_answer(e_res.answer) == normalize_gqa_answer(gold)
            arms["E9-E+FB (Oracle Prog + Open-World + Fallback, Upper Bound)"].append({
                "question_id": qid, "correct": e_ok, "source": "executor", "prediction": e_res.answer
            })
        else:
            arms["E9-E+FB (Oracle Prog + Open-World + Fallback, Upper Bound)"].append({
                "question_id": qid, "correct": b_ok, "source": "vlm_fallback", "prediction": b_pred
            })

    total = len(unseen_ids)
    arm_metrics: dict[str, dict[str, Any]] = {}
    for name, rows in arms.items():
        corr = sum(1 for r in rows if r["correct"])
        ex_rows = [r for r in rows if r["source"] == "executor"]
        fb_rows = [r for r in rows if r["source"] == "vlm_fallback"]
        arm_metrics[name] = {
            "total": total,
            "correct": corr,
            "em": corr / total,
            "executor_count": len(ex_rows),
            "executor_coverage": len(ex_rows) / total,
            "executor_precision": (sum(1 for r in ex_rows if r["correct"]) / len(ex_rows)) if ex_rows else None,
            "fallback_count": len(fb_rows),
            "fallback_rate": len(fb_rows) / total,
        }

    b_flags = [r["correct"] for r in arms["E9-B (Oracle Prompted VQA)"]]
    d_flags = [r["correct"] for r in arms["E9-D (R1 Open-World + VLM Fallback)"]]
    vp_flags = [r["correct"] for r in arms["VisProg-style + VLM Fallback"]]
    vg_flags = [r["correct"] for r in arms["ViperGPT-style + VLM Fallback"]]
    e_flags = [r["correct"] for r in arms["E9-E+FB (Oracle Prog + Open-World + Fallback, Upper Bound)"]]

    comparisons = {
        "E9-D_vs_E9-B": _paired_bootstrap_em(d_flags, b_flags),
        "VisProg+FB_vs_E9-B": _paired_bootstrap_em(vp_flags, b_flags),
        "ViperGPT+FB_vs_E9-B": _paired_bootstrap_em(vg_flags, b_flags),
        "E9-D_vs_VisProg+FB": _paired_bootstrap_em(d_flags, vp_flags),
        "E9-D_vs_ViperGPT+FB": _paired_bootstrap_em(d_flags, vg_flags),
        "E9-E+FB_vs_E9-B_upper_bound": _paired_bootstrap_em(e_flags, b_flags),
    }

    summary = {
        "parser_version": PARSER_VERSION,
        "model": str(args.model),
        "decoding": {"max_new_tokens": args.max_new_tokens, "num_beams": args.num_beams, "seed": args.seed},
        "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
        "unseen_question_count": total,
        "arm_metrics": arm_metrics,
        "paired_comparisons": comparisons,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# GQA 未见 224 题全量混合评测报告（真实 PaliGemma VLM 回退）",
        "",
        f"- 模型：`{args.model}`（MPS，`max_new_tokens={args.max_new_tokens}`，`num_beams={args.num_beams}`，`answer_interface=question_type`）",
        f"- 样本：**224 题 / {len(needed_images)} 图**（严格排除 `smoke_seed42_n32`，零泄露）",
        f"- 冻结解析器：`{PARSER_VERSION}`",
        "",
        "## 一、全量 224 题各臂 EM 汇总",
        "",
        "| 臂 | 正确 / 224 | 全样本 EM | 执行器覆盖率 | 执行内准确率 | VLM 回退率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in arm_metrics.items():
        prec = f"{m['executor_precision']*100:.1f}%" if m["executor_precision"] is not None else "—"
        md.append(
            f"| {name} | {m['correct']} / {m['total']} | **{m['em']*100:.2f}%** | "
            f"{m['executor_coverage']*100:.1f}% ({m['executor_count']}) | {prec} | {m['fallback_rate']*100:.1f}% |"
        )

    md += [
        "",
        "## 二、核心配对比较（Paired Bootstrap 95% CI，2000 次重采样）",
        "",
        "| 比较项 | ΔEM (pp) | 95% CI (pp) | 修复数 | 回归数 |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for cname, c in comparisons.items():
        md.append(
            f"| `{cname}` | **{c['delta_em']*100:+.2f}** | "
            f"[{c['ci_low']*100:+.2f}, {c['ci_high']*100:+.2f}] | "
            f"{c['repaired']} | {c['regressed']} |"
        )
    md.append("")
    report_path = args.output_dir / "report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print("\n" + report_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

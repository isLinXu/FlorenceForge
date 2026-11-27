#!/usr/bin/env python3
"""Cross-backbone independent confirmation (N=256) using Qwen2.5-VL-3B-Instruct on MPS.

Runs both Direct VQA (no evidence) and E9-B (Oracle Full prompted VQA) with
resumable line-by-line JSONL persistence, then evaluates R1 Open-World (+FB),
Open-World (No Kleene, +FB), VisProg-style (+FB), ViperGPT-style (+FB), and
E9-E (+FB) with paired bootstrap 95% CIs on the exact same frozen 256-question
confirmation split used for PaliGemma-3B-mix-224.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from florence_forge.evaluation.gqa.answer_interface import build_gqa_answer_prompt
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


def _qwen_vqa_predict(
    model: Any,
    processor: Any,
    image: Image.Image,
    question: str,
    context: str | None,
    question_metadata: dict[str, Any],
    *,
    device: str,
    max_new_tokens: int,
) -> str:
    prompt_body = build_gqa_answer_prompt(
        question,
        context,
        answer_interface="question_type",
        question_metadata=question_metadata,
    )
    user_text = (
        "Answer concisely with only the final answer (1-3 words, or yes/no for binary questions). "
        "Do not add explanations.\n"
        f"{prompt_body}"
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        }
    ]
    chat_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[chat_text], images=[image], return_tensors="pt").to(device)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    raw = processor.decode(gen_ids, skip_special_tokens=True).strip()
    # Keep first line only in case the chat model emits trailing newlines
    return raw.splitlines()[0].strip() if raw else ""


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
        "--scene-graphs-parquet",
        type=Path,
        default=Path("data/gqa/mirrors/alexwww94_gqa/val_all_scene_graphs.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/gqa_r1_confirm_qwen25vl_3b_n256"),
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions: dict[str, dict[str, Any]] = json.loads(args.questions.read_text(encoding="utf-8"))
    ordered_ids = list(questions.keys())

    df = pd.read_parquet(args.scene_graphs_parquet)
    df["imageId"] = df["imageId"].astype(str)
    sgs = {
        str(row["imageId"]): {
            "width": int(row["width"]) if str(row["width"]).isdigit() else None,
            "height": int(row["height"]) if str(row["height"]).isdigit() else None,
            "location": None if str(row.get("location")) in {"None", "nan", ""} else row.get("location"),
            "weather": None if str(row.get("weather")) in {"None", "nan", ""} else row.get("weather"),
            "objects": json.loads(row["objects"]) if isinstance(row["objects"], str) else row["objects"],
        }
        for row in df[df["imageId"].isin({str(q["imageId"]) for q in questions.values()})].to_dict(orient="records")
    }
    oracle_by_id = {qid: build_oracle_evidence(qid, questions[qid], sgs) for qid in ordered_ids}

    direct_path = args.output_dir / "direct_predictions.jsonl"
    e9b_path = args.output_dir / "e9b_predictions.jsonl"
    direct_done = _load_existing(direct_path)
    e9b_done = _load_existing(e9b_path)

    rem_direct = [qid for qid in ordered_ids if qid not in direct_done]
    rem_e9b = [qid for qid in ordered_ids if qid not in e9b_done]
    print(
        f"Qwen2.5-VL-3B confirm-256 | Direct remaining: {len(rem_direct)} | E9-B remaining: {len(rem_e9b)}",
        flush=True,
    )

    if rem_direct or rem_e9b:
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
        print(f"Loaded Qwen2.5-VL-3B-Instruct in {time.perf_counter() - t_load:.2f}s", flush=True)

        def _run_pass(
            remaining: list[str],
            out_path: Path,
            store: dict[str, dict[str, Any]],
            *,
            use_oracle: bool,
            label: str,
        ) -> None:
            if not remaining:
                return
            t0 = time.perf_counter()
            with out_path.open("a", encoding="utf-8") as handle:
                for idx, qid in enumerate(remaining, start=1):
                    q = questions[qid]
                    img_path = _find_image_path(args.image_root, str(q["imageId"]))
                    ctx = str(oracle_by_id[qid]["evidence_text"]) if use_oracle else None
                    started = time.perf_counter()
                    error = None
                    pred = ""
                    try:
                        with Image.open(img_path) as opened:
                            img = opened.convert("RGB")
                            pred = _qwen_vqa_predict(
                                model,
                                processor,
                                img,
                                str(q["question"]),
                                ctx,
                                q,
                                device=args.device,
                                max_new_tokens=args.max_new_tokens,
                            )
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                    gold = str(q["answer"])
                    rec = {
                        "question_id": qid,
                        "image_id": str(q["imageId"]),
                        "question": str(q["question"]),
                        "gold": gold,
                        "prediction": pred,
                        "normalized_gold": normalize_gqa_answer(gold),
                        "normalized_prediction": normalize_gqa_answer(pred),
                        "correct": (normalize_gqa_answer(pred) == normalize_gqa_answer(gold)) and not error,
                        "error": error,
                        "latency_seconds": time.perf_counter() - started,
                    }
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    handle.flush()
                    store[qid] = rec
                    if idx % 32 == 0 or idx == len(remaining):
                        done = len(store)
                        corr = sum(1 for r in store.values() if r["correct"])
                        avg_s = (time.perf_counter() - t0) / idx
                        print(
                            f"[{label} {done}/{len(ordered_ids)}] EM={corr/done*100:.2f}% "
                            f"| avg {avg_s:.2f}s/q | ETA {(len(remaining)-idx)*avg_s:.0f}s",
                            flush=True,
                        )

        _run_pass(rem_direct, direct_path, direct_done, use_oracle=False, label="Direct")
        _run_pass(rem_e9b, e9b_path, e9b_done, use_oracle=True, label="E9-B")

    # Evaluate all hybrid arms on Qwen2.5-VL-3B-Instruct
    dir_flags: list[bool] = []
    b_flags: list[bool] = []
    d_flags: list[bool] = []
    vp_flags: list[bool] = []
    vg_flags: list[bool] = []
    e_flags: list[bool] = []

    exec_d = exec_d_ok = exec_vp = exec_vp_ok = exec_e = exec_e_ok = 0

    for qid in ordered_ids:
        q = questions[qid]
        gold = str(q["answer"])
        dir_ok = bool(direct_done[qid]["correct"])
        b_ok = bool(e9b_done[qid]["correct"])
        dir_flags.append(dir_ok)
        b_flags.append(b_ok)

        ev = oracle_by_id[qid]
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

        if r1 is not None and r1.status == "executed" and r1.answer is not None:
            ok = normalize_gqa_answer(r1.answer) == normalize_gqa_answer(gold)
            d_flags.append(ok)
            exec_d += 1
            exec_d_ok += int(ok)
        else:
            d_flags.append(b_ok)

        if vp is not None and vp.status == "executed" and vp.answer is not None:
            ok = normalize_gqa_answer(vp.answer) == normalize_gqa_answer(gold)
            vp_flags.append(ok)
            exec_vp += 1
            exec_vp_ok += int(ok)
        else:
            vp_flags.append(b_ok)

        if vg is not None and vg.status == "executed" and vg.answer is not None:
            vg_flags.append(normalize_gqa_answer(vg.answer) == normalize_gqa_answer(gold))
        else:
            vg_flags.append(b_ok)

        oracle_prog = list(q.get("semantic") or [])
        er = execute_semantic_program(state, oracle_prog) if oracle_prog else None
        if er is not None and er.status == "executed" and er.answer is not None:
            ok = normalize_gqa_answer(er.answer) == normalize_gqa_answer(gold)
            e_flags.append(ok)
            exec_e += 1
            exec_e_ok += int(ok)
        else:
            e_flags.append(b_ok)

    n = len(ordered_ids)
    arms = {
        "Direct VQA": {"correct": sum(dir_flags), "em": sum(dir_flags) / n},
        "E9-B (Oracle Prompted VQA)": {"correct": sum(b_flags), "em": sum(b_flags) / n},
        "E9-D (R1 Open-World + FB)": {
            "correct": sum(d_flags),
            "em": sum(d_flags) / n,
            "exec_count": exec_d,
            "exec_precision": exec_d_ok / exec_d if exec_d else None,
        },
        "VisProg-style + FB": {
            "correct": sum(vp_flags),
            "em": sum(vp_flags) / n,
            "exec_count": exec_vp,
            "exec_precision": exec_vp_ok / exec_vp if exec_vp else None,
        },
        "ViperGPT-style + FB": {"correct": sum(vg_flags), "em": sum(vg_flags) / n},
        "E9-E+FB (Upper Bound)": {
            "correct": sum(e_flags),
            "em": sum(e_flags) / n,
            "exec_count": exec_e,
            "exec_precision": exec_e_ok / exec_e if exec_e else None,
        },
    }
    comparisons = {
        "E9-B_vs_Direct": _paired_bootstrap_em(b_flags, dir_flags),
        "E9-D_vs_Direct": _paired_bootstrap_em(d_flags, dir_flags),
        "E9-D_vs_E9-B": _paired_bootstrap_em(d_flags, b_flags),
        "VisProg+FB_vs_E9-B": _paired_bootstrap_em(vp_flags, b_flags),
        "E9-D_vs_VisProg+FB": _paired_bootstrap_em(d_flags, vp_flags),
        "E9-E+FB_vs_E9-B": _paired_bootstrap_em(e_flags, b_flags),
    }

    summary = {
        "model": "Qwen2.5-VL-3B-Instruct",
        "model_dir": str(args.model_dir),
        "parser_version": PARSER_VERSION,
        "total": n,
        "arms": arms,
        "comparisons": comparisons,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# 跨基座独立确认报告（N=256）：Qwen2.5-VL-3B-Instruct",
        "",
        "| 臂（Qwen2.5-VL-3B-Instruct，N=256） | 正确 / 256 | 全样本 EM |",
        "| --- | ---: | ---: |",
    ]
    for name, m in arms.items():
        md.append(f"| {name} | {m['correct']} / {n} | **{m['em']*100:.2f}%** |")

    md += [
        "",
        "## 配对比较（Paired Bootstrap 95% CI）",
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
    rep_path = args.output_dir / "report.md"
    rep_path.write_text("\n".join(md), encoding="utf-8")
    print("\n" + rep_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

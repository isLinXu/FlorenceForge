#!/usr/bin/env python3
"""P0-1: Real LLM Few-Shot Program Generator on Confirm-256 (zero gold answers, zero scene graphs).

Uses a local instruction-tuned model (default: ``Qwen2.5-VL-3B-Instruct`` in
text-only mode, no image input) to compile each Confirm-256 question into a
structured GQA semantic program via 8 generic few-shot examples covering all 5
GQA structural types (query, verify, logical, choose, compare).

Then evaluates **LLM-Generated VisProg-style + FB**, **LLM-Generated
ViperGPT-style + FB**, and **LLM-Generated R1 Open-World K3 + FB** across ALL
4 already-frozen VLM backbones (PaliGemma-3B, Qwen2.5-VL-3B, Qwen3.5-2B,
Qwen3.5-4B) with zero additional VLM calls.

Resumable line-by-line via ``llm_programs.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em
from florence_forge.evaluation.gqa.oracle_evidence import build_oracle_evidence
from florence_forge.evaluation.gqa.program_baselines import (
    run_vipergpt_style,
    run_visprog_style,
)
from florence_forge.evaluation.gqa.semantic_state import (
    execute_semantic_program,
    state_from_oracle_evidence,
)

FEW_SHOT_SYSTEM = (
    "You are a semantic parser for visual question answering. "
    "Translate an English question into a JSON array of executable operations. "
    "Output ONLY valid JSON (no markdown fences, no commentary). "
    "Allowed operations: select, filter <attr>, relate, verify rel, verify <attr>, "
    "query, choose <attr>, exist, and, or, same <attr>, different <attr>. "
    "For relate / verify rel, argument format is 'target_label,relation,direction' "
    "where direction is 's' (target is subject of relation) or 'o' (target is object). "
    "Use '_' for wildcard target_label. Use 'left|right' or 'opt1|opt2' for choose."
)

FEW_SHOT_EXAMPLES: list[tuple[str, list[dict[str, Any]]]] = [
    (
        "What is the man wearing?",
        [
            {"operation": "select", "dependencies": [], "argument": "man"},
            {"operation": "relate", "dependencies": [0], "argument": "_,wearing,o"},
            {"operation": "query", "dependencies": [1], "argument": "name"},
        ],
    ),
    (
        "Is the wooden table brown?",
        [
            {"operation": "select", "dependencies": [], "argument": "table"},
            {"operation": "filter material", "dependencies": [0], "argument": "wooden"},
            {"operation": "verify color", "dependencies": [1], "argument": "brown"},
        ],
    ),
    (
        "Is the dog on the left or on the right?",
        [
            {"operation": "select", "dependencies": [], "argument": "dog"},
            {"operation": "choose hposition", "dependencies": [0], "argument": "left|right"},
        ],
    ),
    (
        "Is the shirt red or blue?",
        [
            {"operation": "select", "dependencies": [], "argument": "shirt"},
            {"operation": "choose color", "dependencies": [0], "argument": "red|blue"},
        ],
    ),
    (
        "Are there either cars or buses?",
        [
            {"operation": "select", "dependencies": [], "argument": "car"},
            {"operation": "exist", "dependencies": [0], "argument": "?"},
            {"operation": "select", "dependencies": [], "argument": "bus"},
            {"operation": "exist", "dependencies": [2], "argument": "?"},
            {"operation": "or", "dependencies": [1, 3], "argument": ""},
        ],
    ),
    (
        "Do the cup and the plate have the same color?",
        [
            {"operation": "select", "dependencies": [], "argument": "cup"},
            {"operation": "select", "dependencies": [], "argument": "plate"},
            {"operation": "same color", "dependencies": [0, 1], "argument": ""},
        ],
    ),
    (
        "Is the cat on the couch?",
        [
            {"operation": "select", "dependencies": [], "argument": "couch"},
            {"operation": "verify rel", "dependencies": [0], "argument": "cat,on,s"},
        ],
    ),
    (
        "What color is the bag to the right of the woman?",
        [
            {"operation": "select", "dependencies": [], "argument": "woman"},
            {"operation": "relate", "dependencies": [0], "argument": "bag,to the right of,s"},
            {"operation": "query", "dependencies": [1], "argument": "color"},
        ],
    ),
]

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _extract_program(raw_text: str) -> tuple[str, list[dict[str, Any]], str | None]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = _JSON_ARRAY_RE.search(text)
    if not match:
        return "unparseable", [], "no_json_array"
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return "unparseable", [], f"json_error:{exc.msg}"
    if not isinstance(parsed, list) or not parsed:
        return "unparseable", [], "empty_or_nonlist"
    cleaned: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict) or not item.get("operation"):
            return "unparseable", [], f"malformed_step_{idx}"
        deps = item.get("dependencies", [])
        if not isinstance(deps, list) or any(
            not isinstance(d, int) or d < 0 or d >= idx for d in deps
        ):
            return "unparseable", [], f"invalid_deps_{idx}"
        cleaned.append({
            "operation": str(item["operation"]).strip().lower(),
            "dependencies": deps,
            "argument": str(item.get("argument") or "").strip(),
        })
    return "parsed", cleaned, None


def _build_prompt_messages(question: str) -> list[dict[str, str]]:
    demo_lines = []
    for q_ex, prog_ex in FEW_SHOT_EXAMPLES:
        demo_lines.append(f"Question: {q_ex}\nProgram: {json.dumps(prog_ex)}")
    user_msg = "\n\n".join(demo_lines) + f"\n\nQuestion: {question}\nProgram:"
    return [
        {"role": "system", "content": FEW_SHOT_SYSTEM},
        {"role": "user", "content": user_msg},
    ]


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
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
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/linxu/models/models/Qwen--Qwen2.5-VL-3B-Instruct/snapshots/master"),
    )
    parser.add_argument("--parser-label", default="Qwen2.5-3B-FewShot-LLM")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/gqa/val_balanced_confirm_seed20261127_n256/questions.json"),
    )
    parser.add_argument(
        "--scene-graphs-json",
        type=Path,
        default=Path("data/gqa/val_balanced_confirm_seed20261127_n256/scene_graphs.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/gqa_r1_confirm_llm_parser_n256"),
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions: dict[str, dict[str, Any]] = json.loads(args.questions.read_text(encoding="utf-8"))
    ordered_ids = list(questions.keys())
    sgs: dict[str, dict[str, Any]] = json.loads(args.scene_graphs_json.read_text(encoding="utf-8"))

    prog_path = args.output_dir / "llm_programs.jsonl"
    existing = _load_jsonl_map(prog_path)
    remaining = [qid for qid in ordered_ids if qid not in existing]
    print(
        f"LLM Program Generator ({args.parser_label}) | Total: {len(ordered_ids)} | "
        f"Done: {len(existing)} | Remaining: {len(remaining)}",
        flush=True,
    )

    if remaining:
        t_load = time.perf_counter()
        processor = AutoProcessor.from_pretrained(str(args.model_dir))
        tokenizer = processor.tokenizer
        model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(args.model_dir), dtype=torch.float16
            )
            .to(args.device)
            .eval()
        )
        print(f"Loaded {args.parser_label} in {time.perf_counter() - t_load:.2f}s", flush=True)

        t0 = time.perf_counter()
        with prog_path.open("a", encoding="utf-8") as handle:
            for idx, qid in enumerate(remaining, start=1):
                q_text = str(questions[qid]["question"])
                messages = _build_prompt_messages(q_text)
                chat_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer([chat_text], return_tensors="pt").to(args.device)
                started = time.perf_counter()
                with torch.inference_mode():
                    out_ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                    )
                gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
                raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                status, prog, reason = _extract_program(raw)
                rec = {
                    "question_id": qid,
                    "question": q_text,
                    "status": status,
                    "program": prog,
                    "reason": reason,
                    "raw_output": raw,
                    "latency_seconds": time.perf_counter() - started,
                }
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()
                existing[qid] = rec
                if idx % 32 == 0 or idx == len(remaining):
                    done = len(existing)
                    valid = sum(1 for r in existing.values() if r["status"] == "parsed")
                    avg_s = (time.perf_counter() - t0) / idx
                    print(
                        f"[LLM-Parse {done}/{len(ordered_ids)}] valid_json={valid}/{done} ({valid/done*100:.1f}%) "
                        f"| avg {avg_s:.2f}s/q | ETA {(len(remaining)-idx)*avg_s:.0f}s",
                        flush=True,
                    )

    # Evaluate LLM-generated programs across ALL 4 frozen VLM backbones!
    backbones = {
        "PaliGemma-3B": Path("runs/gqa_r1_confirm_seed20261127_n256/e9b_predictions.jsonl"),
        "Qwen2.5-VL-3B": Path("runs/gqa_r1_confirm_qwen25vl_3b_n256/e9b_predictions.jsonl"),
        "Qwen3.5-2B": Path("runs/gqa_r1_confirm_qwen35_2b_n256/e9b_predictions.jsonl"),
        "Qwen3.5-4B": Path("runs/gqa_r1_confirm_qwen35_4b_n256/e9b_predictions.jsonl"),
    }

    # Pre-run deterministic execution (model-independent!)
    r1_exec_res: dict[str, tuple[str, str | None]] = {}
    vp_exec_res: dict[str, tuple[str, str | None]] = {}
    vg_exec_res: dict[str, tuple[str, str | None]] = {}
    for qid in ordered_ids:
        q = questions[qid]
        ev = build_oracle_evidence(qid, q, sgs)
        sg = sgs[str(q["imageId"])]
        state = state_from_oracle_evidence(
            ev, closed_world=False, image_width=sg.get("width"), image_height=sg.get("height")
        )
        rec = existing[qid]
        if rec["status"] == "parsed":
            r1 = execute_semantic_program(state, rec["program"])
            vp = run_visprog_style(state, rec["program"])
            vg = run_vipergpt_style(state, rec["program"])
            r1_exec_res[qid] = (r1.status, r1.answer)
            vp_exec_res[qid] = (vp.status, vp.answer)
            vg_exec_res[qid] = (vg.status, vg.answer)
        else:
            r1_exec_res[qid] = ("unparseable", None)
            vp_exec_res[qid] = ("unparseable", None)
            vg_exec_res[qid] = ("unparseable", None)

    n = len(ordered_ids)
    r1_cov = sum(1 for q in ordered_ids if r1_exec_res[q][0] == "executed" and r1_exec_res[q][1] is not None)
    r1_ok = sum(
        1
        for q in ordered_ids
        if r1_exec_res[q][0] == "executed"
        and r1_exec_res[q][1] is not None
        and normalize_gqa_answer(r1_exec_res[q][1]) == normalize_gqa_answer(questions[q]["answer"])
    )
    vp_cov = sum(1 for q in ordered_ids if vp_exec_res[q][0] == "executed" and vp_exec_res[q][1] is not None)
    vp_ok = sum(
        1
        for q in ordered_ids
        if vp_exec_res[q][0] == "executed"
        and vp_exec_res[q][1] is not None
        and normalize_gqa_answer(vp_exec_res[q][1]) == normalize_gqa_answer(questions[q]["answer"])
    )

    backbone_results: dict[str, Any] = {}
    for bname, bpath in backbones.items():
        if not bpath.is_file():
            continue
        e9b = _load_jsonl_map(bpath)
        b_flags, d_flags, vp_flags, vg_flags = [], [], [], []
        for qid in ordered_ids:
            gold = str(questions[qid]["answer"])
            b_ok = bool(e9b[qid]["correct"])
            b_flags.append(b_ok)
            for store, flags in (
                (r1_exec_res, d_flags),
                (vp_exec_res, vp_flags),
                (vg_exec_res, vg_flags),
            ):
                st, ans = store[qid]
                if st == "executed" and ans is not None:
                    flags.append(normalize_gqa_answer(ans) == normalize_gqa_answer(gold))
                else:
                    flags.append(b_ok)
        backbone_results[bname] = {
            "e9b_em": sum(b_flags) / n,
            "llm_r1_em": sum(d_flags) / n,
            "llm_visprog_em": sum(vp_flags) / n,
            "llm_vipergpt_em": sum(vg_flags) / n,
            "llm_r1_vs_e9b": _paired_bootstrap_em(d_flags, b_flags),
            "llm_visprog_vs_e9b": _paired_bootstrap_em(vp_flags, b_flags),
            "llm_r1_vs_llm_visprog": _paired_bootstrap_em(d_flags, vp_flags),
        }

    summary = {
        "parser_label": args.parser_label,
        "total": n,
        "valid_json_programs": sum(1 for r in existing.values() if r["status"] == "parsed"),
        "r1_executed_count": r1_cov,
        "r1_executed_precision": r1_ok / r1_cov if r1_cov else None,
        "visprog_executed_count": vp_cov,
        "visprog_executed_precision": vp_ok / vp_cov if vp_cov else None,
        "backbones": backbone_results,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# P0-1: 真实 LLM Few-Shot 程序生成器对照报告（{args.parser_label}，Confirm-256）",
        "",
        f"- 合法 JSON 程序率：**{summary['valid_json_programs']} / {n} ({summary['valid_json_programs']/n*100:.1f}%)**",
        f"- **LLM + R1 Open-World 执行**：覆盖 **{r1_cov}/{n} ({r1_cov/n*100:.1f}%)**，执行内精度 **{r1_ok/r1_cov*100:.1f}% ({r1_ok}/{r1_cov})**",
        f"- **LLM + VisProg/ViperGPT 二值执行**：覆盖 **{vp_cov}/{n} ({vp_cov/n*100:.1f}%)**，执行内精度 **{vp_ok/vp_cov*100:.1f}% ({vp_ok}/{vp_cov})**",
        "",
        "| VLM 基座 | E9-B (Prompted) | LLM-VisProg/ViperGPT+FB | **LLM-R1 Open-World+FB** | $\\Delta$(LLM-R1 vs E9-B) | $\\Delta$(LLM-R1 vs LLM-VisProg) |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for bname, res in backbone_results.items():
        c1 = res["llm_r1_vs_e9b"]
        c2 = res["llm_r1_vs_llm_visprog"]
        md.append(
            f"| **{bname}** | {res['e9b_em']*100:.2f}% | {res['llm_visprog_em']*100:.2f}% | "
            f"**{res['llm_r1_em']*100:.2f}%** | "
            f"**{c1['delta_em']*100:+.2f}** [{c1['ci_low']*100:+.2f}, {c1['ci_high']*100:+.2f}] (+{c1['repaired']}/-{c1['regressed']}) | "
            f"**{c2['delta_em']*100:+.2f}** [{c2['ci_low']*100:+.2f}, {c2['ci_high']*100:+.2f}] (+{c2['repaired']}/-{c2['regressed']}) |"
        )
    md.append("")
    rep_path = args.output_dir / "report.md"
    rep_path.write_text("\n".join(md), encoding="utf-8")
    print("\n" + rep_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

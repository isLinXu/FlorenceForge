"""P3-2: Structural K3 Abstention (U) vs Neural Logit/Entropy Selective Abstention on Confirm-256.

Directly compares our structural three-valued abstention (OW-K3+FB) against a strong
token-entropy selective-prediction baseline that routes Closed-World VisProg outputs
to Prompted-VQA fallback whenever the host VLM (PaliGemma-3B) is confident (low
first-token entropy H <= tau) — swept across thresholds tau to report the best
possible neural-entropy baseline alongside matched-coverage tau.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer  # noqa: E402
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em  # noqa: E402
from florence_forge.evaluation.gqa.oracle_evidence import build_oracle_evidence  # noqa: E402
from florence_forge.evaluation.gqa.program_baselines import run_visprog_style  # noqa: E402
from florence_forge.evaluation.gqa.program_parser import parse_gqa_question  # noqa: E402
from florence_forge.evaluation.gqa.semantic_state import (  # noqa: E402
    execute_semantic_program,
    state_from_oracle_evidence,
)

CONFIRM_DIR = REPO_ROOT / "data" / "gqa" / "val_balanced_confirm_seed20261127_n256"
RUN_DIR = REPO_ROOT / "runs" / "gqa_r1_confirm_seed20261127_n256"
PALIGEMMA_PATH = REPO_ROOT / "models" / "paligemma-3b-mix-224"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    qs = json.loads((CONFIRM_DIR / "questions.json").read_text(encoding="utf-8"))
    sgs = json.loads((CONFIRM_DIR / "scene_graphs.json").read_text(encoding="utf-8"))
    e9b_rows = {str(r["question_id"]): r for r in _load_jsonl(RUN_DIR / "e9b_predictions.jsonl")}
    ordered_qids = sorted(qs.keys())

    # 1. Compute/cache PaliGemma-3B first-token entropy & max-prob on Prompted-VQA
    ent_cache = RUN_DIR / "p3_paligemma_prompted_entropy.jsonl"
    cached = {str(r["question_id"]): r for r in _load_jsonl(ent_cache)}
    todo = [qid for qid in ordered_qids if qid not in cached]

    evidences: dict[str, dict[str, Any]] = {}
    for qid in ordered_qids:
        evidences[qid] = build_oracle_evidence(qid, qs[qid], sgs)

    if todo:
        import torch
        import torch.nn.functional as F
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        print(f"[P3-2 Entropy] Computing first-token entropy for {len(todo)} questions on {device}...", flush=True)
        processor = AutoProcessor.from_pretrained(str(PALIGEMMA_PATH), local_files_only=True)
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            str(PALIGEMMA_PATH), dtype=dtype, local_files_only=True
        ).to(device)
        model.eval()

        with ent_cache.open("a", encoding="utf-8") as fh:
            for idx, qid in enumerate(todo, 1):
                q = qs[qid]
                with Image.open(CONFIRM_DIR / "images" / f"{q['imageId']}.jpg") as im:
                    rgb = im.convert("RGB")
                ev_str = str(evidences[qid].get("evidence_text") or "")
                prompt = f"<image>answer en Evidence: {ev_str}\nQuestion: {q['question']}"
                inputs = processor(text=prompt, images=rgb, return_tensors="pt").to(device)
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1, :].float()
                    probs = F.softmax(logits, dim=-1)
                    max_p = float(probs.max().item())
                    ent = float(-(probs * torch.clamp(probs, min=1e-12).log()).sum().item())
                rec = {"question_id": qid, "max_prob": round(max_p, 6), "entropy": round(ent, 6)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                cached[qid] = rec
                if idx % 64 == 0 or idx == len(todo):
                    print(f"  [Entropy {idx}/{len(todo)}] ent={ent:.3f} max_p={max_p:.3f}", flush=True)

    # 2. Evaluate CW-Prog + Entropy Abstention vs OW-K3+FB
    e9b_flags: list[bool] = []
    ow_flags: list[bool] = []
    cw_exec_map: dict[str, tuple[bool, bool]] = {}  # qid -> (executed, correct)
    for qid in ordered_qids:
        gold = normalize_gqa_answer(qs[qid]["answer"])
        b_ok = bool(e9b_rows[qid]["correct"])
        e9b_flags.append(b_ok)
        parsed = parse_gqa_question(str(qs[qid]["question"]))
        st_open = state_from_oracle_evidence(evidences[qid], closed_world=False)
        st_closed = state_from_oracle_evidence(evidences[qid], closed_world=True)
        if parsed.status == "parsed" and parsed.program:
            vp = run_visprog_style(st_closed, parsed.program)
            if vp.status == "executed" and vp.answer is not None:
                cw_exec_map[qid] = (True, normalize_gqa_answer(vp.answer) == gold)
            else:
                cw_exec_map[qid] = (False, b_ok)
            ow = execute_semantic_program(st_open, parsed.program)
            ow_flags.append(
                normalize_gqa_answer(ow.answer) == gold if (ow.status == "executed" and ow.answer) else b_ok
            )
        else:
            cw_exec_map[qid] = (False, b_ok)
            ow_flags.append(b_ok)

    # Sweep entropy thresholds tau: commit CW-Prog ONLY when VLM entropy >= tau
    cw_qids = [q for q in ordered_qids if cw_exec_map[q][0]]
    ent_values = sorted({float(cached[q]["entropy"]) for q in cw_qids})
    best_em = -1.0
    best_row: dict[str, Any] = {}
    matched_cov_row: dict[str, Any] = {}
    best_cov_diff = 999

    for tau in [0.0] + ent_values + [math.inf]:
        flags = []
        exec_cnt = exec_ok = 0
        for idx, qid in enumerate(ordered_qids):
            is_exec, cw_ok = cw_exec_map[qid]
            if is_exec and float(cached[qid]["entropy"]) >= tau:
                exec_cnt += 1
                exec_ok += int(cw_ok)
                flags.append(cw_ok)
            else:
                flags.append(e9b_flags[idx])
        em = 100.0 * sum(flags) / len(ordered_qids)
        prec = (100.0 * exec_ok / exec_cnt) if exec_cnt else 0.0
        row = {
            "tau": tau if math.isfinite(tau) else 999.0,
            "em": round(em, 2),
            "exec": exec_cnt,
            "prec": round(prec, 2),
            "vs_e9b": _paired_bootstrap_em(flags, e9b_flags),
            "ow_vs_this": _paired_bootstrap_em(ow_flags, flags),
        }
        if em > best_em:
            best_em = em
            best_row = row
        if abs(exec_cnt - 53) < best_cov_diff:
            best_cov_diff = abs(exec_cnt - 53)
            matched_cov_row = row

    summary = {
        "e9b_em": round(100.0 * sum(e9b_flags) / len(ordered_qids), 2),
        "ow_k3_em": round(100.0 * sum(ow_flags) / len(ordered_qids), 2),
        "cw_entropy_matched_cov53": matched_cov_row,
        "cw_entropy_oracle_best_tau": best_row,
    }
    (RUN_DIR / "p3_entropy_abstention_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[P3-2 RESULT] Prompted-VQA={summary['e9b_em']:.2f}% | OW-K3+FB={summary['ow_k3_em']:.2f}% (53 exec, 98.1% prec)\n"
        f"  CW-Prog + Entropy (matched cov={matched_cov_row['exec']}): EM={matched_cov_row['em']:.2f}% "
        f"(prec={matched_cov_row['prec']:.1f}%, OW-K3 lead={matched_cov_row['ow_vs_this']['delta_em']*100:+.2f} pp)\n"
        f"  CW-Prog + Entropy (oracle-tuned best tau={best_row['tau']:.3f}, exec={best_row['exec']}): "
        f"EM={best_row['em']:.2f}% (prec={best_row['prec']:.1f}%, OW-K3 lead={best_row['ow_vs_this']['delta_em']*100:+.2f} pp)",
        flush=True,
    )


if __name__ == "__main__":
    main()

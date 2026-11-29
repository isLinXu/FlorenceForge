"""P2-3: Large-Scale Zero-Overlap GQA Validation (N=1,000 unseen questions, PaliGemma-3B).

Addresses the ICML sample-size concern (N=256) by evaluating 1,000 brand-new GQA
val_balanced questions strictly disjoint (by question_id) from all 1,056 prior split
questions (Smoke-32, Holdout-512, Dev-224, Confirm-256), comparing:
  1. Direct VQA (no evidence)
  2. Prompted-VQA (answer-free Oracle scene graph serialized into prompt)
  3. CW-Prog+FB (two-valued closed-world VisProg-style + Prompted-VQA fallback)
  4. OW-K3+FB (Ours: Open-World K3 + Controlled Prompted-VQA fallback)
  5. OW-K3 (Oracle-Prog) (upper bound)

100% local cached GQA data + resumable line-by-line JSONL caches.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from florence_forge.evaluation.gqa.dataset import normalize_gqa_answer  # noqa: E402
from florence_forge.evaluation.gqa.e9_matrix import _paired_bootstrap_em  # noqa: E402
from florence_forge.evaluation.gqa.oracle_evidence import (  # noqa: E402
    build_oracle_evidence,
)
from florence_forge.evaluation.gqa.program_baselines import run_visprog_style  # noqa: E402
from florence_forge.evaluation.gqa.program_parser import parse_gqa_question  # noqa: E402
from florence_forge.evaluation.gqa.semantic_state import (  # noqa: E402
    execute_semantic_program,
    state_from_oracle_evidence,
)

PALIGEMMA_PATH = REPO_ROOT / "models" / "paligemma-3b-mix-224"
QUESTIONS_CACHE = REPO_ROOT / "data" / "gqa" / "_cache" / "val_balanced_questions.json"
IMAGES_PARQUET = REPO_ROOT / "data" / "gqa" / "_cache" / "vikhyatk-gqa-val.parquet"
SCENE_GRAPHS_ZIP = Path("/Users/linxu/datasets/GQA/raw/sceneGraphs.zip")
PRIOR_SPLITS = [
    REPO_ROOT / "data/gqa/val_balanced_seed42_n32/questions.json",
    REPO_ROOT / "data/gqa/val_balanced_holdout_seed20261027_n512/questions.json",
    REPO_ROOT / "data/gqa/val_balanced_dev_seed20261028_n256/questions.json",
    REPO_ROOT / "data/gqa/val_balanced_confirm_seed20261127_n256/questions.json",
]
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "gqa_large_scale_n1000"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _collect_prior_qids() -> set[str]:
    qids: set[str] = set()
    for path in PRIOR_SPLITS:
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            qids.update(str(k) for k in raw.keys())
        elif isinstance(raw, list):
            qids.update(str(r["question_id"]) for r in raw if "question_id" in r)
    return qids


def _prepare_n1000_split(out_dir: Path, n_samples: int = 1000, seed: int = 20261129) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    split_dir = out_dir / "split"
    q_path = split_dir / "questions.json"
    sg_cache = out_dir / "scene_graphs_n1000.json"

    raw_qs = json.loads(q_path.read_text(encoding="utf-8"))
    if isinstance(raw_qs, dict):
        items = [dict(v, question_id=str(k)) for k, v in raw_qs.items()]
    else:
        items = [dict(r, question_id=str(r["question_id"])) for r in raw_qs]

    if sg_cache.is_file():
        sub_sgs = json.loads(sg_cache.read_text(encoding="utf-8"))
    else:
        needed = {str(it["imageId"]) for it in items}
        with zipfile.ZipFile(SCENE_GRAPHS_ZIP) as zf:
            all_sgs: dict[str, Any] = json.loads(zf.read("val_sceneGraphs.json").decode("utf-8"))
        sub_sgs = {iid: all_sgs[iid] for iid in needed if iid in all_sgs}
        sg_cache.write_text(json.dumps(sub_sgs, ensure_ascii=False), encoding="utf-8")
    print(f"[Split] Loaded {len(items)} questions and {len(sub_sgs)} scene graphs from {split_dir}", flush=True)
    return items, sub_sgs


def _run_paligemma(
    items: list[dict[str, Any]],
    prompts: dict[str, str],
    img_dir: Path,
    out_path: Path,
    label: str,
) -> dict[str, str]:
    cached = {str(r["question_id"]): str(r["prediction"]) for r in _load_jsonl(out_path)}
    todo = [it for it in items if it["question_id"] not in cached]
    if todo:
        import torch
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        print(f"[{label}] Running PaliGemma-3B on {len(todo)} questions ({device})...", flush=True)
        processor = AutoProcessor.from_pretrained(str(PALIGEMMA_PATH), local_files_only=True)
        processor.tokenizer.padding_side = "left"
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            str(PALIGEMMA_PATH), dtype=dtype, local_files_only=True
        ).to(device)
        model.eval()

        batch_size = 8
        t0 = time.time()
        done = 0
        with out_path.open("a", encoding="utf-8") as fh:
            for start in range(0, len(todo), batch_size):
                chunk = todo[start : start + batch_size]
                imgs = []
                txts = []
                for it in chunk:
                    with Image.open(img_dir / f"{it['imageId']}.jpg") as im:
                        imgs.append(im.convert("RGB"))
                    txts.append(f"<image>{prompts[it['question_id']]}")
                inputs = processor(text=txts, images=imgs, return_tensors="pt", padding=True).to(device)
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, max_new_tokens=16, do_sample=False)
                gen = out_ids[:, inputs["input_ids"].shape[1] :]
                decoded = processor.batch_decode(gen, skip_special_tokens=True)
                for it, raw in zip(chunk, decoded):
                    qid = it["question_id"]
                    pred = raw.strip()
                    rec = {"question_id": qid, "prediction": pred}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cached[qid] = pred
                fh.flush()
                done += len(chunk)
                if done % 80 < batch_size or done == len(todo):
                    print(
                        f"  [{label} {done}/{len(todo)}] avg={(time.time() - t0) / done:.2f}s/q",
                        flush=True,
                    )
        del model, processor
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return cached


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items, sgs = _prepare_n1000_split(args.out_dir, n_samples=args.n, seed=args.seed)
    img_dir = args.out_dir / "split" / "images"

    # Build Oracle evidence & prompts (zero gold answers)
    direct_prompts: dict[str, str] = {}
    prompted_prompts: dict[str, str] = {}
    evidences: dict[str, dict[str, Any]] = {}
    for it in items:
        qid = it["question_id"]
        q_text = it["question"]
        direct_prompts[qid] = f"answer en {q_text}"
        ev = build_oracle_evidence(
            question_id=qid,
            question=it,
            scene_graphs=sgs,
        )
        evidences[qid] = ev
        ev_str = str(ev.get("evidence_text") or "")
        prompted_prompts[qid] = f"answer en Evidence: {ev_str}\nQuestion: {q_text}"

    direct_preds = _run_paligemma(
        items, direct_prompts, img_dir, args.out_dir / "direct_paligemma.jsonl", "Direct-N1000"
    )
    prompted_preds = _run_paligemma(
        items, prompted_prompts, img_dir, args.out_dir / "prompted_paligemma.jsonl", "Prompted-N1000"
    )

    # Deterministic arms (0 extra VLM calls)
    dir_f, prm_f, cw_f, ow_f, ora_f = [], [], [], [], []
    cw_exec = cw_ok = ow_exec = ow_ok = ora_exec = ora_ok = 0

    for it in items:
        qid = it["question_id"]
        gold = normalize_gqa_answer(it["answer"])
        d_ok = normalize_gqa_answer(direct_preds[qid]) == gold
        p_ok = normalize_gqa_answer(prompted_preds[qid]) == gold
        dir_f.append(d_ok)
        prm_f.append(p_ok)

        st_open = state_from_oracle_evidence(evidences[qid], closed_world=False)
        st_closed = state_from_oracle_evidence(evidences[qid], closed_world=True)
        parsed = parse_gqa_question(it["question"])

        if parsed.status == "parsed" and parsed.program:
            vp = run_visprog_style(st_closed, parsed.program)
            if vp.status == "executed" and vp.answer is not None:
                cw_exec += 1
                ok = normalize_gqa_answer(vp.answer) == gold
                cw_ok += int(ok)
                cw_f.append(ok)
            else:
                cw_f.append(p_ok)

            ow = execute_semantic_program(st_open, parsed.program)
            if ow.status == "executed" and ow.answer is not None:
                ow_exec += 1
                ok = normalize_gqa_answer(ow.answer) == gold
                ow_ok += int(ok)
                ow_f.append(ok)
            else:
                ow_f.append(p_ok)
        else:
            cw_f.append(p_ok)
            ow_f.append(p_ok)

        sem = it.get("semantic") or []
        if sem:
            ora = execute_semantic_program(st_open, sem)
            if ora.status == "executed" and ora.answer is not None:
                ora_exec += 1
                ok = normalize_gqa_answer(ora.answer) == gold
                ora_ok += int(ok)
                ora_f.append(ok)
            else:
                ora_f.append(p_ok)
        else:
            ora_f.append(p_ok)

    n = len(items)
    b_ow_prm = _paired_bootstrap_em(ow_f, prm_f)
    b_ow_cw = _paired_bootstrap_em(ow_f, cw_f)
    b_ow_dir = _paired_bootstrap_em(ow_f, dir_f)
    b_cw_prm = _paired_bootstrap_em(cw_f, prm_f)
    b_ora_prm = _paired_bootstrap_em(ora_f, prm_f)

    summary = {
        "n": n,
        "direct_em": round(100.0 * sum(dir_f) / n, 2),
        "prompted_em": round(100.0 * sum(prm_f) / n, 2),
        "cw_em": round(100.0 * sum(cw_f) / n, 2),
        "cw_exec": cw_exec,
        "cw_prec": round(100.0 * cw_ok / cw_exec, 2) if cw_exec else 0.0,
        "ow_em": round(100.0 * sum(ow_f) / n, 2),
        "ow_exec": ow_exec,
        "ow_prec": round(100.0 * ow_ok / ow_exec, 2) if ow_exec else 0.0,
        "oracle_prog_em": round(100.0 * sum(ora_f) / n, 2),
        "oracle_prog_exec": ora_exec,
        "oracle_prog_prec": round(100.0 * ora_ok / ora_exec, 2) if ora_exec else 0.0,
        "ow_vs_prompted": b_ow_prm,
        "ow_vs_cw": b_ow_cw,
        "ow_vs_direct": b_ow_dir,
        "cw_vs_prompted": b_cw_prm,
        "oracle_prog_vs_prompted": b_ora_prm,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            f"# P2-3: Large-Scale Zero-Overlap GQA Validation (N={n}, PaliGemma-3B)",
            "",
            "| Arm | EM (%) | Executed (Prec) | Δ vs Prompted-VQA (95% CI) | Repairs / Regressions |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| Direct VQA | {summary['direct_em']:.2f}% | 0 (---) | --- | --- |",
            f"| Prompted-VQA | {summary['prompted_em']:.2f}% | 0 (---) | --- | --- |",
            f"| CW-Prog+FB (VisProg) | {summary['cw_em']:.2f}% | {cw_exec} ({summary['cw_prec']:.1f}%) | "
            f"{b_cw_prm['delta_em']*100:+.2f} pp [{b_cw_prm['ci_low']*100:+.2f}, {b_cw_prm['ci_high']*100:+.2f}] | "
            f"+{b_cw_prm['repaired']} / -{b_cw_prm['regressed']} |",
            f"| **OW-K3+FB (Ours)** | **{summary['ow_em']:.2f}%** | {ow_exec} (**{summary['ow_prec']:.1f}%**) | "
            f"**{b_ow_prm['delta_em']*100:+.2f} pp** [{b_ow_prm['ci_low']*100:+.2f}, {b_ow_prm['ci_high']*100:+.2f}] | "
            f"+{b_ow_prm['repaired']} / -{b_ow_prm['regressed']} |",
            f"| OW-K3 (Oracle-Prog) | {summary['oracle_prog_em']:.2f}% | {ora_exec} ({summary['oracle_prog_prec']:.1f}%) | "
            f"{b_ora_prm['delta_em']*100:+.2f} pp [{b_ora_prm['ci_low']*100:+.2f}, {b_ora_prm['ci_high']*100:+.2f}] | "
            f"+{b_ora_prm['repaired']} / -{b_ora_prm['regressed']} |",
            "",
            f"- **Δ(OW-K3+FB − CW-Prog+FB)**: **{b_ow_cw['delta_em']*100:+.2f} pp** "
            f"[{b_ow_cw['ci_low']*100:+.2f}, {b_ow_cw['ci_high']*100:+.2f}] (+{b_ow_cw['repaired']}/-{b_ow_cw['regressed']})",
            f"- **Δ(OW-K3+FB − Direct VQA)**: **{b_ow_dir['delta_em']*100:+.2f} pp** "
            f"[{b_ow_dir['ci_low']*100:+.2f}, {b_ow_dir['ci_high']*100:+.2f}] (+{b_ow_dir['repaired']}/-{b_ow_dir['regressed']})",
        ]
    )
    (args.out_dir / "report.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()

"""Train one mixed-query adapter and compare it with the matched single-task adapters."""
import argparse
import gc
import json
from pathlib import Path
import random

from docs.cases.grounding_followup.run import HERE, ORIGINAL, SEEDS, TASKS, grounding, save_json

PROTOCOL = json.loads((HERE / "joint_protocol.json").read_text())


def training_rows(out):
    selected = []
    for task, spec in TASKS.items():
        members = grounding.read_lines(out / task / "cohort.jsonl")
        for positive in (True, False):
            pool = sorted((r for r in members if r["split"] == "train" and r["arm"] in ("balanced", "shared")
                           and bool(r["target_boxes"]) == positive), key=lambda r: r["id"])
            if len(pool) != 96:
                raise ValueError("Unexpected specialist training pool")
            random.Random(PROTOCOL["sampling_seed"]).shuffle(pool)
            for row in pool[:48]:
                selected.append(dict(row, task=task, prompt="<CAPTION_TO_PHRASE_GROUNDING>" + spec["target"]))
    return sorted(selected, key=lambda r: r["id"])


def models(coco, out, base, weights):
    import torch
    from transformers import set_seed

    original = json.loads((ORIGINAL / "provenance.json").read_text())
    for filename, digest in original["model_files_sha256"].items():
        if grounding.sha(base / filename) != digest:
            raise ValueError(f"Base checkpoint mismatch: {filename}")
    selected = training_rows(out)
    dest = out / "joint"
    dest.mkdir(exist_ok=True)
    grounding.write_lines(dest / "cohort.jsonl", selected)
    for seed in SEEDS:
        set_seed(seed)
        directory = dest / str(seed)
        directory.mkdir(exist_ok=True)
        adapter = weights / "joint" / str(seed)
        print(f"Training joint adapter {seed}", flush=True)
        model = grounding.load_model(base, True)
        grounding.train_model(model, coco, selected.copy(), directory, adapter, seed=seed)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = grounding.load_model(adapter, False)
        for task, spec in TASKS.items():
            rows = grounding.read_lines(out / task / "cohort.jsonl")
            grounding.predict(model, coco, [r for r in rows if r["split"] == "holdout"], out / task,
                              f"joint_{seed}", prompt="<CAPTION_TO_PHRASE_GROUNDING>" + spec["target"])
        del model
        gc.collect()
        torch.cuda.empty_cache()


def score(out):
    cohort = out / "joint" / "cohort.jsonl"
    if grounding.read_lines(cohort) != training_rows(out):
        raise ValueError("Archived joint training cohort differs from sampling protocol")
    result = dict(protocol_sha256=grounding.sha(HERE / "joint_protocol.json"), cohort_sha256=grounding.sha(cohort),
                  seeds={})
    for seed in SEEDS:
        log = out / "joint" / str(seed) / "training.json"
        record = json.loads(log.read_text())
        if record["seed"] != seed or record["batch_size"] != 4 or len(record["losses"]) != 48:
            raise ValueError("Unexpected joint training budget")
        run = dict(tasks={}, training_sha256=grounding.sha(log))
        for task in TASKS:
            pairs = {}
            for ref in ("baseline", f"balanced_{seed}"):
                m, _ = grounding.score(out / task, f"joint_{seed}.jsonl", baseline_file=ref + ".jsonl")
                pairs[ref] = {k: m[k] for k in ("holdout", "paired_f1_delta_95pct_interval",
                                                "cohort_sha256", "prediction_sha256", "select_candidate")}
            run["tasks"][task] = pairs
        run["passes_base_on_both"] = all(task["baseline"]["select_candidate"] for task in run["tasks"].values())
        replace = True
        for task in run["tasks"].values():
            h = task[f"balanced_{seed}"]["holdout"]
            a, b = h["baseline"], h["candidate"]
            replace &= (b["f1"] >= a["f1"] and b["recall"] >= a["recall"] and
                        b["negative_images_with_false_alarms"] <= a["negative_images_with_false_alarms"])
        run["matches_or_exceeds_both_specialists"] = replace
        result["seeds"][str(seed)] = run
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["models", "score"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--coco", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.stage == "models":
        if not all([args.coco, args.model, args.weights]):
            p.error("models requires --coco, --model and --weights")
        models(args.coco, args.out, args.model, args.weights)
    else:
        report = score(args.out)
        path = args.out / "joint_metrics.json"
        if args.verify:
            if report != json.loads(path.read_text()):
                raise ValueError("Archived joint comparisons differ from replay")
            print("All joint comparisons verified.")
        else:
            save_json(path, report)


if __name__ == "__main__":
    main()

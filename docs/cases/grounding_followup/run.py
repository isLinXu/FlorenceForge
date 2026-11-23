"""Replay and reproduce the two COCO grounding experiments from the repository root."""
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import random

from docs.cases.coco_traffic_lights import run as grounding

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "coco_traffic_lights"
PLAN = json.loads((HERE / "protocol.json").read_text())
TASKS = PLAN["tasks"]
SEEDS = PLAN["seeds"]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(coco, out):
    original = grounding.read_lines(ORIGINAL / "cohort.jsonl")
    used_ids = {r["id"] for r in original}
    used_hashes = {r["image_sha256"] for r in original}
    cohorts = {task: [] for task in TASKS}
    for r in original:
        if r["split"] == "train":
            arm = "shared" if r["target_boxes"] else "balanced"
            cohorts["traffic"].append(dict(r, arm=arm))
    hashes = json.loads((ORIGINAL / "provenance.json").read_text())["annotations_sha256"]
    for filename, digest in hashes.items():
        if grounding.sha(coco / "annotations" / filename) != digest:
            raise ValueError(f"COCO annotation mismatch: {filename}")
    for split in ("train", "holdout"):
        source = "train2017" if split == "train" else "val2017"
        data = json.loads((coco / "annotations" / f"instances_{source}.json").read_bytes())
        images = {r["id"]: r for r in data["images"]}
        categories = {r["name"]: r["id"] for r in data["categories"]}
        for task, spec in TASKS.items():
            context = categories[spec["context"]]
            target = categories[spec["target"]]
            boxes = defaultdict(list)
            eligible, crowd = set(), set()
            for a in data["annotations"]:
                key = a["image_id"]
                if a["category_id"] == context and not a["iscrowd"]:
                    eligible.add(key)
                if a["category_id"] == target:
                    if a["iscrowd"]:
                        crowd.add(key)
                    else:
                        boxes[key].append(a["bbox"])
            pool = sorted(eligible - crowd - used_ids)
            random.Random(PLAN["sampling_seed"]).shuffle(pool)
            for positive in (True, False):
                if split == "train" and task == "traffic" and not positive:
                    continue
                need = 64 if split == "holdout" else 96
                arm = "eval" if split == "holdout" else ("positive_only" if task == "traffic" else "balanced")
                for key in pool:
                    if bool(boxes.get(key)) != positive:
                        continue
                    img = images[key]
                    image = Path(source) / img["file_name"]
                    digest = grounding.sha(coco / image)
                    if digest in used_hashes:
                        continue
                    coords = sorted(grounding.normalize_bbox(b, (img["width"], img["height"]), input_format="xywh")
                                    for b in boxes[key])
                    ref = spec["target"] + "".join(f"<loc_{v}>" for box in coords for v in box) if coords else ""
                    cohorts[task].append(dict(id=key, split=split, arm=arm, image=str(image),
                                              image_sha256=digest, target_boxes=coords, reference=ref))
                    used_ids.add(key)
                    used_hashes.add(digest)
                    need -= 1
                    if need == 0:
                        break
                if need:
                    raise ValueError(f"Insufficient examples in {task} {split}")
        del data
    for task, rows in cohorts.items():
        (out / task).mkdir(parents=True, exist_ok=True)
        grounding.write_lines(out / task / "cohort.jsonl", sorted(rows, key=lambda r: r["id"]))


def experiments(task):
    for seed in SEEDS:
        for recipe in (("balanced", "positive_only") if task == "traffic" else ("balanced",)):
            yield recipe, seed


def run_models(coco, out, model_path, weights):
    import torch
    from transformers import set_seed

    original = json.loads((ORIGINAL / "provenance.json").read_text())
    for filename, digest in original["model_files_sha256"].items():
        if grounding.sha(model_path / filename) != digest:
            raise ValueError(f"Base checkpoint mismatch: {filename}")
    rows = {t: grounding.read_lines(out / t / "cohort.jsonl") for t in TASKS}

    def evaluate(path, task, name):
        model = grounding.load_model(path, False)
        grounding.predict(model, coco, [r for r in rows[task] if r["split"] == "holdout"], out / task,
                          name, prompt="<CAPTION_TO_PHRASE_GROUNDING>" + TASKS[task]["target"])
        del model
        gc.collect()
        torch.cuda.empty_cache()

    for task in TASKS:
        evaluate(model_path, task, "baseline")
    for task in TASKS:
        for recipe, seed in experiments(task):
            name = f"{recipe}_{seed}"
            log_dir = out / task / name
            log_dir.mkdir(exist_ok=True)
            adapter = weights / task / name
            train = [r for r in rows[task] if r["split"] == "train" and r["arm"] in (recipe, "shared")]
            if len(train) != 192:
                raise ValueError(f"Incorrect training budget for {task} {name}")
            print(f"Training {task} {name}", flush=True)
            set_seed(seed)
            model = grounding.load_model(model_path, True)
            grounding.train_model(model, coco, train, log_dir, adapter, seed=seed,
                                  prompt="<CAPTION_TO_PHRASE_GROUNDING>" + TASKS[task]["target"])
            del model
            gc.collect()
            torch.cuda.empty_cache()
            evaluate(adapter, task, name)
            if seed == SEEDS[0] and recipe == "balanced":
                other = "cup" if task == "traffic" else "traffic"
                evaluate(adapter, other, f"from_{task}_{seed}")


def score(out):
    report = {"protocol_sha256": grounding.sha(HERE / "protocol.json"), "comparisons": {}}
    for task in TASKS:
        members = grounding.read_lines(out / task / "cohort.jsonl")
        counts = {r["id"]: len(r["target_boxes"]) for r in members if r["split"] == "holdout"}
        pairs = [("baseline", f"{recipe}_{seed}") for recipe, seed in experiments(task)]
        if task == "traffic":
            pairs.extend((f"positive_only_{s}", f"balanced_{s}") for s in SEEDS)
        other = "cup" if task == "traffic" else "traffic"
        pairs.append(("baseline", f"from_{other}_{SEEDS[0]}"))
        table = {}
        for base, candidate in pairs:
            result, cases = grounding.score(out / task, candidate + ".jsonl", baseline_file=base + ".jsonl")
            table[f"{base}__{candidate}"] = {k: result[k] for k in
                ("cohort_sha256", "prediction_sha256", "holdout", "select_candidate", "paired_f1_delta_95pct_interval")}
            for role in ("baseline", "candidate"):
                per_image = {c["id"]: c[role] for c in cases}
                summary = result["holdout"][role]
                if summary["true_positives"] + summary["false_negatives"] != sum(counts.values()):
                    raise ValueError("Scored reference count disagrees with the frozen boxes")
                slices = {}
                for group, group_ids in (
                    ("empty", [i for i, n in counts.items() if n == 0]),
                    ("single", [i for i, n in counts.items() if n == 1]),
                    ("multiple", [i for i, n in counts.items() if n > 1]),
                ):
                    slices[group] = dict(images=len(group_ids), reference_boxes=sum(counts[i] for i in group_ids),
                        images_without_predictions=sum(per_image[i]["true_positives"] + per_image[i]["false_positives"] == 0
                                                       for i in group_ids),
                        matched_boxes=sum(per_image[i]["true_positives"] for i in group_ids))
                summary["by_target_count"] = slices
        report["comparisons"][task] = table
        for recipe, seed in experiments(task):
            key = f"{recipe}_{seed}"
            path = out / task / key / "training.json"
            log = json.loads(path.read_text())
            if log["seed"] != seed or len(log["losses"]) != 48 or log["batch_size"] != 4:
                raise ValueError(f"Training record disagrees with protocol: {task} {key}")
            report.setdefault("training_sha256", {}).setdefault(task, {})[key] = grounding.sha(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "models", "score"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coco", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.stage == "score":
        metrics = score(args.out)
        path = args.out / "metrics.json"
        if args.verify:
            if json.loads(path.read_text()) != metrics:
                raise ValueError("Archived scores differ from replay")
            print("All archived comparisons verified.")
        else:
            save_json(path, metrics)
    elif args.stage == "prepare" and args.coco:
        prepare(args.coco, args.out)
    elif args.stage == "models" and args.coco and args.model and args.weights:
        run_models(args.coco, args.out, args.model, args.weights)
    else:
        parser.error("prepare requires --coco; models requires --coco, --model and --weights")


if __name__ == "__main__":
    main()

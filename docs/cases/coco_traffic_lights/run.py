"""Reproduce the single-class COCO traffic-light grounding case in docs/cases."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from florence_forge.core.visual_primitives import normalize_bbox
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

SEED = 314159
LABEL = "traffic light"
PROMPT = "<CAPTION_TO_PHRASE_GROUNDING>" + LABEL
BATCH = 4


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare(root, out):
    manifest = []
    for source in ("train2017", "val2017"):
        data = json.loads((root / "annotations" / f"instances_{source}.json").read_bytes())
        cars, crowd, boxes = set(), set(), defaultdict(list)
        categories = {cat["name"]: cat["id"] for cat in data["categories"]}
        for ann in data["annotations"]:
            key = ann["image_id"]
            if ann["category_id"] == categories["car"] and not ann["iscrowd"]:
                cars.add(key)
            if ann["category_id"] == categories[LABEL]:
                if ann["iscrowd"]:
                    crowd.add(key)
                else:
                    boxes[key].append(ann["bbox"])
        images = {img["id"]: img for img in data["images"]}
        ids = sorted(cars - crowd)
        random.Random(SEED).shuffle(ids)
        for positive in (True, False):
            pool = [i for i in ids if bool(boxes.get(i)) == positive]
            splits = [("train", 96), ("dev", 12)] if source == "train2017" else [("holdout", 32)]
            for split, n in splits:
                selected, pool = pool[:n], pool[n:]
                if len(selected) != n:
                    raise ValueError(f"Insufficient {source} examples")
                for key in selected:
                    img = images[key]
                    image = Path(source) / img["file_name"]
                    coords = sorted(normalize_bbox(box, (img["width"], img["height"]), input_format="xywh")
                                    for box in boxes[key])
                    reference = LABEL + "".join(f"<loc_{v}>" for box in coords for v in box) if coords else ""
                    manifest.append(dict(id=key, split=split, image=str(image), image_sha256=sha(root / image),
                                         target_boxes=coords, reference=reference))
    for name in ("id", "image_sha256"):
        if len({r[name] for r in manifest}) != len(manifest):
            raise ValueError(f"Duplicate {name} across the selected cohort")
    write_lines(out / "cohort.jsonl", sorted(manifest, key=lambda row: row["id"]))


def load_model(path, train):
    from florence_forge.core.config import LoRAConfig, ModelConfig
    from florence_forge.core.model import Florence2MultiTaskModel

    return Florence2MultiTaskModel(ModelConfig(
        model_name=str(path.resolve()), device="cuda:0", device_map="none", torch_dtype="bfloat16",
        use_lora=train, lora_config=LoRAConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                               modules_to_save=[], lora_dropout=0.0),
    )).load()


def encode(model, root, rows, prompt=PROMPT):
    from PIL import Image

    images = []
    for row in rows:
        path = root / row["image"]
        if sha(path) != row["image_sha256"]:
            raise ValueError(f"Image changed: {path}")
        with Image.open(path) as img:
            images.append(img.convert("RGB"))
    return model.processor(images=images, text=[row.get("prompt", prompt) for row in rows], return_tensors="pt", padding=True)


def train_model(model, root, rows, out, adapter, *, seed=SEED, prompt=PROMPT):
    import torch

    rng = random.Random(seed)
    rng.shuffle(rows)
    model.model.train()
    params = [p for p in model.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    losses = []
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        inputs = encode(model, root, batch, prompt)
        targets = model.processor.tokenizer([r["reference"] for r in batch], padding=True, return_tensors="pt")
        labels = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inputs, labels=labels).loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if len(losses) % 8 == 0:
            print("train step", len(losses), "loss", losses[-1], flush=True)
    model.save_pretrained(str(adapter))
    (out / "training.json").write_text(json.dumps(dict(seed=seed, batch_size=BATCH, lr=2e-4,
        trainable_parameters=sum(p.numel() for p in params), losses=losses,
        adapter_sha256=sha(adapter / "adapter_model.safetensors")), indent=2) + "\n")


def predict(model, root, rows, out, name, *, prompt=PROMPT):
    import torch

    model.model.eval()
    records = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(rows), BATCH):
            batch = rows[i:i + BATCH]
            ids = model.generate(**encode(model, root, batch, prompt), num_beams=1, do_sample=False,
                                 use_cache=True, max_new_tokens=128)
            texts = model.processor.batch_decode(ids, skip_special_tokens=False)
            for row, text in zip(batch, texts, strict=True):
                records.append(dict(id=row["id"], image_sha256=row["image_sha256"], prediction=text))
    write_lines(out / f"{name}.jsonl", records)


def paired_f1_interval(rows, cases):
    """Resample images together across models and keep the two strata balanced."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    totals = np.zeros((10000, 2, 3), dtype=np.int64)
    for positive in (True, False):
        ids = [r["id"] for r in rows if r["split"] == "holdout" and bool(r["target_boxes"]) == positive]
        counts = np.array([[[cases[key][model][field] for field in
                           ("true_positives", "false_positives", "false_negatives")]
                           for model in ("baseline", "candidate")] for key in ids])
        samples = rng.integers(len(ids), size=(len(totals), len(ids)))
        totals += counts[samples].sum(axis=1)
    tp, fp, fn = totals.transpose(2, 0, 1)
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)
    return np.quantile(f1[:, 1] - f1[:, 0], [0.025, 0.975]).tolist()


def score(out, candidate_file="candidate.jsonl", *, baseline_file="baseline.jsonl"):
    rows = read_lines(out / "cohort.jsonl")
    eval_rows = [row for row in rows if row["split"] != "train"]
    if len({r["id"] for r in rows}) != len(rows) or len({r["image_sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate cohort member")
    report = {"cohort_sha256": sha(out / "cohort.jsonl"), "prediction_sha256": {}}
    cases = {}
    for name in ("baseline", "candidate"):
        path = out / (candidate_file if name == "candidate" else baseline_file)
        report["prediction_sha256"][name] = sha(path)
        preds = read_lines(path)
        if [(p["id"], p["image_sha256"]) for p in preds] != [(r["id"], r["image_sha256"]) for r in eval_rows]:
            raise ValueError(f"{name} predictions do not match the frozen evaluation cohort")
        for split in ("dev", "holdout"):
            calc = DetectionMetrics()
            negative_images = false_alarm_images = 0
            for row, pred in zip(eval_rows, preds, strict=True):
                if row["split"] != split:
                    continue
                text = pred["prediction"]
                calc.add_batch([text], [row["reference"]])
                single = DetectionMetrics()
                single.add_batch([text], [row["reference"]])
                metrics = single.compute()
                if not row["target_boxes"]:
                    negative_images += 1
                    false_alarm_images += int(metrics["false_positives"] > 0)
                case = cases.setdefault(row["id"], {"id": row["id"], "split": split})
                case[name] = {k: metrics[k] for k in ("true_positives", "false_positives", "false_negatives")}
            report.setdefault(split, {})[name] = {
                **calc.compute(), "images": len(calc.references), "negative_images": negative_images,
                "negative_images_with_false_alarms": false_alarm_images,
            }
    a, b = (report["holdout"][name] for name in ("baseline", "candidate"))
    report["select_candidate"] = (b["f1"] > a["f1"] and b["recall"] >= a["recall"]
        and b["negative_images_with_false_alarms"] <= a["negative_images_with_false_alarms"])
    report["paired_f1_delta_95pct_interval"] = paired_f1_interval(rows, cases)
    return report, list(cases.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "baseline", "train", "candidate", "score"])
    parser.add_argument("--verify", action="store_true", help="Recompute and compare saved scores without writing")
    parser.add_argument("--coco", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.verify and args.stage != "score":
        parser.error("--verify is only supported with score")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "score":
        report, cases = score(out)
        if args.verify:
            if report != json.loads((out / "metrics.json").read_text()) or cases != read_lines(out / "cases.jsonl"):
                raise ValueError("Saved report differs from replay")
            if (out / "candidate_retrained.jsonl").is_file():
                repeat, _ = score(out, "candidate_retrained.jsonl")
                provenance = json.loads((out / "provenance.json").read_text())
                if repeat != provenance["independent_retrain"]["report"]:
                    raise ValueError("Independent retrain differs from archived report")
            print("Verified saved reports and all primary per-image counts")
            return
        (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(out / "cases.jsonl", cases)
        return
    if args.coco is None:
        parser.error("--coco is required for this stage")
    if args.stage == "prepare":
        prepare(args.coco, out)
        return
    if args.stage in ("baseline", "train") and not args.model:
        parser.error("--model must point to the Florence base checkpoint")
    if args.stage in ("train", "candidate") and not args.adapter:
        parser.error("--adapter is required for this stage")

    from transformers import set_seed
    set_seed(SEED)
    rows = read_lines(out / "cohort.jsonl")
    if args.stage == "train":
        train_model(load_model(args.model, True), args.coco, [r for r in rows if r["split"] == "train"],
                    out, args.adapter)
    else:
        path = args.model if args.stage == "baseline" else args.adapter
        predict(load_model(path, False), args.coco, [r for r in rows if r["split"] != "train"], out, args.stage)


if __name__ == "__main__":
    main()

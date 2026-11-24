"""Reproject and evaluate fixed crop outputs against full-image labels."""
import argparse
import json
import math
from pathlib import Path

from docs.cases.coco_traffic_lights.run import read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import parse
from florence_forge.core.visual_primitives import validate_normalized_bbox
from florence_forge.evaluation._detection_scoring import pairwise_iou
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "agentic_abstention_mining"
FIELDS = ("true_positives", "false_positives", "false_negatives")


def reproject(box, rect, size):
    x0, y0, x1, y1 = rect
    w, h = size
    mapped = [round((x0 + box[0] / 999 * (x1 - x0)) / w * 999),
              round((y0 + box[1] / 999 * (y1 - y0)) / h * 999),
              round((x0 + box[2] / 999 * (x1 - x0)) / w * 999),
              round((y0 + box[3] / 999 * (y1 - y0)) / h * 999)]
    if not validate_normalized_bbox(mapped):
        raise ValueError("invalid reprojected box")
    return mapped


def combined_crops(record):
    w, h = record["image_size"]
    if len(record["crops"]) != 4 or w <= 0 or h <= 0:
        raise ValueError("invalid crop count or image dimensions")
    expected = [[math.floor(w*x0), math.floor(h*y0), min(w, math.ceil(w*x1)), min(h, math.ceil(h*y1))]
                for y0, y1 in ((0, .6), (.4, 1)) for x0, x1 in ((0, .6), (.4, 1))]
    retained = []
    for crop, rect in zip(record["crops"], expected, strict=True):
        if crop["error"] or crop["rect"] != rect:
            raise ValueError("crop failure or rectangle mismatch")
        for item in parse(crop["raw"]):
            box = reproject(item["bbox"], rect, [w, h])
            if retained and (pairwise_iou([box], [v["bbox"] for v in retained])[0] >= .5).any():
                continue
            retained.append({"label": "traffic light", "bbox": box})
    return retained


def run():
    provenance = json.loads((HERE / "collection_provenance.json").read_text())
    if (sha(HERE / "protocol.json") != provenance["protocol_sha256"]
            or sha(SOURCE / "cases.jsonl") != provenance["source_cases_sha256"]
            or sha(SOURCE / "records.jsonl") != provenance["source_records_sha256"]):
        raise ValueError("input mismatch")
    cohort = {r["id"]: r for r in read_lines(SOURCE / "cohort.jsonl")}
    prior = {r["id"]: r for r in read_lines(SOURCE / "records.jsonl")}
    cases, records = read_lines(SOURCE / "cases.jsonl"), read_lines(HERE / "records.jsonl")
    if [(r["id"], r["image_sha256"]) for r in cases] != [(r["id"], r["image_sha256"]) for r in records]:
        raise ValueError("cohort mismatch")
    metrics = {k: DetectionMetrics() for k in ("adapter", "base", "crops")}
    results, invalid = [], []
    for case, record in zip(cases, records, strict=True):
        row = cohort[case["id"]]; orig = prior[case["id"]]
        try:
            if orig["adapter"]["error"] or orig["base"]["error"]:
                raise ValueError("model error")
            predictions = {"adapter": parse(orig["adapter"]["raw"]), "base": parse(orig["base"]["raw"]),
                           "crops": combined_crops(record)}
            if predictions["adapter"]:
                raise ValueError("primary output is not empty")
        except (ValueError, TypeError) as exc:
            invalid.append({"id": case["id"], "reason": str(exc)}); continue
        ref = json.dumps([{"label": "traffic light", "bbox": b} for b in row["target_boxes"]])
        result = {"id": case["id"], "image_sha256": case["image_sha256"], "predictions": predictions}
        for name, boxes in predictions.items():
            pred = json.dumps(boxes); metrics[name].add_batch([pred], [ref])
            one = DetectionMetrics(); one.add_batch([pred], [ref]); val = one.compute()
            result[name] = {k: val[k] for k in FIELDS}
        results.append(result)
    report = {"protocol_sha256": sha(HERE / "protocol.json"), "records_sha256": sha(HERE / "records.jsonl"),
              "images": len(cases), "valid_images": len(results), "invalid": invalid,
              "crop_calls": sum(len(r["crops"]) for r in records),
              "scores": {k: m.compute() for k, m in metrics.items()}}
    return report, results


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--verify", action="store_true"); args = p.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "metrics.json").read_text()) or cases != read_lines(HERE / "cases.jsonl"):
            raise ValueError("result mismatch")
        print("Crop recovery verified")
    else:
        if (HERE / "metrics.json").exists() or (HERE / "cases.jsonl").exists():
            raise FileExistsError("preserve results")
        (HERE / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "cases.jsonl", cases)
        print(json.dumps(report, indent=2))

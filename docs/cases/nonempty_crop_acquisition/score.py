"""Score fixed nonempty crop-acquisition policies on a diagnostic sample."""
import argparse
import json
import statistics
from pathlib import Path

from docs.cases.agentic_crop_recovery.score import combined_crops
from docs.cases.coco_traffic_lights.run import paired_f1_interval, read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import parse
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.deployment.grounding_fusion import gated_box_fusion
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "crop_recovery_validation"
FIELDS = ("true_positives", "false_positives", "false_negatives")


def run():
    frozen = json.loads((HERE / "selection_provenance.json").read_text())
    collection = json.loads((HERE / "collection_provenance.json").read_text())
    for key, path in (("protocol_sha256", HERE / "protocol.json"), ("cohort_sha256", HERE / "cohort.jsonl"),
                      ("source_cohort_sha256", SOURCE / "cohort.jsonl"), ("source_records_sha256", SOURCE / "records.jsonl"),
                      ("crop_protocol_sha256", HERE.parent / "agentic_crop_recovery/protocol.json")):
        if sha(path) != frozen[key]:
            raise ValueError("frozen input mismatch")
    if sha(HERE / "selection_provenance.json") != collection["selection_sha256"]:
        raise ValueError("collection mismatch")
    rows, records = read_lines(HERE / "cohort.jsonl"), read_lines(HERE / "records.jsonl")
    old = {r["id"]: r for r in read_lines(SOURCE / "records.jsonl")}
    if [(r["id"], r["image_sha256"]) for r in rows] != [(r["id"], r["image_sha256"]) for r in records]:
        raise ValueError("records mismatch")
    names = ("adapter", "crop_nonempty", "crop_k1")
    metrics = {n: DetectionMetrics() for n in names}; alarms = dict.fromkeys(names, 0)
    calls = dict.fromkeys(names, 0); times = {n: [] for n in names}
    cases, pairs, valid, invalid = [], {}, [], []
    for row, record in zip(rows, records, strict=True):
        prior = old[row["id"]]
        try:
            if prior["image_sha256"] != row["image_sha256"] or prior["primary"]["error"] or prior["issue"]:
                raise ValueError("invalid primary")
            primary = parse(prior["primary"]["raw"])
            if primary:
                crops = combined_crops(record)
                fused = gated_box_fusion(crops, primary)
            else:
                if record["crops"]:
                    raise ValueError("unexpected crop call")
                fused = primary
        except (ValueError, TypeError) as exc:
            invalid.append({"id": row["id"], "reason": str(exc)}); continue
        valid.append(dict(row, split="holdout")); pairs[row["id"]] = {}
        case = {"id": row["id"], "image_sha256": row["image_sha256"], "positive": bool(row["target_boxes"]),
                "primary_count": len(primary)}
        ref = json.dumps([{"label": "traffic light", "bbox": b} for b in row["target_boxes"]])
        for name, boxes, use in (("adapter", primary, False), ("crop_nonempty", fused, bool(primary)),
                                 ("crop_k1", fused if len(primary) == 1 else primary, len(primary) == 1)):
            pred = json.dumps(boxes); metrics[name].add_batch([pred], [ref])
            one = DetectionMetrics(); one.add_batch([pred], [ref]); result = one.compute()
            pairs[row["id"]][name] = case[name] = {f: result[f] for f in FIELDS}
            alarms[name] += int(not row["target_boxes"] and result["false_positives"] > 0)
            calls[name] += 1 + 4 * int(use)
            times[name].append(prior["primary"]["seconds"] + (sum(c["seconds"] for c in record["crops"]) if use else 0))
        cases.append(case)
    if not any(r["target_boxes"] for r in valid) or not any(not r["target_boxes"] for r in valid):
        raise ValueError("missing valid stratum")
    comparisons = {}
    for candidate in ("crop_nonempty", "crop_k1"):
        pair = {key: {"baseline": data["adapter"], "candidate": data[candidate]} for key, data in pairs.items()}
        comparisons[candidate] = {"f1_delta_95pct": paired_f1_interval(valid, pair), **paired_intervals(valid, pair)}
    report = {"protocol_sha256": sha(HERE / "protocol.json"), "records_sha256": sha(HERE / "records.jsonl"),
              "images": len(rows), "valid_images": len(valid), "invalid": invalid,
              "scores": {name: {**metrics[name].compute(), "negative_alarm_images": alarms[name],
                                  "model_calls": calls[name], "estimated_mean_model_call_seconds": statistics.mean(times[name])}
                         for name in names}, "comparisons": comparisons}
    return report, cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--verify", action="store_true"); args = p.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "metrics.json").read_text()) or cases != read_lines(HERE / "cases.jsonl"):
            raise ValueError("result mismatch")
        print("Nonempty crop acquisition verified")
    else:
        if (HERE / "metrics.json").exists() or (HERE / "cases.jsonl").exists():
            raise FileExistsError("preserve results")
        (HERE / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "cases.jsonl", cases)
        print(json.dumps(report, indent=2))

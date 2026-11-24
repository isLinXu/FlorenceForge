"""Evaluate all three fixed recovery policies on matched valid images."""
import argparse
import json
import statistics
from pathlib import Path

from docs.cases.agentic_crop_recovery.score import combined_crops
from docs.cases.coco_traffic_lights.run import paired_f1_interval, read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import parse
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
CASES = HERE.parent
FIELDS = ("true_positives", "false_positives", "false_negatives")


def run():
    selection = json.loads((HERE / "selection_provenance.json").read_text())
    collection = json.loads((HERE / "collection_provenance.json").read_text())
    for key, path in (("cohort_sha256", HERE / "cohort.jsonl"), ("protocol_sha256", HERE / "protocol.json"),
                      ("crop_protocol_sha256", CASES / "agentic_crop_recovery/protocol.json")):
        if sha(path) != selection[key]:
            raise ValueError("selection mismatch")
    if sha(HERE / "selection_provenance.json") != collection["selection_sha256"]:
        raise ValueError("collection mismatch")
    rows, records = read_lines(HERE / "cohort.jsonl"), read_lines(HERE / "records.jsonl")
    if [(r["id"], r["image_sha256"]) for r in rows] != [(r["id"], r["image_sha256"]) for r in records]:
        raise ValueError("incomplete or misaligned records")
    names = ("adapter", "base_recovery", "crop_recovery")
    metrics = {n: DetectionMetrics() for n in names}; alarms = dict.fromkeys(names, 0)
    calls = dict.fromkeys(names, 0); times = {n: [] for n in names}
    pairs, cases, valid, invalid = {}, [], [], []
    empty_pos = empty_neg = 0
    for row, record in zip(rows, records, strict=True):
        try:
            if record["issue"] or record["primary"]["error"]:
                raise ValueError("primary failure")
            primary = parse(record["primary"]["raw"])
            if not primary:
                if record["base"] is None or record["base"]["error"]:
                    raise ValueError("base failure")
                base = parse(record["base"]["raw"]); crops = combined_crops(record)
            else:
                if record["base"] is not None or record["crops"]:
                    raise ValueError("unexpected action")
                base = crops = primary
        except (ValueError, TypeError) as exc:
            invalid.append({"id": row["id"], "reason": str(exc)}); continue
        empty_pos += int(not primary and bool(row["target_boxes"]))
        empty_neg += int(not primary and not row["target_boxes"])
        valid.append(dict(row, split="holdout")); pairs[row["id"]] = {}
        case = {"id": row["id"], "image_sha256": row["image_sha256"], "positive": bool(row["target_boxes"]),
                "primary_empty": not primary}
        ref = json.dumps([{"label": "traffic light", "bbox": b} for b in row["target_boxes"]])
        for name, boxes in (("adapter", primary), ("base_recovery", base), ("crop_recovery", crops)):
            pred = json.dumps(boxes); metrics[name].add_batch([pred], [ref])
            one = DetectionMetrics(); one.add_batch([pred], [ref]); score = one.compute()
            pairs[row["id"]][name] = case[name] = {k: score[k] for k in FIELDS}
            alarms[name] += int(not row["target_boxes"] and score["false_positives"] > 0)
            extra = (1 if name == "base_recovery" else 4 if name == "crop_recovery" else 0) if not primary else 0
            calls[name] += 1 + extra
            duration = record["primary"]["seconds"]
            if extra == 1:
                duration += record["base"]["seconds"]
            elif extra == 4:
                duration += sum(c["seconds"] for c in record["crops"])
            times[name].append(duration)
        cases.append(case)
    if not any(r["target_boxes"] for r in valid) or not any(not r["target_boxes"] for r in valid):
        raise ValueError("missing valid positive or negative stratum")
    comparisons = {}
    for candidate in ("base_recovery", "crop_recovery"):
        paired = {key: {"baseline": pair["adapter"], "candidate": pair[candidate]} for key, pair in pairs.items()}
        comparisons[candidate] = {"f1_delta_95pct": paired_f1_interval(valid, paired), **paired_intervals(valid, paired)}
    report = {"protocol_sha256": sha(HERE / "protocol.json"), "records_sha256": sha(HERE / "records.jsonl"),
              "images": len(rows), "valid_images": len(valid), "invalid": invalid,
              "valid_positives": sum(bool(r["target_boxes"]) for r in valid),
              "valid_negatives": sum(not r["target_boxes"] for r in valid),
              "primary_empty_positive": empty_pos, "primary_empty_negative": empty_neg,
              "scores": {n: {**metrics[n].compute(), "negative_alarm_images": alarms[n],
                              "model_calls": calls[n], "estimated_mean_model_call_seconds": statistics.mean(times[n])}
                         for n in names}, "comparisons": comparisons}
    return report, cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--verify", action="store_true"); args = p.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "metrics.json").read_text()) or cases != read_lines(HERE / "cases.jsonl"):
            raise ValueError("results mismatch")
        print("Paired recovery evaluation verified")
    else:
        if (HERE / "metrics.json").exists() or (HERE / "cases.jsonl").exists():
            raise FileExistsError("preserve results")
        (HERE / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "cases.jsonl", cases)
        print(json.dumps(report, indent=2))

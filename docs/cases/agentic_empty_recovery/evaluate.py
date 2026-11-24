"""Evaluate base-model rescue of empty primary grounding outputs."""
import argparse
import json
from pathlib import Path

from docs.cases.coco_traffic_lights.run import paired_f1_interval, read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import parse
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "evidence_trajectories"
LABEL = "traffic light"
FIELDS = ("true_positives", "false_positives", "false_negatives")


def load():
    cohort, records = read_lines(SOURCE / "cohort.jsonl"), read_lines(SOURCE / "predictions.jsonl")
    if [(r["id"], r["image_sha256"], r["split"]) for r in cohort] != [
            (r["id"], r["image_sha256"], r["split"]) for r in records]:
        raise ValueError("cohort mismatch")
    splits = {"development": [], "test": []}
    for row, record in zip(cohort, records, strict=True):
        if any(record["actions"][name]["error"] for name in ("base", "adapter")):
            raise ValueError(f"model error on {row['id']}")
        splits[row["split"]].append((row, parse(record["actions"]["adapter"]["raw"]),
                                     parse(record["actions"]["base"]["raw"])))
    return splits


def evaluate(examples, threshold):
    metrics = {n: DetectionMetrics() for n in ("baseline", "candidate")}
    alarms = dict.fromkeys(metrics, 0)
    calls, pairs, cases = 0, {}, []
    for row, primary, base in examples:
        use_base = threshold is not None and not primary
        recovered = bool(use_base and len(base) >= threshold)
        outputs = {"baseline": primary, "candidate": base if recovered else primary}
        calls += 1 + int(use_base)
        ref = json.dumps([{"label": LABEL, "bbox": b} for b in row["target_boxes"]])
        case = {"id": row["id"], "image_sha256": row["image_sha256"],
                "primary_empty": not primary, "base_called": use_base, "recovered": recovered}
        pairs[row["id"]] = {}
        for name, boxes in outputs.items():
            pred = json.dumps(boxes)
            metrics[name].add_batch([pred], [ref])
            one = DetectionMetrics(); one.add_batch([pred], [ref]); values = one.compute()
            case[name] = pairs[row["id"]][name] = {k: values[k] for k in FIELDS}
            alarms[name] += int(not row["target_boxes"] and values["false_positives"] > 0)
        cases.append(case)
    results = {name: {**calc.compute(), "negative_alarm_images": alarms[name]} for name, calc in metrics.items()}
    return results, calls, cases, pairs


def run():
    splits = load()
    options = []
    for threshold in (1, 2, 3, 4, 5):
        values, calls, _, _ = evaluate(splits["development"], threshold)
        base, candidate = values["baseline"], values["candidate"]
        options.append({"minimum_base_boxes": threshold, "calls": calls, "scores": candidate,
                        "eligible": candidate["true_positives"] > base["true_positives"]
                        and candidate["negative_alarm_images"] <= base["negative_alarm_images"]})
    eligible = [o for o in options if o["eligible"]]
    selected = max(eligible, key=lambda o: (o["scores"]["f1"], o["scores"]["true_positives"],
                                           -o["scores"]["false_positives"], -o["calls"],
                                           o["minimum_base_boxes"])) if eligible else None
    threshold = selected["minimum_base_boxes"] if selected else None
    values, calls, cases, pairs = evaluate(splits["test"], threshold)
    rows = [dict(row, split="holdout") for row, _, _ in splits["test"]]
    report = {"protocol_sha256": sha(HERE / "protocol.json"),
              "cohort_sha256": sha(SOURCE / "cohort.jsonl"),
              "predictions_sha256": sha(SOURCE / "predictions.jsonl"),
              "development_options": options, "selected_threshold": threshold,
              "test": {"images": len(rows), "calls": calls, "scores": values,
                       "positive_empty_primary": sum(bool(row["target_boxes"]) and not primary
                                                     for row, primary, _ in splits["test"]),
                       "f1_delta_95pct": paired_f1_interval(rows, pairs), **paired_intervals(rows, pairs)}}
    return report, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--verify", action="store_true"); args = parser.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "metrics.json").read_text()) or cases != read_lines(HERE / "cases.jsonl"):
            raise ValueError("report mismatch")
        print("Selection and recovery replay verified")
    else:
        if (HERE / "metrics.json").exists() or (HERE / "cases.jsonl").exists():
            raise FileExistsError("preserve existing results")
        (HERE / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "cases.jsonl", cases)
        print(json.dumps(report, indent=2))

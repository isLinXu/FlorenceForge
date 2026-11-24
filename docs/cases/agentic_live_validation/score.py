"""Score the frozen live comparison without rerunning or overwriting models."""
import argparse
import json
import re
import statistics
from pathlib import Path

from docs.cases.coco_traffic_lights.run import paired_f1_interval, read_lines, sha, write_lines
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.evaluation.structured_vp_decoder import FlorenceNativeDetectionParser
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
FIELDS = ("true_positives", "false_positives", "false_negatives")
LABEL = "traffic light"


def run():
    rows, records = read_lines(HERE / "cohort.jsonl"), read_lines(HERE / "records.jsonl")
    protocol = json.loads((HERE / "protocol.json").read_text())
    provenance = json.loads((HERE / "collection_provenance.json").read_text())
    if (sha(HERE / "cohort.jsonl") != protocol["cohort_sha256"]
            or sha(HERE / "protocol.json") != provenance["protocol_sha256"]
            or [(x["id"], x["image_sha256"]) for x in rows] !=
               [(x["id"], x["image_sha256"]) for x in records]):
        raise ValueError("study inputs mismatch")
    metrics = {name: DetectionMetrics() for name in ("baseline", "candidate")}
    alarms = dict.fromkeys(metrics, 0)
    pairs, valid, cases, invalid = {}, [], [], []
    parser = FlorenceNativeDetectionParser()
    for row, record in zip(rows, records, strict=True):
        result = record["result"]
        calls = result["calls"]
        if not calls or any(call.get("error") for call in calls):
            invalid.append({"id": row["id"], "reason": "model call failed"})
            continue
        parsed = []
        bad = False
        for call in calls:
            raw = call["raw_output"]
            boxes = parser.parse(raw, default_label=LABEL)
            if (len(re.findall(r"<loc_\d+>", raw)) != len(boxes) * 4
                    or not raw.replace("<pad>", "").rstrip().endswith("</s>")):
                bad = True
            parsed.append([x["bbox"] for x in boxes])
        observation = result["observations"].get("grounding")
        if bad or observation is None:
            invalid.append({"id": row["id"], "reason": "invalid or incomplete output"})
            continue
        valid.append(dict(row, split="holdout"))
        pairs[row["id"]] = {}
        case = {"id": row["id"], "positive": bool(row["target_boxes"]), "calls": len(calls)}
        for name, boxes in (("baseline", parsed[0]), ("candidate", observation["boxes"])):
            prediction = json.dumps([{"label": LABEL, "bbox": b} for b in boxes])
            reference = json.dumps([{"label": LABEL, "bbox": b} for b in row["target_boxes"]])
            metrics[name].add_batch([prediction], [reference])
            one = DetectionMetrics(); one.add_batch([prediction], [reference])
            score = one.compute()
            pairs[row["id"]][name] = {k: score[k] for k in FIELDS}
            case[name] = pairs[row["id"]][name]
            alarms[name] += int(not row["target_boxes"] and score["false_positives"] > 0)
        cases.append(case)
    if not any(r["target_boxes"] for r in valid) or not any(not r["target_boxes"] for r in valid):
        raise ValueError("missing valid positive or negative stratum")
    scores = {name: {**calc.compute(), "negative_alarm_images": alarms[name]} for name, calc in metrics.items()}
    report = {"cohort_sha256": sha(HERE / "cohort.jsonl"), "protocol_sha256": sha(HERE / "protocol.json"),
              "records_sha256": sha(HERE / "records.jsonl"), "images": len(rows), "valid_images": len(valid),
              "invalid": invalid, "scores": scores, "paired_f1_delta_95pct": paired_f1_interval(valid, pairs),
              **paired_intervals(valid, pairs), "total_calls": sum(len(r["result"]["calls"]) for r in records),
              "agent_mean_seconds": statistics.mean(r["agent_seconds"] for r in records),
              "adapter_call_mean_seconds": statistics.mean(s for r in records for s in r["adapter_seconds"]),
              "base_call_mean_seconds": statistics.mean(s for r in records for s in r["base_seconds"])
                  if any(r["base_seconds"] for r in records) else None}
    return report, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--verify", action="store_true"); args = parser.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "metrics.json").read_text()) or cases != read_lines(HERE / "cases.jsonl"):
            raise ValueError("saved report mismatch")
        print("Live comparison verified")
    else:
        if (HERE / "metrics.json").exists() or (HERE / "cases.jsonl").exists():
            raise FileExistsError("preserve existing results")
        (HERE / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "cases.jsonl", cases)
        print(json.dumps(report, indent=2))

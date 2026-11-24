"""Select a simple geometry filter on development trajectories and replay it."""
import argparse
import json
import math
import re
from pathlib import Path

from docs.cases.coco_traffic_lights.run import paired_f1_interval, read_lines, sha, write_lines
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.deployment.grounding_fusion import gated_box_fusion
from florence_forge.evaluation.structured_vp_decoder import FlorenceNativeDetectionParser
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
TRAJECTORY = HERE.parent / "evidence_trajectories"
LIVE = HERE.parent / "agentic_live_validation"
LABEL = "traffic light"
FIELDS = ("true_positives", "false_positives", "false_negatives")
RULES = [("none", None), ("area", 2), ("area", 4), ("area", 8),
         ("distance", 0.1), ("distance", 0.2), ("distance", 0.4)]


def parse(raw):
    if not isinstance(raw, str):
        raise ValueError("missing output")
    parsed = FlorenceNativeDetectionParser().parse(raw, default_label=LABEL)
    if (len(re.findall(r"<loc_\d+>", raw)) != 4 * len(parsed)
            or not raw.replace("<pad>", "").rstrip().endswith("</s>")):
        raise ValueError("invalid output")
    return [{"label": LABEL, "bbox": x["bbox"]} for x in parsed]


def load():
    cohort, preds = read_lines(TRAJECTORY / "cohort.jsonl"), read_lines(TRAJECTORY / "predictions.jsonl")
    if [(r["id"], r["image_sha256"]) for r in cohort] != [(p["id"], p["image_sha256"]) for p in preds]:
        raise ValueError("trajectory mismatch")
    sets = {"development": [], "trajectory_test": [], "live": []}
    for row, record in zip(cohort, preds, strict=True):
        actions = record["actions"]
        if any(actions[k]["error"] for k in ("base", "adapter")):
            raise ValueError("model error")
        sets["development" if row["split"] == "development" else "trajectory_test"].append(
            (row, parse(actions["adapter"]["raw"]), parse(actions["base"]["raw"])))
    cohort, records = read_lines(LIVE / "cohort.jsonl"), read_lines(LIVE / "records.jsonl")
    if [(r["id"], r["image_sha256"]) for r in cohort] != [(p["id"], p["image_sha256"]) for p in records]:
        raise ValueError("live cohort mismatch")
    for row, record in zip(cohort, records, strict=True):
        calls = record["result"]["calls"]
        if not calls or any(c["error"] for c in calls):
            raise ValueError("live call error")
        primary = parse(calls[0]["raw_output"])
        if (len(primary) == 1) != (len(calls) == 2):
            raise ValueError("unexpected live acquisition")
        sets["live"].append((row, primary, parse(calls[1]["raw_output"]) if len(calls) == 2 else []))
    return sets


def filtered(primary, base, rule):
    if len(primary) != 1:
        return list(primary)
    fused = gated_box_fusion(base, primary)
    kind, limit = rule
    if kind == "none":
        return fused
    x1, y1, x2, y2 = primary[0]["bbox"]
    area = (x2 - x1) * (y2 - y1)
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    extra = []
    for box in fused[1:]:
        a, b, c, d = box["bbox"]
        if kind == "area":
            ratio = ((c - a) * (d - b)) / area if area else float("inf")
            keep = 1 / limit <= ratio <= limit
        else:
            distance = math.hypot((a + c) / 2 - center[0], (b + d) / 2 - center[1]) / (999 * math.sqrt(2))
            keep = distance <= limit
        if keep:
            extra.append(box)
    return primary + extra


def evaluate(examples, rule):
    calculators = {n: DetectionMetrics() for n in ("adapter", "unfiltered", "filtered")}
    pairs, cases, alarms, calls = {}, [], dict.fromkeys(calculators, 0), 0
    for row, primary, base in examples:
        outputs = {"adapter": primary, "unfiltered": filtered(primary, base, RULES[0]),
                   "filtered": filtered(primary, base, rule)}
        calls += 1 + int(len(primary) == 1)
        ref = json.dumps([{"label": LABEL, "bbox": box} for box in row["target_boxes"]])
        case = {"id": row["id"], "image_sha256": row["image_sha256"], "positive": bool(row["target_boxes"])}
        pairs[row["id"]] = {}
        for name, boxes in outputs.items():
            pred = json.dumps(boxes)
            calculators[name].add_batch([pred], [ref])
            one = DetectionMetrics(); one.add_batch([pred], [ref]); values = one.compute()
            case[name] = {k: values[k] for k in FIELDS}
            pairs[row["id"]][name] = case[name]
            alarms[name] += int(not row["target_boxes"] and values["false_positives"] > 0)
        cases.append(case)
    scores = {n: {**calc.compute(), "negative_alarm_images": alarms[n]} for n, calc in calculators.items()}
    return scores, cases, pairs, calls


def run():
    sets = load()
    options = []
    for index, rule in enumerate(RULES):
        scores, _, _, _ = evaluate(sets["development"], rule)
        a, b = scores["adapter"], scores["filtered"]
        eligible = b["true_positives"] >= a["true_positives"] and b["false_positives"] <= a["false_positives"]
        options.append({"rule": list(rule), "eligible": eligible, "scores": scores["filtered"], "index": index})
    eligible = [o for o in options if o["eligible"]]
    if not eligible:
        selected = None
        # The adapter-only result always satisfies the constraints; no proposed
        # filter did, so do not select a rule for deployment.
        selected_rule = None
    else:
        selected = max(eligible, key=lambda o: (o["scores"]["f1"], o["scores"]["true_positives"],
                                               -o["scores"]["false_positives"], -o["index"]))
        selected_rule = tuple(selected["rule"])
    reports, all_cases = {}, []
    if selected_rule is not None:
        for name in ("trajectory_test", "live"):
            examples = sets[name]; scores, cases, pairs, calls = evaluate(examples, selected_rule)
            rows = [dict(row, split="holdout") for row, _, _ in examples]
            comparisons = {}
            for baseline in ("adapter", "unfiltered"):
                paired = {key: {"baseline": p[baseline], "candidate": p["filtered"]} for key, p in pairs.items()}
                comparisons[baseline] = {"f1_delta_95pct": paired_f1_interval(rows, paired),
                                         **paired_intervals(rows, paired)}
            reports[name] = {"images": len(rows), "calls": calls, "scores": scores, "comparisons": comparisons}
            all_cases.extend(dict(c, cohort=name) for c in cases)
    report = {"protocol_sha256": sha(HERE / "protocol.json"),
              "inputs": {str(p.relative_to(HERE.parent)): sha(p) for p in
                         (TRAJECTORY / "cohort.jsonl", TRAJECTORY / "predictions.jsonl",
                          LIVE / "cohort.jsonl", LIVE / "records.jsonl")},
              "development_options": options, "selected_rule": list(selected_rule) if selected_rule else None,
              "test_results": reports}
    return report, all_cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--verify", action="store_true"); args = parser.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "metrics.json").read_text()) or cases != read_lines(HERE / "cases.jsonl"):
            raise ValueError("report mismatch")
        print("Filter selection and evaluation verified")
    else:
        if (HERE / "metrics.json").exists() or (HERE / "cases.jsonl").exists():
            raise FileExistsError("preserve existing results")
        (HERE / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "cases.jsonl", cases)
        print(json.dumps({"selected_rule": report["selected_rule"], "test_results": report["test_results"]}, indent=2))

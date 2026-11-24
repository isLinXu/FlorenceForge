"""Explore distinct-crop agreement using a fixed stratified split."""
import argparse
import json
import random
from pathlib import Path

from docs.cases.agentic_crop_recovery.score import combined_crops, reproject
from docs.cases.coco_traffic_lights.run import paired_f1_interval, read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import parse
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.deployment.grounding_fusion import gated_box_fusion
from florence_forge.evaluation._detection_scoring import pairwise_iou
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "nonempty_crop_acquisition"
ORIGINAL = HERE.parent / "crop_recovery_validation"
FIELDS = ("true_positives", "false_positives", "false_negatives")
THRESHOLDS = (0.2, 0.3, 0.5)


def crop_candidates(record):
    # Perform the existing rectangle, parsing and projection validation first.
    combined_crops(record)
    result = []
    for index, crop in enumerate(record["crops"]):
        for detection in parse(crop["raw"]):
            result.append((index, {"label": "traffic light", "bbox": reproject(
                detection["bbox"], crop["rect"], record["image_size"])}))
    return result


def consensus(primary, candidates, threshold):
    accepted = []
    for index, detection in candidates:
        others = [d["bbox"] for i, d in candidates if i != index]
        if others and (pairwise_iou([detection["bbox"]], others)[0] >= threshold).any():
            accepted.append(detection)
    return gated_box_fusion(accepted, primary)


def load():
    rows, records = read_lines(INPUT / "cohort.jsonl"), read_lines(INPUT / "records.jsonl")
    old = {r["id"]: r for r in read_lines(ORIGINAL / "records.jsonl")}
    metrics = json.loads((INPUT / "metrics.json").read_text())
    if (sha(INPUT / "records.jsonl") != metrics["records_sha256"] or
            [(r["id"], r["image_sha256"]) for r in rows] != [(r["id"], r["image_sha256"]) for r in records]):
        raise ValueError("source mismatch")
    pairs = []
    for row, record in zip(rows, records, strict=True):
        prior = old[row["id"]]
        if prior["image_sha256"] != row["image_sha256"] or prior["primary"]["error"] or prior["issue"]:
            raise ValueError("primary invalid")
        primary = parse(prior["primary"]["raw"])
        if not primary and record["crops"]:
            raise ValueError("unexpected crop calls")
        candidates = crop_candidates(record) if primary else []
        pairs.append((row, primary, candidates))
    rng = random.Random(26112405)
    groups = {"development": [], "test": []}
    for positive in (True, False):
        subset = sorted([v for v in pairs if bool(v[0]["target_boxes"]) == positive], key=lambda v: v[0]["id"])
        if len(subset) != 64:
            raise ValueError("incorrect stratum size")
        rng.shuffle(subset)
        groups["development"].extend(subset[:32]); groups["test"].extend(subset[32:])
    return groups


def evaluate(examples, threshold):
    names = ("adapter", "unfiltered", "consensus")
    meters = {name: DetectionMetrics() for name in names}; alarms = dict.fromkeys(names, 0)
    pairs, cases, calls = {}, [], dict.fromkeys(names, 0)
    for row, primary, candidates in examples:
        deduped = []
        for _, detection in candidates:
            if deduped and (pairwise_iou([detection["bbox"]], [d["bbox"] for d in deduped])[0] >= 0.5).any():
                continue
            deduped.append(detection)
        all_boxes = gated_box_fusion(deduped, primary) if primary else []
        selected = consensus(primary, candidates, threshold) if primary and threshold is not None else primary
        outputs = {"adapter": primary, "unfiltered": all_boxes, "consensus": selected}
        ref = json.dumps([{"label": "traffic light", "bbox": b} for b in row["target_boxes"]])
        case = {"id": row["id"], "image_sha256": row["image_sha256"], "positive": bool(row["target_boxes"]),
                "primary_count": len(primary)}
        pairs[row["id"]] = {}
        for name in names:
            boxes = outputs[name]; pred = json.dumps(boxes); meters[name].add_batch([pred], [ref])
            one = DetectionMetrics(); one.add_batch([pred], [ref]); result = one.compute()
            pairs[row["id"]][name] = case[name] = {k: result[k] for k in FIELDS}
            alarms[name] += int(not row["target_boxes"] and result["false_positives"] > 0)
            calls[name] += 1 + (4 if primary and (name == "unfiltered" or (name == "consensus" and threshold is not None)) else 0)
        cases.append(case)
    scores = {n: {**meters[n].compute(), "negative_alarm_images": alarms[n], "model_calls": calls[n]} for n in names}
    return scores, pairs, cases


def run():
    groups = load(); options = []
    for threshold in THRESHOLDS:
        scores, _, _ = evaluate(groups["development"], threshold)
        a, u, c = (scores[k] for k in ("adapter", "unfiltered", "consensus"))
        options.append({"threshold": threshold, "scores": c,
                        "eligible": c["f1"] > a["f1"] and c["true_positives"] >= a["true_positives"]
                        and c["false_positives"] <= u["false_positives"]})
    eligible = [o for o in options if o["eligible"]]
    selected = max(eligible, key=lambda o: (o["scores"]["f1"], o["scores"]["true_positives"],
                                           -o["scores"]["false_positives"], o["threshold"])) if eligible else None
    threshold = selected["threshold"] if selected else None
    scores, pairs, cases = evaluate(groups["test"], threshold)
    rows = [dict(row, split="holdout") for row, _, _ in groups["test"]]
    comparisons = {}
    for reference in ("adapter", "unfiltered"):
        paired = {key: {"baseline": val[reference], "candidate": val["consensus"]} for key, val in pairs.items()}
        comparisons[reference] = {"f1_delta_95pct": paired_f1_interval(rows, paired), **paired_intervals(rows, paired)}
    report = {"protocol_sha256": sha(HERE / "protocol.json"),
              "input_cohort_sha256": sha(INPUT / "cohort.jsonl"), "input_records_sha256": sha(INPUT / "records.jsonl"),
              "primary_records_sha256": sha(ORIGINAL / "records.jsonl"), "development_options": options,
              "selected_threshold": threshold, "test": {"scores": scores, "comparisons": comparisons}}
    return report, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--verify", action="store_true"); args = parser.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "metrics.json").read_text()) or cases != read_lines(HERE / "cases.jsonl"):
            raise ValueError("report mismatch")
        print("Consensus selection and exploratory replay verified")
    else:
        if (HERE / "metrics.json").exists() or (HERE / "cases.jsonl").exists():
            raise FileExistsError("preserve existing results")
        (HERE / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "cases.jsonl", cases)
        print(json.dumps(report, indent=2))

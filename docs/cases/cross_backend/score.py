"""Replay box-level comparisons from the raw native model continuations."""
import argparse
import json
import re
from pathlib import Path

from docs.cases.cross_backend.run import COHORTS, HERE, TARGETS
from docs.cases.coco_traffic_lights.run import paired_f1_interval, read_lines, sha
from florence_forge.core.visual_primitives import normalize_bbox
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics


def decode(row, backend, target):
    raw = row["raw"]
    if backend.startswith("paligemma"):
        detections = []
        for match in re.finditer(r"<loc(\d{4})><loc(\d{4})><loc(\d{4})><loc(\d{4})>\s*([^;<]*)", raw):
            y1, x1, y2, x2 = (int(v) for v in match.groups()[:4])
            detections.append(dict(label=match.group(5).strip(), bbox=normalize_bbox([x1,y1,x2,y2], (1024,1024))))
    else:
        from florence_forge.core.backends.youtuvl_backend import YouTuVLBackend

        detections = YouTuVLBackend.parse_detection_output(raw)
        for box in detections:
            box["bbox"] = normalize_bbox(box["bbox"], row["coordinate_size"])
            box["label"] = box["label"] or target
    return json.dumps(detections)


def score(out, models):
    results = {}
    for task, target in TARGETS.items():
        cohort = COHORTS / task / "cohort.jsonl"
        rows = [r for r in read_lines(cohort) if r["split"] == "holdout"]
        cases, scores, fingerprints = {}, {}, {}
        for name in ["florence", "florence_lora", *models]:
            native = name in ("florence", "florence_lora")
            if native:
                filename = "baseline.jsonl" if name == "florence" else "joint_314159.jsonl"
                path = COHORTS / task / filename
            else:
                path = out / f"{name}_{task}.jsonl"
            preds = read_lines(path)
            keys = ("id", "image_sha256")
            if [tuple(p[k] for k in keys) for p in preds] != [tuple(r[k] for k in keys) for r in rows]:
                raise ValueError(f"Misaligned predictions: {path}")
            total = DetectionMetrics()
            casefolded = DetectionMetrics()
            alarms = 0
            unparsed_text = unfinished = 0
            for row, pred in zip(rows, preds, strict=True):
                text = pred["prediction"] if native else decode(pred, name, target)
                if not native:
                    raw = pred["raw"]
                    eos = "<eos>" if name.startswith("paligemma") else "<|end_of_text|>"
                    unfinished += int(eos not in raw)
                    content = raw.replace(eos, "").replace("<pad>", "").strip()
                    unparsed_text += int(bool(content) and not json.loads(text))
                ref = row["reference"]
                total.add_batch([text], [ref])
                casefolded.add_batch([text.casefold()], [ref.casefold()])
                single = DetectionMetrics()
                single.add_batch([text], [ref])
                stats = single.compute()
                cases.setdefault(row["id"], {})[name] = stats
                alarms += int(not row["target_boxes"] and stats["false_positives"] > 0)
            s = total.compute()
            assert s["true_positives"] + s["false_negatives"] == sum(len(r["target_boxes"]) for r in rows)
            scores[name] = {**s, "negative_images_with_false_alarms": alarms}
            scores[name]["case_insensitive"] = casefolded.compute()
            if not native:
                scores[name].update(nonempty_text_without_boxes=unparsed_text, outputs_without_eos=unfinished)
            fingerprints[name] = sha(path)
        pairs = {}
        comparisons = [("florence", "florence_lora")]
        for name in models:
            if name.endswith("_lora"):
                comparisons.extend([(name.removesuffix("_lora"), name), ("florence_lora", name)])
            else:
                comparisons.append(("florence", name))
        for base, name in comparisons:
            data = {k: {"baseline": v[base], "candidate": v[name]} for k, v in cases.items()}
            a,b = scores[base], scores[name]
            pairs[base + "__" + name] = dict(f1_delta=b["f1"]-a["f1"],
                paired_image_bootstrap_95pct=paired_f1_interval(rows,data),
                passes_gate=b["f1"]>a["f1"] and b["recall"]>=a["recall"] and
                            b["negative_images_with_false_alarms"]<=a["negative_images_with_false_alarms"])
        results[task] = dict(cohort_sha256=sha(cohort), raw_sha256=fingerprints,
                             images=len(rows), negatives=sum(not r["target_boxes"] for r in rows),
                             scores=scores, comparisons=pairs)
    return results


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--verify", action="store_true")
    args=p.parse_args()
    result = score(args.out, ["paligemma","youtuvl","paligemma_lora","youtuvl_lora"])
    dest = args.out / "metrics.json"
    if args.verify:
        if result != json.loads(dest.read_text()):
            raise ValueError("Replay differs from archived scores")
        print("Verified all comparisons on both holdouts")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n")

"""Measure crop false alarms on previously fixed empty negative images."""
import argparse
import json
from pathlib import Path

from docs.cases.agentic_crop_recovery.score import combined_crops
from docs.cases.coco_traffic_lights.run import read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "agentic_live_validation"


def run():
    prov = json.loads((HERE / "negative_provenance.json").read_text())
    for key, path in (("protocol_sha256", HERE / "protocol.json"),
                      ("negative_protocol_sha256", HERE / "negative_protocol.json"),
                      ("source_cohort_sha256", SOURCE / "cohort.jsonl"),
                      ("source_records_sha256", SOURCE / "records.jsonl")):
        if sha(path) != prov[key]:
            raise ValueError("source mismatch")
    rows, prior = read_lines(SOURCE / "cohort.jsonl"), read_lines(SOURCE / "records.jsonl")
    chosen = [r for r, pred in zip(rows, prior, strict=True) if not r["target_boxes"]
              and pred["result"]["observations"].get("grounding", {}).get("count") is None
              and len(pred["result"]["calls"]) == 1 and not pred["result"]["calls"][0]["error"]]
    records = read_lines(HERE / "negative_records.jsonl")
    if (len(chosen) != prov["selected"] or [(r["id"], r["image_sha256"]) for r in chosen] !=
            [(r["id"], r["image_sha256"]) for r in records]):
        raise ValueError("selection mismatch")
    cases, invalid = [], []
    for row, record in zip(chosen, records, strict=True):
        try:
            boxes = combined_crops(record)
        except (ValueError, TypeError) as exc:
            invalid.append({"id": row["id"], "reason": str(exc)}); continue
        cases.append({"id": row["id"], "image_sha256": row["image_sha256"],
                      "false_positives": len(boxes), "boxes": boxes})
    return {"negative_protocol_sha256": sha(HERE / "negative_protocol.json"),
            "records_sha256": sha(HERE / "negative_records.jsonl"), "images": len(records),
            "valid_images": len(cases), "invalid": invalid, "crop_calls": sum(len(r["crops"]) for r in records),
            "negative_alarm_images": sum(c["false_positives"] > 0 for c in cases),
            "false_positive_boxes": sum(c["false_positives"] for c in cases)}, cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--verify", action="store_true"); args = p.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "negative_metrics.json").read_text()) or cases != read_lines(HERE / "negative_cases.jsonl"):
            raise ValueError("result mismatch")
        print("Negative crop recovery verified")
    else:
        if (HERE / "negative_metrics.json").exists() or (HERE / "negative_cases.jsonl").exists():
            raise FileExistsError("preserve results")
        (HERE / "negative_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "negative_cases.jsonl", cases)
        print(json.dumps(report, indent=2))

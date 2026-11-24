"""Summarize positive-image abstention mining without selecting a policy."""
import argparse
import json
from pathlib import Path

from docs.cases.coco_traffic_lights.run import read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import parse
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
LABEL = "traffic light"


def run():
    protocol = json.loads((HERE / "protocol.json").read_text())
    provenance = json.loads((HERE / "collection_provenance.json").read_text())
    rows, records = read_lines(HERE / "cohort.jsonl"), read_lines(HERE / "records.jsonl")
    if (protocol["cohort_sha256"] != sha(HERE / "cohort.jsonl")
            or provenance["protocol_sha256"] != sha(HERE / "protocol.json")
            or [(r["id"], r["image_sha256"]) for r in rows] != [(r["id"], r["image_sha256"]) for r in records]):
        raise ValueError("inputs mismatch or incomplete collection")
    invalid, cases, base_calls = [], [], 0
    empty_count = 0
    totals = dict.fromkeys(("true_positives", "false_positives", "false_negatives"), 0)
    for row, record in zip(rows, records, strict=True):
        try:
            if record["adapter"]["error"] or record["adapter_parse_error"]:
                raise ValueError("adapter call or parse error")
            primary = parse(record["adapter"]["raw"])
            if primary:
                if record["base"] is not None:
                    raise ValueError("unexpected base call")
                continue
            empty_count += 1
            base_calls += int(record["base"] is not None)
            if record["base"] is None or record["base"]["error"]:
                raise ValueError("base call missing or failed")
            base = parse(record["base"]["raw"])
            score = DetectionMetrics()
            score.add_batch([json.dumps(base)], [json.dumps([{"label": LABEL, "bbox": b} for b in row["target_boxes"]])])
            values = score.compute()
            case = {"id": row["id"], "image_sha256": row["image_sha256"], "target_count": len(row["target_boxes"]),
                    "base_box_count": len(base), **{k: values[k] for k in totals}}
            for key in totals:
                totals[key] += case[key]
            cases.append(case)
        except (ValueError, TypeError) as exc:
            invalid.append({"id": row["id"], "reason": str(exc)})
    report = {"protocol_sha256": sha(HERE / "protocol.json"), "records_sha256": sha(HERE / "records.jsonl"),
              "images": len(rows), "invalid": invalid, "valid_adapter_empty": empty_count,
              "base_calls": base_calls, "valid_paired_empty": len(cases),
              "images_with_base_true_positive": sum(c["true_positives"] > 0 for c in cases),
              "base_empty": sum(c["base_box_count"] == 0 for c in cases), "base_box_totals": totals}
    return report, cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--verify", action="store_true"); args = p.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "metrics.json").read_text()) or cases != read_lines(HERE / "cases.jsonl"):
            raise ValueError("results mismatch")
        print("Abstention mining verified")
    else:
        if (HERE / "metrics.json").exists() or (HERE / "cases.jsonl").exists():
            raise FileExistsError("preserve existing outputs")
        (HERE / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "cases.jsonl", cases)
        print(json.dumps(report, indent=2))

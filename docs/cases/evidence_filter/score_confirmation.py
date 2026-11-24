"""Score the fixed filter on the new live cohort."""
import argparse
import json
from pathlib import Path

from docs.cases.coco_traffic_lights.run import paired_f1_interval, read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import evaluate, parse
from docs.cases.wevisone_recall.score import paired_intervals

HERE = Path(__file__).resolve().parent
OUT = HERE / "new_live"


def run():
    protocol = json.loads((OUT / "filter_protocol.json").read_text())
    provenance = json.loads((OUT / "collection_provenance.json").read_text())
    if (protocol["selection_metrics_sha256"] != sha(HERE / "metrics.json")
            or protocol["cohort_sha256"] != sha(OUT / "cohort.jsonl")
            or protocol["collection_protocol_sha256"] != sha(OUT / "protocol.json")
            or provenance["protocol_sha256"] != sha(OUT / "protocol.json")):
        raise ValueError("input mismatch")
    rows, records = read_lines(OUT / "cohort.jsonl"), read_lines(OUT / "records.jsonl")
    if [(r["id"], r["image_sha256"]) for r in rows] != [(r["id"], r["image_sha256"]) for r in records]:
        raise ValueError("cohort mismatch")
    examples = []
    for row, record in zip(rows, records, strict=True):
        calls = record["result"]["calls"]
        if not calls or any(c["error"] for c in calls):
            raise ValueError(f"model failure on {row['id']}")
        primary = parse(calls[0]["raw_output"])
        if (len(primary) == 1) != (len(calls) == 2):
            raise ValueError("unexpected acquisition")
        examples.append((row, primary, parse(calls[1]["raw_output"]) if len(calls) == 2 else []))
    scores, cases, pairs, calls = evaluate(examples, ("area", 2))
    bootstrap_rows = [dict(row, split="holdout") for row in rows]
    comparisons = {}
    for baseline in ("adapter", "unfiltered"):
        paired = {key: {"baseline": p[baseline], "candidate": p["filtered"]} for key, p in pairs.items()}
        comparisons[baseline] = {"f1_delta_95pct": paired_f1_interval(bootstrap_rows, paired),
                                 **paired_intervals(bootstrap_rows, paired)}
    report = {"filter_protocol_sha256": sha(OUT / "filter_protocol.json"),
              "records_sha256": sha(OUT / "records.jsonl"), "images": len(rows), "calls": calls,
              "scores": scores, "comparisons": comparisons}
    return report, cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--verify", action="store_true"); args = p.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((OUT / "metrics.json").read_text()) or cases != read_lines(OUT / "cases.jsonl"):
            raise ValueError("report mismatch")
        print("Confirmation verified")
    else:
        if (OUT / "metrics.json").exists() or (OUT / "cases.jsonl").exists():
            raise FileExistsError("preserve existing results")
        (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(OUT / "cases.jsonl", cases)
        print(json.dumps(report, indent=2))

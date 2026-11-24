"""Freeze and collect a new live cohort after choosing the area filter."""
import argparse
import json
from pathlib import Path

from docs.cases.agentic_live_validation import study
from docs.cases.coco_traffic_lights.run import sha

HERE = Path(__file__).resolve().parent
OUT = HERE / "new_live"
study.HERE = OUT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "collect"))
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--adapter", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        if json.loads((HERE / "metrics.json").read_text())["selected_rule"] != ["area", 2]:
            raise ValueError("unexpected development selection")
        OUT.mkdir(exist_ok=True)
        study.prepare(args.coco)
        record = {"selection_metrics_sha256": sha(HERE / "metrics.json"),
                  "cohort_sha256": sha(OUT / "cohort.jsonl"),
                  "collection_protocol_sha256": sha(OUT / "protocol.json"),
                  "fixed_filter": "After k=1 fusion, retain a supplemental box iff its area is 0.5 to 2 times the primary box area; never remove a primary box.",
                  "evaluation": "paired comparison to adapter and unfiltered k=1, stratified image bootstrap; no tuning on this cohort",
                  "limitations": "COCO train, image ID/hash excluded from earlier project cases, no guarantee of scene or pretraining independence; balanced positive/negative sample"}
        (OUT / "filter_protocol.json").write_text(json.dumps(record, indent=2) + "\n")
    else:
        if not args.base or not args.adapter:
            p.error("collect requires --base and --adapter")
        protocol = json.loads((OUT / "filter_protocol.json").read_text())
        if (protocol["selection_metrics_sha256"] != sha(HERE / "metrics.json")
                or protocol["cohort_sha256"] != sha(OUT / "cohort.jsonl")
                or protocol["collection_protocol_sha256"] != sha(OUT / "protocol.json")):
            raise ValueError("frozen protocol mismatch")
        study.collect(args.coco, args.base, args.adapter)


if __name__ == "__main__":
    main()

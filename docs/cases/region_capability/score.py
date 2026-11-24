"""Score native region tasks against paired reference box categories."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from docs.cases.coco_traffic_lights.run import read_lines, sha, write_lines
from florence_forge.evaluation.structured_vp_decoder import FlorenceNativeDetectionParser

HERE = Path(__file__).resolve().parent
TASKS = ("REGION_TO_CATEGORY", "REGION_TO_DESCRIPTION")


def extract(raw, bbox):
    if not isinstance(raw, str):
        return None, "nontext"
    locs = re.findall(r"<loc_\d+>", raw)
    if locs:
        parsed = FlorenceNativeDetectionParser().parse(raw)
        if len(locs) != 4 or len(parsed) != 1 or parsed[0]["bbox"] != bbox:
            return None, "invalid_structured"
        return parsed[0]["label"].strip(), "structured"
    text = re.sub(r"<[^>]+>", " ", raw).strip()
    return (text, "plain") if text else (None, "empty")


def normalize(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def run():
    selection = json.loads((HERE / "selection_provenance.json").read_text())
    collection = json.loads((HERE / "collection_provenance.json").read_text())
    if (sha(HERE / "selection_provenance.json") != collection["selection_sha256"]
            or sha(HERE / "protocol.json") != selection["protocol_sha256"]
            or sha(HERE / "cohort.jsonl") != selection["cohort_sha256"]):
        raise ValueError("input hash mismatch")
    rows, records = read_lines(HERE / "cohort.jsonl"), read_lines(HERE / "records.jsonl")
    if [(r["id"], r["image_sha256"]) for r in rows] != [(r["id"], r["image_sha256"]) for r in records]:
        raise ValueError("record mismatch")
    cases = []
    for row, record in zip(rows, records, strict=True):
        case = {"id": row["id"], "image_sha256": row["image_sha256"], "tasks": {}}
        for task in TASKS:
            values = {}
            for category in ("traffic light", "car"):
                action = record["results"][category][task]; bbox = row["regions"][category]["bbox"]
                expected_input = "".join(f"<loc_{v}>" for v in bbox)
                if action["region_input"] != expected_input:
                    raise ValueError("region input mismatch")
                text, kind = (None, "error") if action["error"] else extract(action["raw"], bbox)
                normalized = normalize(text) if text else None
                correct = normalized in ({"car", "cars"} if category == "car" else {"traffic light", "traffic lights"})
                values[category] = {"text": text, "format": kind, "correct": correct}
            case["tasks"][task] = values
        cases.append(case)
    rng = np.random.default_rng(26112407)
    samples = rng.integers(len(cases), size=(10000, len(cases)))
    report = {"protocol_sha256": sha(HERE / "protocol.json"), "records_sha256": sha(HERE / "records.jsonl"),
              "images": len(cases), "tasks": {}}
    for task in TASKS:
        outcomes = [c["tasks"][task] for c in cases]
        both = np.array([int(o["car"]["correct"] and o["traffic light"]["correct"]) for o in outcomes])
        report["tasks"][task] = {
            "total_requests": len(cases) * 2,
            "valid_outputs": sum(v[k]["text"] is not None for v in outcomes for k in ("car", "traffic light")),
            "correct": sum(v[k]["correct"] for v in outcomes for k in ("car", "traffic light")),
            "correct_car": sum(v["car"]["correct"] for v in outcomes),
            "correct_traffic_light": sum(v["traffic light"]["correct"] for v in outcomes),
            "both_correct_images": int(both.sum()),
            "both_correct_rate_95pct": np.quantile(both[samples].mean(axis=1), [.025, .975]).tolist(),
            "different_valid_text_images": sum(o["car"]["text"] is not None and o["traffic light"]["text"] is not None
                and normalize(o["car"]["text"]) != normalize(o["traffic light"]["text"]) for o in outcomes),
            "formats": {fmt: sum(v[k]["format"] == fmt for v in outcomes for k in ("car", "traffic light"))
                        for fmt in ("structured", "plain", "invalid_structured", "empty", "error", "nontext")},
        }
    return report, cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--verify", action="store_true"); args = p.parse_args()
    report, cases = run()
    if args.verify:
        if report != json.loads((HERE / "metrics.json").read_text()) or cases != read_lines(HERE / "cases.jsonl"):
            raise ValueError("report mismatch")
        print("Region capability results verified")
    else:
        if (HERE / "metrics.json").exists() or (HERE / "cases.jsonl").exists():
            raise FileExistsError("preserve results")
        (HERE / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        write_lines(HERE / "cases.jsonl", cases)
        print(json.dumps(report, indent=2))

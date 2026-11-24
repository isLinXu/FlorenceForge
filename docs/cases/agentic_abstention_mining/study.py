"""Mine primary-empty positive images and collect paired recovery evidence."""
import argparse
from collections import defaultdict
import json
import platform
import random
import time
from pathlib import Path

from docs.cases.coco_traffic_lights.run import normalize_bbox, read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import parse

HERE = Path(__file__).resolve().parent
CASES = HERE.parent
LABEL = "traffic light"
TASK = "CAPTION_TO_PHRASE_GROUNDING"


def prepare(root):
    if (HERE / "cohort.jsonl").exists() or (HERE / "protocol.json").exists():
        raise FileExistsError("cohort already frozen")
    ann_path = root / "annotations/instances_train2017.json"
    source = json.loads((CASES / "coco_traffic_lights/provenance.json").read_text())
    if sha(ann_path) != source["annotations_sha256"][ann_path.name]:
        raise ValueError("annotation mismatch")
    ids, hashes = set(), set()
    for path in CASES.rglob("*.jsonl"):
        if HERE in path.parents:
            continue
        for row in read_lines(path):
            if isinstance(row.get("id"), int):
                ids.add(row["id"])
            if row.get("image_sha256"):
                hashes.add(row["image_sha256"])
    data = json.loads(ann_path.read_bytes())
    cats = {x["name"]: x["id"] for x in data["categories"]}
    images = {x["id"]: x for x in data["images"]}
    cars, crowds, boxes = set(), set(), defaultdict(list)
    for ann in data["annotations"]:
        if ann["category_id"] == cats["car"] and not ann["iscrowd"]:
            cars.add(ann["image_id"])
        if ann["category_id"] == cats[LABEL]:
            if ann["iscrowd"]:
                crowds.add(ann["image_id"])
            else:
                boxes[ann["image_id"]].append(ann["bbox"])
    pool = sorted((cars & boxes.keys()) - crowds - ids)
    random.Random(26112301).shuffle(pool)
    rows = []
    for key in pool:
        image = images[key]
        path = Path("train2017") / image["file_name"]
        digest = sha(root / path)
        if digest in hashes:
            continue
        hashes.add(digest)
        rows.append({"id": key, "image": str(path), "image_sha256": digest,
                     "target_boxes": sorted(normalize_bbox(b, (image["width"], image["height"]),
                                                            input_format="xywh") for b in boxes[key])})
        if len(rows) == 512:
            break
    if len(rows) != 512:
        raise ValueError(f"insufficient eligible positives: {len(rows)}")
    write_lines(HERE / "cohort.jsonl", rows)
    protocol = {"cohort_sha256": sha(HERE / "cohort.jsonl"), "annotation_sha256": sha(ann_path),
                "selection": "512 positive COCO train2017 images, each with non-crowd car, excluding traffic-light crowd and previous project JSONL IDs and image SHA-256; seed 26112301",
                "collection": "Run adapter on every image; only when its output is valid and parses to zero boxes, call base once. Greedy, 128 tokens, BF16, GPU-synchronized calls. All failures recorded.",
                "evaluation": "Report valid adapter empty count and base results for those images only, IoU 0.5 matching, no threshold selection or model tuning.",
                "limitations": "Mining data only, positive labels only, no false-alarm estimates; not scene or pretraining disjoint; prior ID/hash exclusion depends on project manifests; annotations may be incomplete."}
    (HERE / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("Frozen", len(rows), "positive images")


def collect(root, base_path, adapter_path):
    import torch
    from PIL import Image
    from docs.cases.coco_traffic_lights.run import load_model

    if (HERE / "records.jsonl").exists():
        raise FileExistsError("records exist; preserve them")
    protocol = json.loads((HERE / "protocol.json").read_text())
    prior = json.loads((CASES / "evidence_trajectories/collection_provenance.json").read_text())
    if sha(HERE / "cohort.jsonl") != protocol["cohort_sha256"]:
        raise ValueError("cohort mismatch")
    if (sha(base_path / "model.safetensors") != prior["base_sha256"]
            or sha(adapter_path / "adapter_model.safetensors") != prior["adapter_sha256"]
            or sha(adapter_path / "adapter_config.json") != prior["adapter_config_sha256"]):
        raise ValueError("model mismatch")
    base, adapter = load_model(base_path, False).eval(), load_model(adapter_path, False).eval()
    rows = read_lines(HERE / "cohort.jsonl")
    with Image.open(root / rows[0]["image"]) as im:
        warm = im.convert("RGB")
    with torch.inference_mode():
        for model in (adapter, base):
            model.predict_task(warm, TASK, text_input=LABEL, max_new_tokens=128, num_beams=1)
    metadata = {"protocol_sha256": sha(HERE / "protocol.json"), "cohort_sha256": sha(HERE / "cohort.jsonl"),
                "base_sha256": prior["base_sha256"], "adapter_sha256": prior["adapter_sha256"],
                "adapter_config_sha256": prior["adapter_config_sha256"], "python": platform.python_version(),
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "gpu_shared": True}
    (HERE / "collection_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def invoke(model, image):
        torch.cuda.synchronize(); start = time.perf_counter()
        try:
            with torch.inference_mode():
                raw = model.predict_task(image, TASK, text_input=LABEL, max_new_tokens=128, num_beams=1)
            torch.cuda.synchronize()
            return {"raw": raw, "error": None, "seconds": time.perf_counter() - start}
        except Exception as exc:
            torch.cuda.synchronize()
            return {"raw": None, "error": f"{type(exc).__name__}: {exc}", "seconds": time.perf_counter() - start}

    with (HERE / "records.jsonl").open("x") as out:
        for i, row in enumerate(rows):
            path = root / row["image"]
            if sha(path) != row["image_sha256"]:
                raise ValueError("image mismatch")
            with Image.open(path) as im:
                image = im.convert("RGB")
            adapter_result = invoke(adapter, image)
            base_result, parse_error = None, None
            try:
                if adapter_result["error"]:
                    raise ValueError("adapter call failed")
                if not parse(adapter_result["raw"]):
                    base_result = invoke(base, image)
            except (TypeError, ValueError) as exc:
                parse_error = str(exc)
            out.write(json.dumps({"id": row["id"], "image_sha256": row["image_sha256"],
                                  "adapter": adapter_result, "base": base_result,
                                  "adapter_parse_error": parse_error}, sort_keys=True) + "\n")
            out.flush()
            if (i + 1) % 32 == 0:
                print("processed", i + 1, "/", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("action", choices=("prepare", "collect"))
    p.add_argument("--coco", required=True, type=Path); p.add_argument("--base", type=Path); p.add_argument("--adapter", type=Path)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.coco)
    else:
        if not a.base or not a.adapter:
            p.error("collect needs --base and --adapter")
        collect(a.coco, a.base, a.adapter)

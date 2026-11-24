"""Freeze new cohort and collect paired evidence actions for empty primaries."""
import argparse
from collections import defaultdict
import json
import math
import platform
import random
import time
from pathlib import Path

from docs.cases.coco_traffic_lights.run import load_model, normalize_bbox, read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import parse

HERE = Path(__file__).resolve().parent
CASES = HERE.parent
TASK = "CAPTION_TO_PHRASE_GROUNDING"
LABEL = "traffic light"


def prepare(root):
    if (HERE / "cohort.jsonl").exists() or (HERE / "selection_provenance.json").exists():
        raise FileExistsError("cohort already frozen")
    ann = root / "annotations/instances_train2017.json"
    expected = json.loads((CASES / "coco_traffic_lights/provenance.json").read_text())["annotations_sha256"][ann.name]
    if sha(ann) != expected:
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
    data = json.loads(ann.read_bytes()); cats = {x["name"]: x["id"] for x in data["categories"]}
    images = {x["id"]: x for x in data["images"]}
    cars, crowds, boxes = set(), set(), defaultdict(list)
    for obj in data["annotations"]:
        if obj["category_id"] == cats["car"] and not obj["iscrowd"]:
            cars.add(obj["image_id"])
        if obj["category_id"] == cats[LABEL]:
            if obj["iscrowd"]:
                crowds.add(obj["image_id"])
            else:
                boxes[obj["image_id"]].append(obj["bbox"])
    pool = sorted(cars - crowds - ids); random.Random(26112302).shuffle(pool)
    chosen = []
    for positive, count in ((True, 512), (False, 128)):
        group = []
        for key in pool:
            if bool(boxes.get(key)) != positive:
                continue
            im = images[key]; path = Path("train2017") / im["file_name"]; digest = sha(root / path)
            if digest in hashes:
                continue
            hashes.add(digest)
            group.append({"id": key, "image": str(path), "image_sha256": digest,
                          "target_boxes": sorted(normalize_bbox(b, (im["width"], im["height"]), input_format="xywh")
                                                 for b in boxes[key])})
            if len(group) == count:
                break
        if len(group) != count:
            raise ValueError(f"insufficient images for positive={positive}: {len(group)}")
        chosen.extend(group)
    random.Random(26112303).shuffle(chosen)
    write_lines(HERE / "cohort.jsonl", chosen)
    (HERE / "selection_provenance.json").write_text(json.dumps({
        "cohort_sha256": sha(HERE / "cohort.jsonl"), "protocol_sha256": sha(HERE / "protocol.json"),
        "crop_protocol_sha256": sha(CASES / "agentic_crop_recovery/protocol.json"),
        "annotation_sha256": expected, "prior_ids_count": len(ids)}, indent=2) + "\n")
    print("Frozen", len(chosen), "images")


def collect(root, base_path, adapter_path):
    import torch
    from PIL import Image
    if (HERE / "records.jsonl").exists():
        raise FileExistsError("preserve existing records")
    selection = json.loads((HERE / "selection_provenance.json").read_text())
    prior = json.loads((CASES / "agentic_abstention_mining/collection_provenance.json").read_text())
    if (sha(HERE / "cohort.jsonl") != selection["cohort_sha256"]
            or sha(HERE / "protocol.json") != selection["protocol_sha256"]
            or sha(CASES / "agentic_crop_recovery/protocol.json") != selection["crop_protocol_sha256"]
            or sha(base_path / "model.safetensors") != prior["base_sha256"]
            or sha(adapter_path / "adapter_model.safetensors") != prior["adapter_sha256"]
            or sha(adapter_path / "adapter_config.json") != prior["adapter_config_sha256"]):
        raise ValueError("protocol, cohort or model mismatch")
    base, adapter = load_model(base_path, False).eval(), load_model(adapter_path, False).eval()
    rows = read_lines(HERE / "cohort.jsonl")
    with Image.open(root / rows[0]["image"]) as im:
        warm = im.convert("RGB")
    with torch.inference_mode():
        for model in (adapter, base):
            model.predict_task(warm, TASK, text_input=LABEL, max_new_tokens=128, num_beams=1)
    (HERE / "collection_provenance.json").write_text(json.dumps({
        "selection_sha256": sha(HERE / "selection_provenance.json"), "base_sha256": prior["base_sha256"],
        "adapter_sha256": prior["adapter_sha256"], "adapter_config_sha256": prior["adapter_config_sha256"],
        "python": platform.python_version(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "gpu_shared": True}, indent=2) + "\n")

    def call(model, image):
        torch.cuda.synchronize(); start = time.perf_counter()
        try:
            with torch.inference_mode():
                raw = model.predict_task(image, TASK, text_input=LABEL, max_new_tokens=128, num_beams=1)
            torch.cuda.synchronize(); error = None
        except Exception as exc:
            torch.cuda.synchronize(); raw = None; error = f"{type(exc).__name__}: {exc}"
        return {"raw": raw, "error": error, "seconds": time.perf_counter() - start}

    with (HERE / "records.jsonl").open("x") as out:
        for i, row in enumerate(rows):
            path = root / row["image"]
            if sha(path) != row["image_sha256"]:
                raise ValueError("image mismatch")
            with Image.open(path) as im:
                image = im.convert("RGB")
            w, h = image.size; primary = call(adapter, image); base_result = None; crops = []; issue = None
            try:
                if primary["error"]:
                    raise ValueError("primary failed")
                if not parse(primary["raw"]):
                    base_result = call(base, image)
                    for y0, y1 in ((0, .6), (.4, 1)):
                        for x0, x1 in ((0, .6), (.4, 1)):
                            rect = [math.floor(w*x0), math.floor(h*y0), min(w, math.ceil(w*x1)), min(h, math.ceil(h*y1))]
                            crops.append({"rect": rect, **call(adapter, image.crop(tuple(rect)))})
            except (TypeError, ValueError) as exc:
                issue = str(exc)
            out.write(json.dumps({"id": row["id"], "image_sha256": row["image_sha256"], "image_size": [w, h],
                                  "primary": primary, "base": base_result, "crops": crops, "issue": issue}, sort_keys=True) + "\n")
            out.flush()
            if (i + 1) % 32 == 0:
                print("processed", i + 1, "/", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("action", choices=("prepare", "collect"))
    p.add_argument("--coco", type=Path, required=True); p.add_argument("--base", type=Path); p.add_argument("--adapter", type=Path)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.coco)
    else:
        if not a.base or not a.adapter:
            p.error("collect needs --base and --adapter")
        collect(a.coco, a.base, a.adapter)

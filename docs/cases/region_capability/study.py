"""Freeze and collect paired native region tasks using annotated boxes."""
import argparse
from collections import defaultdict
import json
import platform
import random
import time
from pathlib import Path

from docs.cases.coco_traffic_lights.run import load_model, normalize_bbox, read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "agentic_abstention_mining"
TASKS = ("REGION_TO_CATEGORY", "REGION_TO_DESCRIPTION")


def prepare(root):
    if (HERE / "cohort.jsonl").exists():
        raise FileExistsError("preserve existing cohort")
    annotation = root / "annotations/instances_train2017.json"
    source_provenance = json.loads((SOURCE / "protocol.json").read_text())
    if sha(annotation) != source_provenance["annotation_sha256"] or sha(SOURCE / "cohort.jsonl") != source_provenance["cohort_sha256"]:
        raise ValueError("source mismatch")
    source = {r["id"]: r for r in read_lines(SOURCE / "cohort.jsonl")}
    data = json.loads(annotation.read_bytes())
    categories = {x["name"]: x["id"] for x in data["categories"]}
    images = {x["id"]: x for x in data["images"] if x["id"] in source}
    objects = defaultdict(lambda: defaultdict(list))
    for ann in data["annotations"]:
        if ann["image_id"] not in source or ann["iscrowd"]:
            continue
        category = next((name for name in ("car", "traffic light") if ann["category_id"] == categories[name]), None)
        if category:
            img = images[ann["image_id"]]
            box = normalize_bbox(ann["bbox"], (img["width"], img["height"]), input_format="xywh")
            if box[0] < box[2] and box[1] < box[3]:
                objects[ann["image_id"]][category].append((ann["bbox"][2] * ann["bbox"][3], ann["id"], box))
    eligible = sorted(key for key in source if objects[key].get("car") and objects[key].get("traffic light"))
    selected = random.Random(26112407).sample(eligible, 64)
    rows = []
    for key in selected:
        row = source[key]
        regions = {}
        for category in ("traffic light", "car"):
            area, ann_id, box = sorted(objects[key][category], key=lambda x: (-x[0], x[1]))[0]
            regions[category] = {"bbox": box, "annotation_id": ann_id, "original_box_area_pixels": area}
        rows.append({"id": key, "image": row["image"], "image_sha256": row["image_sha256"], "regions": regions})
    write_lines(HERE / "cohort.jsonl", rows)
    (HERE / "selection_provenance.json").write_text(json.dumps({
        "protocol_sha256": sha(HERE / "protocol.json"), "source_cohort_sha256": sha(SOURCE / "cohort.jsonl"),
        "cohort_sha256": sha(HERE / "cohort.jsonl"), "annotation_sha256": sha(annotation), "eligible_images": len(eligible)}, indent=2) + "\n")
    print("Frozen", len(rows), "images")


def collect(root, base_path):
    import torch
    from PIL import Image
    if (HERE / "records.jsonl").exists():
        raise FileExistsError("preserve existing records")
    selection = json.loads((HERE / "selection_provenance.json").read_text())
    source = json.loads((SOURCE / "collection_provenance.json").read_text())
    if (sha(HERE / "cohort.jsonl") != selection["cohort_sha256"]
            or sha(HERE / "protocol.json") != selection["protocol_sha256"]
            or sha(base_path / "model.safetensors") != source["base_sha256"]):
        raise ValueError("input or model mismatch")
    model = load_model(base_path, False).eval()
    (HERE / "collection_provenance.json").write_text(json.dumps({
        "selection_sha256": sha(HERE / "selection_provenance.json"), "base_sha256": source["base_sha256"],
        "python": platform.python_version(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "gpu_shared": True}, indent=2) + "\n")
    with (HERE / "records.jsonl").open("x") as out:
        for i, row in enumerate(read_lines(HERE / "cohort.jsonl")):
            path = root / row["image"]
            if sha(path) != row["image_sha256"]:
                raise ValueError("image mismatch")
            with Image.open(path) as im:
                image = im.convert("RGB")
            results = {}
            for category in ("traffic light", "car"):
                region = "".join(f"<loc_{value}>" for value in row["regions"][category]["bbox"])
                results[category] = {}
                for task in TASKS:
                    torch.cuda.synchronize(); start = time.perf_counter()
                    try:
                        with torch.inference_mode():
                            raw = model.predict_task(image, task, text_input=region, max_new_tokens=128, num_beams=1)
                        torch.cuda.synchronize(); error = None
                    except Exception as exc:
                        torch.cuda.synchronize(); raw = None; error = f"{type(exc).__name__}: {exc}"
                    results[category][task] = {"region_input": region, "raw": raw, "error": error,
                                               "seconds": time.perf_counter() - start}
            out.write(json.dumps({"id": row["id"], "image_sha256": row["image_sha256"], "results": results}, sort_keys=True) + "\n"); out.flush()
            if (i + 1) % 8 == 0:
                print("processed", i + 1, "/", len(read_lines(HERE / "cohort.jsonl")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("action", choices=("prepare", "collect"))
    p.add_argument("--coco", type=Path, required=True); p.add_argument("--base", type=Path); a = p.parse_args()
    if a.action == "prepare":
        prepare(a.coco)
    else:
        if not a.base:
            p.error("collect requires --base")
        collect(a.coco, a.base)

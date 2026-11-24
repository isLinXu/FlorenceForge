"""Freeze and evaluate a new project-held-out COCO cohort with live calls."""
import argparse
from collections import defaultdict
import json
import platform
import random
import time
from pathlib import Path

from docs.cases.coco_traffic_lights.run import normalize_bbox, read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
CASES = HERE.parent
LABEL = "traffic light"
TASK = "CAPTION_TO_PHRASE_GROUNDING"


def prepare(root):
    cohort = HERE / "cohort.jsonl"
    if cohort.exists() or (HERE / "protocol.json").exists():
        raise FileExistsError("Frozen study already exists")
    annotation = root / "annotations/instances_train2017.json"
    expected = json.loads((CASES / "coco_traffic_lights/provenance.json").read_text())["annotations_sha256"][annotation.name]
    if sha(annotation) != expected:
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
    data = json.loads(annotation.read_bytes())
    categories = {r["name"]: r["id"] for r in data["categories"]}
    images = {r["id"]: r for r in data["images"]}
    cars, crowds, boxes = set(), set(), defaultdict(list)
    for ann in data["annotations"]:
        if ann["category_id"] == categories["car"] and not ann["iscrowd"]:
            cars.add(ann["image_id"])
        if ann["category_id"] == categories[LABEL]:
            if ann["iscrowd"]:
                crowds.add(ann["image_id"])
            else:
                boxes[ann["image_id"]].append(ann["bbox"])
    pool = sorted(cars - crowds - ids)
    random.Random(20261123).shuffle(pool)
    rows = []
    for positive in (True, False):
        chosen = []
        for key in pool:
            if bool(boxes.get(key)) != positive:
                continue
            image = images[key]
            path = Path("train2017") / image["file_name"]
            digest = sha(root / path)
            if digest in hashes:
                continue
            hashes.add(digest)
            chosen.append({"id": key, "image": str(path), "image_sha256": digest,
                           "target_boxes": sorted(normalize_bbox(b, (image["width"], image["height"]),
                                                                  input_format="xywh") for b in boxes[key])})
            if len(chosen) == 32:
                break
        if len(chosen) != 32:
            raise ValueError(f"insufficient eligible images: positive={positive}, found={len(chosen)}")
        rows.extend(chosen)
    random.Random(20261124).shuffle(rows)
    write_lines(cohort, rows)
    protocol = {"cohort_sha256": sha(cohort), "annotation_sha256": expected,
                "selection": "COCO train2017, 32 positive and 32 unannotated traffic light, non-crowd car, excluding traffic-light crowd and prior project JSONL ids and image hashes, seed 20261123; execution order seed 20261124",
                "policy": "pre-existing target-specific k=1, adapter first; no secondary call for empty or >1 primary boxes; max_calls=2",
                "comparison": "paired primary adapter output versus live agent final boxes; IoU 0.5; negatives are unannotated; stratified paired image bootstrap",
                "inference": "BF16 greedy 128 tokens, GPU synchronized; live agent duration excludes image reading and loading, includes orchestration; adapter model-call duration measured inside wrapper",
                "limitations": "COCO train; project image-id/hash disjoint, not necessarily scene-disjoint or pretraining-disjoint; balanced prevalence is artificial; annotations may omit objects"}
    (HERE / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("Frozen", len(rows), "images")


def collect(root, base_path, adapter_path):
    import torch
    from PIL import Image
    from docs.cases.coco_traffic_lights.run import load_model
    from florence_forge.agentic import AdaptiveFlorenceAgent, GroundingEvidencePolicy, ModelRule, TaskModelRouter

    output = HERE / "records.jsonl"
    if output.exists():
        raise FileExistsError("Records exist; preserve before running")
    protocol = json.loads((HERE / "protocol.json").read_text())
    if sha(HERE / "cohort.jsonl") != protocol["cohort_sha256"]:
        raise ValueError("cohort mismatch")
    prior = json.loads((CASES / "evidence_trajectories/collection_provenance.json").read_text())
    if (sha(base_path / "model.safetensors") != prior["base_sha256"]
            or sha(adapter_path / "adapter_model.safetensors") != prior["adapter_sha256"]
            or sha(adapter_path / "adapter_config.json") != prior["adapter_config_sha256"]):
        raise ValueError("model mismatch")

    class TimedModel:
        def __init__(self, model):
            self.model, self.seconds = model, []

        def predict_task(self, *args, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                return self.model.predict_task(*args, **kwargs)
            finally:
                torch.cuda.synchronize()
                self.seconds.append(time.perf_counter() - start)

    base = TimedModel(load_model(base_path, False).eval())
    adapter = TimedModel(load_model(adapter_path, False).eval())
    router = TaskModelRouter({"base": base, "adapter": adapter}, [ModelRule(TASK, "adapter", LABEL)])
    agent = AdaptiveFlorenceAgent(router, max_calls=2, backend_kwargs={"max_new_tokens": 128, "num_beams": 1},
                                  grounding_evidence=GroundingEvidencePolicy(LABEL, "base"))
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
    with output.open("x") as out:
        for i, row in enumerate(rows):
            path = root / row["image"]
            if sha(path) != row["image_sha256"]:
                raise ValueError("image mismatch")
            with Image.open(path) as im:
                image = im.convert("RGB")
            adapter.seconds.clear(); base.seconds.clear()
            torch.cuda.synchronize(); start = time.perf_counter()
            with torch.inference_mode():
                result = agent.run(image, "locate the traffic light")
            torch.cuda.synchronize()
            record = {"id": row["id"], "image_sha256": row["image_sha256"], "result": result.to_dict(),
                      "agent_seconds": time.perf_counter() - start,
                      "adapter_seconds": adapter.seconds, "base_seconds": base.seconds}
            out.write(json.dumps(record, sort_keys=True) + "\n"); out.flush()
            if (i + 1) % 8 == 0:
                print("processed", i + 1, "/", len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "collect"))
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.coco)
    else:
        if not args.base or not args.adapter:
            parser.error("collect requires --base and --adapter")
        collect(args.coco, args.base, args.adapter)


if __name__ == "__main__":
    main()

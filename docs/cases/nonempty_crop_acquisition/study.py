"""Freeze a diagnostic subset and collect crop evidence for nonempty primaries."""
import argparse
import json
import math
import platform
import random
import time
from pathlib import Path

from docs.cases.coco_traffic_lights.run import load_model, read_lines, sha, write_lines
from docs.cases.evidence_filter.evaluate import parse

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "crop_recovery_validation"
TASK = "CAPTION_TO_PHRASE_GROUNDING"


def prepare():
    if (HERE / "cohort.jsonl").exists():
        raise FileExistsError("cohort already exists")
    rows, records = read_lines(SOURCE / "cohort.jsonl"), read_lines(SOURCE / "records.jsonl")
    metrics = json.loads((SOURCE / "metrics.json").read_text())
    if (sha(SOURCE / "records.jsonl") != metrics["records_sha256"]
            or [(r["id"], r["image_sha256"]) for r in rows] != [(r["id"], r["image_sha256"]) for r in records]):
        raise ValueError("source mismatch")
    rng = random.Random(26112401)
    selected = rng.sample([r for r in rows if r["target_boxes"]], 64)
    selected += rng.sample([r for r in rows if not r["target_boxes"]], 64)
    rng.shuffle(selected)
    write_lines(HERE / "cohort.jsonl", selected)
    (HERE / "selection_provenance.json").write_text(json.dumps({
        "protocol_sha256": sha(HERE / "protocol.json"), "cohort_sha256": sha(HERE / "cohort.jsonl"),
        "source_cohort_sha256": sha(SOURCE / "cohort.jsonl"), "source_records_sha256": sha(SOURCE / "records.jsonl"),
        "crop_protocol_sha256": sha(HERE.parent / "agentic_crop_recovery/protocol.json")}, indent=2) + "\n")
    print("Frozen", len(selected), "images")


def collect(root, adapter_path):
    import torch
    from PIL import Image
    if (HERE / "records.jsonl").exists():
        raise FileExistsError("preserve existing records")
    selection = json.loads((HERE / "selection_provenance.json").read_text())
    collection = json.loads((SOURCE / "collection_provenance.json").read_text())
    for key, path in (("protocol_sha256", HERE / "protocol.json"), ("cohort_sha256", HERE / "cohort.jsonl"),
                      ("source_cohort_sha256", SOURCE / "cohort.jsonl"), ("source_records_sha256", SOURCE / "records.jsonl"),
                      ("crop_protocol_sha256", HERE.parent / "agentic_crop_recovery/protocol.json")):
        if sha(path) != selection[key]:
            raise ValueError("frozen input mismatch")
    if (sha(adapter_path / "adapter_model.safetensors") != collection["adapter_sha256"]
            or sha(adapter_path / "adapter_config.json") != collection["adapter_config_sha256"]):
        raise ValueError("adapter mismatch")
    primary = {r["id"]: r for r in read_lines(SOURCE / "records.jsonl")}
    model = load_model(adapter_path, False).eval()
    (HERE / "collection_provenance.json").write_text(json.dumps({
        "selection_sha256": sha(HERE / "selection_provenance.json"), "adapter_sha256": collection["adapter_sha256"],
        "python": platform.python_version(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "gpu_shared": True, "note": "first crop includes warmup; per-call times do not represent end-to-end latency"}, indent=2) + "\n")
    with (HERE / "records.jsonl").open("x") as out:
        for i, row in enumerate(read_lines(HERE / "cohort.jsonl")):
            old = primary[row["id"]]
            if old["image_sha256"] != row["image_sha256"] or old["primary"]["error"] or old["issue"]:
                raise ValueError("invalid primary")
            boxes = parse(old["primary"]["raw"])
            path = root / row["image"]
            if sha(path) != row["image_sha256"]:
                raise ValueError("image mismatch")
            with Image.open(path) as im:
                image = im.convert("RGB")
            w, h = image.size; crops = []
            if boxes:
                for y0, y1 in ((0, .6), (.4, 1)):
                    for x0, x1 in ((0, .6), (.4, 1)):
                        rect = [math.floor(w*x0), math.floor(h*y0), min(w, math.ceil(w*x1)), min(h, math.ceil(h*y1))]
                        torch.cuda.synchronize(); start = time.perf_counter()
                        try:
                            with torch.inference_mode():
                                raw = model.predict_task(image.crop(tuple(rect)), TASK, text_input="traffic light", max_new_tokens=128, num_beams=1)
                            torch.cuda.synchronize(); error = None
                        except Exception as exc:
                            torch.cuda.synchronize(); raw = None; error = f"{type(exc).__name__}: {exc}"
                        crops.append({"rect": rect, "raw": raw, "error": error, "seconds": time.perf_counter() - start})
            out.write(json.dumps({"id": row["id"], "image_sha256": row["image_sha256"],
                                  "image_size": [w, h], "crops": crops}, sort_keys=True) + "\n"); out.flush()
            if (i + 1) % 16 == 0:
                print("processed", i + 1, "/", 128, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("action", choices=("prepare", "collect"))
    p.add_argument("--coco", type=Path); p.add_argument("--adapter", type=Path); a = p.parse_args()
    if a.action == "prepare":
        prepare()
    else:
        if not a.coco or not a.adapter:
            p.error("collect needs --coco and --adapter")
        collect(a.coco, a.adapter)

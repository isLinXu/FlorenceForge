"""Run target inspection on eight previously used COCO positives."""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
from PIL import Image
from docs.cases.coco_traffic_lights.run import load_model, read_lines, sha, write_lines
from florence_forge.agentic import AdaptiveFlorenceAgent
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "agentic_multitask/coco.jsonl"


def main():
    p = argparse.ArgumentParser(); p.add_argument("--base", type=Path, required=True); p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--crop-fallback", action="store_true")
    a = p.parse_args()
    if (a.out / "records.jsonl").exists():
        raise FileExistsError("preserve existing results")
    a.out.mkdir(parents=True, exist_ok=True)
    expected = json.loads((HERE.parent / "coco_traffic_lights/provenance.json").read_text())["model_files_sha256"]["model.safetensors"]
    if sha(a.base / "model.safetensors") != expected:
        raise ValueError("model mismatch")
    rows = sorted((r for r in read_lines(SOURCE) if r["target_boxes"]), key=lambda r: r["id"])[:8]
    if len(rows) != 8:
        raise ValueError("insufficient images")
    model = load_model(a.base, False).eval()
    agent = AdaptiveFlorenceAgent(model, max_calls=3 if a.crop_fallback else 2, backend_kwargs={"max_new_tokens": 128, "num_beams": 1})
    records = []
    for row in rows:
        path = a.coco / row["image"]
        if sha(path) != row["image_sha256"]:
            raise ValueError("image mismatch")
        with Image.open(path) as im:
            image = im.convert("RGB")
        torch.cuda.synchronize(); start = time.perf_counter()
        with torch.inference_mode():
            result = agent.inspect_target(image, "traffic light", allow_crop_fallback=a.crop_fallback)
        torch.cuda.synchronize()
        pred = result.observations.get("grounding", {}).get("boxes", [])
        metric = DetectionMetrics()
        metric.add_batch([json.dumps([{"label": "traffic light", "bbox": b} for b in pred])],
                         [json.dumps([{"label": "traffic light", "bbox": b} for b in row["target_boxes"]])])
        metrics = metric.compute()
        records.append({"id": row["id"], "image_sha256": row["image_sha256"], "target_boxes": row["target_boxes"],
                        "result": result.to_dict(), "seconds": time.perf_counter() - start,
                        "detection_metrics": {k: metrics[k] for k in ("true_positives", "false_positives", "false_negatives")}})
        print("processed", row["id"], result.status, flush=True)
    write_lines(a.out / "records.jsonl", records)
    (a.out / "provenance.json").write_text(json.dumps({"source_sha256": sha(SOURCE), "records_sha256": sha(a.out / "records.jsonl"),
        "base_sha256": expected, "python": platform.python_version(), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(), "target": "traffic light", "max_new_tokens": 128, "num_beams": 1,
        "crop_fallback": a.crop_fallback,
        "selection": "first 8 positive image IDs from previously used agentic_multitask sample; not independent",
        "limitations": "single-task smoke test, no human assessment of region descriptions, no claim of recognition accuracy"}, indent=2) + "\n")


if __name__ == "__main__":
    main()

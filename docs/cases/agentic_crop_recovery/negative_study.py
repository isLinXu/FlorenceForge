"""Collect the fixed crop action on previously frozen empty negative images."""
import argparse
import json
import math
import platform
import time
from pathlib import Path

from docs.cases.coco_traffic_lights.run import load_model, read_lines, sha

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "agentic_live_validation"


def main():
    import torch
    from PIL import Image
    p = argparse.ArgumentParser(); p.add_argument("--coco", required=True, type=Path); p.add_argument("--adapter", required=True, type=Path)
    a = p.parse_args()
    if (HERE / "negative_records.jsonl").exists():
        raise FileExistsError("preserve existing records")
    provenance = json.loads((SOURCE / "collection_provenance.json").read_text())
    metrics = json.loads((SOURCE / "metrics.json").read_text())
    if (sha(SOURCE / "records.jsonl") != metrics["records_sha256"]
            or sha(a.adapter / "adapter_model.safetensors") != provenance["adapter_sha256"]
            or sha(a.adapter / "adapter_config.json") != provenance["adapter_config_sha256"]):
        raise ValueError("source or model mismatch")
    rows, records = read_lines(SOURCE / "cohort.jsonl"), read_lines(SOURCE / "records.jsonl")
    if [(r["id"], r["image_sha256"]) for r in rows] != [(r["id"], r["image_sha256"]) for r in records]:
        raise ValueError("cohort mismatch")
    chosen = [r for r, pred in zip(rows, records, strict=True) if not r["target_boxes"]
              and pred["result"]["observations"].get("grounding", {}).get("count") is None
              and len(pred["result"]["calls"]) == 1 and not pred["result"]["calls"][0]["error"]]
    model = load_model(a.adapter, False).eval()
    (HERE / "negative_provenance.json").write_text(json.dumps({
        "protocol_sha256": sha(HERE / "protocol.json"), "negative_protocol_sha256": sha(HERE / "negative_protocol.json"),
        "source_cohort_sha256": sha(SOURCE / "cohort.jsonl"), "source_records_sha256": sha(SOURCE / "records.jsonl"),
        "adapter_sha256": provenance["adapter_sha256"], "selected": len(chosen),
        "python": platform.python_version(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "gpu_shared": True}, indent=2) + "\n")
    with (HERE / "negative_records.jsonl").open("x") as out:
        for index, row in enumerate(chosen):
            path = a.coco / row["image"]
            if sha(path) != row["image_sha256"]:
                raise ValueError("image mismatch")
            with Image.open(path) as im:
                image = im.convert("RGB")
            w, h = image.size; crops = []
            for ymin, ymax in ((0, .6), (.4, 1)):
                for xmin, xmax in ((0, .6), (.4, 1)):
                    rect = [math.floor(w*xmin), math.floor(h*ymin), min(w, math.ceil(w*xmax)), min(h, math.ceil(h*ymax))]
                    torch.cuda.synchronize(); start = time.perf_counter()
                    try:
                        with torch.inference_mode():
                            raw = model.predict_task(image.crop(tuple(rect)), "CAPTION_TO_PHRASE_GROUNDING",
                                                     text_input="traffic light", max_new_tokens=128, num_beams=1)
                        torch.cuda.synchronize(); error = None
                    except Exception as exc:
                        torch.cuda.synchronize(); raw = None; error = f"{type(exc).__name__}: {exc}"
                    crops.append({"rect": rect, "raw": raw, "error": error, "seconds": time.perf_counter()-start})
            out.write(json.dumps({"id": row["id"], "image_sha256": row["image_sha256"],
                                  "image_size": [w, h], "crops": crops}, sort_keys=True) + "\n"); out.flush()
            if (index + 1) % 8 == 0:
                print("processed", index + 1, "/", len(chosen), flush=True)


if __name__ == "__main__":
    main()

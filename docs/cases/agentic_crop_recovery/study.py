"""Collect fixed crop actions on the existing primary-empty positive cases."""
import argparse
import json
import math
import platform
import time
from pathlib import Path

from docs.cases.coco_traffic_lights.run import load_model, read_lines, sha

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "agentic_abstention_mining"


def main():
    import torch
    from PIL import Image
    p = argparse.ArgumentParser(); p.add_argument("--coco", type=Path, required=True); p.add_argument("--adapter", type=Path, required=True)
    args = p.parse_args()
    if (HERE / "records.jsonl").exists():
        raise FileExistsError("preserve existing records")
    provenance = json.loads((SOURCE / "collection_provenance.json").read_text())
    metrics = json.loads((SOURCE / "metrics.json").read_text())
    if (sha(SOURCE / "records.jsonl") != metrics["records_sha256"]
            or sha(args.adapter / "adapter_model.safetensors") != provenance["adapter_sha256"]
            or sha(args.adapter / "adapter_config.json") != provenance["adapter_config_sha256"]):
        raise ValueError("source or model mismatch")
    source = {r["id"]: r for r in read_lines(SOURCE / "cohort.jsonl")}
    selected = read_lines(SOURCE / "cases.jsonl")
    if len(selected) != metrics["valid_paired_empty"]:
        raise ValueError("case count mismatch")
    model = load_model(args.adapter, False).eval()
    (HERE / "collection_provenance.json").write_text(json.dumps({
        "protocol_sha256": sha(HERE / "protocol.json"), "source_cases_sha256": sha(SOURCE / "cases.jsonl"),
        "source_records_sha256": sha(SOURCE / "records.jsonl"), "adapter_sha256": provenance["adapter_sha256"],
        "python": platform.python_version(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "generation": {"max_new_tokens": 128, "num_beams": 1}, "gpu_shared": True}, indent=2) + "\n")
    with (HERE / "records.jsonl").open("x") as out:
        for case in selected:
            row = source[case["id"]]; path = args.coco / row["image"]
            if sha(path) != case["image_sha256"]:
                raise ValueError("image mismatch")
            with Image.open(path) as im:
                image = im.convert("RGB")
            w, h = image.size; crops = []
            for ymin, ymax in ((0, 0.6), (0.4, 1)):
                for xmin, xmax in ((0, 0.6), (0.4, 1)):
                    rect = [math.floor(w*xmin), math.floor(h*ymin), min(w, math.ceil(w*xmax)), min(h, math.ceil(h*ymax))]
                    torch.cuda.synchronize(); start = time.perf_counter()
                    try:
                        with torch.inference_mode():
                            raw = model.predict_task(image.crop(tuple(rect)), "CAPTION_TO_PHRASE_GROUNDING",
                                                     text_input="traffic light", max_new_tokens=128, num_beams=1)
                        torch.cuda.synchronize()
                        error = None
                    except Exception as exc:
                        torch.cuda.synchronize(); raw = None; error = f"{type(exc).__name__}: {exc}"
                    crops.append({"rect": rect, "raw": raw, "error": error, "seconds": time.perf_counter()-start})
            out.write(json.dumps({"id": row["id"], "image_sha256": row["image_sha256"],
                                  "image_size": [w, h], "crops": crops}, sort_keys=True) + "\n"); out.flush()
            print("processed", case["id"], flush=True)


if __name__ == "__main__":
    main()

"""Generate native predictions on the two frozen COCO grounding holdouts."""
import argparse
import json
from pathlib import Path
import time

from docs.cases.coco_traffic_lights.run import read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
COHORTS = HERE.parent / "grounding_followup"
TARGETS = {"traffic": "traffic light", "cup": "cup"}


def task_prompt(backend, target):
    if backend == "paligemma":
        return f"detect {target}"
    return (f"Detect all instances of {target} in the provided image. "
            "Provide their bounding boxes. If none are present, return an empty result.")


def predict(backend, checkpoint, coco, out, *, adapter=False):
    import torch
    from PIL import Image
    import transformers
    from florence_forge.core.config import ModelConfig
    from florence_forge.core.backends import VLMBackendRegistry

    cfg = ModelConfig(model_name=str(checkpoint.resolve()), backend_name=backend, device="cuda:0",
                      torch_dtype="bfloat16", device_map="cuda:0", attn_implementation="sdpa", use_lora=False)
    if adapter:
        from florence_forge.core.model import Florence2MultiTaskModel
        wrapper = Florence2MultiTaskModel.load_pretrained(str(checkpoint), cfg)
        model = wrapper._backend
    else:
        model = VLMBackendRegistry.create(backend, cfg).load()
    name = f"{backend}_lora" if adapter else backend
    model.eval()
    prompts = {}
    for task, target in TARGETS.items():
        prompt = task_prompt(backend, target)
        prompts[task] = prompt
        rows = [r for r in read_lines(COHORTS / task / "cohort.jsonl") if r["split"] == "holdout"]
        predictions = []
        batch_size = 4 if backend == "paligemma" else 1
        start = time.monotonic()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(0, len(rows), batch_size):
                batch = rows[j:j + batch_size]
                images = []
                for row in batch:
                    p = coco / row["image"]
                    if sha(p) != row["image_sha256"]:
                        raise ValueError(f"Unexpected image digest: {p}")
                    with Image.open(p) as image:
                        images.append(image.convert("RGB"))
                inputs = model.encode(images=images, text=[prompt] * len(batch), padding=True)
                ids = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=128, use_cache=True)
                texts = model.decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
                for index, (r, raw) in enumerate(zip(batch, texts, strict=True)):
                    entry = dict(id=r["id"], image_sha256=r["image_sha256"], raw=raw)
                    if backend == "youtuvl":
                        h, w = inputs["spatial_shapes"][index].tolist()
                        entry["coordinate_size"] = [16 * w, 16 * h]
                    predictions.append(entry)
                if j == 0 or (j + batch_size) % 32 == 0:
                    print(backend, task, len(predictions), repr(texts[0][:160]), flush=True)
        write_lines(out / f"{name}_{task}.jsonl", predictions)
        print("elapsed", time.monotonic() - start, flush=True)
    (out / f"{name}_run.json").write_text(json.dumps(dict(model=checkpoint.name, prompts=prompts,
        torch=str(torch.__version__), transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
        max_new_tokens=128, batch_size=batch_size, model_class=type(model.model).__name__,
        params=sum(p.numel() for p in model.model.parameters())), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["paligemma", "youtuvl"])
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--coco", required=True, type=Path)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--adapter", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    predict(args.backend, args.checkpoint, args.coco, args.out, adapter=args.adapter)

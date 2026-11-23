"""Train one joint grounding LoRA on the archived 192 images with model-native responses."""
import argparse
import json
from pathlib import Path
import random

from docs.cases.cross_backend.run import COHORTS, HERE, TARGETS, task_prompt
from docs.cases.coco_traffic_lights.run import read_lines, sha

SEED = 314159


def pali_answer(boxes, target):
    parts = []
    for box in boxes:
        x1, y1, x2, y2 = [min(1023, round(x * 1024 / 999)) for x in box]
        parts.append("".join(f"<loc{v:04d}>" for v in (y1, x1, y2, x2)) + " " + target)
    return " ; ".join(parts)


def youtu_answer(boxes, target, size):
    if not boxes:
        return ""
    w, h = size
    parts = [f"<ref>{target}</ref>"]
    for box in boxes:
        x1, y1, x2, y2 = [round(val * dim / 999) for val, dim in zip(box, [w, h, w, h])]
        parts.append(f"<box><x_{x1}><y_{y1}><x_{x2}><y_{y2}></box>")
    return "".join(parts)


def train(backend, checkpoint, coco, adapter, out):
    import torch
    from PIL import Image
    from transformers import set_seed
    from florence_forge.core.config import ModelConfig, LoRAConfig
    from florence_forge.core.model import Florence2MultiTaskModel

    rows = read_lines(COHORTS / "joint" / "cohort.jsonl")
    if len(rows) != 192:
        raise ValueError("Missing joint training examples")
    random.Random(SEED).shuffle(rows)
    set_seed(SEED)
    if backend == "paligemma":
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        targets = [k.removesuffix(".weight") for k in index["weight_map"] if k.startswith("language_model.")
                   and k.endswith(("self_attn.q_proj.weight", "self_attn.v_proj.weight"))]
    else:
        targets = ["q_b_proj", "kv_b_proj"]
    cfg = ModelConfig(model_name=str(checkpoint.resolve()), backend_name=backend, device="cuda:0",
        device_map="cuda:0", torch_dtype="bfloat16", attn_implementation="sdpa", use_lora=True,
        lora_config=LoRAConfig(r=8, lora_alpha=16, lora_dropout=0, target_modules=targets, modules_to_save=[]))
    model = Florence2MultiTaskModel(cfg).load().train()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    losses, norms = [], []
    for i, row in enumerate(rows, 1):
        path = coco / row["image"]
        if sha(path) != row["image_sha256"]:
            raise ValueError(f"Unexpected image digest: {path}")
        with Image.open(path) as f:
            img = f.convert("RGB")
        target = TARGETS[row["task"]]
        prompt = task_prompt(backend, target)
        if backend == "paligemma":
            inputs = model.processor(images=img, text=prompt, suffix=pali_answer(row["target_boxes"], target),
                                     return_tensors="pt")
        else:
            inputs = model._backend.encode(images=[img], text=[prompt])
            h, w = inputs["spatial_shapes"][0].tolist()
            response = youtu_answer(row["target_boxes"], target, (16*w, 16*h))
            tokenizer = model.processor.tokenizer
            suffix = tokenizer(response, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            ids = torch.tensor([suffix], device=inputs["input_ids"].device)
            inputs["labels"] = torch.cat((torch.full_like(inputs["input_ids"], -100), ids), 1)
            inputs["input_ids"] = torch.cat((inputs["input_ids"], ids), 1)
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inputs, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss on {row['id']}")
        (loss / 4).backward()
        losses.append(loss.item())
        if i % 4 == 0:
            norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            norms.append(norm.item())
            optim.step()
            optim.zero_grad(set_to_none=True)
            if i % 32 == 0:
                print(backend, "step", i//4, "loss", sum(losses[-4:])/4, flush=True)
    model.save_pretrained(str(adapter))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{backend}_training.json").write_text(json.dumps(dict(seed=SEED, steps=len(norms),
        sample_losses=losses, gradient_norms=norms, trainable_parameters=sum(p.numel() for p in params),
        cohort_sha256=sha(COHORTS / "joint" / "cohort.jsonl"), adapter_sha256=sha(adapter / "adapter_model.safetensors")),
        indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["paligemma","youtuvl"])
    for key in ("checkpoint", "adapter", "coco"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--out", default=HERE, type=Path)
    args = parser.parse_args()
    train(args.backend, args.checkpoint, args.coco, args.adapter, args.out)

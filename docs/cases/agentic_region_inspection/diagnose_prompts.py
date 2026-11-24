"""Inspect actual encoder inputs and outputs for region/task interventions."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from docs.cases.coco_traffic_lights.run import load_model, sha

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(); p.add_argument("--base", type=Path, required=True); p.add_argument("--coco", type=Path, required=True)
    args = p.parse_args(); output = HERE / "prompt_diagnostic.json"
    if output.exists():
        raise FileExistsError("preserve diagnostic")
    model = load_model(args.base, False).eval()
    image_path = args.coco / "val2017/000000026204.jpg"
    with Image.open(image_path) as im:
        image = im.convert("RGB")
    cases = [("ground", "CAPTION_TO_PHRASE_GROUNDING", "traffic light"),
             ("region_match", "REGION_TO_DESCRIPTION", "<loc_170><loc_366><loc_199><loc_445>"),
             ("region_other", "REGION_TO_DESCRIPTION", "<loc_500><loc_500><loc_900><loc_900>"),
             ("category_match", "REGION_TO_CATEGORY", "<loc_170><loc_366><loc_199><loc_445>"),
             ("caption", "DETAILED_CAPTION", None)]
    records = []
    for name, task, text in cases:
        # Record the actual processor input ids, not only the constructed template.
        from florence_forge.core.tasks import get_task_config_typed
        prompt = get_task_config_typed(task).prompt + (text or "")
        encoded = model._backend.encode(images=[image], text=[prompt])
        ids = encoded["input_ids"][0].tolist()
        with torch.inference_mode():
            raw = model.predict_task(image, task, text_input=text, max_new_tokens=128, num_beams=1)
        records.append({"case": name, "task": task, "text_input": text, "raw_prompt": prompt,
                        "encoded_text": model.processor.tokenizer.decode(ids, skip_special_tokens=False),
                        "input_ids": ids, "output": raw})
    output.write_text(json.dumps({"image_sha256": sha(image_path), "model_sha256": sha(args.base / "model.safetensors"),
                                  "cases": records}, indent=2) + "\n")
    for record in records:
        print(record["case"], record["encoded_text"], "=>", record["output"], flush=True)


if __name__ == "__main__":
    main()

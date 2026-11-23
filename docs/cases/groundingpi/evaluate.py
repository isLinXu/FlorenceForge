"""Evaluate GroundingPI on the frozen COCO holdouts."""
import argparse
import json
from pathlib import Path
import re
import torch
from PIL import Image
from florence_forge.core.backends import GroundingPIBackend
from florence_forge.core.config import ModelConfig
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics
from docs.cases.coco_traffic_lights.run import read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "grounding_followup"


def parse(raw):
    if not raw.endswith('<|im_end|>'):
        raise ValueError('Incomplete model generation')
    content = raw.removesuffix('<|im_end|>')
    entry = r'<\|object_ref_start\|>[^<]+<\|object_ref_end\|><\|box_start\|>(?:None|(?:<\d+>){4}(?:,(?:<\d+>){4})*)<\|box_end\|>'
    if not re.fullmatch(entry + r'(?:, ' + entry + r')*', content):
        raise ValueError(f'Malformed model output: {content}')
    entries = re.findall(r'<\|object_ref_start\|>(.*?)<\|object_ref_end\|><\|box_start\|>(.*?)<\|box_end\|>', content)
    boxes = []
    for label, payload in entries:
        for item in payload.split(','):
            coords = re.findall(r'<(\d+)>', item)
            if len(coords) == 4:
                values = [int(x) for x in coords]
                if any(v > 999 for v in values) or values[0] >= values[2] or values[1] >= values[3]:
                    raise ValueError(f'Invalid bounding box: {values}')
                boxes.append({'label': label, 'bbox': values})
    return json.dumps(boxes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--adapter", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = ModelConfig(model_name=str(args.model), backend_name='groundingpi',
        device='cuda:0', device_map='cuda:0', torch_dtype='bfloat16')
    if args.adapter:
        from florence_forge.core.model import Florence2MultiTaskModel
        model = Florence2MultiTaskModel.load_pretrained(str(args.model), config)._backend.eval()
    else:
        model = GroundingPIBackend(config).load().eval()
    results = {}
    for task, label in [('traffic', 'traffic light'), ('cup', 'cup')]:
        rows = [r for r in read_lines(DATA / task / 'cohort.jsonl') if r['split'] == 'holdout']
        predictions = []
        total = DetectionMetrics()
        alarms = 0
        invalid = 0
        with torch.inference_mode():
            for row in rows:
                path = args.coco / row['image']
                if sha(path) != row['image_sha256']:
                    raise ValueError('Image hash mismatch')
                with Image.open(path) as img:
                    image = img.convert('RGB')
                inputs = model.encode([image], f'Locate all the instances that match the following categories: {label}.')
                ids = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=128)
                raw = model.decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=False)[0]
                try:
                    prediction = parse(raw)
                except ValueError:
                    invalid += 1
                else:
                    total.add_batch([prediction], [row['reference']])
                    single = DetectionMetrics()
                    single.add_batch([prediction], [row['reference']])
                    alarms += int(not row['target_boxes'] and single.compute()['false_positives'] > 0)
                predictions.append({'id': row['id'], 'image_sha256': row['image_sha256'], 'raw': raw})
                if len(predictions) % 16 == 0:
                    print(task, len(predictions), flush=True)
        write_lines(args.out / f'{task}.jsonl', predictions)
        results[task] = {**total.compute(), 'negative_images_with_false_alarms': alarms, 'invalid_outputs': invalid}
        (args.out / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()

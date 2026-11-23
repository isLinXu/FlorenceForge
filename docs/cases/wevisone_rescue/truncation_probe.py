"""Probe greedy decoding limits for the failed held-out sample."""
import json
from pathlib import Path
import torch
from PIL import Image
from florence_forge.core.backends import WeVisOneBackend
from florence_forge.core.config import ModelConfig
from docs.cases.wevisone.evaluate import parse

HERE = Path(__file__).resolve().parent
COCO = Path('/comp_robot/home/xu.lin/public_data/coco2017')
rows = [json.loads(x) for x in (HERE/'cohorts/traffic/cohort.jsonl').read_text().splitlines()]
row = next(r for r in rows if r['id'] == 60437)
from docs.cases.coco_traffic_lights.run import sha
if sha(COCO/row['image']) != row['image_sha256']:
    raise ValueError('Image hash mismatch')
config = ModelConfig(model_name='outputs/grounding_models/WeVisOne-VL-2B', backend_name='wevisone-vl',
                     device='cuda:0', device_map='cuda:0', torch_dtype='bfloat16')
model = WeVisOneBackend(config).load().eval()
with Image.open(COCO/row['image']) as im:
    image = im.convert('RGB')
inputs = model.encode([image], 'Locate all the instances that match the following description: traffic light.')
results = []
with torch.inference_mode():
    for n in (128, 256, 512):
        ids = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=n)
        gen = ids[:, inputs['input_ids'].shape[1]:]
        raw = model.decode(gen, skip_special_tokens=False)[0]
        try:
            parsed, error = json.loads(parse(raw)), None
        except ValueError as exc:
            parsed, error = None, str(exc)[:250]
        results.append(dict(max_new_tokens=n, generated_tokens=gen.shape[1], raw=raw, parsed=parsed, error=error))
        print(n, gen.shape[1], error, flush=True)
(HERE/'truncation_probe.json').write_text(json.dumps(dict(id=row['id'], image_sha256=row['image_sha256'],
                                                         results=results), indent=2)+'\n')

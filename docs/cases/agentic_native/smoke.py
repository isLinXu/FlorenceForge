"""Run three representative agent requests on one fixed COCO image."""
import argparse
import json
from pathlib import Path
from PIL import Image
from docs.cases.coco_traffic_lights.run import load_model, read_lines, sha
from florence_forge.agentic import AdaptiveFlorenceAgent

p = argparse.ArgumentParser()
p.add_argument('--coco', type=Path, required=True)
p.add_argument('--model', type=Path, required=True)
p.add_argument('--out', type=Path, default=Path(__file__).with_name('smoke.json'))
args = p.parse_args()
row = next(r for r in read_lines(Path('docs/cases/coco_traffic_lights/cohort.jsonl'))
           if r['id'] == 26204 and r['split'] == 'holdout')
path = args.coco / row['image']
if sha(path) != row['image_sha256']:
    raise ValueError('Image hash mismatch')
model = load_model(args.model, False)
with Image.open(path) as im:
    image = im.convert('RGB')
agent = AdaptiveFlorenceAgent(model, backend_kwargs={'max_new_tokens': 128, 'num_beams': 1})
results = []
for goal in ['describe the image', 'read the text', 'how many traffic lights in the image?']:
    result = agent.run(image, goal)
    results.append(result.to_dict())
    print(goal, result.status, [c['task'] for c in result.calls], flush=True)
args.out.write_text(json.dumps(dict(model='microsoft/Florence-2-base-ft', image_id=row['id'],
                                    image_sha256=row['image_sha256'], reference_boxes=row['target_boxes'],
                                    results=results), ensure_ascii=False, indent=2)+'\n')

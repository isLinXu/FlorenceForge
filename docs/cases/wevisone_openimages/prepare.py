"""Freeze all available non-group Open Images validation traffic lights."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from docs.cases.coco_traffic_lights.run import sha, write_lines

ROOT = Path('/comp_robot/home/xu.lin/public_data/openimages_v7')
HERE = Path(__file__).resolve().parent
LABEL = '/m/015qff'
boxes = defaultdict(list)
for row in csv.DictReader((ROOT/'annotations/bbox/validation_bbox.csv').open()):
    if row['LabelName'] == LABEL:
        boxes[row['ImageID']].append(row)
negative = set()
for row in csv.DictReader((ROOT/'annotations/imagelabels/validation_human.csv').open()):
    if row['LabelName'] == LABEL and float(row['Confidence']) == 0:
        negative.add(row['ImageID'])
if set(boxes) & negative:
    raise ValueError('Conflicting positive and negative annotations')
prior_hashes = set()
for path in HERE.parent.rglob('cohort.jsonl'):
    if HERE in path.parents:
        continue
    for line in path.read_text().splitlines():
        prior_hashes.add(json.loads(line)['image_sha256'])
rows = []
eligible = [(key, value) for key, value in boxes.items() if not any(x['IsGroupOf'] == '1' for x in value)]
eligible += [(key, []) for key in negative]
for key, annotations in sorted(eligible):
    image = Path('images/validation') / (key+'.jpg')
    if not (ROOT/image).is_file():
        continue
    digest = sha(ROOT/image)
    if digest in prior_hashes:
        continue
    coords = []
    for ann in annotations:
        box = [round(float(ann[k])*999) for k in ('XMin','YMin','XMax','YMax')]
        if not (0 <= box[0] < box[2] <= 999 and 0 <= box[1] < box[3] <= 999):
            raise ValueError(f'Invalid normalized box: {key}')
        coords.append(box)
    coords.sort()
    reference = 'traffic light'+''.join(f'<loc_{v}>' for box in coords for v in box) if coords else ''
    rows.append(dict(id=key, split='holdout', image=str(image), image_sha256=digest,
                     target_boxes=coords, reference=reference))
dest = HERE/'cohorts/traffic'
dest.mkdir(parents=True, exist_ok=True)
write_lines(dest/'cohort.jsonl', rows)
inputs = [ROOT/'annotations/bbox/validation_bbox.csv',ROOT/'annotations/imagelabels/validation_human.csv',
          ROOT/'metadata/class_descriptions_boxable.csv']
(HERE/'provenance.json').write_text(json.dumps(dict(
    dataset='Open Images V7 validation', label_id=LABEL,
    selection='all available bounding-box positives excluding group-of, and human-verified negatives; exclude previous case image hashes',
    positives=sum(bool(x['target_boxes']) for x in rows), negatives=sum(not x['target_boxes'] for x in rows),
    source_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
    cohort_sha256=sha(dest/'cohort.jsonl')),indent=2)+'\n')
print(len(rows), sum(bool(r['target_boxes']) for r in rows), sum(not r['target_boxes'] for r in rows))

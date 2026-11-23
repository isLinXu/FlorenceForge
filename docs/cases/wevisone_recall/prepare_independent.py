"""Build a new stratified validation set disjoint from all earlier case images."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from docs.cases.coco_traffic_lights.run import normalize_bbox, read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
CASES = HERE.parent
TASKS = {'traffic': ('car', 'traffic light', 16), 'cup': ('dining table', 'cup', 64)}


def prepare(coco):
    previous = []
    for path in [CASES/'coco_traffic_lights/cohort.jsonl',
                 CASES/'grounding_followup/traffic/cohort.jsonl',
                 CASES/'grounding_followup/cup/cohort.jsonl']:
        previous.extend(read_lines(path))
    ids = {r['id'] for r in previous}
    hashes = {r['image_sha256'] for r in previous}
    annotation = coco/'annotations/instances_val2017.json'
    expected = json.loads((CASES/'coco_traffic_lights/provenance.json').read_text())['annotations_sha256']['instances_val2017.json']
    if sha(annotation) != expected:
        raise ValueError('COCO validation annotations changed')
    data = json.loads(annotation.read_bytes())
    cats = {r['name']: r['id'] for r in data['categories']}
    images = {r['id']: r for r in data['images']}
    for task, (context, target, count) in TASKS.items():
        valid, crowd, boxes = set(), set(), defaultdict(list)
        for ann in data['annotations']:
            if ann['category_id'] == cats[context] and not ann['iscrowd']:
                valid.add(ann['image_id'])
            if ann['category_id'] == cats[target]:
                if ann['iscrowd']:
                    crowd.add(ann['image_id'])
                else:
                    boxes[ann['image_id']].append(ann['bbox'])
        pool = sorted(valid - crowd - ids)
        random.Random(438781).shuffle(pool)
        chosen = []
        for positive in (True, False):
            needed = count
            for key in pool:
                if key in ids or bool(boxes.get(key)) != positive:
                    continue
                img = images[key]
                path = Path('val2017') / img['file_name']
                digest = sha(coco / path)
                if digest in hashes:
                    continue
                coords = sorted(normalize_bbox(b, (img['width'],img['height']),input_format='xywh') for b in boxes[key])
                reference = target + ''.join(f'<loc_{v}>' for box in coords for v in box) if coords else ''
                chosen.append(dict(id=key, split='holdout', image=str(path), image_sha256=digest,
                                   target_boxes=coords, reference=reference))
                ids.add(key)
                hashes.add(digest)
                needed -= 1
                if needed == 0:
                    break
            if needed:
                raise ValueError(f'Insufficient independent {task} examples')
        directory = HERE/'independent'/task
        directory.mkdir(parents=True, exist_ok=True)
        write_lines(directory/'cohort.jsonl', sorted(chosen, key=lambda r:r['id']))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--coco', type=Path, required=True)
    prepare(p.parse_args().coco)

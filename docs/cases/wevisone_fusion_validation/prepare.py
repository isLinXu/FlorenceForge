"""Create a frozen COCO image set for the fixed gated-fusion validation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from docs.cases.coco_traffic_lights.run import normalize_bbox, read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
CASES = HERE.parent
TASKS = {'traffic': ('traffic light', 'car'), 'cup': ('cup', 'dining table')}


def prepare(coco, out):
    paths = [
        CASES/'coco_traffic_lights/cohort.jsonl',
        CASES/'grounding_followup/traffic/cohort.jsonl',
        CASES/'grounding_followup/cup/cohort.jsonl',
        CASES/'wevisone_recall/independent/traffic/cohort.jsonl',
        CASES/'wevisone_recall/independent/cup/cohort.jsonl',
    ]
    previous = [row for path in paths for row in read_lines(path)]
    ids = {row['id'] for row in previous}
    hashes = {row['image_sha256'] for row in previous}
    annotation = coco/'annotations/instances_val2017.json'
    expected = json.loads((CASES/'coco_traffic_lights/provenance.json').read_text())['annotations_sha256']['instances_val2017.json']
    if sha(annotation) != expected:
        raise ValueError('COCO validation annotations changed')
    data = json.loads(annotation.read_bytes())
    categories = {c['name']: c['id'] for c in data['categories']}
    images = {image['id']: image for image in data['images']}
    for task, (target, context) in TASKS.items():
        boxes, crowd, contexts = defaultdict(list), set(), set()
        for annotation in data['annotations']:
            if annotation['category_id'] == categories[context] and not annotation['iscrowd']:
                contexts.add(annotation['image_id'])
            if annotation['category_id'] == categories[target]:
                if annotation['iscrowd']:
                    crowd.add(annotation['image_id'])
                else:
                    boxes[annotation['image_id']].append(annotation['bbox'])
        pool = sorted(set(images) - crowd - ids)
        random.Random(917143).shuffle(pool)
        cohort = []
        for positive in (True, False):
            remaining = 64
            for key in pool:
                if key in ids or bool(boxes.get(key)) != positive:
                    continue
                image = images[key]
                path = Path('val2017')/image['file_name']
                digest = sha(coco/path)
                if digest in hashes:
                    continue
                coords = sorted(normalize_bbox(b, (image['width'], image['height']), input_format='xywh')
                                for b in boxes[key])
                reference = target + ''.join(f'<loc_{v}>' for box in coords for v in box) if coords else ''
                cohort.append(dict(id=key, split='holdout', image=str(path), image_sha256=digest,
                    target_boxes=coords, reference=reference, context_present=key in contexts))
                ids.add(key)
                hashes.add(digest)
                remaining -= 1
                if not remaining:
                    break
            if remaining:
                raise ValueError(f'Insufficient {task} samples: {remaining} remaining')
        dest=out/task
        dest.mkdir(parents=True, exist_ok=True)
        write_lines(dest/'cohort.jsonl', sorted(cohort, key=lambda row:row['id']))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--coco', required=True, type=Path)
    p.add_argument('--out', type=Path, default=HERE/'cohorts')
    args=p.parse_args()
    prepare(args.coco,args.out)

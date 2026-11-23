"""Freeze fresh training-split COCO images for proposal-count rescue validation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from docs.cases.coco_traffic_lights.run import normalize_bbox, read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
CASES = HERE.parent


def prepare(coco, out):
    paths = [CASES/'coco_traffic_lights/cohort.jsonl',
             CASES/'grounding_followup/traffic/cohort.jsonl',
             CASES/'grounding_followup/cup/cohort.jsonl',
             CASES/'wevisone_recall/independent/traffic/cohort.jsonl',
             CASES/'wevisone_recall/independent/cup/cohort.jsonl',
             CASES/'wevisone_fusion_validation/cohorts/traffic/cohort.jsonl',
             CASES/'wevisone_fusion_validation/cohorts/cup/cohort.jsonl']
    prior = [row for path in paths for row in read_lines(path)]
    ids = {r['id'] for r in prior}
    hashes = {r['image_sha256'] for r in prior}
    annotation = coco/'annotations/instances_train2017.json'
    expected = json.loads((CASES/'coco_traffic_lights/provenance.json').read_text())['annotations_sha256']['instances_train2017.json']
    if sha(annotation) != expected:
        raise ValueError('COCO train annotations changed')
    data = json.loads(annotation.read_bytes())
    categories = {c['name']:c['id'] for c in data['categories']}
    images = {r['id']:r for r in data['images']}
    for task,target in [('traffic','traffic light'),('cup','cup')]:
        boxes, crowd = defaultdict(list), set()
        for ann in data['annotations']:
            if ann['category_id'] == categories[target]:
                if ann['iscrowd']:
                    crowd.add(ann['image_id'])
                else:
                    boxes[ann['image_id']].append(ann['bbox'])
        pool = sorted(set(images)-crowd-ids)
        random.Random(516029).shuffle(pool)
        selected=[]
        for positive in (True,False):
            need=64
            for key in pool:
                if key in ids or bool(boxes.get(key)) != positive:
                    continue
                image=images[key]
                path=Path('train2017')/image['file_name']
                digest=sha(coco/path)
                if digest in hashes:
                    continue
                coords=sorted(normalize_bbox(b,(image['width'],image['height']),input_format='xywh') for b in boxes[key])
                ref=target+''.join(f'<loc_{v}>' for box in coords for v in box) if coords else ''
                selected.append(dict(id=key,split='holdout',image=str(path),image_sha256=digest,
                                     target_boxes=coords,reference=ref))
                ids.add(key)
                hashes.add(digest)
                need-=1
                if not need: break
            if need:
                raise ValueError(f'Insufficient {task} examples')
        dest=out/task
        dest.mkdir(parents=True,exist_ok=True)
        write_lines(dest/'cohort.jsonl',sorted(selected,key=lambda r:r['id']))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--coco',required=True,type=Path)
    p.add_argument('--out',type=Path,default=HERE/'cohorts')
    args=p.parse_args()
    prepare(args.coco,args.out)

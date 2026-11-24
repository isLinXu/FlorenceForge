"""Freeze new COCO traffic-light trajectories, excluding previous case images."""
import argparse,json,random
from collections import defaultdict
from pathlib import Path
from docs.cases.coco_traffic_lights.run import normalize_bbox,read_lines,sha,write_lines
HERE=Path(__file__).resolve().parent
CASES=HERE.parent
p=argparse.ArgumentParser()
p.add_argument('--coco',type=Path,required=True)
p.add_argument('--out',type=Path,default=HERE)
args=p.parse_args()
ann=args.coco/'annotations/instances_train2017.json'
expected=json.loads((CASES/'coco_traffic_lights/provenance.json').read_text())['annotations_sha256']['instances_train2017.json']
if sha(ann)!=expected:raise ValueError('COCO annotations mismatch')
prior_ids=set();prior_hash=set()
# All project case JSONL entries with image identity, including predictions.
for path in CASES.rglob('*.jsonl'):
    if HERE in path.parents:continue
    for row in read_lines(path):
        digest=row.get('image_sha256')
        if digest:
            prior_hash.add(digest)
            if isinstance(row.get('id'),int):prior_ids.add(row['id'])
data=json.loads(ann.read_bytes())
cat={r['name']:r['id'] for r in data['categories']}
images={r['id']:r for r in data['images']}
traffic=defaultdict(list);cars=set();crowds=set()
for a in data['annotations']:
    if a['category_id']==cat['car'] and not a['iscrowd']:cars.add(a['image_id'])
    if a['category_id']==cat['traffic light']:
        if a['iscrowd']:crowds.add(a['image_id'])
        else:traffic[a['image_id']].append(a['bbox'])
pool=sorted(cars-crowds-prior_ids)
random.Random(3112501).shuffle(pool)
rows=[]
for positive in (True,False):
    selected=[]
    for key in pool:
        if bool(traffic.get(key))!=positive:continue
        img=images[key];path=Path('train2017')/img['file_name']
        digest=sha(args.coco/path)
        if digest in prior_hash:continue
        boxes=sorted(normalize_bbox(b,(img['width'],img['height']),input_format='xywh') for b in traffic[key])
        selected.append({'id':key,'image':str(path),'image_sha256':digest,'target_boxes':boxes})
        prior_ids.add(key);prior_hash.add(digest)
        if len(selected)==64:break
    if len(selected)!=64:raise ValueError('insufficient images')
    for i,row in enumerate(selected):
        row['split']='development' if i<32 else 'test'
        rows.append(row)
out=args.out
out.mkdir(parents=True,exist_ok=True)
write_lines(out/'cohort.jsonl',sorted(rows,key=lambda r:(r['split'],r['id'])))
(out/'provenance.json').write_text(json.dumps({
 'selection':'COCO train2017; seed 3112501; contains non-crowd car; excludes traffic-light crowd, previous case ID and image SHA; 32 positive and 32 negative each in development and test.',
 'annotation_sha256':sha(ann),'cohort_sha256':sha(out/'cohort.jsonl'),
 'selection_prior_unique_ids':len(prior_ids)-len(rows),
 'limitation':'disjoint from project cases and adapter training by ID and bytes; not scene-disjoint; base pretraining exposure unknown; forced 50% prevalence.'},indent=2)+'\n')
print('selected',len(rows))

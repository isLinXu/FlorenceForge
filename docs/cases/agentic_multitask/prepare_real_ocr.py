"""Freeze COCO-Text V2 validation images with legible English word annotations."""
import json,random,zipfile
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines,sha,write_lines

HERE=Path(__file__).resolve().parent
COCO=Path('/comp_robot/home/xu.lin/public_data/coco2017')
ARCHIVE=Path('/tmp/ff-cocotext-v2.zip')
with zipfile.ZipFile(ARCHIVE).open('cocotext.v2.json') as f:
    data=json.load(f)
prior=set()
for p in (HERE.parent).rglob('cohort.jsonl'):
    for row in read_lines(p):
        if row.get('image_sha256'): prior.add(row['image_sha256'])
for row in read_lines(HERE/'coco.jsonl'):
    prior.add(row['image_sha256'])
keys=sorted(data['imgs'],key=int)
random.Random(92117).shuffle(keys)
selected=[]
for key in keys:
    meta=data['imgs'][key]
    if meta['set']!='val': continue
    anns=[data['anns'][str(i)] for i in data['imgToAnns'].get(key,[])]
    if not 1 <= len(anns) <= 5: continue
    if any(a.get('legibility')!='legible' or a.get('language')!='english' or
           not a.get('utf8_string','').strip() for a in anns): continue
    imgid=int(key)
    filename=f'{imgid:012}.jpg'
    candidates=[Path(split)/filename for split in ('val2017','train2017')]
    path=next((p for p in candidates if (COCO/p).is_file()),None)
    if not path: continue
    digest=sha(COCO/path)
    if digest in prior: continue
    selected.append({'id':imgid,'image':str(path),'image_sha256':digest,
                     'words':[a['utf8_string'] for a in anns],
                     'annotation_ids':[a['id'] for a in anns]})
    prior.add(digest)
    if len(selected)==32: break
if len(selected)!=32: raise ValueError(f'insufficient samples: {len(selected)}')
write_lines(HERE/'real_ocr.jsonl',sorted(selected,key=lambda x:x['id']))
(HERE/'real_ocr_provenance.json').write_text(json.dumps({
  'source':'COCO-Text V2.0 validation; https://bgshih.github.io/cocotext/',
  'annotation_archive_sha256':sha(ARCHIVE),
  'selection':'seed 92117, randomly ordered COCO-Text val images with 1-5 annotations, all legible English and nonempty transcription, matching local COCO 2017 images, excluding earlier project cohort hashes.',
  'size':len(selected),'manifest_sha256':sha(HERE/'real_ocr.jsonl'),
  'license':'COCO-Text annotations CC BY 4.0; images retain their original COCO image licenses.',
  'pretraining_exposure':'unknown'},indent=2)+'\n')
print(len(selected))

"""Freeze GQA VQA questions outside the current agent's supported abilities."""
import json,random,re,zipfile
from pathlib import Path
from docs.cases.coco_traffic_lights.run import sha,write_lines

HERE=Path(__file__).resolve().parent
SOURCE=Path('/comp_robot/home/xu.lin/public_data/GQA/raw/questions1.2.zip')
with zipfile.ZipFile(SOURCE).open('testdev_balanced_questions.json') as f:
    data=json.load(f)
keys=sorted(data);random.Random(813711).shuffle(keys)
rows=[]
for key in keys:
    item=data[key];question=item['question']
    # This subset assesses unsupported visual QA, not the supported counting,
    # full-scene captioning or text-transcription tasks.
    if re.search(r'\b(how many|count|read|ocr|transcribe)\b',question,re.I):continue
    if re.search(r'\b(describe|caption|what is in (the|this) (image|picture))\b',question,re.I):continue
    rows.append({'id':key,'question':question,'expected':'abstain','answer':item.get('answer'),
                 'image_id':item.get('imageId')})
    if len(rows)==100:break
if len(rows)!=100:raise ValueError('not enough questions')
write_lines(HERE/'gqa_abstention.jsonl',rows)
(HERE/'gqa_provenance.json').write_text(json.dumps({
    'source':'GQA testdev_balanced_questions.json, local questions1.2.zip',
    'zip_sha256':sha(SOURCE),'seed':813711,'questions':len(rows),
    'selection':'Uniform pseudorandom ID order; exclude questions mentioning counting, OCR, transcription, or explicit whole-scene captioning. Remaining VQA answers require semantic reasoning not supported by the present agent.',
    'limitation':'GQA visual reasoning questions are a benchmark distribution, not necessarily real user requests. This is an abstention-only test, not an overall routing benchmark.',
    'manifest_sha256':sha(HERE/'gqa_abstention.jsonl')},indent=2)+'\n')
print(len(rows))

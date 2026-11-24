"""Evaluate fixed routing, COCO tasks, synthetic OCR, and injected fallback."""
import argparse
from collections import Counter, defaultdict
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from docs.cases.coco_traffic_lights.run import load_model, normalize_bbox, read_lines, sha, write_lines
from florence_forge.agentic import AdaptiveFlorenceAgent
from florence_forge.evaluation.structured_vp_decoder import FlorenceNativeDetectionParser
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent


class Fake:
    def predict_task(self, images, task_name, text_input=None, **kwargs):
        return {'OD':'object<loc_1><loc_2><loc_3><loc_4>',
                'CAPTION_TO_PHRASE_GROUNDING':'object<loc_1><loc_2><loc_3><loc_4>',
                'OCR_WITH_REGION':'text', 'OCR':'text', 'DETAILED_CAPTION':'description'}[task_name]


class Timed:
    def __init__(self, model, inject=False):
        self.model, self.inject, self.times = model, inject, []
    def predict_task(self, images, task_name, text_input=None, **kwargs):
        if self.inject and task_name == 'OCR_WITH_REGION':
            self.times.append({'task':task_name,'seconds':0.0,'injected':True})
            raise RuntimeError('injected region OCR failure')
        torch.cuda.synchronize()
        start=time.perf_counter()
        try:
            return self.model.predict_task(images=images, task_name=task_name, text_input=text_input, **kwargs)
        finally:
            torch.cuda.synchronize()
            self.times.append({'task':task_name,'seconds':time.perf_counter()-start,'injected':False})


def clean(text):
    return re.sub(r'<[^>]+>', '', text or '').strip()


def normalized(text):
    return re.sub(r'[^A-Z0-9]', '', clean(text).upper())


def distance(a,b):
    prev=list(range(len(b)+1))
    for i, x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1):
            curr.append(min(curr[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=curr
    return prev[-1]


def token_f1(pred, refs):
    def toks(s): return re.findall(r'[a-z0-9]+',clean(s).lower())
    a=Counter(toks(pred))
    best=0.
    for ref in refs:
        b=Counter(toks(ref)); common=sum((a & b).values())
        if common: best=max(best,2*common/(sum(a.values())+sum(b.values())))
    return best


def routing():
    rows=read_lines(HERE/'routes.jsonl')
    results=[]
    for row in rows:
        result=AdaptiveFlorenceAgent(Fake()).run(None,row['goal'])
        tasks=[c['task'] for c in result.calls]
        target=next((c['text_input'] for c in result.calls if c['task']=='CAPTION_TO_PHRASE_GROUNDING'),None)
        results.append({**row,'actual_tasks':tasks,'actual_target':target,
                        'correct':tasks==row['expected_tasks'] and target==row['expected_target']})
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--coco',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    args=p.parse_args()
    provenance=json.loads((HERE/'provenance.json').read_text())
    expected_model=json.loads((HERE.parent/'coco_traffic_lights/provenance.json').read_text())['model_files_sha256']['model.safetensors']
    if sha(args.model/'model.safetensors') != expected_model:
        raise ValueError('Model weights differ from the archived checkpoint')
    for filename,key in [('coco.jsonl','coco_manifest_sha256'),('ocr.jsonl','ocr_manifest_sha256'),('routes.jsonl','routes_sha256')]:
        if sha(HERE/filename)!=provenance[key]: raise ValueError('Manifest mismatch: '+filename)
    for path,key in [('instances_val2017.json','coco_instance_sha256'),('captions_val2017.json','coco_caption_sha256')]:
        if sha(args.coco/'annotations'/path)!=provenance[key]: raise ValueError('Annotation mismatch: '+path)
    coco=read_lines(HERE/'coco.jsonl'); ocr=read_lines(HERE/'ocr.jsonl')
    ann=json.loads((args.coco/'annotations/instances_val2017.json').read_bytes())
    cat={c['id']:c['name'] for c in ann['categories']}
    dimensions={im['id']:(im['width'],im['height']) for im in ann['images']}
    boxes=defaultdict(list)
    for a in ann['annotations']:
        if not a['iscrowd'] and a['image_id'] in dimensions:
            boxes[a['image_id']].append({'label':cat[a['category_id']],
                                         'bbox':normalize_bbox(a['bbox'],dimensions[a['image_id']],input_format='xywh')})
    caps=defaultdict(list)
    for a in json.loads((args.coco/'annotations/captions_val2017.json').read_bytes())['annotations']:
        caps[a['image_id']].append(a['caption'])
    model=load_model(args.model,False)
    with Image.open(args.coco/coco[0]['image']) as im: warm=im.convert('RGB')
    model.predict_task(warm,'DETAILED_CAPTION',max_new_tokens=128,num_beams=1)
    records=[]
    def execute(image,goal,kind,ident,inject=False):
        timed=Timed(model,inject)
        agent=AdaptiveFlorenceAgent(timed,backend_kwargs={'max_new_tokens':128,'num_beams':1})
        start=time.perf_counter()
        with torch.inference_mode(): result=agent.run(image,goal)
        elapsed=time.perf_counter()-start
        record={'kind':kind,'id':ident,'result':result.to_dict(),'elapsed_seconds':elapsed,'calls':timed.times}
        records.append(record)
        return record
    for index,row in enumerate(coco):
        path=args.coco/row['image']
        if sha(path)!=row['image_sha256']: raise ValueError('Image mismatch')
        with Image.open(path) as im:image=im.convert('RGB')
        record=execute(image,'how many traffic light in the image?','ground_count',row['id'])
        record['reference_boxes']=row['target_boxes']
        if index<16:
            record=execute(image,'detect objects','detect',row['id'])
            record['references']=boxes[row['id']]
            record=execute(image,'describe the image','caption',row['id'])
            record['references']=caps[row['id']]
        print('coco',index+1,flush=True)
    for row in ocr:
        path=HERE/row['image']
        if sha(path)!=row['image_sha256']: raise ValueError('OCR image mismatch')
        with Image.open(path) as im:image=im.convert('RGB')
        for inject in (False,True):
            record=execute(image,'read the text','ocr_injected' if inject else 'ocr',row['id'],inject)
            record['reference']=row['reference']
        print('ocr',row['id']+1,flush=True)
    write_lines(HERE/'records.jsonl',records)
    routes=routing()
    write_lines(HERE/'route_results.jsonl',routes)
    print('all records saved',len(records),flush=True)


if __name__=='__main__': main()

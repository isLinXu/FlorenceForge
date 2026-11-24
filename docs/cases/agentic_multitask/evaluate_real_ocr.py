"""Evaluate normal and fault-injected agent OCR on fixed COCO-Text examples."""
import argparse,json,time
from pathlib import Path
import torch
from PIL import Image
from docs.cases.coco_traffic_lights.run import load_model,read_lines,sha,write_lines
from docs.cases.agentic_multitask.evaluate import Timed
from florence_forge.agentic import AdaptiveFlorenceAgent
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--model',type=Path,required=True)
p.add_argument('--coco',type=Path,required=True)
a=p.parse_args()
prov=json.loads((HERE/'real_ocr_provenance.json').read_text())
if sha(HERE/'real_ocr.jsonl')!=prov['manifest_sha256']:raise ValueError('manifest changed')
expected=json.loads((HERE.parent/'coco_traffic_lights/provenance.json').read_text())['model_files_sha256']['model.safetensors']
if sha(a.model/'model.safetensors')!=expected: raise ValueError('model changed')
rows=read_lines(HERE/'real_ocr.jsonl')
model=load_model(a.model,False)
with Image.open(a.coco/rows[0]['image']) as im: warm=im.convert('RGB')
with torch.inference_mode(): model.predict_task(warm,'OCR_WITH_REGION',max_new_tokens=128,num_beams=1)
records=[]
for row in rows:
    path=a.coco/row['image']
    if sha(path)!=row['image_sha256']:raise ValueError('image changed')
    with Image.open(path) as im:image=im.convert('RGB')
    for injected in (False,True):
        backend=Timed(model,injected)
        agent=AdaptiveFlorenceAgent(backend,backend_kwargs={'max_new_tokens':128,'num_beams':1})
        start=time.perf_counter()
        with torch.inference_mode(): result=agent.run(image,'read the text')
        records.append({'id':row['id'],'image_sha256':row['image_sha256'],
                        'kind':'injected' if injected else 'normal','reference':row['words'],
                        'result':result.to_dict(),'calls':backend.times,
                        'elapsed_seconds':time.perf_counter()-start})
    print('image',row['id'],flush=True)
write_lines(HERE/'real_ocr_records.jsonl',records)

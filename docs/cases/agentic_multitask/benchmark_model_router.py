"""Measure preloaded task routing and concurrent isolation on real checkpoints."""
import argparse,hashlib,json,statistics,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from PIL import Image
from docs.cases.coco_traffic_lights.run import load_model,read_lines,sha
from florence_forge.agentic import ModelRule,TaskModelRouter

HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--base',type=Path,required=True)
p.add_argument('--adapter',type=Path,required=True)
p.add_argument('--coco',type=Path,required=True)
args=p.parse_args()
row=next(r for r in read_lines(HERE.parent/'coco_traffic_lights/cohort.jsonl') if r['id']==26204)
image_path=args.coco/row['image']
if sha(image_path)!=row['image_sha256']:raise ValueError('image changed')
expected=json.loads((HERE.parent/'coco_traffic_lights/provenance.json').read_text())['model_files_sha256']['model.safetensors']
if sha(args.base/'model.safetensors')!=expected:raise ValueError('base changed')
adapter_base=Path(json.loads((args.adapter/'adapter_config.json').read_text())['base_model_name_or_path'])
if sha(adapter_base/'model.safetensors')!=expected:raise ValueError('adapter base changed')
with Image.open(image_path) as im:image=im.convert('RGB')
def timed_load(path):
    torch.cuda.synchronize(); start=time.perf_counter()
    model=load_model(path,False)
    model.eval()
    torch.cuda.synchronize()
    return model,time.perf_counter()-start
base,base_load=timed_load(args.base)
base_mem=torch.cuda.memory_allocated()
adapter,adapter_load=timed_load(args.adapter)
both_mem=torch.cuda.memory_allocated()
router=TaskModelRouter({'base':base,'traffic':adapter},
   [ModelRule('CAPTION_TO_PHRASE_GROUNDING','traffic','traffic light')])
kwargs={'max_new_tokens':128,'num_beams':1}
jobs=[('CAPTION_TO_PHRASE_GROUNDING','traffic light'),('DETAILED_CAPTION',None)]
def invoke(job):
    task,target=job
    with torch.inference_mode():
        return router.predict_task(image,task,text_input=target,**kwargs)
expected_outputs=[invoke(job) for job in jobs]
torch.cuda.synchronize()
direct=[];sequential=[]
for i in range(16):
    job=jobs[i%2];task_name,target=job
    model=adapter if i%2==0 else base
    # Alternate measurement order for each pair to reduce time-order bias.
    for mode in (('direct','router') if (i//2)%2==0 else ('router','direct')):
        torch.cuda.synchronize();start=time.perf_counter()
        with torch.inference_mode():
            out=(model.predict_task(image,task_name,text_input=target,**kwargs)
                 if mode=='direct' else invoke(job))
        torch.cuda.synchronize()
        item={'model':router.route_for(*job),'seconds':time.perf_counter()-start,
              'matches_reference':out==expected_outputs[i%2]}
        (direct if mode=='direct' else sequential).append(item)
def task(i):
    start=time.perf_counter()
    out=invoke(jobs[i%2])
    return {'job':i,'model':router.route_for(*jobs[i%2]),
            'matches_reference':out==expected_outputs[i%2],
            'elapsed_with_queue':time.perf_counter()-start}
torch.cuda.synchronize(); start=time.perf_counter()
with ThreadPoolExecutor(max_workers=4) as pool:
    concurrent=list(pool.map(task,range(16)))
torch.cuda.synchronize();total=time.perf_counter()-start
n=50000;start=time.perf_counter()
for _ in range(n):router.route_for('CAPTION_TO_PHRASE_GROUNDING','traffic light')
routing=(time.perf_counter()-start)/n
out={'protocol':'Two separately preloaded models; all calls through one router instance lock. Sequential requests alternate traffic adapter and base caption. 4-thread requests alternate same tasks and compare output byte-for-byte against serial reference.',
     'image_id':row['id'],'image_sha256':row['image_sha256'],
     'base_sha256':expected,'adapter_sha256':sha(args.adapter/'adapter_model.safetensors'),
     'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
     'base_load_seconds':base_load,'adapter_load_seconds':adapter_load,
     'base_allocated_bytes':base_mem,'both_allocated_bytes':both_mem,
     'route_lookup_mean_seconds':routing,'direct_alternating':direct,'sequential':sequential,
     'concurrent':concurrent,'concurrent_wall_seconds':total,
     'reference_sha256':[hashlib.sha256(x.encode()).hexdigest() for x in expected_outputs]}
(HERE/'model_router_benchmark.json').write_text(json.dumps(out,indent=2)+'\n')
print('base load',base_load,'adapter load',adapter_load,'gpu allocated',both_mem,flush=True)
print('sequential mean',statistics.mean(r['seconds'] for r in sequential),'concurrent',total,
      'matches',sum(r['matches_reference'] for r in concurrent),'/',len(concurrent),flush=True)

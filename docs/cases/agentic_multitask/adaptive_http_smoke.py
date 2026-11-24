"""Exercise the adaptive HTTP route using real preloaded Florence checkpoints."""
import argparse,io,json,time,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
from docs.cases.coco_traffic_lights.run import load_model,read_lines,sha
from florence_forge.agentic import ModelRule,TaskModelRouter
from florence_forge.deployment.server import ModelServer

class UnusedBackend:
    def predict(self, images, **kwargs): return 'not used'
p=argparse.ArgumentParser()
p.add_argument('--base',type=Path,required=True)
p.add_argument('--adapter',type=Path,required=True)
p.add_argument('--coco',type=Path,required=True)
a=p.parse_args()
HERE=Path(__file__).resolve().parent
row=next(r for r in read_lines(HERE.parent/'coco_traffic_lights/cohort.jsonl') if r['id']==26204)
path=a.coco/row['image']
if sha(path)!=row['image_sha256']:raise ValueError('image mismatch')
expected=json.loads((HERE.parent/'coco_traffic_lights/provenance.json').read_text())['model_files_sha256']['model.safetensors']
if sha(a.base/'model.safetensors')!=expected:raise ValueError('base mismatch')
adbase=Path(json.loads((a.adapter/'adapter_config.json').read_text())['base_model_name_or_path'])
if sha(adbase/'model.safetensors')!=expected:raise ValueError('adapter base mismatch')
base=load_model(a.base,False).eval()
adapter=load_model(a.adapter,False).eval()
route=TaskModelRouter({'base':base,'traffic':adapter},[
  ModelRule('CAPTION_TO_PHRASE_GROUNDING','traffic','traffic light')])
os.environ['FLORENCE_AGENTIC_MAX_CONCURRENCY']='4'
server=ModelServer(UnusedBackend(),adaptive_backend=route)
image=path.read_bytes()
def request(client,goal):
    t=time.perf_counter()
    res=client.post('/agentic/adaptive',files={'image':('image.jpg',image,'image/jpeg')},data={'goal':goal})
    return {'status_code':res.status_code,'elapsed':time.perf_counter()-t,'payload':res.json()}
with TestClient(server.app) as client:
    reference=[request(client,g) for g in ['locate the traffic light','describe the image']]
    unsupported=request(client,'compare the two objects')
    with ThreadPoolExecutor(max_workers=4) as pool:
        goals=['locate the traffic light','describe the image']*2
        concurrent=list(pool.map(lambda goal:request(client,goal),goals))
report={'image_id':row['id'],'image_sha256':row['image_sha256'],
        'adapter_sha256':sha(a.adapter/'adapter_model.safetensors'),
        'reference':reference,'unsupported':unsupported,'concurrent':concurrent,
        'all_match_reference':all(r['payload']==reference[i%2]['payload'] for i,r in enumerate(concurrent))}
(HERE/'adaptive_http_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
print('reference',[(r['status_code'],r['payload']['status'],[c.get('model') for c in r['payload']['calls']]) for r in reference])
print('unsupported',unsupported['payload']['status'],len(unsupported['payload']['calls']))
print('concurrent matching',sum(r['payload']==reference[i%2]['payload'] for i,r in enumerate(concurrent)), '/',len(concurrent))

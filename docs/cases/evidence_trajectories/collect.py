"""Collect paired, timed Florence trajectories for the frozen cohort."""
import argparse,json,platform,time
from pathlib import Path
import torch
from PIL import Image
from docs.cases.coco_traffic_lights.run import load_model,read_lines,sha

HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--base',type=Path,required=True)
p.add_argument('--adapter',type=Path,required=True)
p.add_argument('--coco',type=Path,required=True)
a=p.parse_args()
prov=json.loads((HERE/'provenance.json').read_text())
if sha(HERE/'cohort.jsonl')!=prov['cohort_sha256']:raise ValueError('cohort changed')
expected=json.loads((HERE.parent/'coco_traffic_lights/provenance.json').read_text())['model_files_sha256']['model.safetensors']
if sha(a.base/'model.safetensors')!=expected:raise ValueError('base weight mismatch')
adapter_base=Path(json.loads((a.adapter/'adapter_config.json').read_text())['base_model_name_or_path'])
if sha(adapter_base/'model.safetensors')!=expected:raise ValueError('adapter base mismatch')
path=HERE/'predictions.jsonl'
if path.exists():raise FileExistsError('Predictions exist; preserve them before rerunning')
metadata={'cohort_sha256':sha(HERE/'cohort.jsonl'),'protocol_sha256':sha(HERE/'protocol.json'),
          'base_sha256':expected,'adapter_sha256':sha(a.adapter/'adapter_model.safetensors'),
          'adapter_config_sha256':sha(a.adapter/'adapter_config.json'),
          'python':platform.python_version(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
          'max_new_tokens':128,'num_beams':1,'time_definition':'synchronized model call wall time; excludes image decoding and model loading; GPU shared'}
(HERE/'collection_provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
rows=read_lines(HERE/'cohort.jsonl')
base=load_model(a.base,False).eval()
adapter=load_model(a.adapter,False).eval()
with Image.open(a.coco/rows[0]['image']) as im:warm=im.convert('RGB')
with torch.inference_mode():
    for model in (adapter,base):
        model.predict_task(warm,'CAPTION_TO_PHRASE_GROUNDING',text_input='traffic light',
                           max_new_tokens=128,num_beams=1)
torch.cuda.synchronize()
with path.open('x',encoding='utf8') as out:
    for i,row in enumerate(rows):
        image_path=a.coco/row['image']
        if sha(image_path)!=row['image_sha256']:raise ValueError('Image mismatch')
        with Image.open(image_path) as im:image=im.convert('RGB')
        pred={'id':row['id'],'split':row['split'],'image_sha256':row['image_sha256'],'actions':{}}
        for name,model in [('adapter',adapter),('base',base)]:
            torch.cuda.synchronize();start=time.perf_counter()
            try:
                with torch.inference_mode():
                    raw=model.predict_task(image,'CAPTION_TO_PHRASE_GROUNDING',text_input='traffic light',
                                           max_new_tokens=128,num_beams=1)
                torch.cuda.synchronize()
                if not isinstance(raw,str):raise TypeError('non-string output')
                pred['actions'][name]={'raw':raw,'error':None,'seconds':time.perf_counter()-start}
            except Exception as exc:
                pred['actions'][name]={'raw':None,'error':f'{type(exc).__name__}: {exc}',
                                       'seconds':time.perf_counter()-start}
        out.write(json.dumps(pred,sort_keys=True)+'\n');out.flush()
        if (i+1)%16==0:print('processed',i+1,'/',len(rows),flush=True)

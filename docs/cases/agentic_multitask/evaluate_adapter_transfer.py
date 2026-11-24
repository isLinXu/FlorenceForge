"""Apply the fixed traffic LoRA to previously evaluated non-traffic requests."""
import argparse,json,time
from pathlib import Path
import torch
from PIL import Image
from docs.cases.coco_traffic_lights.run import load_model,read_lines,sha,write_lines
from docs.cases.agentic_multitask.evaluate import Timed
from florence_forge.agentic import AdaptiveFlorenceAgent

HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--adapter',type=Path,required=True)
p.add_argument('--coco',type=Path,required=True)
args=p.parse_args()
config=json.loads((args.adapter/'adapter_config.json').read_text())
base_path=Path(config['base_model_name_or_path'])
expected=json.loads((HERE.parent/'coco_traffic_lights/provenance.json').read_text())['model_files_sha256']['model.safetensors']
if sha(base_path/'model.safetensors') != expected:
    raise ValueError('Adapter base checkpoint differs from the reference model')
model=load_model(args.adapter,False)
coco={r['id']:r for r in read_lines(HERE/'coco.jsonl')}
ocr={r['id']:r for r in read_lines(HERE/'real_ocr.jsonl')}
base=[r for r in read_lines(HERE/'records.jsonl') if r['kind'] in ('detect','caption')]
base += [r for r in read_lines(HERE/'real_ocr_records.jsonl') if r['kind']=='normal']
with Image.open(args.coco/next(iter(coco.values()))['image']) as im: warm=im.convert('RGB')
with torch.inference_mode(): model.predict_task(warm,'DETAILED_CAPTION',max_new_tokens=128,num_beams=1)
out=[]
for row in base:
    kind=row['kind']
    source=ocr[row['id']] if kind=='normal' else coco[row['id']]
    path=args.coco/source['image']
    if sha(path)!=source['image_sha256']:raise ValueError('image changed')
    with Image.open(path) as im:image=im.convert('RGB')
    goal={'detect':'detect objects','caption':'describe the image','normal':'read the text'}[kind]
    timed=Timed(model)
    agent=AdaptiveFlorenceAgent(timed,backend_kwargs={'max_new_tokens':128,'num_beams':1})
    t=time.perf_counter()
    with torch.inference_mode():result=agent.run(image,goal)
    out.append({'kind':kind,'id':row['id'],'image_sha256':source['image_sha256'],
                'result':result.to_dict(),'calls':timed.times,'elapsed_seconds':time.perf_counter()-t})
    print(kind,row['id'],flush=True)
write_lines(HERE/'adapter_transfer_records.jsonl',out)
(HERE/'adapter_transfer_provenance.json').write_text(json.dumps({
    'adapter_sha256':sha(args.adapter/'adapter_model.safetensors'),
    'adapter_config_sha256':sha(args.adapter/'adapter_config.json'),
    'baseline_records_sha256':sha(HERE/'records.jsonl'),
    'baseline_ocr_records_sha256':sha(HERE/'real_ocr_records.jsonl'),
    'protocol_sha256':sha(HERE/'adapter_transfer_protocol.json'),
    'records_sha256':sha(HERE/'adapter_transfer_records.jsonl')},indent=2)+'\n')

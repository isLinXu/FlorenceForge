"""Score paired base and traffic-adapter results for unrelated tasks."""
import argparse,json,re,statistics
from collections import Counter
from pathlib import Path
import numpy as np
from docs.cases.coco_traffic_lights.run import read_lines,sha,write_lines
from docs.cases.agentic_multitask.evaluate import token_f1
from florence_forge.evaluation.structured_vp_decoder import FlorenceNativeDetectionParser
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE=Path(__file__).resolve().parent
def toks(text):
    return re.findall(r'[A-Z0-9]+',re.sub(r'<[^>]+>',' ',text or '').upper())
def interval(data,metric):
    a=np.asarray(data,dtype=float); rng=np.random.default_rng(314159)
    sampled=a[rng.integers(len(a),size=(10000,len(a)))].sum(axis=1)
    if metric=='f1':
        t,f,n=sampled.transpose(2,0,1);den=2*t+f+n
        vals=np.divide(2*t,den,out=np.zeros_like(t),where=den>0)
    elif metric=='recall':
        t,n=sampled.transpose(2,0,1); den=t+n
        vals=np.divide(t,den,out=np.zeros_like(t),where=den>0)
    else:
        vals=sampled/len(a)
    return np.quantile(vals[:,1]-vals[:,0],[0.025,0.975]).tolist()
def calculate():
    provenance=json.loads((HERE/'adapter_transfer_provenance.json').read_text())
    for path,key in [('records.jsonl','baseline_records_sha256'),('real_ocr_records.jsonl','baseline_ocr_records_sha256'),('adapter_transfer_protocol.json','protocol_sha256'),('adapter_transfer_records.jsonl','records_sha256')]:
        if sha(HERE/path)!=provenance[key]:raise ValueError('fingerprint mismatch: '+path)
    base=[r for r in read_lines(HERE/'records.jsonl') if r['kind'] in ('detect','caption')]
    base += [r for r in read_lines(HERE/'real_ocr_records.jsonl') if r['kind']=='normal']
    candidate=read_lines(HERE/'adapter_transfer_records.jsonl')
    if [(x['kind'],x['id']) for x in base]!=[(x['kind'],x['id']) for x in candidate]:raise ValueError('pair mismatch')
    ocr={r['id']:r for r in read_lines(HERE/'real_ocr.jsonl')}
    coco={r['id']:r for r in read_lines(HERE/'coco.jsonl')}
    parser=FlorenceNativeDetectionParser()
    reports={};all_cases=[]
    for kind in ('detect','caption','normal'):
        selected=[(a,b) for a,b in zip(base,candidate) if a['kind']==kind]
        vals=[];cases=[];stats={name:Counter() for name in ('base','adapter')}
        for a,b in selected:
            pair=[]
            for name,row in (('base',a),('adapter',b)):
                source=ocr[row['id']] if kind=='normal' else coco[row['id']]
                if row is b and row['image_sha256']!=source['image_sha256']:raise ValueError('image mismatch')
                obs=row['result']['observations']
                stats[name]['complete']+=int(row['result']['status']=='complete')
                if kind=='detect':
                    raw=row['result']['calls'][0].get('raw_output') or ''
                    pred=[{'label':d['label'].lower(),'bbox':d['bbox']} for d in parser.parse(raw)]
                    calc=DetectionMetrics();calc.add_batch([json.dumps(pred)],[json.dumps(a['references'])])
                    m=calc.compute(); vector=[m['true_positives'],m['false_positives'],m['false_negatives']]
                elif kind=='caption':
                    vector=[token_f1(obs.get('description',''),a['references'])]
                else:
                    ref=Counter(t for s in source['words'] for t in toks(s))
                    pred=Counter(toks(obs.get('ocr','')))
                    hit=sum((ref&pred).values())
                    vector=[hit,sum(ref.values())-hit]
                    stats[name]['extra_words']+=sum(pred.values())-hit
                    stats[name]['exact_images']+=int(ref==pred)
                pair.append(vector)
            vals.append(pair)
            cases.append({'id':a['id'],'kind':kind,'base':pair[0],'adapter':pair[1]})
        totals=np.array(vals).sum(axis=0)
        info={'images':len(vals),'complete':{n:s['complete'] for n,s in stats.items()}}
        if kind=='detect':
            info['scores']={}
            for i,name in enumerate(('base','adapter')):
                t,f,n=totals[i];info['scores'][name]={'tp':int(t),'fp':int(f),'fn':int(n),
                     'precision':float(t/(t+f)) if t+f else 0,'recall':float(t/(t+n)) if t+n else 0,
                     'f1':float(2*t/(2*t+f+n)) if 2*t+f+n else 0}
            info['paired_f1_delta_95pct']=interval(vals,'f1')
        elif kind=='caption':
            info['scores']={name:float(totals[i][0]/len(vals)) for i,name in enumerate(('base','adapter'))}
            info['paired_mean_delta_95pct']=interval(np.array(vals)[:,:,0].tolist(),'mean')
        else:
            info['scores']={}
            for i,name in enumerate(('base','adapter')):
                t,n=totals[i];fp=stats[name]['extra_words']
                info['scores'][name]={'matched':int(t),'missed':int(n),'extra':fp,
                    'recall':float(t/(t+n)) if t+n else 0,'precision':float(t/(t+fp)) if t+fp else 0,
                    'exact_images':stats[name]['exact_images']}
            info['paired_recall_delta_95pct']=interval(vals,'recall')
        reports[kind]=info;all_cases.extend(cases)
    return {'provenance_sha256':sha(HERE/'adapter_transfer_provenance.json'),'tasks':reports},all_cases

p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
report,cases=calculate()
if args.verify:
    if report!=json.loads((HERE/'adapter_transfer_metrics.json').read_text()) or cases!=read_lines(HERE/'adapter_transfer_cases.jsonl'):raise ValueError('report mismatch')
    print('Adapter transfer report verified.')
else:
    (HERE/'adapter_transfer_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    write_lines(HERE/'adapter_transfer_cases.jsonl',cases)
    print(json.dumps(report,indent=2))

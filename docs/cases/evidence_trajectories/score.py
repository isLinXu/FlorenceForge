"""Train a small controller on development trajectories and evaluate test policies."""
import argparse,json,re,statistics
from pathlib import Path
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from docs.cases.coco_traffic_lights.run import read_lines,sha,write_lines,paired_f1_interval
from docs.cases.wevisone_recall.score import paired_intervals
from docs.cases.evidence_acquisition.learned_controller import features
from florence_forge.deployment.grounding_fusion import gated_box_fusion,selective_box_fusion
from florence_forge.evaluation.structured_vp_decoder import FlorenceNativeDetectionParser
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE=Path(__file__).resolve().parent
LABEL='traffic light'


def prepare_pairs():
    rows=read_lines(HERE/'cohort.jsonl');pred=read_lines(HERE/'predictions.jsonl')
    if [(r['id'],r['split'],r['image_sha256']) for r in rows] != [(r['id'],r['split'],r['image_sha256']) for r in pred]:
        raise ValueError('incomplete or misaligned predictions')
    parser=FlorenceNativeDetectionParser();pairs=[];invalid=[]
    for r,p in zip(rows,pred):
        pair={'row':r,'timings':{}}
        issues={}
        for name in ('adapter','base'):
            action=p['actions'][name];raw=action['raw']
            pair['timings'][name]=action['seconds']
            if action['error'] or not isinstance(raw,str):
                issues[name]='model error';continue
            parsed=parser.parse(raw,default_label=LABEL)
            count=len(re.findall(r'<loc_\d+>',raw))
            if count!=4*len(parsed) or not raw.replace('<pad>','').rstrip().endswith('</s>'):
                issues[name]='invalid or incomplete output';continue
            pair[name]=[{'label':LABEL,'bbox':box['bbox']} for box in parsed]
        if issues:invalid.append({'id':r['id'],'split':r['split'],'issues':issues})
        else:pairs.append(pair)
    return pairs,invalid


def per_image(boxes,refs):
    one=DetectionMetrics()
    one.add_batch([json.dumps(boxes)],[json.dumps([{'label':LABEL,'bbox':b} for b in refs])])
    result=one.compute()
    return {k:result[k] for k in ('true_positives','false_positives','false_negatives')}


def run():
    provenance=json.loads((HERE/'collection_provenance.json').read_text())
    for f,k in [('cohort.jsonl','cohort_sha256'),('protocol.json','protocol_sha256')]:
        if sha(HERE/f)!=provenance[k]:raise ValueError('fingerprint mismatch')
    pairs,invalid=prepare_pairs()
    train=[e for e in pairs if e['row']['split']=='development' and e['adapter']]
    if not train:raise ValueError('no eligible training data')
    x=[];y=[];train_rows=[]
    for e in train:
        gate=e['adapter'];refs=e['row']['target_boxes']
        a=per_image(gate,refs);b=per_image(gated_box_fusion(e['base'],gate),refs)
        dt=b['true_positives']-a['true_positives'];df=b['false_positives']-a['false_positives']
        f=features(gate);label=int(dt>df)
        x.append(f);y.append(label)
        train_rows.append({'id':e['row']['id'],'features':f,'label':label,'delta_tp':dt,'delta_fp':df})
    scaler=StandardScaler().fit(x)
    if len(set(y))>1:
        model=LogisticRegression(C=1,random_state=314159).fit(scaler.transform(x),y)
        prob=lambda f:float(model.predict_proba(scaler.transform([f]))[0,1])
        params={'kind':'logistic','coefficients':model.coef_[0].tolist(),'intercept':float(model.intercept_[0]),
                'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),'threshold':0.5}
    else:
        prob=lambda f:float(y[0]);params={'kind':'constant','value':int(y[0]),'threshold':0.5}
    test=[e for e in pairs if e['row']['split']=='test']
    if not test or not any(e['row']['target_boxes'] for e in test) or not any(not e['row']['target_boxes'] for e in test):
        raise ValueError('test lacks both classes')
    names=('base','adapter','always','fixed_k1','learned')
    metrics={name:DetectionMetrics() for name in names}
    alarms={name:0 for name in names};calls={name:0 for name in names};times={name:[] for name in names}
    cases=[];paired={}
    for e in test:
        r=e['row'];gate=e['adapter'];base=e['base']
        fixed,used=selective_box_fusion(gate,lambda:base,maximum_gate_boxes=1)
        probability=prob(features(gate)) if gate else None
        use_learned=bool(gate and probability>=0.5)
        learned=gated_box_fusion(base,gate) if use_learned else gated_box_fusion([],gate)
        outputs={'base':base,'adapter':gate,'always':gated_box_fusion(base,gate),'fixed_k1':fixed,'learned':learned}
        action={'base':(False,True),'adapter':(True,False),'always':(True,True),
                'fixed_k1':(True,used),'learned':(True,use_learned)}
        ref=json.dumps([{'label':LABEL,'bbox':b} for b in r['target_boxes']])
        case={'id':r['id'],'image_sha256':r['image_sha256'],'positive':bool(r['target_boxes']),
              'adapter_boxes':len(gate),'learned_probability':probability,
              'fixed_base_called':used,'learned_base_called':use_learned,
              'adapter_empty_abstention':not gate,'metrics':{}}
        paired[r['id']]={}
        for name in names:
            boxes=outputs[name];text=json.dumps(boxes)
            metrics[name].add_batch([text],[ref])
            single=per_image(boxes,r['target_boxes'])
            paired[r['id']][name]=single;case['metrics'][name]=single
            alarms[name]+=int(not r['target_boxes'] and single['false_positives']>0)
            use_a,use_b=action[name];calls[name]+=int(use_a)+int(use_b)
            times[name].append((e['timings']['adapter'] if use_a else 0)+(e['timings']['base'] if use_b else 0))
        cases.append(case)
    result={n:{**metrics[n].compute(),'negative_alarm_images':alarms[n],'calls':calls[n],
               'estimated_mean_model_seconds':statistics.mean(times[n])} for n in names}
    rows=[dict(e['row'],split='holdout') for e in test]
    comparisons={}
    for cand,base in [('fixed_k1','adapter'),('learned','adapter'),('fixed_k1','always'),('learned','always')]:
        ps={i:{'baseline':v[base],'candidate':v[cand]} for i,v in paired.items()}
        comparisons[cand+'_vs_'+base]={'paired_f1_delta_95pct':paired_f1_interval(rows,ps),**paired_intervals(rows,ps)}
    report={'cohort_sha256':sha(HERE/'cohort.jsonl'),'protocol_sha256':sha(HERE/'protocol.json'),
            'predictions_sha256':sha(HERE/'predictions.jsonl'),'collection_provenance_sha256':sha(HERE/'collection_provenance.json'),
            'sklearn':sklearn.__version__,'invalid':invalid,
            'valid_development':sum(e['row']['split']=='development' for e in pairs),
            'valid_test':len(test),'test_positive':sum(bool(e['row']['target_boxes']) for e in test),
            'test_negative':sum(not e['row']['target_boxes'] for e in test),
            'controller_training_examples':len(y),'controller_positive_labels':sum(y),'controller':params,
            'test_abstained_images':sum(c['adapter_empty_abstention'] for c in cases),
            'results':result,'comparisons':comparisons}
    return report,train_rows,cases

p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args()
report,train,cases=run()
if a.verify:
    if report!=json.loads((HERE/'metrics.json').read_text()) or train!=read_lines(HERE/'development_trajectories.jsonl') or cases!=read_lines(HERE/'test_cases.jsonl'):raise ValueError('report mismatch')
    print('Training and test results verified.')
else:
    (HERE/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    write_lines(HERE/'development_trajectories.jsonl',train)
    write_lines(HERE/'test_cases.jsonl',cases)
    print(json.dumps(report,indent=2))

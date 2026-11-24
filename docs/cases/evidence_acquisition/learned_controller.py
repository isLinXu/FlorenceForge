"""Train a tiny action controller on development trajectories and replay holdout."""
import argparse,json,math
from pathlib import Path
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from docs.cases.coco_traffic_lights.run import sha,write_lines,read_lines,paired_f1_interval
from docs.cases.wevisone_recall.score import paired_intervals
from docs.cases.evidence_acquisition.evaluate import predictions,evaluate,LABEL
from florence_forge.deployment.grounding_fusion import gated_box_fusion
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE=Path(__file__).resolve().parent

def features(boxes):
    coords=np.asarray([r['bbox'] for r in boxes],dtype=float)/999
    area=(coords[:,2]-coords[:,0])*(coords[:,3]-coords[:,1])
    return [len(boxes),float(area.mean()),float(area.min()),float(area.max()),
            float(((coords[:,0]+coords[:,2])/2).mean()),float(((coords[:,1]+coords[:,3])/2).mean())]

def run():
    examples=predictions()
    _,dev_cases,_=evaluate(examples,3,'dev')
    cases_by_id={x['id']:x for x in dev_cases}
    x=[];y=[];train=[]
    for e in examples:
        row=e['row'];gate=e['adapter']
        if row['split']!='dev' or not gate:continue
        c=cases_by_id[row['id']]
        dt=c['always']['true_positives']-c['adapter']['true_positives']
        df=c['always']['false_positives']-c['adapter']['false_positives']
        label=int(dt>df)
        f=features(gate);x.append(f);y.append(label)
        train.append({'id':row['id'],'features':f,'label':label,'delta_tp':dt,'delta_fp':df})
    if not x: raise ValueError('No eligible training examples')
    scaler=StandardScaler().fit(x)
    if len(set(y))>1:
        model=LogisticRegression(C=1,random_state=314159).fit(scaler.transform(x),y)
        probability=lambda f: float(model.predict_proba(scaler.transform([f]))[0,1])
        params={'kind':'logistic_regression','coefficients':model.coef_[0].tolist(),
                'intercept':float(model.intercept_[0]),'scaler_mean':scaler.mean_.tolist(),
                'scaler_scale':scaler.scale_.tolist(),'threshold':0.5}
    else:
        probability=lambda f: float(y[0])
        params={'kind':'constant','value':int(y[0]),'threshold':0.5}
    hold=[e for e in examples if e['row']['split']=='holdout']
    metrics=DetectionMetrics();cases=[];paired={};calls=alarms=0
    for e in hold:
        row=e['row'];gate=e['adapter'];base=e['base']
        prob=probability(features(gate)) if gate else None
        use=bool(gate and prob>=0.5)
        pred=gated_box_fusion(base,gate) if use else gated_box_fusion([],gate)
        reference=json.dumps([{'label':LABEL,'bbox':b} for b in row['target_boxes']])
        pair={}
        for name,boxes in [('baseline',gate),('candidate',pred)]:
            s=DetectionMetrics();s.add_batch([json.dumps(boxes)],[reference]);v=s.compute()
            pair[name]={k:v[k] for k in ('true_positives','false_positives','false_negatives')}
        metrics.add_batch([json.dumps(pred)],[reference])
        alarms+=int(not row['target_boxes'] and pair['candidate']['false_positives']>0)
        calls+=1+int(use)
        paired[row['id']]=pair
        cases.append({'id':row['id'],'image_sha256':row['image_sha256'],'positive':bool(row['target_boxes']),
                      'probability':prob,'base_acquired':use,**pair})
    rows=[e['row'] for e in hold]
    report={'protocol_sha256':sha(HERE/'learned_protocol.json'),
            'source_sha256':{f:sha(HERE.parent/'coco_traffic_lights'/f) for f in ('cohort.jsonl','baseline.jsonl','candidate.jsonl')},
            'sklearn':sklearn.__version__,'training_examples':len(y),'positive_labels':sum(y),
            'parameters':params,'holdout':{**metrics.compute(),'negative_images_with_false_alarms':alarms,
                                          'model_calls':calls,'base_calls':calls-len(hold),'images':len(hold)},
            'vs_adapter':{'paired_f1_delta_95pct':paired_f1_interval(rows,paired),**paired_intervals(rows,paired)}}
    return report,train,cases
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
    report,train,cases=run()
    if args.verify:
        if report!=json.loads((HERE/'learned_metrics.json').read_text()) or train!=read_lines(HERE/'learned_train.jsonl') or cases!=read_lines(HERE/'learned_cases.jsonl'):raise ValueError('Mismatch')
        print('Learned controller and results verified.')
    else:
        (HERE/'learned_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
        write_lines(HERE/'learned_train.jsonl',train)
        write_lines(HERE/'learned_cases.jsonl',cases)
        print(json.dumps(report,indent=2))

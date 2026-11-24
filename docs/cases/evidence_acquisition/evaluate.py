"""Replay a fixed selective acquisition policy over archived Florence predictions."""
import argparse,json,re
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines,sha,write_lines,paired_f1_interval
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.deployment.grounding_fusion import gated_box_fusion,selective_box_fusion
from florence_forge.evaluation.structured_vp_decoder import FlorenceNativeDetectionParser
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'coco_traffic_lights'
LABEL='traffic light'


def predictions():
    rows=[r for r in read_lines(SOURCE/'cohort.jsonl') if r['split'] in ('dev','holdout')]
    preds={name:read_lines(SOURCE/f'{file}.jsonl') for name,file in
           [('base','baseline'),('adapter','candidate')]}
    expected=[(r['id'],r['image_sha256']) for r in rows]
    if any([(r['id'],r['image_sha256']) for r in values]!=expected for values in preds.values()):
        raise ValueError('Cohort mismatch')
    parser=FlorenceNativeDetectionParser()
    examples=[]
    for i,row in enumerate(rows):
        example={'row':row}
        for name in preds:
            raw=preds[name][i]['prediction']
            parsed=parser.parse(raw,default_label=LABEL)
            token_count=len(re.findall(r'<loc_\d+>',raw))
            if token_count!=4*len(parsed):
                raise ValueError(f'Malformed {name} prediction on {row["id"]}')
            example[name]=[{'label':LABEL,'bbox':x['bbox']} for x in parsed]
        examples.append(example)
    return examples


def evaluate(examples,k,split):
    examples=[e for e in examples if e['row']['split']==split]
    scores={name:DetectionMetrics() for name in ('base','adapter','always','selective')}
    alarms={name:0 for name in scores};calls={name:0 for name in scores}
    cases=[];paired={}
    for e in examples:
        row=e['row'];base=e['base'];gate=e['adapter']
        selected,acquired=selective_box_fusion(gate,lambda:base,maximum_gate_boxes=k)
        outputs={'base':base,'adapter':gate,'always':gated_box_fusion(base,gate),'selective':selected}
        count_calls={'base':1,'adapter':1,'always':2,'selective':1+int(acquired)}
        refs=json.dumps([{'label':LABEL,'bbox':b} for b in row['target_boxes']])
        case={'id':row['id'],'image_sha256':row['image_sha256'],'positive':bool(row['target_boxes']),
              'adapter_boxes':len(gate),'base_acquired':acquired,'abstained':not gate}
        paired[row['id']]={}
        for name,boxes in outputs.items():
            text=json.dumps(boxes)
            scores[name].add_batch([text],[refs])
            single=DetectionMetrics();single.add_batch([text],[refs]); result=single.compute()
            metrics={field:result[field] for field in ('true_positives','false_positives','false_negatives')}
            paired[row['id']][name]=metrics; case[name]=metrics
            alarms[name]+=int(not row['target_boxes'] and result['false_positives']>0)
            calls[name]+=count_calls[name]
        cases.append(case)
    result={name:{**score.compute(),'negative_images_with_false_alarms':alarms[name],
                  'model_calls':calls[name], 'calls_per_image':calls[name]/len(examples)}
            for name,score in scores.items()}
    return result,cases,paired


def run():
    examples=predictions()
    dev_options=[]
    for k in (0,1,2,3):
        scores,_,_=evaluate(examples,k,'dev')
        a=scores['adapter'];b=scores['selective']
        dev_options.append({'k':k,'scores':scores,'eligible':b['f1']>=a['f1'] and
                            b['negative_images_with_false_alarms']<=a['negative_images_with_false_alarms']})
    eligible=[o for o in dev_options if o['eligible']]
    chosen=max(eligible,key=lambda o:(o['scores']['selective']['recall'],
                                     -o['scores']['selective']['model_calls'],-o['k']))['k']
    holdout,cases,pairs=evaluate(examples,chosen,'holdout')
    rows=[e['row'] for e in examples if e['row']['split']=='holdout']
    comparison={}
    for ref in ('adapter','always'):
        paired={key:{'baseline':value[ref],'candidate':value['selective']} for key,value in pairs.items()}
        comparison[ref]={'paired_f1_delta_95pct':paired_f1_interval(rows,paired),**paired_intervals(rows,paired)}
    report={'protocol_sha256':sha(HERE/'protocol.json'),
            'source_sha256':{f:sha(SOURCE/f) for f in ('cohort.jsonl','baseline.jsonl','candidate.jsonl')},
            'dev_options':dev_options,'selected_k':chosen,'holdout':holdout,
            'holdout_abstained_images':sum(c['abstained'] for c in cases),
            'holdout_base_calls':sum(c['base_acquired'] for c in cases),
            'comparisons':comparison}
    return report,cases

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
    report,cases=run()
    if args.verify:
        if report!=json.loads((HERE/'metrics.json').read_text()) or cases!=read_lines(HERE/'cases.jsonl'):
            raise ValueError('Report mismatch')
        print('Policy selection and paired results verified.')
    else:
        (HERE/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
        write_lines(HERE/'cases.jsonl',cases)
        print(json.dumps({'selected_k':report['selected_k'],'holdout':report['holdout'],
                          'holdout_abstained_images':report['holdout_abstained_images'],
                          'holdout_base_calls':report['holdout_base_calls'],
                          'comparisons':report['comparisons']},indent=2))

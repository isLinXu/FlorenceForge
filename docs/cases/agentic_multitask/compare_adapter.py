"""Post-hoc paired comparison of previously saved Florence traffic predictions."""
import json
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines, write_lines, sha, paired_f1_interval
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.evaluation.structured_vp_decoder import FlorenceNativeDetectionParser
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'coco_traffic_lights'
cohort=read_lines(HERE/'coco.jsonl')
preds={k:{r['id']:r for r in read_lines(SOURCE/f'{file}.jsonl')}
       for k,file in [('baseline','baseline'),('candidate','candidate')]}
native=FlorenceNativeDetectionParser()
metrics={k:DetectionMetrics() for k in preds}
pairs={}; cases=[]; stats={k:{'negative_alarms':0,'positive_count_exact':0,'empty_positive':0} for k in preds}
for row in cohort:
    pair={}; entry={'id':row['id'],'image_sha256':row['image_sha256'],'positive':bool(row['target_boxes'])}
    for name in preds:
        pred=preds[name][row['id']]
        if pred['image_sha256']!=row['image_sha256']: raise ValueError('Image hash mismatch')
        boxes=native.parse(pred['prediction'],default_label='traffic light')
        normalized=[{'label':'traffic light','bbox':box['bbox']} for box in boxes]
        refs=[{'label':'traffic light','bbox':box} for box in row['target_boxes']]
        p=json.dumps(normalized); r=json.dumps(refs)
        metrics[name].add_batch([p],[r])
        single=DetectionMetrics(); single.add_batch([p],[r]); result=single.compute()
        pair[name]={k:result[k] for k in ('true_positives','false_positives','false_negatives')}
        if refs:
            stats[name]['positive_count_exact']+=int(len(normalized)==len(refs))
            stats[name]['empty_positive']+=int(not normalized)
        else:
            stats[name]['negative_alarms']+=int(bool(normalized))
        entry[name]={'boxes':normalized,**pair[name]}
    pairs[row['id']]=pair;cases.append(entry)
report={'purpose':'Post-hoc comparison on the same 32 images; not an independent test.',
        'cohort_sha256':sha(HERE/'coco.jsonl'),
        'prediction_sha256':{'baseline':sha(SOURCE/'baseline.jsonl'),'candidate':sha(SOURCE/'candidate.jsonl')},
        'models':{name:{**calc.compute(),**stats[name]} for name,calc in metrics.items()},
        'paired_f1_delta_95pct':paired_f1_interval(cohort,pairs),**paired_intervals(cohort,pairs)}
write_lines(HERE/'traffic_adapter_cases.jsonl',cases)
(HERE/'traffic_adapter_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

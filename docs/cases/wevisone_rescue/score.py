"""Score the fixed rescue policy and archive per-image counts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines, sha, paired_f1_interval, write_lines
from docs.cases.wevisone.evaluate import parse
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.deployment.grounding_fusion import gated_box_fusion, rescue_box_fusion
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
THRESHOLDS = {'traffic':2, 'cup':4}


def score():
    report = {'protocol_sha256':sha(HERE/'protocol.json'), 'tasks':{}}
    per_task = {}
    for task,threshold in THRESHOLDS.items():
        cohort=HERE/'cohorts'/task/'cohort.jsonl'
        rows=read_lines(cohort)
        paths={name:HERE/'predictions'/name/f'{task}.jsonl' for name in ('base','balanced')}
        predictions={name:read_lines(path) for name,path in paths.items()}
        for records in predictions.values():
            if [(p['id'],p['image_sha256']) for p in records] != [(r['id'],r['image_sha256']) for r in rows]:
                raise ValueError('Prediction cohort mismatch')
        metrics={name:DetectionMetrics() for name in ('base','balanced','gated','rescue')}
        alarms, positive_fp, invalid, stats = Counter(), Counter(), Counter(), Counter()
        paired_cases, retained, cases = {}, [], []
        for i,row in enumerate(rows):
            parsed={}
            case={'id':row['id'], 'image_sha256':row['image_sha256'], 'valid':False}
            for name in ('base','balanced'):
                try:
                    parsed[name]=json.loads(parse(predictions[name][i]['raw']))
                except ValueError:
                    invalid[name]+=1
            if len(parsed)!=2:
                cases.append(case)
                continue
            parsed['gated']=gated_box_fusion(parsed['base'],parsed['balanced'])
            parsed['rescue']=rescue_box_fusion(parsed['base'],parsed['balanced'],minimum_base_boxes=threshold)
            is_rescued=not parsed['balanced'] and len(parsed['base'])>=threshold
            if is_rescued:
                stats['rescued_positive_images' if row['target_boxes'] else 'rescued_negative_images']+=1
            case['valid']=True
            case['rescued']=is_rescued
            retained.append(row)
            paired_cases[row['id']]={}
            for name,boxes in parsed.items():
                text=json.dumps(boxes)
                metrics[name].add_batch([text],[row['reference']])
                single=DetectionMetrics()
                single.add_batch([text],[row['reference']])
                result=single.compute()
                counts={k:result[k] for k in ('true_positives','false_positives','false_negatives')}
                paired_cases[row['id']][name]=counts
                case[name]={'boxes':boxes, **counts}
                if row['target_boxes']:
                    positive_fp[name]+=result['false_positives']
                else:
                    alarms[name]+=int(result['false_positives']>0)
            cases.append(case)
        scores={name:{**calc.compute(),'negative_images_with_false_alarms':alarms[name],
                      'positive_false_positive_boxes':positive_fp[name]} for name,calc in metrics.items()}
        comparisons={}
        for ref in ('base','balanced','gated'):
            pairs={key:{'baseline':value[ref], 'candidate':value['rescue']} for key,value in paired_cases.items()}
            a,b=scores[ref],scores['rescue']
            comparisons[ref]={'paired_f1_delta_95pct':paired_f1_interval(retained,pairs),
                **paired_intervals(retained,pairs),
                'recall_up_alarm_not_increased': b['recall']>a['recall'] and
                    b['negative_images_with_false_alarms']<=a['negative_images_with_false_alarms'] and not invalid}
        report['tasks'][task]={'images':len(rows),'valid_images':len(retained),
            'positive_images':sum(bool(r['target_boxes']) for r in retained),
            'negative_images':sum(not r['target_boxes'] for r in retained),
            'invalid':dict(invalid),'rescue_counts':dict(stats),'threshold':threshold,
            'cohort_sha256':sha(cohort),'prediction_sha256':{n:sha(p) for n,p in paths.items()},
            'scores':scores,'comparisons':comparisons}
        per_task[task]=cases
    return report,per_task


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    report,cases=score()
    path=HERE/'metrics.json'
    if args.verify:
        if json.loads(path.read_text())!=report:
            raise ValueError('Saved metrics differ')
        for task,rows in cases.items():
            if read_lines(HERE/f'{task}_cases.jsonl')!=rows:
                raise ValueError(f'Saved cases differ for {task}')
        print('Metrics, fingerprints and per-image results verified.')
    else:
        path.write_text(json.dumps(report,indent=2)+'\n')
        for task,rows in cases.items():write_lines(HERE/f'{task}_cases.jsonl',rows)

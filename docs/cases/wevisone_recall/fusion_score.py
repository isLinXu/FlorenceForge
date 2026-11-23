"""Replay the gated merge on prior and independent holdouts."""
import json
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines, sha, paired_f1_interval
from docs.cases.wevisone.evaluate import parse
from docs.cases.wevisone_recall.fusion import fuse
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def score():
    report = {'protocol_sha256': sha(HERE/'protocol_fusion.json'), 'cohorts': {}}
    for cohort in ('previous','independent'):
        datasets = ROOT/'grounding_followup' if cohort == 'previous' else HERE/'independent'
        report['cohorts'][cohort] = {}
        for task in ('traffic','cup'):
            rows = [r for r in read_lines(datasets/task/'cohort.jsonl') if r['split']=='holdout']
            if cohort == 'previous':
                paths = {'base': ROOT/'wevisone'/f'{task}.jsonl',
                         'balanced': ROOT/'wevisone'/'adapter'/f'{task}.jsonl'}
            else:
                paths = {name: HERE/'independent_predictions'/name/f'{task}.jsonl'
                         for name in ('base','balanced')}
            raw = {name: read_lines(path) for name,path in paths.items()}
            for records in raw.values():
                if [(p['id'],p['image_sha256']) for p in records] != [(r['id'],r['image_sha256']) for r in rows]:
                    raise ValueError('Prediction cohort mismatch')
            calcs = {name: DetectionMetrics() for name in ('base','balanced','fused')}
            cases, retained = {}, []
            alarms = {name: 0 for name in calcs}
            invalid = 0
            for i,row in enumerate(rows):
                try:
                    base = parse(raw['base'][i]['raw'])
                    balanced = parse(raw['balanced'][i]['raw'])
                    merged = json.dumps(fuse(raw['base'][i]['raw'],raw['balanced'][i]['raw']))
                except ValueError:
                    invalid += 1
                    continue
                retained.append(row)
                cases[row['id']] = {}
                for name,text in [('base',base),('balanced',balanced),('fused',merged)]:
                    calcs[name].add_batch([text],[row['reference']])
                    single=DetectionMetrics()
                    single.add_batch([text],[row['reference']])
                    stats=single.compute()
                    cases[row['id']][name] = {k:stats[k] for k in
                        ('true_positives','false_positives','false_negatives')}
                    alarms[name] += int(not row['target_boxes'] and stats['false_positives']>0)
            scores = {n:{**c.compute(),'negative_images_with_false_alarms':alarms[n]} for n,c in calcs.items()}
            comparisons={}
            for name in ('base','balanced'):
                paired={key:{'baseline':value[name], 'candidate':value['fused']} for key,value in cases.items()}
                a,b=scores[name],scores['fused']
                comparisons[name]={'paired_f1_delta_95pct':paired_f1_interval(retained,paired),
                    **paired_intervals(retained,paired),
                    'recall_up_alarm_down':b['recall']>a['recall'] and
                        b['negative_images_with_false_alarms']<a['negative_images_with_false_alarms']}
            report['cohorts'][cohort][task] = {'images':len(rows),'valid_images':len(retained),'invalid':invalid,
                'negative_images':sum(not r['target_boxes'] for r in retained),
                'cohort_sha256':sha(datasets/task/'cohort.jsonl'),
                'prediction_sha256':{name:sha(path) for name,path in paths.items()},
                'scores':scores,'comparisons':comparisons}
    return report


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    report=score()
    output=HERE/'fusion_metrics.json'
    if args.verify:
        if json.loads(output.read_text()) != report:
            raise ValueError('Saved report differs from replay')
        print('Fusion comparisons verified')
    else:
        output.write_text(json.dumps(report,indent=2)+'\n')

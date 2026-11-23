"""Replay the previously fixed gated-fusion rule on the new COCO cohort."""
import argparse
from collections import Counter
import json
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines, sha, paired_f1_interval
from docs.cases.wevisone.evaluate import parse
from docs.cases.wevisone_recall.fusion import fuse
from docs.cases.wevisone_recall.score import paired_intervals
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent


def score():
    report = {'protocol_sha256': sha(HERE/'protocol.json'), 'tasks': {}}
    for task in ('traffic','cup'):
        cohort = HERE/'cohorts'/task/'cohort.jsonl'
        rows = read_lines(cohort)
        paths = {name: HERE/'predictions'/name/f'{task}.jsonl' for name in ('base','balanced')}
        raw = {name: read_lines(path) for name,path in paths.items()}
        for predictions in raw.values():
            if [(p['id'],p['image_sha256']) for p in predictions] != [(r['id'],r['image_sha256']) for r in rows]:
                raise ValueError('Prediction cohort mismatch')
        calculators = {name:DetectionMetrics() for name in ('base','balanced','fused')}
        cases, retained, invalid = {}, [], Counter()
        slices = {context:{name:DetectionMetrics() for name in calculators} for context in (False, True)}
        slice_alarms = {context:Counter() for context in (False, True)}
        alarms, positive_fp = Counter(), Counter()
        for index,row in enumerate(rows):
            parsed = {}
            for name in ('base','balanced'):
                try:
                    parsed[name] = parse(raw[name][index]['raw'])
                except ValueError:
                    invalid[name] += 1
            if len(parsed) != 2:
                continue
            parsed['fused'] = json.dumps(fuse(raw['base'][index]['raw'],raw['balanced'][index]['raw']))
            retained.append(row)
            cases[row['id']] = {}
            for name,text in parsed.items():
                calculators[name].add_batch([text],[row['reference']])
                slices[row['context_present']][name].add_batch([text],[row['reference']])
                single = DetectionMetrics()
                single.add_batch([text],[row['reference']])
                result = single.compute()
                cases[row['id']][name] = {key:result[key] for key in
                    ('true_positives','false_positives','false_negatives')}
                if row['target_boxes']:
                    positive_fp[name] += result['false_positives']
                else:
                    alarms[name] += int(result['false_positives'] > 0)
                    slice_alarms[row['context_present']][name] += int(result['false_positives'] > 0)
        scores = {name:{**calc.compute(), 'negative_images_with_false_alarms':alarms[name],
                        'positive_false_positive_boxes':positive_fp[name]} for name,calc in calculators.items()}
        comparisons = {}
        for reference in ('base','balanced'):
            paired = {key:{'baseline':value[reference], 'candidate':value['fused']} for key,value in cases.items()}
            a,b=scores[reference],scores['fused']
            comparisons[reference] = {
                'paired_f1_delta_95pct':paired_f1_interval(retained,paired),
                **paired_intervals(retained,paired),
                'recall_up_alarm_not_increased': b['recall']>a['recall'] and
                    b['negative_images_with_false_alarms']<=a['negative_images_with_false_alarms'] and
                    not invalid,
            }
        report['tasks'][task] = {'images':len(rows), 'valid_images':len(retained),
            'positive_images':sum(bool(r['target_boxes']) for r in retained),
            'negative_images':sum(not r['target_boxes'] for r in retained),
            'context_present_positive_images':sum(bool(r['target_boxes']) and r['context_present'] for r in retained),
            'invalid':dict(invalid), 'cohort_sha256':sha(cohort),
            'prediction_sha256':{name:sha(path) for name,path in paths.items()},
            'scores':scores, 'comparisons':comparisons,
            'context_slices': {
                str(context).lower(): {
                    'positive_images': sum(bool(r['target_boxes']) and r['context_present']==context for r in retained),
                    'negative_images': sum(not r['target_boxes'] and r['context_present']==context for r in retained),
                    'scores': {name:{**calc.compute(), 'negative_images_with_false_alarms':slice_alarms[context][name]}
                               for name,calc in group.items()}}
                for context,group in slices.items()
            }}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    result = score()
    out = HERE/'metrics.json'
    if args.verify:
        if result != json.loads(out.read_text()):
            raise ValueError('Saved report differs from replay')
        print('Validated all comparisons and prediction fingerprints.')
    else:
        out.write_text(json.dumps(result,indent=2)+'\n')

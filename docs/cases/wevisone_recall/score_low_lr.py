"""Compare fixed WeVisOne recipes on matched, valid holdout images."""
import argparse
import json
from pathlib import Path
from docs.cases.coco_traffic_lights.run import paired_f1_interval, read_lines, sha
from docs.cases.wevisone.evaluate import parse
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'wevisone'
DATA = HERE.parent / 'grounding_followup'
SEEDS = (314159, 271828, 161803)


def paired_intervals(rows, cases):
    import numpy as np

    rng = np.random.default_rng(314159)
    positive = [row for row in rows if row['target_boxes']]
    negative = [row for row in rows if not row['target_boxes']]
    pcounts = np.array([[[cases[r['id']][name][field] for field in ('true_positives', 'false_negatives')]
                         for name in ('baseline', 'candidate')] for r in positive])
    nalarms = np.array([[int(cases[r['id']][name]['false_positives'] > 0)
                         for name in ('baseline', 'candidate')] for r in negative])
    psample = rng.integers(len(positive), size=(10000, len(positive)))
    nsample = rng.integers(len(negative), size=(10000, len(negative)))
    totals = pcounts[psample].sum(axis=1)
    recall = np.divide(totals[:, :, 0], totals.sum(axis=2),
                       out=np.zeros(totals.shape[:2], dtype=float), where=totals.sum(axis=2) != 0)
    rates = nalarms[nsample].mean(axis=1)
    return {'recall_delta_95pct': np.quantile(recall[:, 1]-recall[:, 0], [0.025,0.975]).tolist(),
            'negative_alarm_rate_delta_95pct': np.quantile(rates[:, 1]-rates[:, 0], [0.025,0.975]).tolist()}



def score():
    report = {'protocol_sha256': sha(HERE / 'protocol_low_lr.json'), 'train_sha256': sha(HERE / 'train.jsonl'),
              'comparisons': {}}
    for task in ('traffic', 'cup'):
        rows = [r for r in read_lines(DATA / task / 'cohort.jsonl') if r['split'] == 'holdout']
        comparisons = {}
        for seed in SEEDS:
            for baseline in ('base', 'balanced'):
                base_path = OLD / f'{task}.jsonl' if baseline == 'base' else OLD / 'adapter' / f'{task}.jsonl'
                candidate_path = HERE / 'low_lr' / str(seed) / f'{task}.jsonl'
                predictions = {'baseline': read_lines(base_path), 'candidate': read_lines(candidate_path)}
                if any([(p['id'], p['image_sha256']) for p in ps] !=
                       [(r['id'], r['image_sha256']) for r in rows] for ps in predictions.values()):
                    raise ValueError('Prediction cohort mismatch')
                metrics = {n: DetectionMetrics() for n in predictions}
                cases, valid_rows = {}, []
                invalid = {n: 0 for n in predictions}
                alarms = {n: 0 for n in predictions}
                negatives = 0
                for i, row in enumerate(rows):
                    parsed = {}
                    for name, ps in predictions.items():
                        try:
                            parsed[name] = parse(ps[i]['raw'])
                        except ValueError:
                            invalid[name] += 1
                    if len(parsed) != len(predictions):
                        continue
                    valid_rows.append(row)
                    negatives += int(not row['target_boxes'])
                    cases[row['id']] = {}
                    for name, text in parsed.items():
                        metrics[name].add_batch([text], [row['reference']])
                        one = DetectionMetrics()
                        one.add_batch([text], [row['reference']])
                        result = one.compute()
                        cases[row['id']][name] = {k: result[k] for k in
                            ('true_positives', 'false_positives', 'false_negatives')}
                        alarms[name] += int(not row['target_boxes'] and result['false_positives'] > 0)
                values = {n: {**m.compute(), 'negative_images_with_false_alarms': alarms[n]}
                          for n, m in metrics.items()}
                a, b = values['baseline'], values['candidate']
                comparisons[f'{baseline}__{seed}'] = {
                    'valid_images': len(valid_rows), 'valid_negative_images': negatives, 'invalid': invalid,
                    'prediction_sha256': {'baseline': sha(base_path), 'candidate': sha(candidate_path)},
                    'scores': values,
                    'paired_f1_delta_95pct': paired_f1_interval(valid_rows, cases),
                    **paired_intervals(valid_rows, cases),
                    'recall_and_alarm_improved': (b['recall'] > a['recall'] and
                        b['negative_images_with_false_alarms'] < a['negative_images_with_false_alarms'] and
                        invalid['candidate'] <= invalid['baseline']),
                }
        report['comparisons'][task] = comparisons
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    result = score()
    path = HERE / 'low_lr_metrics.json'
    if args.verify:
        if result != json.loads(path.read_text()):
            raise ValueError('Saved metrics differ from replay')
        print('All comparisons verified')
    else:
        path.write_text(json.dumps(result, indent=2) + '\n')

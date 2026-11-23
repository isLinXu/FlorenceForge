"""Recalculate paired valid-image GroundAnything detection metrics."""
import json
from pathlib import Path
from collections import Counter
from docs.cases.coco_traffic_lights.run import read_lines, sha
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'grounding_followup'


def main():
    report = {}
    for task in ['traffic', 'cup']:
        rows = [r for r in read_lines(DATA / task / 'cohort.jsonl') if r['split'] == 'holdout']
        paths = {'base': HERE / f'{task}.jsonl', 'adapter': HERE / 'adapter' / f'{task}.jsonl'}
        predictions = {k: read_lines(v) for k, v in paths.items()}
        calculators = {k: DetectionMetrics() for k in paths}
        invalid, alarms = Counter(), Counter()
        valid = negatives = 0
        if any(len(p) != len(rows) for p in predictions.values()):
            raise ValueError('Prediction count differs from cohort')
        for i, row in enumerate(rows):
            entries = {k: v[i] for k, v in predictions.items()}
            for name, entry in entries.items():
                if (entry['id'], entry['image_sha256']) != (row['id'], row['image_sha256']):
                    raise ValueError('Prediction cohort mismatch')
                if not entry['valid']:
                    invalid[name] += 1
            if not all(entry['valid'] for entry in entries.values()):
                continue
            valid += 1
            negatives += int(not row['target_boxes'])
            for name, entry in entries.items():
                boxes = [{'label': e['label'], 'bbox': b}
                         for e in entry['predictions'] for b in (e['coordinates'] or [])]
                text = json.dumps(boxes)
                calculators[name].add_batch([text], [row['reference']])
                single = DetectionMetrics()
                single.add_batch([text], [row['reference']])
                alarms[name] += int(not row['target_boxes'] and single.compute()['false_positives'] > 0)
        report[task] = dict(valid_images=valid, valid_negative_images=negatives, invalid=dict(invalid),
            prediction_sha256={k: sha(v) for k, v in paths.items()},
            scores={k: {**c.compute(), 'negative_images_with_false_alarms': alarms[k]}
                    for k, c in calculators.items()})
    saved = json.loads((HERE / 'verified_metrics.json').read_text())
    if saved != report:
        raise ValueError('Saved metrics differ from replay')
    print('All paired GroundAnything scores verified.')


if __name__ == '__main__':
    main()

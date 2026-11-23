"""Replay LocateAnything metrics on images valid for both checkpoints."""
import json
from pathlib import Path
from collections import Counter
from docs.cases.coco_traffic_lights.run import read_lines, sha
from docs.cases.locateanything.evaluate import parse, DATA, HERE
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics


def main():
    report = {}
    for task in ('traffic', 'cup'):
        rows = [r for r in read_lines(DATA / task / 'cohort.jsonl') if r['split'] == 'holdout']
        paths = {'base': HERE / f'{task}.jsonl', 'adapter': HERE / 'adapter' / f'{task}.jsonl'}
        predictions = {name: read_lines(path) for name, path in paths.items()}
        calculators = {name: DetectionMetrics() for name in predictions}
        alarms = Counter()
        invalid = Counter()
        retained = 0
        for i, row in enumerate(rows):
            converted = {}
            for name, records in predictions.items():
                pred = records[i]
                if (pred['id'], pred['image_sha256']) != (row['id'], row['image_sha256']):
                    raise ValueError('Prediction cohort mismatch')
                try:
                    converted[name] = parse(pred['raw'])
                except ValueError:
                    invalid[name] += 1
            if len(converted) != len(predictions):
                continue
            retained += 1
            for name, output in converted.items():
                calculators[name].add_batch([output], [row['reference']])
                item = DetectionMetrics()
                item.add_batch([output], [row['reference']])
                alarms[name] += int(not row['target_boxes'] and item.compute()['false_positives'] > 0)
        report[task] = {'valid_images': retained, 'invalid': dict(invalid),
            'prediction_sha256': {name: sha(path) for name, path in paths.items()},
            'cohort_sha256': sha(DATA / task / 'cohort.jsonl'),
            'scores': {name: {**calc.compute(), 'negative_images_with_false_alarms': alarms[name]}
                       for name, calc in calculators.items()}}
    (HERE / 'verified_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

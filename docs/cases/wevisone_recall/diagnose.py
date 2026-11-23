"""Summarize positive-image misses for archived predictions."""
import json
from collections import Counter
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines
from docs.cases.wevisone.evaluate import parse
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
result = {}
for task in ('traffic', 'cup'):
    rows = [r for r in read_lines(ROOT/'grounding_followup'/task/'cohort.jsonl') if r['split']=='holdout']
    result[task] = {}
    for name, path in [('base', ROOT/'wevisone'/f'{task}.jsonl'),
                       ('balanced', ROOT/'wevisone'/'adapter'/f'{task}.jsonl')]:
        predictions = read_lines(path)
        if [(p['id'],p['image_sha256']) for p in predictions] != [(r['id'],r['image_sha256']) for r in rows]:
            raise ValueError('Prediction cohort mismatch')
        counts = Counter()
        for row, prediction in zip(rows,predictions,strict=True):
            if not row['target_boxes']:
                continue
            parsed = parse(prediction['raw'])
            metric = DetectionMetrics()
            metric.add_batch([parsed],[row['reference']])
            score = metric.compute()
            counts['positive_images'] += 1
            counts['images_without_boxes'] += int(not json.loads(parsed))
            counts['images_with_misses'] += int(score['false_negatives'] > 0)
            counts['images_without_matches'] += int(score['true_positives'] == 0)
            counts['missed_boxes'] += score['false_negatives']
            if len(row['target_boxes']) > 1:
                counts['multiple_object_images'] += 1
                counts['missed_boxes_in_multiple_object_images'] += score['false_negatives']
        result[task][name] = dict(counts)
(HERE/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))

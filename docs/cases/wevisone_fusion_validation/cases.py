"""Export or verify per-image detections and TP/FP/FN for the fixed fusion rule."""
import argparse
import json
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines, write_lines
from docs.cases.wevisone.evaluate import parse
from docs.cases.wevisone_recall.fusion import fuse
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE = Path(__file__).resolve().parent


def cases(task):
    rows = read_lines(HERE/'cohorts'/task/'cohort.jsonl')
    records = {n:read_lines(HERE/'predictions'/n/f'{task}.jsonl') for n in ('base','balanced')}
    for predictions in records.values():
        if [(p['id'],p['image_sha256']) for p in predictions] != [(r['id'],r['image_sha256']) for r in rows]:
            raise ValueError('Prediction cohort mismatch')
    output = []
    for i,row in enumerate(rows):
        record = {'id':row['id'], 'image_sha256':row['image_sha256'], 'valid':False}
        try:
            base = json.loads(parse(records['base'][i]['raw']))
            balanced = json.loads(parse(records['balanced'][i]['raw']))
            merged = fuse(records['base'][i]['raw'],records['balanced'][i]['raw'])
        except ValueError as exc:
            record['error'] = str(exc)
        else:
            record['valid'] = True
            for name,boxes in [('base',base),('balanced',balanced),('fused',merged)]:
                calc=DetectionMetrics()
                calc.add_batch([json.dumps(boxes)],[row['reference']])
                metrics=calc.compute()
                record[name]={'boxes':boxes, **{k:metrics[k] for k in
                    ('true_positives','false_positives','false_negatives')}}
        output.append(record)
    return output


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    for task in ('traffic','cup'):
        path=HERE/f'{task}_cases.jsonl'
        rows=cases(task)
        if args.verify:
            if read_lines(path) != rows:
                raise ValueError(f'Per-image results differ: {task}')
        else:
            write_lines(path,rows)
    print('Per-image results verified.' if args.verify else 'Per-image results saved.')

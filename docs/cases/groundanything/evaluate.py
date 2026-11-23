"""Evaluate a running GroundAnything service on referring-box queries."""
import argparse
import json
from pathlib import Path
from florence_forge.deployment.groundanything import GroundAnythingClient
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics
from docs.cases.coco_traffic_lights.run import read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
COHORTS = HERE.parent / 'grounding_followup'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--coco', required=True, type=Path)
    parser.add_argument('--base-url', default='http://127.0.0.1:8101/v1')
    parser.add_argument('--model', default='groundinganything')
    parser.add_argument('--out', default=HERE, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    client = GroundAnythingClient(args.base_url, args.model, timeout=240)
    results = {}
    for task, label in [('traffic', 'traffic light'), ('cup', 'cup')]:
        rows = [r for r in read_lines(COHORTS / task / 'cohort.jsonl') if r['split'] == 'holdout']
        predictions, invalid, alarms = [], 0, 0
        total = DetectionMetrics()
        for row in rows:
            path = args.coco / row['image']
            if sha(path) != row['image_sha256']:
                raise ValueError('Image hash mismatch')
            result = client.predict(path, label, max_tokens=128)
            predictions.append({'id': row['id'], 'image_sha256': row['image_sha256'], **result.to_dict()})
            if not result.valid:
                invalid += 1
                continue
            objects = [{'label': entry.label, 'bbox': list(box)} for entry in result.predictions
                       for box in (entry.coordinates or ())]
            text = json.dumps(objects)
            total.add_batch([text], [row['reference']])
            single = DetectionMetrics()
            single.add_batch([text], [row['reference']])
            alarms += int(not row['target_boxes'] and single.compute()['false_positives'] > 0)
            if len(predictions) % 16 == 0:
                print(task, len(predictions), flush=True)
        write_lines(args.out / f'{task}.jsonl', predictions)
        results[task] = {**total.compute(), 'invalid_outputs': invalid, 'negative_images_with_false_alarms': alarms}
        (args.out / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()

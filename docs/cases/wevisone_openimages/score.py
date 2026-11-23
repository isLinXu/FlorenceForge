"""Run the pre-existing paired evaluator against the fixed Open Images cohort."""
import argparse
import json
from pathlib import Path
import docs.cases.wevisone_rescue.score as shared
from docs.cases.coco_traffic_lights.run import read_lines, write_lines

HERE = Path(__file__).resolve().parent
shared.HERE = HERE
shared.THRESHOLDS = {'traffic': 2}
parser = argparse.ArgumentParser()
parser.add_argument('--verify', action='store_true')
args = parser.parse_args()
report, cases = shared.score()
path = HERE/'metrics.json'
case_path = HERE/'traffic_cases.jsonl'
if args.verify:
    if json.loads(path.read_text()) != report or read_lines(case_path) != cases['traffic']:
        raise ValueError('Saved results do not match')
    print('Metrics, fingerprints and per-image results verified.')
else:
    path.write_text(json.dumps(report, indent=2)+'\n')
    write_lines(case_path, cases['traffic'])

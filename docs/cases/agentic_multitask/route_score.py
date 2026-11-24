"""Score route labels without a model; supports frozen pre-change records."""
import argparse
import json
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines, sha, write_lines
from docs.cases.agentic_multitask.evaluate import Fake
from florence_forge.agentic import AdaptiveFlorenceAgent

parser = argparse.ArgumentParser()
parser.add_argument('--input', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
rows = []
for ref in read_lines(args.input):
    result = AdaptiveFlorenceAgent(Fake()).run(None, ref['goal'])
    tasks = [c['task'] for c in result.calls]
    target = next((c['text_input'] for c in result.calls if c['task']=='CAPTION_TO_PHRASE_GROUNDING'), None)
    rows.append({**ref, 'actual_tasks':tasks, 'actual_target':target,
                 'correct': tasks == ref['expected_tasks'] and target == ref['expected_target']})
write_lines(args.out, rows)
print(json.dumps({'input_sha256':sha(args.input),'total':len(rows),
                  'correct':sum(r['correct'] for r in rows),
                  'errors':[{'goal':r['goal'],'actual':r['actual_tasks'],'target':r['actual_target']}
                            for r in rows if not r['correct']]}, ensure_ascii=False, indent=2))

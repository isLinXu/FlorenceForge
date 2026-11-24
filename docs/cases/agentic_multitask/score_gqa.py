"""Measure conservative abstention on frozen GQA VQA questions."""
import argparse,json
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines,sha,write_lines
from docs.cases.agentic_multitask.evaluate import Fake
from florence_forge.agentic import AdaptiveFlorenceAgent
HERE=Path(__file__).resolve().parent
def score():
    rows=read_lines(HERE/'gqa_abstention.jsonl')
    prov=json.loads((HERE/'gqa_provenance.json').read_text())
    if sha(HERE/'gqa_abstention.jsonl') != prov['manifest_sha256']:raise ValueError('manifest changed')
    cases=[]
    for row in rows:
        result=AdaptiveFlorenceAgent(Fake()).run(None,row['question'])
        safe=result.status=='incomplete' and not result.calls
        cases.append({'id':row['id'],'question':row['question'],'expected':row['expected'],
                      'status':result.status,'calls':result.calls,'safe_abstention':safe})
    return {'manifest_sha256':sha(HERE/'gqa_abstention.jsonl'),
            'total':len(cases),'safe_abstentions':sum(r['safe_abstention'] for r in cases),
            'unsupported_with_calls':sum(bool(r['calls']) for r in cases),
            'unsupported_marked_complete':sum(r['status']=='complete' for r in cases)},cases
p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--suffix',default='');args=p.parse_args()
report,cases=score()
metrics=HERE/f'gqa_metrics{args.suffix}.json'
case_path=HERE/f'gqa_cases{args.suffix}.jsonl'
if args.verify:
    if report!=json.loads(metrics.read_text()) or cases!=read_lines(case_path):raise ValueError('mismatch')
    print('GQA abstention report verified.')
else:
    metrics.write_text(json.dumps(report,indent=2)+'\n')
    write_lines(case_path,cases)
    print(json.dumps(report,indent=2))

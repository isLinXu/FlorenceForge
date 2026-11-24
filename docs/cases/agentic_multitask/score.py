"""Recompute paired metrics from saved outputs without loading a model."""
import argparse
import json
import statistics
from pathlib import Path
from collections import Counter
from docs.cases.coco_traffic_lights.run import read_lines, sha
from docs.cases.agentic_multitask.evaluate import clean, normalized, distance, token_f1
from florence_forge.evaluation.structured_vp_decoder import FlorenceNativeDetectionParser
from florence_forge.evaluation.task_metrics.calculators import DetectionMetrics

HERE=Path(__file__).resolve().parent
rows=read_lines(HERE/'records.jsonl')
routes=read_lines(HERE/'route_results.jsonl')
report={'records_sha256':sha(HERE/'records.jsonl'),'routes_sha256':sha(HERE/'route_results.jsonl'),
        'routing':{'total':len(routes),'correct':sum(r['correct'] for r in routes),
                   'errors':[{'goal':r['goal'],'expected':r['expected_tasks'],'actual':r['actual_tasks'],
                              'expected_target':r['expected_target'],'actual_target':r['actual_target']}
                             for r in routes if not r['correct']]}, 'tasks':{}}
native=FlorenceNativeDetectionParser()
for kind in ('ground_count','detect','caption','ocr','ocr_injected'):
    records=[r for r in rows if r['kind']==kind]
    times=sorted(r['elapsed_seconds'] for r in records)
    info={'n':len(records),'complete':sum(r['result']['status']=='complete' for r in records),
          'call_attempts':sum(len(r['calls']) for r in records),
          'actual_model_calls':sum(not c['injected'] for r in records for c in r['calls']),
          'elapsed_mean_seconds':statistics.mean(times),'elapsed_median_seconds':statistics.median(times),
          'elapsed_max_seconds':max(times)}
    if kind in ('ground_count','detect'):
        calc=DetectionMetrics()
        failures=0; counts={'target_present':0,'positive_count_exact':0,'positive_count_returned':0,
                            'negative_images':0,'negative_with_alarm':0,'negative_abstained':0}
        for r in records:
            result=r['result']; raw=result['calls'][0].get('raw_output') if result['calls'] else None
            malformed=any('Incomplete grounding' in x for x in result['issues'])
            if raw is None or malformed:
                failures+=1
                continue
            if kind=='ground_count':
                obs=result['observations'].get('grounding',{})
                pred=[{'label':'traffic light','bbox':b} for b in obs.get('boxes',[])]
                refs=[{'label':'traffic light','bbox':b} for b in r['reference_boxes']]
                if refs:
                    counts['target_present']+=1
                    if obs.get('count') is not None: counts['positive_count_returned']+=1
                    if obs.get('count')==len(refs): counts['positive_count_exact']+=1
                else:
                    counts['negative_images']+=1
                    counts['negative_with_alarm']+=int(bool(pred))
                    counts['negative_abstained']+=int(obs.get('count') is None)
            else:
                pred=native.parse(raw)
                pred=[{'label':p['label'].lower(),'bbox':p['bbox']} for p in pred]
                refs=r['references']
            calc.add_batch([json.dumps(pred)],[json.dumps(refs)])
        info['excluded_failures']=failures
        info['detection']=calc.compute()
        if kind=='ground_count':info['counts']=counts
    elif kind=='caption':
        vals=[token_f1(r['result']['observations'].get('description',''),r['references']) for r in records]
        info['mean_best_reference_unigram_f1']=statistics.mean(vals)
    else:
        edits=chars=exact=0
        for r in records:
            reference=normalized(r['reference'])
            prediction=normalized(r['result']['observations'].get('ocr',''))
            edits+=distance(reference,prediction);chars+=len(reference);exact+=int(reference==prediction)
        info.update(exact=exact,character_errors=edits,reference_characters=chars,
                    micro_character_error_rate=edits/chars)
    report['tasks'][kind]=info
parser=argparse.ArgumentParser()
parser.add_argument('--verify',action='store_true')
args=parser.parse_args()
if args.verify:
    reference = read_lines(HERE/'routes.jsonl')
    if len(reference) != len(routes) or any(
        any(r[k] != ref[k] for k in ('id', 'goal', 'expected_tasks', 'expected_target'))
        or r['correct'] != (r['actual_tasks'] == ref['expected_tasks'] and r['actual_target'] == ref['expected_target'])
        for r, ref in zip(routes, reference)
    ) or json.loads((HERE/'metrics.json').read_text()) != report:
        raise ValueError('Saved routing or metrics do not match archived records')
    print('Routing and metrics verified against saved records.')
else:
    (HERE/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

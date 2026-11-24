"""Score saved OCR text as normalized word multisets."""
import argparse,json,re,statistics
from collections import Counter
from pathlib import Path
from docs.cases.coco_traffic_lights.run import read_lines,sha,write_lines
HERE=Path(__file__).resolve().parent


def tokens(text):
    text=re.sub(r'<[^>]+>',' ',text or '')
    return re.findall(r'[A-Z0-9]+',text.upper())


def score():
    rows=read_lines(HERE/'real_ocr_records.jsonl')
    cohort=read_lines(HERE/'real_ocr.jsonl')
    expected=[(r['id'],r['image_sha256'],kind,r['words']) for r in cohort for kind in ('normal','injected')]
    if [(r['id'],r['image_sha256'],r['kind'],r['reference']) for r in rows]!=expected:
        raise ValueError('cohort and records mismatch')
    report={'records_sha256':sha(HERE/'real_ocr_records.jsonl'),
            'manifest_sha256':sha(HERE/'real_ocr.jsonl'),
            'protocol_sha256':sha(HERE/'real_ocr_protocol.json'),'modes':{}}
    details=[]
    for mode in ('normal','injected'):
        sub=[r for r in rows if r['kind']==mode]
        tp=fp=fn=exact=0
        for r in sub:
            ref=Counter(token for s in r['reference'] for token in tokens(s))
            pred=Counter(tokens(r['result']['observations'].get('ocr','')))
            match=sum((pred & ref).values())
            tp+=match;fp+=sum(pred.values())-match;fn+=sum(ref.values())-match
            exact+=int(pred==ref)
            details.append({'id':r['id'],'kind':mode,'reference_tokens':dict(ref),
                            'predicted_tokens':dict(pred),'matched':match})
        report['modes'][mode]={'images':len(sub),'complete':sum(r['result']['status']=='complete' for r in sub),
            'matched_words':tp,'extra_words':fp,'missed_words':fn,
            'word_precision':tp/(tp+fp) if tp+fp else 0,'word_recall':tp/(tp+fn) if tp+fn else 0,
            'exact_word_set_images':exact,
            'model_calls':sum(not c['injected'] for r in sub for c in r['calls']),
            'call_attempts':sum(len(r['calls']) for r in sub),
            'mean_seconds':statistics.mean(r['elapsed_seconds'] for r in sub)}
    return report,details
p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
report,details=score()
if args.verify:
    if json.loads((HERE/'real_ocr_metrics.json').read_text())!=report or read_lines(HERE/'real_ocr_cases.jsonl')!=details:
        raise ValueError('report mismatch')
    print('Real OCR report verified.')
else:
    (HERE/'real_ocr_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    write_lines(HERE/'real_ocr_cases.jsonl',details)
    print(json.dumps(report,indent=2))

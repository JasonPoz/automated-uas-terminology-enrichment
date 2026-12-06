#!/usr/bin/env python3
"""Offline reproduction of archived DroneDic v0.9 Top-10/20/30 metrics.

Preliminary annotations are NOT independent expert validation. Pass a newly
completed label CSV to recompute metrics after review.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
METHODS=('baseline','balanced','matcher','hybrid','hybrid_v09')
KS=(10,20,30)


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter=';'))


def compute(rankings,labels):
    if len({r.get('canonical_key') for r in labels})!=len(labels):
        raise ValueError('Duplicate canonical_key in labels')
    label_map={r['canonical_key']:r for r in labels}
    methods={m:[] for m in METHODS}
    for item in rankings:
        method=item.get('method')
        if method not in methods:
            raise ValueError('Unknown method: '+str(method))
        methods[method].append(item)
    out=[]
    for method,items in methods.items():
        items.sort(key=lambda r:int(r['rank']))
        if [int(r['rank']) for r in items[:30]]!=list(range(1,31)):
            raise ValueError(f'{method}: missing / duplicate Top-30 ranks')
        for k in KS:
            subset=[]
            for rank in items[:k]:
                label=label_map.get(rank['canonical_key'])
                if label is None:
                    raise ValueError(f'Unmatched candidate {rank["canonical_key"]} in {method}')
                subset.append(label)
            term=[r.get('is_term_0_or_1','').strip() for r in subset]
            use=[r.get('suitable_for_dronedic_0_or_1','').strip() for r in subset]
            if any(x not in ('0','1','') for x in term+use):
                raise ValueError(f'Bad label in {method} Top-{k}')
            h=sum(x=='1' for x in term) if all(x in ('0','1') for x in term) else None
            u=sum(x=='1' for x in use) if all(x in ('0','1') for x in use) else None
            bc=sum(x.get('annotation_confidence')=='borderline' for x in subset) if all('annotation_confidence' in x for x in subset) else ''
            out.append({'method':method,'k':k,'term_hits':h if h is not None else '',
                        'precision_at_k':round(h/k,6) if h is not None else '',
                        'new_card_hits':u if u is not None else '',
                        'useful_at_k':round(u/k,6) if u is not None else '',
                        'borderline_count':bc})
    return out


def write_csv(path,items):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]),delimiter=';')
        writer.writeheader();writer.writerows(items)


def check_reported(actual,reported_path):
    reported={(r['method'],int(r['k'])):r for r in rows(reported_path)}
    for row in actual:
        reference=reported[(row['method'],int(row['k']))]
        if row['term_hits']=='' or row['new_card_hits']=='':
            raise ValueError('Incomplete annotations cannot be compared to frozen metrics')
        for field in ('term_hits','new_card_hits'):
            if int(row[field])!=int(reference[field]):
                raise AssertionError(f'Count mismatch: {row["method"]} k={row["k"]} {field}')
        for field in ('precision_at_k','useful_at_k'):
            if abs(float(row[field])-float(reference[field]))>1.1e-6:
                raise AssertionError(f'Metric mismatch: {row["method"]} k={row["k"]} {field}')
        if row['borderline_count']!='' and int(row['borderline_count'])!=int(reference['borderline_count']):
            raise AssertionError(f'Borderline count mismatch: {row["method"]} k={row["k"]}')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rankings',type=Path,default=ROOT/'data/frozen/v09_rankings.csv')
    preliminary_labels = ROOT / 'data/annotations/v09_preliminary_labels_99.csv'
    p.add_argument('--labels',type=Path,default=preliminary_labels)
    p.add_argument('--output',type=Path,default=ROOT/'results/v09_metrics_recomputed.csv')
    p.add_argument('--check-reported',action='store_true',help='Assert equality to original preliminary results')
    a=p.parse_args(argv)
    scores=compute(rows(a.rankings),rows(a.labels))
    if a.check_reported:check_reported(scores,ROOT/'data/frozen/v09_metrics_reported.csv')
    write_csv(a.output,scores)
    warning = 'Recall is not estimated.'
    if a.labels.resolve() == preliminary_labels.resolve():
        warning = 'Preliminary labels are not independently validated. ' + warning
    a.output.with_suffix('.json').write_text(json.dumps({'label_file':str(a.labels),'metrics':scores,
      'warning':warning},ensure_ascii=False,indent=2),encoding='utf8')
    print('method           Top  Technical   P@k       New cards   Useful@k')
    for r in scores:
        print(f'{r["method"]:<16} {r["k"]:>3}  {str(r["term_hits"]):>9}   {str(r["precision_at_k"]):>7}   {str(r["new_card_hits"]):>9}   {str(r["useful_at_k"]):>7}')
    print('Saved:',a.output)
    if a.check_reported: print('PASS: all saved v0.9 metrics match the original CSV.')

if __name__=='__main__':main()

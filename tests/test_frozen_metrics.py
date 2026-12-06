"""No-network regression checks for the released identifiers and result tables."""
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from reproduce_metrics import METHODS, compute, check_reported, rows


def test_ids_are_disjoint():
    ids=[]
    for name in ('development','v08','v09'):
        texts=(ROOT/f'data/ids/{name}_arxiv_ids.txt').read_text(encoding='utf8').splitlines()
        assert len(texts)==len(set(texts))==50
        ids.append(set(texts))
    assert all(not a&b for i,a in enumerate(ids) for b in ids[i+1:])


def test_reproduces_15_metric_rows():
    rankings=rows(ROOT/'data/frozen/v09_rankings.csv')
    labels=rows(ROOT/'data/annotations/v09_preliminary_labels_99.csv')
    assert len(labels)==99
    result=compute(rankings,labels)
    assert len(result)==15
    check_reported(result,ROOT/'data/frozen/v09_metrics_reported.csv')
    assert [r['term_hits'] for r in result if r['method']=='hybrid_v09' and r['k']==30]==[25]


def test_blank_expert_labels_do_not_become_zeroes():
    ranks=rows(ROOT/'data/frozen/v09_rankings.csv')
    labels=rows(ROOT/'data/annotations/v09_blind_review_blank.csv')
    results=compute(ranks,labels)
    assert len(results)==15
    assert all(r['precision_at_k']=='' for r in results)

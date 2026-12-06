"""No internet, no GigaChat and no Django writes. Tests of independent holdout protocol."""
import csv
import json
from pathlib import Path
import pytest

from pipeline.holdout_experiment import (canonical_arxiv_id, collect_holdout,
    check_holdout_corpus, ids_from_development_results, build_blind_review,
    score_holdout)


def dev_candidates(path, n=50):
    obj = [{'term':f'term{i}', 'contexts':[{'source_id':f'2611.{i:05d}v1'}]}
           for i in range(n)]
    path.write_text(json.dumps(obj),encoding='utf8')


def paper(i, *, version=1):
    return {'source':'arxiv','source_id':f'2612.{i:05d}v{version}',
            'source_url':f'https://arxiv.org/abs/2612.{i:05d}v{version}',
            'title':f'Drone navigation study number {i}',
            'language':'en','published':'2026-12-01T10:00:00Z',
            'text':f'Unmanned aerial navigation and payload control number {i}.'}


def test_ids_and_versions(tmp_path):
    p=tmp_path/'dev.json';dev_candidates(p)
    assert len(ids_from_development_results(p))==50
    assert canonical_arxiv_id('https://arxiv.org/abs/2611.12345v3')=='2611.12345'
    assert canonical_arxiv_id('2611.12345v12')=='2611.12345'


def test_collect_excludes_all_versions_and_freezes(tmp_path):
    p=tmp_path/'dev.json';dev_candidates(p)
    batch1 = [{**paper(900+i), 'source_id':f'2611.{i:05d}v5'} for i in range(50)]
    batch1[0]['source_id']='2611.00000v9'
    batch2=[paper(i) for i in range(50)]
    sleeps=[]
    calls=[]
    def fetch(q,start,count):
        calls.append(start)
        return batch1 if start==0 else batch2
    root=tmp_path/'holdout';manifest=tmp_path/'manifest.json'
    result=collect_holdout(root,manifest,p,limit=50,batch_size=50,
                          fetcher=fetch,sleeper=lambda x:sleeps.append(x))
    assert calls == [0,50]
    assert sleeps==[3.2]
    assert result['holdout_documents']==50
    assert result['excluded_overlapping_results']==50
    assert result['overlap_development_ids']==0
    assert len(list(root.glob('*.json')))==50
    docs,_=check_holdout_corpus(root,manifest)
    assert len(docs)==50
    (next(root.glob('*.json'))).write_text('{}',encoding='utf8')
    with pytest.raises(ValueError):
        check_holdout_corpus(root,manifest)


def test_reject_incomplete_dev_provenance_without_network(tmp_path):
    p=tmp_path/'dev.json';dev_candidates(p,49)
    with pytest.raises(ValueError,match='Expected 50'):
        collect_holdout(tmp_path/'holdout',tmp_path/'manifest.json',p,
                       fetcher=lambda *args: (_ for _ in ()).throw(Exception('should not fetch')))


def test_no_partial_data_when_not_enough_results(tmp_path):
    p=tmp_path/'dev.json';dev_candidates(p)
    with pytest.raises(RuntimeError,match='Only 1/50'):
        collect_holdout(tmp_path/'holdout',tmp_path/'manifest.json',p,
                        fetcher=lambda *args:[paper(999)], sleeper=lambda x:None)
    assert not (tmp_path/'manifest.json').exists()
    assert not list((tmp_path/'holdout').glob('*.json')) if (tmp_path/'holdout').exists() else True


def test_complete_union_labeling_and_strict_metric_coverage(tmp_path):
    def obj(term):
        return {'term':term,'canonical_key':term,'contexts':[
            {'sentence':f'An example about {term}','source_title':'Paper',
             'source_url':'https://arxiv.org/abs/2612.11111'}]}
    methods={k:[obj('uav trajectory'),obj('optical flow')] for k in ('baseline','balanced','matcher','hybrid')}
    info=build_blind_review(methods,tmp_path,evaluation_k=2)
    assert info['blind_review_unique_terms']==2
    review=tmp_path/'blind_review_topk_union.csv'
    with review.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f,delimiter=';'))
    assert all(r['is_term_0_or_1']=='' for r in rows)
    # No labels yields NULL; never interpret missing labels as negatives.
    output=tmp_path/'score.json'
    result=score_holdout(review,tmp_path/'rankings.csv',output,provenance='author_review')
    assert result['results']['hybrid']['p_at_10'] is None
    assert result['review_rows_with_termhood_label']==0
    assert result['label_provenance']=='author_review'


def test_review_rejects_bad_label(tmp_path):
    label=tmp_path/'review.csv';ranks=tmp_path/'rankings.csv'
    label.write_text('canonical_key;is_term_0_or_1;suitable_for_dronedic_0_or_1\nx;maybe;1\n')
    ranks.write_text('method;rank;canonical_key\nhybrid;1;x\n')
    with pytest.raises(ValueError,match='Invalid label'):
        score_holdout(label,ranks,tmp_path/'score.json')


def test_frozen_benchmark_end_to_end_without_live_arxiv_or_llm(tmp_path, monkeypatch):
    import spacy
    from spacy.language import Language
    from pipeline import extract, pattern_matcher
    from pipeline.holdout_experiment import benchmark_holdout
    @Language.component('v08_holdout_tagging')
    def v08_holdout_tagging(doc):
        adj={'autonomous','aerial','optical','unmanned','inertial','onboard',
             'multi','remote','hyper','digital'}
        for t in doc:
            t.pos_='ADJ' if t.text.lower() in adj else 'NOUN'
            t.lemma_=t.text.lower()
        return doc
    nlp=spacy.blank('en')
    nlp.add_pipe('sentencizer')
    nlp.add_pipe('v08_holdout_tagging')
    monkeypatch.setattr(extract, 'load_spacy_model',lambda language:(nlp,'frozen_test_model'))
    monkeypatch.setattr(pattern_matcher, 'load_spacy_model',lambda language:(nlp,'frozen_test_model'))
    dev=tmp_path/'dev.json';dev_candidates(dev)
    corpus=tmp_path/'corpus';manifest=tmp_path/'manifest.json'
    records=[]
    for i in range(50):
        d=paper(i)
        suffix=(
            'Autonomous drone navigation and optical flow improve aerial sensing. '
            if i%2 else
            'Unmanned aerial vehicles use onboard cameras for obstacle avoidance and target localization. '
        )
        d['text']=d['text']+' '+suffix+f'Flight testing phase {i}.'
        records.append(d)
    collected=collect_holdout(corpus,manifest,dev,limit=50,batch_size=50,
                              fetcher=lambda *args: records, sleeper=lambda x:None)
    assert collected['holdout_documents']==50
    dictionary=tmp_path/'dictionary.json';dictionary.write_text('[]',encoding='utf8')
    out=tmp_path/'result'
    summary=benchmark_holdout(corpus,manifest,out,dictionary,top_k=100,
                              evaluation_k=10)
    assert summary['holdout_paper_count']==50
    assert summary['overlap_development_ids']==0
    assert (out/'benchmark_report.json').is_file()
    for mode in ('baseline','balanced','matcher','hybrid'):
        assert (out/mode/'candidates_all.json').is_file()
        assert (out/mode/'report.json').is_file()
    assert (out/'blind_review_topk_union.csv').is_file()
    assert summary['evaluation']['precision_at_10'] is None
    assert summary['evaluation']['blind_review_unique_terms']>0
    # Frozen output may not be silently overwritten.
    with pytest.raises(FileExistsError):
        benchmark_holdout(corpus,manifest,out,dictionary,top_k=100,evaluation_k=10)

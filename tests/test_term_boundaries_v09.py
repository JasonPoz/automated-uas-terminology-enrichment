"""Offline v0.9 tests. No arXiv/GigaChat calls or writes to Django."""
import json
from pathlib import Path

from main import main
from pipeline.term_boundaries import audit_term_boundaries, boundary_change_summary


def candidate(term, *, score=.65, tier='priority', context='', df=1, status='new_candidate'):
    return {
        'term': term, 'canonical_key': term.lower(), 'hybrid_score': score,
        'priority': tier, 'quality_pass': tier == 'priority', 'language': 'en',
        'source_methods': ['balanced', 'matcher'],
        'document_frequency': df, 'dictionary_status': status,
        'contexts': [{'source_id': '2611.00001v1', 'sentence': context}] if context else [],
    }


def get(rows, term):
    return next(row for row in rows if row['term'] == term)


def test_scientific_framing_is_rejected_without_blacklisting_special_terms():
    rows = audit_term_boundaries([
        candidate('simulations with real gps', context='In simulations with real GPS, drones detected anomalies.'),
        candidate('windows in straight flight', context='The result is 10 s windows in straight flight.'),
        candidate('problem of autonomous navigation', context='We solve the problem of autonomous navigation.'),
        candidate('line of sight', context='The line of sight is blocked.'),
        candidate('degrees of freedom', context='There are six degrees of freedom in the system.'),
    ])
    for t in ('simulations with real gps','windows in straight flight','problem of autonomous navigation'):
        assert get(rows,t)['priority'] == 'reject', t
    for t in ('line of sight','degrees of freedom'):
        assert get(rows,t)['priority'] != 'reject', t


def test_generic_media_heads_are_not_sent_automatically_to_llm():
    rows = audit_term_boundaries([
        candidate('uav alerts', context='Early UAV alerts enable faster detection.'),
        candidate('uav videos', context='The dataset contains 15,504 UAV videos and captions.'),
        candidate('lidar sensor', context='A UAV uses a LiDAR sensor.'),
        candidate('obstacle avoidance', context='Obstacle avoidance is important.'),
        candidate('slung payload', context='A quadrotor carries a slung payload.'),
    ])
    assert get(rows, 'uav alerts')['priority'] == 'review'
    assert get(rows, 'uav videos')['priority'] == 'review'
    for t in ('lidar sensor', 'obstacle avoidance', 'slung payload'):
        assert get(rows,t)['priority'] == 'priority', t


def test_context_expansion_penalizes_but_does_not_hard_reject():
    rows = audit_term_boundaries([
        candidate('localization supervision', context='We introduce a localization supervision cue.'),
        candidate('model predictive control',context='A model predictive control expert provides labels.'),
    ])
    assert get(rows,'localization supervision')['priority'] == 'review'
    # Valid standalone terms must not be rejected just because a specialist follows.
    assert get(rows,'model predictive control')['priority'] == 'priority'
    assert get(rows,'localization supervision')['boundary_evidence']['right_head_expansions'] == 1
    assert get(rows,'model predictive control')['quality_pass']


def test_attested_independent_occurrence_prevents_truncation_penalty():
    rows = audit_term_boundaries([
        {**candidate('obstacle avoidance', context='The obstacle avoidance guarantees hold.'),
         'contexts': [{'sentence':'The obstacle avoidance guarantees hold.'},
                      {'sentence':'Obstacle avoidance along the path is required.'}]},
    ])
    r=rows[0]
    assert r['boundary_evidence']['right_head_expansions']==1
    assert r['boundary_evidence']['unextended_mentions']==1
    assert r['priority']=='priority'


def test_only_downgrade_and_existing_not_sent():
    rows = audit_term_boundaries([
        candidate('uav trajectory',tier='review'),
        candidate('uav trajectory dataset',tier='low_priority'),
        candidate('uav trajectory', tier='priority',status='exists'),
    ])
    assert get(rows,'uav trajectory dataset')['priority']=='low_priority'
    assert all(r['quality_pass'] is False for r in rows)


def test_idempotent_non_mutating_and_explainable():
    before = [candidate('uav alerts')]
    once = audit_term_boundaries(before)
    twice = audit_term_boundaries(once)
    assert once == twice
    assert before[0]['priority'] == 'priority'
    assert once[0]['boundary_input_score'] == .65
    assert boundary_change_summary(once)['tier_changes'] == 1


def test_command_creates_separate_output_and_protects_results(tmp_path):
    source=tmp_path/'holdout'/'hybrid'/'candidates_all.json'
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps([candidate('uav videos'), candidate('lidar sensor')]))
    (source.parent/'report.json').write_text('{"corpus_documents": 50}')
    out=tmp_path/'v09'
    main(['refine-boundaries','--input',str(source),'--output',str(out)])
    data=json.loads((out/'report.json').read_text(encoding='utf-8'))
    assert data['boundary_policy'].startswith('v0.9')
    assert data['corpus_documents']==50
    assert data['tier_changes']==1
    assert len(json.loads((out/'candidates_all.json').read_text()))==2
    assert json.loads(source.read_text())[0]['priority']=='priority'  # untouched source
    import pytest
    with pytest.raises(FileExistsError):
        main(['refine-boundaries','--input',str(source),'--output',str(out)])


def test_third_corpus_excludes_both_prior_corpora(tmp_path):
    from pipeline.holdout_experiment import collect_holdout, check_holdout_corpus
    original=tmp_path/'original.json'
    original.write_text(json.dumps([
        {'term':str(i),'contexts':[{'source_id':f'2610.{i:05d}v1'}]}
        for i in range(50)]), encoding='utf-8')
    previous=tmp_path/'previous.json'
    previous.write_text(json.dumps({
        'protocol_version':'DroneDic-holdout-v0.8', 'holdout_documents':50,
        'documents':[{'id':f'2611.{i:05d}', 'source_id':f'2611.{i:05d}v1'} for i in range(50)]
    }),encoding='utf-8')
    def make(i, prefix='2612'):
        return {'source_id':f'{prefix}.{i:05d}v1', 'source_url':f'https://arxiv.org/abs/{prefix}.{i:05d}v1',
                'title':'Independent UAV Term Study '+str(i),'language':'en',
                'source':'arxiv', 'published':'2026-12-01T10:00:00Z',
                'text':'Technical drone navigation and trajectory control '+str(i)}
    def fetch(_query,offset,_size):
        if offset==0:
            return [make(i,'2611') for i in range(50)]
        return [make(i) for i in range(50)]
    dest=tmp_path/'new';manifest=tmp_path/'new_manifest.json'
    report=collect_holdout(dest,manifest,original,limit=50,batch_size=50,
                           exclude_manifests=[previous],fetcher=fetch,sleeper=lambda _:None)
    assert report['additional_excluded_count']==50
    assert report['excluded_overlapping_results']==50
    assert report['holdout_documents']==50
    docs, loaded=check_holdout_corpus(dest,manifest)
    assert len(docs)==50
    assert not {x['id'] for x in loaded['documents']} & set(loaded['additional_excluded_ids'])


def test_bad_third_corpus_manifest_fails_before_network(tmp_path):
    from pipeline.holdout_experiment import collect_holdout
    original=tmp_path/'original.json'
    original.write_text(json.dumps([{'contexts':[{'source_id':f'2610.{i:05d}'}]}
                                    for i in range(50)]))
    previous=tmp_path/'bad.json';previous.write_text('{"protocol_version": "wrong"}')
    import pytest
    with pytest.raises(ValueError,match='Unsupported exclusion manifest'):
        collect_holdout(tmp_path/'new',tmp_path/'manifest.json',original,
                        exclude_manifests=[previous],fetcher=lambda *_:None)


def test_fiveway_blind_review_and_source_provenance(tmp_path):
    import csv
    from pipeline.term_boundaries import make_fiveway_blind_review
    benchmark=tmp_path/'benchmark'
    benchmark.mkdir()
    fingerprint='testfingerprint'
    (benchmark/'benchmark_report.json').write_text(json.dumps({
        'holdout_paper_count':50, 'overlap_development_ids':0,
        'corpus_fingerprint_sha256':fingerprint
    }))
    def obj(i):
        return {'term':f'term{i}', 'canonical_key':f'term{i}', 'priority':'review',
                'contexts':[{'sentence':f'term{i} is used here'}]}
    for method in ('baseline','balanced','matcher','hybrid'):
        folder=benchmark/method;folder.mkdir()
        rows=[obj(i) for i in range(40)]
        (folder/'candidates_all.json').write_text(json.dumps({'candidates':rows}))
    refined=tmp_path/'refined';refined.mkdir()
    (refined/'report.json').write_text(json.dumps({
        'boundary_policy':'v0.9_contextual_boundary_gate_not_expert_label',
        'input_paths':[str(benchmark/'hybrid'/'candidates_all.json')]}))
    (refined/'candidates_all.json').write_text(json.dumps([obj(i) for i in range(10,50)]))
    review=tmp_path/'review'
    plan=make_fiveway_blind_review(benchmark,refined,review,evaluation_k=30)
    assert plan['blind_review_unique_terms']==40
    with (review/'rankings.csv').open(encoding='utf-8-sig',newline='') as fh:
        ranks=list(csv.DictReader(fh, delimiter=';'))
    assert {r['method'] for r in ranks} == {'baseline','balanced','matcher','hybrid','hybrid_v09'}
    with (review/'blind_review_topk_union.csv').open(encoding='utf-8-sig',newline='') as fh:
        labels=list(csv.DictReader(fh,delimiter=';'))
    assert len(labels)==40
    assert all(not row['is_term_0_or_1'] for row in labels)
    import pytest
    with pytest.raises(FileExistsError):
        make_fiveway_blind_review(benchmark,refined,review,evaluation_k=30)
    (refined/'report.json').write_text(json.dumps({
        'boundary_policy':'v0.9_contextual_boundary_gate_not_expert_label',
        'input_paths':[str(tmp_path/'wrong_corpus'/'hybrid'/'candidates_all.json')]}))
    with pytest.raises(ValueError,match='derive'):
        make_fiveway_blind_review(benchmark,refined,tmp_path/'other_review',evaluation_k=30)

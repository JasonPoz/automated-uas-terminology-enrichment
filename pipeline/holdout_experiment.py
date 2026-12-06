"""Frozen, held-out arXiv experiment for DroneDic v0.8.

Does not train, revise rule lists, contact GigaChat, or touch Django.
Live arXiv collection and offline benchmark execution are separate commands.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import csv
import json
import random
import re
from urllib.parse import urlparse

from .arxiv import DEFAULT_QUERY, fetch_page
from .corpus import clean_text, read_documents, save_document

ARXIV_ID_VERSION = re.compile(r"v\d+$", re.IGNORECASE)
LABEL_COLUMNS = ('is_term_0_or_1', 'suitable_for_dronedic_0_or_1')


def canonical_arxiv_id(value: object) -> str:
    """Version-independent arXiv ID. Distinguishes papers, not preprint versions."""
    s = str(value or '').strip().split('?', 1)[0].split('#', 1)[0]
    if '/abs/' in s:
        s = s.split('/abs/', 1)[1]
    elif s.startswith('http://') or s.startswith('https://'):
        s = urlparse(s).path.strip('/')
    s = s.rsplit('/', 1)[-1] if not re.match(r'^\w+-\w+/\d{7}$', s) else s
    return ARXIV_ID_VERSION.sub('', s)


def hash_abstract(text: str) -> str:
    return sha256(clean_text(text).casefold().encode('utf-8')).hexdigest()


def ids_from_development_results(path: Path) -> set[str]:
    """Require original candidate provenance; no term-only list is sufficient."""
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    rows = data.get('candidates', []) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError('Development candidates file must contain a candidate list')
    ids: set[str] = set()
    for row in rows:
        for ctx in row.get('contexts') or []:
            raw = ctx.get('source_id') or ctx.get('source_url')
            if raw:
                ids.add(canonical_arxiv_id(raw))
    return ids


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def collect_holdout(
    corpus_dir: Path,
    manifest_path: Path,
    exclude_candidates: Path,
    *,
    limit: int = 50,
    expected_dev_count: int = 50,
    query: str = DEFAULT_QUERY,
    batch_size: int = 50,
    max_pages: int = 30,
    exclude_manifests: list[Path] | None = None,
    sleep_seconds: float = 3.2,
    fetcher=None,
    sleeper=None,
) -> dict:
    """Collect exactly N new records, with no development arXiv IDs / versions.

    Everything is fetched/validated BEFORE saving, so a failed collection does
    not create a misleading partial 'held-out corpus'.
    """
    from time import sleep
    if limit < 1 or expected_dev_count < 1 or batch_size < 1 or max_pages < 1:
        raise ValueError('Counts must be positive')
    if sleep_seconds < 3.0:
        raise ValueError('arXiv API requests must be paced by at least 3 seconds')
    corpus_dir = Path(corpus_dir)
    manifest_path = Path(manifest_path)
    if corpus_dir.exists() and list(corpus_dir.glob('*.json')):
        raise FileExistsError(f'Holdout directory must be empty: {corpus_dir}')
    if manifest_path.exists():
        raise FileExistsError(f'Manifest already exists: {manifest_path}; use a fresh experiment path')
    dev_ids = ids_from_development_results(Path(exclude_candidates))
    if len(dev_ids) != expected_dev_count:
        raise ValueError(f'Expected {expected_dev_count} original paper IDs, found {len(dev_ids)}. '
                         'Use the complete v0.5/v0.7 candidates_all.json of the original 50 papers.')
    extra_ids: set[str] = set()
    for reference_path in exclude_manifests or []:
        reference = json.loads(Path(reference_path).read_text(encoding='utf-8-sig'))
        if reference.get('protocol_version') != 'DroneDic-holdout-v0.8':
            raise ValueError(f'Unsupported exclusion manifest: {reference_path}')
        documents = reference.get('documents') or []
        if not documents or len(documents) != reference.get('holdout_documents'):
            raise ValueError(f'Incomplete exclusion manifest: {reference_path}')
        ref_ids = {canonical_arxiv_id(d.get('id') or d.get('source_id')) for d in documents}
        if '' in ref_ids or len(ref_ids) != len(documents):
            raise ValueError(f'Invalid duplicate or missing IDs in manifest: {reference_path}')
        extra_ids.update(ref_ids)
    if extra_ids & dev_ids:
        raise ValueError('Exclusion manifest overlaps original development IDs')
    excluded_ids = dev_ids | extra_ids
    fetcher = fetcher or fetch_page
    sleeper = sleeper or sleep
    new: list[dict] = []
    observed: set[str] = set()
    text_hashes: set[str] = set()
    excluded_by_id = duplicates = 0
    pages_used = 0
    last_start = -1
    for p in range(max_pages):
        if p:
            sleeper(sleep_seconds)
        last_start = p * batch_size
        batch = fetcher(query, last_start, batch_size)
        pages_used += 1
        if not batch:
            break
        for doc in batch:
            source_id = canonical_arxiv_id(doc.get('source_id') or doc.get('source_url'))
            if not source_id or not doc.get('text'):
                continue
            if source_id in excluded_ids:
                excluded_by_id += 1
                continue
            h = hash_abstract(doc['text'])
            if source_id in observed or h in text_hashes:
                duplicates += 1
                continue
            observed.add(source_id)
            text_hashes.add(h)
            new.append(doc)
            if len(new) == limit:
                break
        if len(new) == limit or len(batch) < batch_size:
            break
    if len(new) != limit:
        raise RuntimeError(f'Only {len(new)}/{limit} independent articles retrieved. '
                           f'No data saved. Increase --max-pages or broaden --query.')
    # Persist only after the selection has passed all integrity checks.
    for record in new:
        _, created = save_document(corpus_dir, record)
        if not created:
            raise RuntimeError('Unexpected duplicate document during fresh corpus save')
    files = read_documents(corpus_dir, language='en')
    if len(files) != limit:
        raise RuntimeError('Saved corpus count mismatch')
    doc_records = sorted(({
        'id': canonical_arxiv_id(d.get('source_id')),
        'source_id': d.get('source_id'),
        'source_url': d.get('source_url'),
        'title': d.get('title'),
        'published': d.get('published'),
        'abstract_sha256': hash_abstract(d['text']),
    } for d in files), key=lambda o: o['id'])
    data = {
        'protocol_version': 'DroneDic-holdout-v0.8',
        'collected_at_utc': datetime.now(timezone.utc).isoformat(),
        'corpus_dir': str(corpus_dir),
        'search_query': query,
        'sort': 'submittedDate descending',
        'selection': 'first unique matching results excluding all development paper IDs',
        'development_candidates_source': str(exclude_candidates),
        'development_paper_count': len(dev_ids),
        'development_ids': sorted(dev_ids),
        'development_ids_sha256': sha256('\n'.join(sorted(dev_ids)).encode()).hexdigest(),
        'additional_excluded_ids': sorted(extra_ids),
        'additional_excluded_count': len(extra_ids),
        'additional_exclusion_manifests': [str(p) for p in (exclude_manifests or [])],
        'holdout_documents': len(doc_records),
        'overlap_development_ids': 0,
        'excluded_overlapping_results': excluded_by_id,
        'duplicate_or_same_abstract_results': duplicates,
        'pages_requested': pages_used,
        'last_arxiv_offset': last_start,
        'documents': doc_records,
        'corpus_fingerprint_sha256': sha256(json.dumps(doc_records, sort_keys=True,
                                                       ensure_ascii=False).encode()).hexdigest(),
        'note': ('Document separation is checked by version-independent arXiv ID and '
                 'exact normalized abstract hash within the holdout. This does not imply '
                 'semantic independence or independent expert annotation.'),
    }
    _atomic_json(manifest_path, data)
    return data


def check_holdout_corpus(corpus_dir: Path, manifest_path: Path) -> tuple[list[dict], dict]:
    """Fail closed if saved texts/IDs change after collection."""
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8-sig'))
    if manifest.get('protocol_version') != 'DroneDic-holdout-v0.8':
        raise ValueError('Not a v0.8 holdout manifest')
    docs = read_documents(Path(corpus_dir), language='en')
    originals = manifest['documents']
    if len(docs) != len(originals) or len(originals) != manifest['holdout_documents']:
        raise ValueError('Corpus has changed size since the holdout was frozen')
    expected = {o['id']: o['abstract_sha256'] for o in originals}
    actual = {canonical_arxiv_id(d.get('source_id')): hash_abstract(d['text']) for d in docs}
    if actual != expected:
        raise ValueError('Holdout text hashes or paper IDs differ from collection manifest')
    if set(expected) & set(manifest['development_ids']):
        raise ValueError('DEVELOPMENT/HOLDOUT LEAKAGE: at least one paper ID overlaps')
    if set(expected) & set(manifest.get('additional_excluded_ids') or []):
        raise ValueError('EXCLUSION LEAKAGE: third corpus overlaps previous evaluation corpus')
    return docs, manifest


def _source_for(candidate: dict) -> tuple[str, str, str]:
    ctx = (candidate.get('contexts') or [{}])[0]
    return (ctx.get('sentence') or '', ctx.get('source_title') or '',
            ctx.get('source_url') or '')


def _safe_csv(x: object) -> str:
    s = '' if x is None else str(x)
    return "'" + s if s and s.lstrip().startswith(('=', '+', '-', '@')) else s


def _csv_write(path: Path, rows: list[dict], columns: list[str]):
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, delimiter=';', fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:_safe_csv(row.get(k, '')) for k in columns})


def build_blind_review(top_by_method: dict[str, list[dict]], output_dir: Path,
                       evaluation_k: int = 30, seed: int = 2027) -> dict:
    """Complete union of first K from each method -> enables honest P@K.

    Hide method and rank from annotators. A blind termhood label is 0 or 1;
    suitability is a separate 0/1 judgement; neither is machine-generated.
    """
    if evaluation_k < 1:
        raise ValueError('evaluation_k must be positive')
    review_pool: dict[str, dict] = {}
    rankings = []
    for mode, rows in top_by_method.items():
        for rank, candidate in enumerate(rows, 1):
            key = candidate.get('canonical_key') or candidate.get('term', '').casefold().strip()
            if not key:
                continue
            rankings.append({'method': mode, 'rank': rank, 'canonical_key': key,
                             'term': candidate.get('term'),
                             'dictionary_status': candidate.get('dictionary_status')})
            if rank > evaluation_k:
                continue
            if key not in review_pool:
                sentence, title, url = _source_for(candidate)
                review_pool[key] = {
                    'canonical_key': key, 'term': candidate.get('term',''),
                    'context': sentence, 'source_title': title, 'source_url': url,
                    'is_term_0_or_1': '', 'suitable_for_dronedic_0_or_1': '',
                    'annotation_note': '',
                }
            elif not review_pool[key]['context']:
                sent, title, url = _source_for(candidate)
                review_pool[key].update(context=sent, source_title=title, source_url=url)
    rng = random.Random(seed)
    records = list(review_pool.values())
    rng.shuffle(records)
    _csv_write(output_dir/'blind_review_topk_union.csv', records,
               ['canonical_key','term','context','source_title','source_url',
                *LABEL_COLUMNS,'annotation_note'])
    _csv_write(output_dir/'rankings.csv', rankings,
               ['method','rank','canonical_key','term','dictionary_status'])
    return {'blind_review_unique_terms': len(records), 'evaluation_k': evaluation_k,
            'annotation_sample_design': 'complete union of each method top-k, shuffled',
            'annotation_seed': seed}


def benchmark_holdout(corpus_dir: Path, manifest_path: Path, output_dir: Path,
                      dictionary_json: Path, *, top_k: int = 1000,
                      evaluation_k: int = 30) -> dict:
    """Run unchanged v0.7 methods on immutable holdout and write comparison.

    Does not produce precision estimates without independently provided labels.
    """
    from .extract import attach_contexts, rank_tfidf
    from .pattern_matcher import extract_with_matcher
    from .dictionary_match import load_translations
    from .results import enrich_matches, export_results
    from .hybrid import merge_candidates, export_hybrid
    from .quality_gate import refine_candidates

    docs, manifest = check_holdout_corpus(corpus_dir, manifest_path)
    if len(docs) != 50:
        raise ValueError('Frozen protocol requires exactly 50 documents')
    if top_k < evaluation_k or evaluation_k < 1:
        raise ValueError('top-k must be >= evaluation-k >= 1')
    dictionary_json = Path(dictionary_json)
    if not dictionary_json.exists():
        raise FileNotFoundError(f'Frozen dictionary snapshot not found: {dictionary_json}')
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        # Do not silently overwrite an earlier scientific run.
        raise FileExistsError(f'Output directory must be empty: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)
    translations = load_translations(dictionary_json, 'en')
    tf_results = {}
    model_names = {}
    reports = {}
    for mode in ('baseline', 'balanced'):
        rows = rank_tfidf(docs, language='en', min_df=1, top_k=top_k,
                          ngram_max=4, ranking=mode)
        rows, model = attach_contexts(rows, docs, language='en', pos_mode='required',
                                      max_contexts=3)
        model_names[mode] = model
        enrich_matches(rows, translations)
        reports[mode] = export_results(rows, output_dir/mode, {
            'documents':len(docs), 'language':'en', 'min_df':1, 'top_k':top_k,
            'spacy_model':model, 'ranking_mode':mode, 'ngram_max':4,
            'note':'frozen heldout evaluation; no expert labels',
        })
        tf_results[mode] = rows
    matcher, model = extract_with_matcher(docs, language='en', min_df=1,
                                          top_k=top_k)
    model_names['matcher'] = model
    enrich_matches(matcher, translations)
    reports['matcher'] = export_results(matcher, output_dir/'matcher', {
        'documents':len(docs), 'language':'en', 'min_df':1, 'top_k':top_k,
        'spacy_model':model, 'ranking_mode':'matcher',
        'note':'frozen heldout evaluation; no expert labels',
    })
    hybrid = merge_candidates(tf_results['balanced'], matcher, language='en', limit=top_k)
    enrich_matches(hybrid, translations)
    hybrid = refine_candidates(hybrid)
    reports['hybrid'] = export_hybrid(hybrid, output_dir/'hybrid',
                                     corpus_documents=len(docs))
    label_plan = build_blind_review({
        'baseline':tf_results['baseline'], 'balanced':tf_results['balanced'],
        'matcher':matcher, 'hybrid':hybrid,
    }, output_dir, evaluation_k=evaluation_k)
    source_checksums = {}
    for name in ('main.py', 'pipeline/extract.py','pipeline/pattern_matcher.py',
                 'pipeline/hybrid.py','pipeline/quality_gate.py','pipeline/dictionary_match.py'):
        p = Path(__file__).resolve().parents[1] / name
        if p.exists():
            source_checksums[name] = sha256(p.read_bytes()).hexdigest()
    keys = lambda rows: {r.get('canonical_key') or r.get('term','').casefold().strip() for r in rows}
    summary = {
        'protocol_version':'DroneDic-holdout-benchmark-v0.8',
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'corpus_fingerprint_sha256': manifest['corpus_fingerprint_sha256'],
        'development_paper_count':manifest['development_paper_count'],
        'holdout_paper_count':len(docs),
        'overlap_development_ids':0,
        'dictionary_snapshot_sha256':sha256(dictionary_json.read_bytes()).hexdigest(),
        'code_sha256':source_checksums,
        'method_configuration':{'top_k':top_k, 'min_df':1,'ngram_max_tfidf':4,
                                'pos_mode':'required','model_names':model_names,
                                'matcher_max_words':5,
                                'hybrid_quality_policy':'v0.5 (frozen, no tuning)'},
        'method_reports': reports,
        'overlap':{'balanced_and_matcher_unique_candidates':len(keys(tf_results['balanced']) & keys(matcher)),
                   'hybrid_priority_terms': [r.get('term') for r in hybrid if r.get('priority') == 'priority'][:50]},
        'evaluation':{**label_plan,
                      'precision_at_10':None,'precision_at_20':None,
                      'precision_at_30':None,
                      'reason':'No independent labels provided; review file is intentionally blank',
                      'recall':None,
                      'note':'Candidate-based manual labels cannot estimate recall across all terms in texts'},
    }
    _atomic_json(output_dir/'benchmark_report.json', summary)
    return summary


def score_holdout(review_csv: Path, rankings_csv: Path, output: Path,
                  *, provenance: str = 'unspecified') -> dict:
    """P@k computed ONLY for fully annotated prefixes; partial labels -> null."""
    with Path(review_csv).open(encoding='utf-8-sig', newline='') as f:
        labels = list(csv.DictReader(f, delimiter=';'))
    with Path(rankings_csv).open(encoding='utf-8-sig', newline='') as f:
        ranks = list(csv.DictReader(f, delimiter=';'))
    if not labels or not ranks:
        raise ValueError('Annotation and ranking CSVs must not be empty')
    if any(field not in labels[0] for field in ('canonical_key', *LABEL_COLUMNS)):
        raise ValueError('Missing required annotation columns')
    for row in labels:
        for field in LABEL_COLUMNS:
            if (row.get(field) or '').strip() not in ('', '0','1'):
                raise ValueError(f'Invalid label {field} for {row.get("canonical_key")}')
    if len({r['canonical_key'] for r in labels}) != len(labels):
        raise ValueError('Duplicate annotation keys')
    lookup = {r['canonical_key']:r for r in labels}
    results = {}
    for mode in sorted({r['method'] for r in ranks}):
        sorted_rows = sorted((r for r in ranks if r['method']==mode),
                             key=lambda r:int(r['rank']))
        stats = {}
        for k in (10, 20, 30):
            first = sorted_rows[:k]
            # Never mistake missing annotations for negatives.
            labeled_term = [lookup.get(r['canonical_key'], {}).get(LABEL_COLUMNS[0], '').strip()
                            for r in first]
            labeled_suit = [lookup.get(r['canonical_key'], {}).get(LABEL_COLUMNS[1], '').strip()
                            for r in first]
            stats[f'p_at_{k}'] = (round(sum(x == '1' for x in labeled_term)/k, 4)
                                   if len(first)==k and all(x in ('0','1') for x in labeled_term)
                                   else None)
            stats[f'suitable_at_{k}'] = (round(sum(x == '1' for x in labeled_suit)/k, 4)
                                         if len(first)==k and all(x in ('0','1') for x in labeled_suit)
                                         else None)
            stats[f'number_annotated_at_{k}'] = sum(x in ('0','1') for x in labeled_term)
        results[mode] = stats
    report = {'label_provenance':provenance,
              'notes':'No recall claims; incomplete top-k groups yield null metrics.',
              'review_rows':len(labels),
              'review_rows_with_termhood_label':sum(r[LABEL_COLUMNS[0]] in ('0','1') for r in labels),
              'results':results}
    _atomic_json(Path(output), report)
    return report

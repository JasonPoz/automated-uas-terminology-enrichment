"""Export term candidates for review; no DB writes and no false accuracy claims."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .dictionary_match import match_term

COLUMNS = [
    'rank', 'term', 'language', 'n_words', 'ranking_mode', 'tfidf',
    'document_frequency', 'contexts_found', 'context_check', 'valid_ratio',
    'dictionary_status', 'matched_term', 'matched_id', 'example_context',
    'source_title', 'source_url', 'expert_is_term_1_or_0',
    'expert_approved_1_or_0', 'expert_comment',
]


def enrich_matches(candidates: list[dict], translations: list[dict]) -> list[dict]:
    for idx, item in enumerate(candidates, 1):
        item['rank'] = idx
        for key, value in match_term(item['term'], translations,
                                     language=item.get('language', 'en')).items():
            item['dictionary_status' if key == 'status' else key] = value
    return candidates


def _safe_csv(value) -> str:
    text = '' if value is None else str(value)
    if text and text.lstrip().startswith(('=', '+', '-', '@')):
        text = "'" + text
    return text


def export_results(candidates: list[dict], outdir: Path, metadata: dict) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'candidates_all.json').write_text(
        json.dumps({'metadata': metadata, 'candidates': candidates},
                   ensure_ascii=False, indent=2), encoding='utf-8')

    def write_csv(path: Path, records: list[dict]) -> None:
        with path.open('w', encoding='utf-8-sig', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS, delimiter=';')
            writer.writeheader()
            for item in records:
                ctx = (item.get('contexts') or [{}])[0]
                data = dict(item)
                data.update(example_context=ctx.get('sentence', ''),
                            source_title=ctx.get('source_title', ''),
                            source_url=ctx.get('source_url', ''),
                            expert_is_term_1_or_0='', expert_approved_1_or_0='',
                            expert_comment='')
                writer.writerow({field: _safe_csv(data.get(field)) for field in COLUMNS})

    write_csv(outdir / 'candidates_all.csv', candidates)
    selected = [c for c in candidates if c['context_check'] != 'failed'
                and c['dictionary_status'] not in {'exists', 'known_variant', 'invalid'}]
    write_csv(outdir / 'candidates_for_review.csv', selected)
    report = {
        'documents': metadata.get('documents', 0),
        'ranking_mode': metadata.get('ranking_mode', 'baseline'),
        'extracted_candidates': len(candidates),
        'single_word_candidates': sum(len(c['term'].split()) == 1 for c in candidates),
        'multiword_candidates': sum(len(c['term'].split()) > 1 for c in candidates),
        'proposed_for_review': len(selected),
        'already_in_dictionary': sum(c['dictionary_status'] in {'exists', 'known_variant'} for c in candidates),
        'known_variants': sum(c['dictionary_status'] == 'known_variant' for c in candidates),
        'possible_duplicates': sum(c['dictionary_status'] == 'possible_duplicate' for c in selected),
        'spacy_model': metadata.get('spacy_model'),
        'note': 'Candidates are unvalidated suggestions, NOT verified new terminology.',
    }
    (outdir / 'report.json').write_text(json.dumps(report, ensure_ascii=False,
                                                    indent=2), encoding='utf-8')
    return report

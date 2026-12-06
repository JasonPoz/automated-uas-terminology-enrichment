"""Read-only dictionary reconciliation; never equate a fuzzy match with identity."""
from __future__ import annotations

from difflib import SequenceMatcher
import json
import re
import unicodedata
from pathlib import Path


def normalize_term(text: str) -> str:
    value = unicodedata.normalize('NFKC', text or '').casefold().replace('ё', 'е')
    value = re.sub(r'[-‐‑–—]+', '-', value)
    return re.sub(r'\s+', ' ', value).strip(' .,;:!\t\r\n')


def _singular_en(token: str) -> str:
    """Conservative rule for plurals; a heuristic, not a semantic synonym model."""
    invariant = {'news', 'series', 'species', 'analysis', 'status', 'physics',
                 'lens', 'gas', 'bus', 'alias', 'process', 'class', 'this', 'is'}
    if token in invariant or len(token) <= 3:
        return token
    if token.endswith('ies') and len(token) > 4:
        return token[:-3] + 'y'
    if token.endswith(('ches', 'shes', 'xes', 'zes')):
        return token[:-2]
    if token.endswith('s') and not token.endswith(('ss', 'us', 'is')):
        return token[:-1]
    return token


def normalize_variant(text: str, language: str) -> str:
    normalized = normalize_term(text)
    if language != 'en':
        return normalized
    return ' '.join(_singular_en(w) for w in normalized.split())


def load_translations(path: Path | None, language: str) -> list[dict]:
    if path is None:
        return []
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, list):
        raise ValueError('Expected a JSON array from Django dumpdata dictionary')
    translations = []
    for obj in data:
        if obj.get('model', '').lower() != 'dictionary.termtranslation':
            continue
        fields = obj.get('fields', {})
        if fields.get('language') != language:
            continue
        for name in ('name', 'abbreviation'):
            value = fields.get(name)
            if value and str(value).strip() not in {'-', '—'}:
                translations.append({'name': str(value),
                                     'normalized': normalize_term(str(value)),
                                     'term_id': fields.get('term'), 'field': name})
    return translations


def match_term(term: str, translations: list[dict], *, threshold: float = 0.88,
               language: str = 'en') -> dict:
    normalized = normalize_term(term)
    if not normalized:
        return {'status': 'invalid', 'matched_term': '', 'matched_id': ''}
    for t in translations:
        if normalized == t['normalized']:
            return {'status': 'exists', 'matched_term': t['name'], 'matched_id': t['term_id']}
    if language == 'en':
        folded = normalize_variant(term, language)
        for t in translations:
            if folded == normalize_variant(t['name'], language):
                return {'status': 'known_variant', 'matched_term': t['name'],
                        'matched_id': t['term_id']}
    best, highest = None, 0.0
    for t in translations:
        if not t['normalized']:
            continue
        score = SequenceMatcher(None, normalized, t['normalized']).ratio()
        if score > highest:
            best, highest = t, score
    if best and highest >= threshold:
        return {'status': 'possible_duplicate', 'matched_term': best['name'],
                'matched_id': best['term_id'], 'similarity': round(highest, 4)}
    return {'status': 'new_candidate', 'matched_term': '', 'matched_id': ''}

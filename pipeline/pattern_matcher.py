"""Experimental POS-pattern term extraction inspired by spaCy Matcher/SpanRuler.

This is a third, independent candidate generator. It does NOT establish that
an expression is a domain term and does not change the existing TF-IDF modes.
Use reviewer feedback to design patterns, but evaluate on unseen publications.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import log
import re

from .dictionary_match import normalize_term
from .extract import load_spacy_model

# Rule names deliberately appear in JSON, to explain which pattern fired.
# Patterns are language-specific: the lecture's Russian patterns MUST NOT be
# blindly applied to English articles.
PATTERNS = {
    'en': {
        'ADJ_NOUN': [[{'POS': 'ADJ'}, {'POS': 'NOUN'}]],
        'ADJ_ADJ_NOUN': [[{'POS': 'ADJ'}, {'POS': 'ADJ'}, {'POS': 'NOUN'}]],
        'ADJ_NOUN_NOUN': [[{'POS': 'ADJ'}, {'POS': 'NOUN'}, {'POS': 'NOUN'}]],
        'ADJ_ADJ_NOUN_NOUN': [[{'POS': 'ADJ'}, {'POS': 'ADJ'}, {'POS': 'NOUN'}, {'POS': 'NOUN'}]],
        'NOUN_NOUN': [[{'POS': 'NOUN'}, {'POS': 'NOUN'}]],
        'NOUN_NOUN_NOUN': [[{'POS': 'NOUN'}, {'POS': 'NOUN'}, {'POS': 'NOUN'}]],
        'NOUN_ADP_NOUN': [[{'POS': 'NOUN'}, {'POS': 'ADP'}, {'POS': 'NOUN'}]],
        'NOUN_ADP_ADJ_NOUN': [[{'POS': 'NOUN'}, {'POS': 'ADP'}, {'POS': 'ADJ'}, {'POS': 'NOUN'}]],
        'PROPN_NOUN': [[{'POS': 'PROPN'}, {'POS': 'NOUN'}]],
        'PROPN_PROPN_NOUN': [[{'POS': 'PROPN'}, {'POS': 'PROPN'}, {'POS': 'NOUN'}]],
    },
    'ru': {
        'ADJ_NOUN': [[{'POS': 'ADJ'}, {'POS': 'NOUN'}]],
        'ADJ_ADJ_NOUN': [[{'POS': 'ADJ'}, {'POS': 'ADJ'}, {'POS': 'NOUN'}]],
        'NOUN_GEN': [[{'POS': 'NOUN'}, {'POS': 'NOUN', 'MORPH': {'IS_SUPERSET': ['Case=Gen']}}]],
        'NOUN_GEN_ADJ_NOUN': [[
            {'POS': 'NOUN'}, {'POS': 'NOUN', 'MORPH': {'IS_SUPERSET': ['Case=Gen']}},
            {'POS': 'ADJ'}, {'POS': 'NOUN'},
        ]],
        'ADJ_NOUN_GEN': [[{'POS': 'ADJ'}, {'POS': 'NOUN'},
                          {'POS': 'NOUN', 'MORPH': {'IS_SUPERSET': ['Case=Gen']}}]],
    },
}

# Scientific-paper boilerplate. This is NOT a domain term dictionary.
# The words were suggested by the expert feedback and should be validated
# against a held-out corpus before reporting improvements.
COMMON_FIRST_EN = {
    'proposed', 'existing', 'numerical', 'theoretical', 'experimental',
    'extensive', 'various', 'different', 'recent', 'previous',
    'several', 'novel', 'current', 'general',
}
COMMON_PHRASES_EN = {
    'large language', 'multimodal large language', 'proposed approach',
    'proposed scheme', 'existing methods', 'numerical results',
    'extensive experiments', 'theoretical analysis', 'proposed algorithm',
    'ablation studies',
}


def build_matcher(vocab, language: str):
    from spacy.matcher import Matcher
    if language not in PATTERNS:
        raise ValueError(f'Unsupported language: {language}')
    matcher = Matcher(vocab)
    for label, alternatives in PATTERNS[language].items():
        matcher.add(label, alternatives)
    return matcher


def _lemma_key(span) -> str:
    words = []
    for token in span:
        lemma = token.lemma_ if token.lemma_ and token.lemma_ != '-PRON-' else token.text
        words.append(lemma.lower())
    return normalize_term(' '.join(words))


def _is_meaningful(span, language: str, max_words: int) -> bool:
    if len(span) < 2 or len(span) > max_words:
        return False
    if span[-1].pos_ not in {'NOUN', 'PROPN'}:
        return False
    if any(t.is_punct or t.is_space or t.text == '\n' for t in span):
        return False
    if not any(t.is_alpha for t in span):
        return False
    surface = normalize_term(span.text)
    if language == 'en':
        if surface in COMMON_PHRASES_EN or span[0].lemma_.lower() in COMMON_FIRST_EN:
            return False
        # ``large language`` is an incomplete subphrase of ``large language model``.
        # If the last noun is syntactically a modifier of another adjacent noun,
        # do not treat it as an independent term.
        last = span[-1]
        if (last.dep_ == 'compound' and last.head.i == span.end and
                last.head.pos_ in {'NOUN', 'PROPN'}):
            return False
    return True


def find_term_spans(doc, matcher, *, language: str, max_words: int = 5):
    """Return maximal non-overlapping-by-containment matches per occurrence.

    If a short phrase occurs independently in another sentence, it can still
    be collected at that location. We discard it only where it is nested.
    """
    hits = {}
    for match_id, start, end in matcher(doc):
        span = doc[start:end]
        if not _is_meaningful(span, language, max_words):
            continue
        key = (start, end)
        hits.setdefault(key, set()).add(doc.vocab.strings[match_id])
    keep = []
    for (start, end), labels in hits.items():
        if any(s <= start and end <= e and (e - s) > (end - start)
               for s, e in hits):
            continue
        keep.append((doc[start:end], labels))
    return sorted(keep, key=lambda x: (x[0].start, -len(x[0])))


def extract_with_matcher(documents: list[dict], *, language: str = 'en',
                         min_df: int = 2, top_k: int = 300,
                         max_words: int = 5, max_contexts: int = 5,
                         nlp=None) -> tuple[list[dict], str]:
    """Extract POS-pattern candidates and rank using mean TF-IDF over matches.

    TF-IDF here is computed on detected pattern occurrences, so its score is
    NOT directly comparable with the whole-corpus baseline TF-IDF scores.
    """
    if not documents:
        raise ValueError('No documents for selected language')
    if not (1 <= min_df <= len(documents) and top_k >= 1 and 2 <= max_words <= 6):
        raise ValueError('Invalid extraction parameters')
    if nlp is None:
        nlp, model_name = load_spacy_model(language)
    else:
        model_name = 'provided_nlp_pipeline'
    if not nlp.has_pipe('parser') and not nlp.has_pipe('senter') and not nlp.has_pipe('sentencizer'):
        nlp.add_pipe('sentencizer')
    matcher = build_matcher(nlp.vocab, language)
    accum: dict[str, dict] = {}
    per_doc_counts: list[Counter] = []

    for document, source in nlp.pipe(((d['text'], d) for d in documents),
                                     as_tuples=True, batch_size=16):
        counts = Counter()
        for span, labels in find_term_spans(document, matcher, language=language,
                                             max_words=max_words):
            key = _lemma_key(span)
            if not key:
                continue
            counts[key] += 1
            item = accum.setdefault(key, {
                'surfaces': Counter(), 'contexts': [], 'seen_contexts': set(),
                'patterns': set(), 'n_docs': 0,
            })
            item['surfaces'][span.text.lower()] += 1
            item['patterns'].update(labels)
            sentence = span.sent.text.strip()
            context_key = (source.get('source_id') or source.get('source_url') or '',
                           re.sub(r'\s+', ' ', sentence).casefold())
            if (context_key not in item['seen_contexts'] and
                    len(item['contexts']) < max_contexts):
                item['seen_contexts'].add(context_key)
                item['contexts'].append({
                    'sentence': sentence,
                    'source_url': source.get('source_url', ''),
                    'source_title': source.get('title', ''),
                    'source_id': source.get('source_id', ''),
                    'valid_pos': True,
                })
        per_doc_counts.append(counts)

    n_docs = len(documents)
    dfs = Counter(k for count in per_doc_counts for k in count)
    # Standard smoothed TF-IDF over the *pattern matches* with L2 normalization.
    eligible = {term for term, df in dfs.items() if df >= min_df}
    if not eligible:
        return [], model_name
    # Calculating sparse vector scores directly avoids re-running spaCy.
    from sklearn.feature_extraction.text import TfidfTransformer
    from scipy.sparse import csr_matrix
    vocabulary = sorted(eligible)
    term_index = {name: i for i, name in enumerate(vocabulary)}
    rows, cols, values = [], [], []
    for d, counts in enumerate(per_doc_counts):
        for key, cnt in counts.items():
            if key in term_index:
                rows.append(d)
                cols.append(term_index[key])
                values.append(cnt)
    matrix = csr_matrix((values, (rows, cols)), shape=(n_docs, len(vocabulary)), dtype=float)
    tfidf = TfidfTransformer().fit_transform(matrix)
    scores = tfidf.mean(axis=0).A1
    ranked = []
    for term, idx in term_index.items():
        info = accum[term]
        # Prefer an attested singular surface when its lemma matches the key;
        # do not invent display expressions that never appeared in a source.
        surfaces = info['surfaces']
        display = sorted(surfaces, key=lambda t: (-surfaces[t], t != term, len(t), t))[0]
        contexts = info['contexts']
        ranked.append({
            'term': display,
            'canonical_lemma': term,
            'tfidf': float(scores[idx]),
            'document_frequency': int(dfs[term]),
            'language': language,
            'n_words': len(display.split()),
            'ranking_mode': 'matcher',
            'patterns': sorted(info['patterns']),
            'contexts_found': len(contexts),
            'valid_contexts': len(contexts),
            'valid_ratio': 1.0 if contexts else 0.0,
            'contexts': contexts,
            'context_check': 'passed' if contexts else 'unverified',
        })
    ranked.sort(key=lambda c: (-c['tfidf'], -c['document_frequency'], c['term']))
    return ranked[:top_k], model_name

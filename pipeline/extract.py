"""Term extraction from research abstracts.

Two reproducible modes:
- baseline: original mean TF-IDF ranking of word n-grams;
- balanced: punctuation-aware n-grams, multiword preference, and a very
  conservative single-word screening (domain vocabulary/acronyms only).

All outputs are UNVERIFIED candidate terms until a subject expert labels them.
"""
from __future__ import annotations

from collections import defaultdict
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

TOKEN_PATTERN = r'(?u)\b[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё-]*\b'
WORD_RE = re.compile(TOKEN_PATTERN, re.UNICODE)
BOUNDARY_RE = re.compile(r'[()\[\]{};:,.!?\n\r]+')
RUSSIAN_STOPWORDS = {
    'а', 'без', 'был', 'была', 'были', 'в', 'во', 'все', 'для', 'до', 'его',
    'ее', 'её', 'же', 'за', 'из', 'или', 'их', 'к', 'как', 'ко', 'на', 'над',
    'не', 'ни', 'но', 'об', 'от', 'по', 'под', 'при', 'с', 'со', 'так', 'то',
    'у', 'что', 'это', 'этот', 'эти', 'является', 'также', 'быть', 'которые',
    'который', 'которых', 'между', 'через', 'того', 'той',
}
# This is deliberately narrow. Its job is to prevent the generic one-word
# academic terms dominating the shortlist, not to define true terminology.
ENGLISH_DOMAIN_SINGLETONS = {
    'uav', 'uas', 'rpas', 'vtol', 'bvlos', 'vlos', 'slam', 'imu', 'gps',
    'gnss', 'lidar', 'radar', 'vio', 'drone', 'drones', 'quadrotor',
    'quadcopter', 'multirotor', 'multicopter', 'geofencing', 'geofence',
    'telemetry', 'photogrammetry', 'autopilot', 'propeller', 'rotor',
    'airframe', 'payload', 'gimbal', 'waypoint', 'odometry',
}
RUSSIAN_DOMAIN_SINGLETONS = {
    'бас', 'бпла', 'бвс', 'дрон', 'дроны', 'квадрокоптер', 'мультикоптер',
    'телеметрия', 'аэрофотосъемка', 'аэрофотосъёмка', 'автопилот',
    'лидар', 'геозона', 'геозонирование', 'навигация',
}


def candidate_allowed(term: str, language: str, *, ngram_max: int = 3) -> bool:
    parts = term.lower().split()
    if not 1 <= len(parts) <= ngram_max:
        return False
    if not all(re.fullmatch(r'[a-zа-яё]+(?:-[a-zа-яё]+)*', w) for w in parts):
        return False
    sw = ENGLISH_STOP_WORDS if language == 'en' else RUSSIAN_STOPWORDS
    if len(parts) == 1:
        return parts[0] not in sw and len(parts[0]) >= 3
    # A multiword term can contain prepositions internally ("line of sight").
    return parts[0] not in sw and parts[-1] not in sw


def _punctuation_aware_analyzer(ngram_max: int):
    """Do not produce phrases spanning commas, sentences or (UAV) brackets."""
    def analyze(text: str):
        for fragment in BOUNDARY_RE.split(text.lower()):
            tokens = WORD_RE.findall(fragment)
            for n in range(1, ngram_max + 1):
                for start in range(len(tokens) - n + 1):
                    phrase = ' '.join(tokens[start:start + n])
                    if candidate_allowed(phrase, 'en' if not re.search(r'[а-яё]', phrase) else 'ru', ngram_max=ngram_max):
                        yield phrase
    return analyze


def _acronyms_from_corpus(documents: list[dict]) -> set[str]:
    acronyms = set()
    for item in documents:
        # Most acronyms are uppercase, but exclude a few generic section markers.
        for a in re.findall(r'(?<![\w])(?:[A-Z]{2,10}|[A-Z]{2,7}\d{1,3})(?![\w])', item['text']):
            if a not in {'PDF', 'FIG', 'API', 'URL', 'CSV', 'JSON', 'IEEE'}:
                acronyms.add(a.lower())
    return acronyms


def rank_tfidf(documents: list[dict], *, language: str = 'en',
               min_df: int = 2, top_k: int = 300, ngram_max: int = 3,
               ranking: str = 'balanced') -> list[dict]:
    if not documents:
        raise ValueError('No documents for selected language. Collect or import a corpus.')
    if not 1 <= min_df <= len(documents) or top_k < 1 or ngram_max not in (1, 2, 3, 4):
        raise ValueError('Invalid extraction parameters')
    if ranking not in {'baseline', 'balanced'}:
        raise ValueError('ranking must be baseline or balanced')
    if ranking == 'baseline':
        vectorizer = TfidfVectorizer(ngram_range=(1, ngram_max), min_df=min_df,
                                     lowercase=True, token_pattern=TOKEN_PATTERN)
    else:
        vectorizer = TfidfVectorizer(min_df=min_df,
                                     analyzer=_punctuation_aware_analyzer(ngram_max))
    matrix = vectorizer.fit_transform([item['text'] for item in documents])
    scores = matrix.mean(axis=0).A1
    dfs = (matrix > 0).sum(axis=0).A1
    words = vectorizer.get_feature_names_out()
    ranked = []
    acronyms = _acronyms_from_corpus(documents) if ranking == 'balanced' else set()
    domain = ENGLISH_DOMAIN_SINGLETONS if language == 'en' else RUSSIAN_DOMAIN_SINGLETONS
    for idx in scores.argsort()[::-1]:
        term = str(words[idx])
        if not candidate_allowed(term, language, ngram_max=ngram_max):
            continue
        if ranking == 'balanced' and len(term.split()) == 1:
            if term not in domain and term not in acronyms:
                continue
        ranked.append({
            'term': term, 'tfidf': float(scores[idx]),
            'document_frequency': int(dfs[idx]), 'language': language,
            'n_words': len(term.split()), 'ranking_mode': ranking,
        })
    if ranking == 'balanced':
        # Select compound terms first, keeping some slots for important
        # single-word field terms and acronyms.
        multi = [c for c in ranked if c['n_words'] > 1]
        singles = [c for c in ranked if c['n_words'] == 1]
        reserved_singles = max(1, top_k // 5) if ngram_max > 1 else top_k
        selected = multi[:max(0, top_k - reserved_singles)] + singles[:reserved_singles]
        if len(selected) < top_k:
            used = {r['term'] for r in selected}
            selected.extend(r for r in ranked if r['term'] not in used)
        # Preserve mean TF-IDF order within groups, but rank multiwords ahead
        # of singles to make scientific review more focused.
        selected.sort(key=lambda c: (c['n_words'] == 1, -c['tfidf'], c['term']))
        return selected[:top_k]
    return ranked[:top_k]


def load_spacy_model(language: str):
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError('spaCy not installed. Install spacy and a language model.') from exc
    names = {'en': ('en_core_web_sm', 'en_core_web_md'),
             'ru': ('ru_core_news_sm', 'ru_core_news_md')}
    if language not in names:
        raise ValueError(f'spaCy POS validation is unsupported for {language}')
    for name in names[language]:
        try:
            nlp = spacy.load(name, disable=['ner'])
            if not nlp.has_pipe('parser') and not nlp.has_pipe('senter'):
                nlp.add_pipe('sentencizer')
            return nlp, name
        except OSError:
            continue
    raise RuntimeError(f'No spaCy model for {language}. Install {names[language][0]}, '
                       'or set --pos-mode off (unverified candidates).')


def _valid_span(span, language: str) -> bool:
    tokens = [t for t in span if not t.is_punct and not t.is_space]
    if not tokens:
        return False
    if len(tokens) == 1:
        return tokens[0].pos_ in {'NOUN', 'PROPN'} or (tokens[0].text.isupper() and len(tokens[0].text) >= 2)
    if not any(t.pos_ in {'NOUN', 'PROPN'} for t in tokens):
        return False
    if language == 'en' and tokens[-1].pos_ not in {'NOUN', 'PROPN'}:
        return False
    return all(t.pos_ in {'NOUN', 'PROPN', 'ADJ', 'VERB', 'ADP', 'NUM'} for t in tokens)


def _sentences_fallback(text: str) -> list[str]:
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]


def attach_contexts(candidates: list[dict], documents: list[dict], *, language: str,
                    pos_mode: str = 'auto', max_contexts: int = 5,
                    min_valid_ratio: float = 0.6) -> tuple[list[dict], str]:
    if pos_mode not in {'auto', 'required', 'off'}:
        raise ValueError('pos_mode must be auto, required or off')
    for c in candidates:
        c.update(contexts_found=0, valid_contexts=None, valid_ratio=None,
                 contexts=[], context_check='unverified')
    if not candidates:
        return candidates, 'no_candidates'
    nlp = None
    model_name = 'regex_only'
    if pos_mode != 'off':
        try:
            nlp, model_name = load_spacy_model(language)
        except RuntimeError:
            if pos_mode == 'required':
                raise
    index = {c['term']: c for c in candidates}
    seen_by_term = defaultdict(set)
    if nlp is not None:
        from spacy.matcher import PhraseMatcher
        matcher = PhraseMatcher(nlp.vocab, attr='LOWER')
        matcher.add('TERMS', [nlp.make_doc(c['term']) for c in candidates])
        for doc, article in nlp.pipe(((item['text'], item) for item in documents),
                                     as_tuples=True, batch_size=16):
            for _, start, end in matcher(doc):
                span = doc[start:end]
                item = index.get(span.text.lower().strip())
                if not item or item['contexts_found'] >= max_contexts:
                    continue
                sentence = span.sent.text.strip()
                key = (article.get('source_id', ''), re.sub(r'\s+', ' ', sentence).casefold())
                if key in seen_by_term[item['term']]:
                    continue
                seen_by_term[item['term']].add(key)
                valid = _valid_span(span, language)
                item['contexts_found'] += 1
                item['valid_contexts'] = (item['valid_contexts'] or 0) + int(valid)
                item['contexts'].append({
                    'sentence': sentence, 'source_url': article.get('source_url', ''),
                    'source_title': article.get('title', ''),
                    'source_id': article.get('source_id', ''), 'valid_pos': valid,
                })
        for c in candidates:
            found = c['contexts_found']
            c['valid_contexts'] = c['valid_contexts'] or 0
            c['valid_ratio'] = c['valid_contexts'] / found if found else 0.0
            c['context_check'] = ('passed' if found and c['valid_ratio'] >= min_valid_ratio
                                  else 'failed')
    else:
        compiled = {term: re.compile(r'(?<!\w)' + re.escape(term) + r'(?!\w)', re.I)
                    for term in index}
        for article in documents:
            for sentence in _sentences_fallback(article['text']):
                for term, pattern in compiled.items():
                    c = index[term]
                    if c['contexts_found'] >= max_contexts or not pattern.search(sentence):
                        continue
                    key = (article.get('source_id', ''), re.sub(r'\s+', ' ', sentence).casefold())
                    if key in seen_by_term[term]:
                        continue
                    seen_by_term[term].add(key)
                    c['contexts_found'] += 1
                    c['contexts'].append({
                        'sentence': sentence, 'source_url': article.get('source_url', ''),
                        'source_title': article.get('title', ''),
                        'source_id': article.get('source_id', ''), 'valid_pos': None,
                    })
    return candidates, model_name

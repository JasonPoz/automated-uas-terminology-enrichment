"""DroneDic v0.4: auditable, read-only fusion of TF-IDF and spaCy Matcher.

The `score` is a heuristic ranking score, NOT a calibrated probability or
expert validation.  Do not auto-import its decisions into a production DB.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from math import log1p
from pathlib import Path
import re

from .dictionary_match import normalize_term, normalize_variant

# Rules derived from error analysis of a DEVELOPMENT set annotated by the
# supervisor. Do not evaluate them as an independent test on the same set.
ACADEMIC_EXACT = {
    'proposed approach', 'proposed scheme', 'proposed algorithm', 'existing methods',
    'numerical results', 'extensive experiments', 'theoretical analysis',
    'main contribution', 'comparative analysis', 'empirical case study',
    'large range', 'stable convergence', 'simulation results',
    'evaluation on unseen stations', 'modest energy overhead',
    'multiple urban management tasks', 'free manner', 'clearest class',
    'guide for intelligent planning', 'operations in unstable environments',
    'safe languages', 'runtime strategies', 'large field',
    'mechanisms for resource', 'aware monitoring mechanisms',
    'nonconvex problem', 'convex problem', 'optimization problem',
    'simulation results', 'percentage points', 'case study', 'common sensor',
    'real uav', 'training seeds', 'large field',
}
ACADEMIC_HEADS = {
    'result', 'results', 'paper', 'contribution', 'approach', 'method',
    'methods', 'experiment', 'experiments', 'study', 'studies',
    'framework', 'performance', 'analysis', 'case study',
}
GENERIC_FIRST = {
    'proposed', 'existing', 'novel', 'various', 'different', 'recent',
    'numerical', 'theoretical', 'experimental', 'main', 'multiple',
    'comparative', 'extensive', 'large', 'new', 'practical',
}
# Incomplete portions commonly caused by n-gram/POS matching.
PARTIAL_PHRASES = {
    'large language', 'multimodal large language', 'deep deterministic policy',
    'noise ratio', 'tolerant control', 'set recognition', 'free framework',
    'aerial vehicle', 'aerial vehicles', 'control law',
}
# Domain salience: these are signals, not a closed list of terms.
DOMAIN_STEMS = {
    'uav', 'drone', 'aerial', 'unmanned', 'flight', 'rotor', 'quadrotor',
    'quadcopter', 'propeller', 'autopilot', 'payload', 'geofence',
    'trajectory', 'waypoint', 'navigation', 'odometry', 'inertial',
    'sensing', 'remote', 'hyperspectral', 'radar', 'lidar', 'gnss',
    'gps', 'camera', 'optical', 'tracking', 'obstacle', 'station',
    'airspace', 'aircraft', 'geospatial', 'telemetry', 'swarm',
    'control', 'localization', 'satellite', 'angular', 'gimbal',
    'beamforming', 'sensor', 'velocity', 'photogrammetr', 'onboard',
}
STRONG_DOMAIN_STEMS = {
    'uav', 'drone', 'aerial', 'unmanned', 'flight', 'rotor', 'quadrotor',
    'quadcopter', 'propeller', 'autopilot', 'payload', 'geofence',
    'gnss', 'gps', 'lidar', 'radar', 'waypoint', 'odometry',
    'hyperspectral', 'onboard', 'aircraft', 'swarm', 'gimbal',
}
RUSSIAN_DOMAIN_STEMS = {
    'бпла', 'бас', 'бвс', 'дрон', 'квадрокоптер', 'беспилот',
    'полет', 'полёт', 'навигац', 'траектор', 'ротор', 'винт',
    'управлен', 'геозон', 'сенсор', 'датчик', 'лидар', 'полезн',
}
CSV_DELIMITER = ';'


def canonical_key(term: str, language: str = 'en') -> str:
    """Normalize case, simple plural forms and dash variants for merging."""
    term = normalize_term(term).replace('‑', '-').replace('–', '-')
    term = re.sub(r'(?<=\w)-(?=\w)', ' ', term)
    term = normalize_variant(term, language)
    term = re.sub(r'\s+', ' ', term).strip()
    return term


def read_candidates_csv(path: Path, *, mode: str) -> list[dict]:
    """Read an existing prototype export (semicolon-separated UTF-8 CSV)."""
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter=CSV_DELIMITER)
        if not reader.fieldnames or 'term' not in reader.fieldnames:
            raise ValueError(f'No term column: {path}')
        data = []
        for row in reader:
            term = (row.get('term') or '').strip().lstrip("'")
            if not term:
                continue
            context = (row.get('example_context') or '').strip().lstrip("'")
            source_url = (row.get('source_url') or '').strip()
            contexts = ([{'sentence': context,
                          'source_url': source_url,
                          'source_title': row.get('source_title') or '',
                          'source_id': ''}]
                        if context else [])
            data.append({
                'term': term, 'language': row.get('language') or 'en',
                'ranking_mode': mode, 'tfidf': float(row.get('tfidf') or 0),
                'document_frequency': int(row.get('document_frequency') or 1),
                'contexts': contexts, 'context_check': row.get('context_check') or 'unverified',
                'dictionary_status': row.get('dictionary_status') or '',
                'matched_term': row.get('matched_term') or '',
                'matched_id': row.get('matched_id') or '',
                'rank': int(row.get('rank') or len(data) + 1),
            })
        return data


def _context_key(context: dict) -> tuple[str, str]:
    return ((context.get('source_id') or context.get('source_url') or ''),
            ' '.join((context.get('sentence') or '').casefold().split()))


def _flags(term: str, language: str, contexts: list[dict]) -> tuple[list[str], bool, bool]:
    key = canonical_key(term, language)
    reason = []
    hard_reject = False
    # Accept both the attested surface and a plural-normalized key.
    if key in {canonical_key(p, language) for p in ACADEMIC_EXACT}:
        reason.append('Общеакадемическая/нетерминологическая формулировка')
        hard_reject = True
    words = key.split()
    if words and words[0] in GENERIC_FIRST and not hard_reject:
        reason.append('Начинается с типичного общеакадемического определения')
    if words and words[-1] in ACADEMIC_HEADS and not hard_reject:
        reason.append('Общее наименование; требуется предметная конкретизация')
    if key in PARTIAL_PHRASES:
        reason.append('Возможно неполное словосочетание — сверить с контекстом')
    if len(words) == 1:
        reason.append('Одиночное слово — проверка отраслевой значимости')
    if language == 'en':
        stems = DOMAIN_STEMS
    else:
        stems = RUSSIAN_DOMAIN_STEMS
    domain_hit = any(w.startswith(stem) or stem in w for w in words for stem in stems)
    if not domain_hit:
        reason.append('Нет прямых признаков тематики БАС в самом выражении')
    # Detect fragments of hyphenated compounds in source context.
    if contexts and words:
        phrase = re.escape(term.casefold())
        for ctx in contexts[:3]:
            txt = (ctx.get('sentence') or '').casefold()
            for m in re.finditer(r'(?<!\w)' + phrase + r'(?!\w)', txt):
                if m.start() > 0 and txt[m.start() - 1] == '-':
                    prefix_match = re.search(r'([a-z]+)-$', txt[:m.start()])
                    prefix = prefix_match.group(1) if prefix_match else ''
                    # `single-rotor failure` still contains the meaningful
                    # broader technical concept `rotor failure`.
                    if prefix not in {'single','multi','dual','double','triple'}:
                        reason.append('Фрагмент составного слова после дефиса')
                    break
                if m.end() < len(txt) and txt[m.end():].lstrip().startswith('-'):
                    reason.append('Фрагмент составного слова перед дефисом')
                    break
            if 'Фрагмент составного слова после дефиса' in reason or 'Фрагмент составного слова перед дефисом' in reason:
                break
    return list(dict.fromkeys(reason)), hard_reject, domain_hit


def merge_candidates(balanced: list[dict], matcher: list[dict], *, language: str = 'en',
                     limit: int = 1000, min_score: float = 0.0) -> list[dict]:
    """Fuse candidates using reciprocal ranks + grammatical/domain signals.

    Balanced and Matcher TF-IDF scores are deliberately NOT averaged: their
    vectorization/statistics differ. Rank fusion is more defensible.
    """
    if limit < 1:
        raise ValueError('limit must be >= 1')
    data: dict[str, dict] = {}
    for mode, source in [('balanced', balanced), ('matcher', matcher)]:
        for rank, item in enumerate(source, 1):
            term = str(item.get('term') or '').strip()
            key = canonical_key(item.get('canonical_lemma') or term, language)
            if not key:
                continue
            if key not in data:
                data[key] = {
                    'canonical_key': key, 'term': term, 'language': language,
                    'source_methods': [], 'positions': {}, 'contexts': [],
                    'seen_contexts': set(), 'document_frequency': 0,
                    'dictionary_status': '', 'matched_term': '', 'matched_id': '',
                }
            r = data[key]
            if mode not in r['positions']:
                r['source_methods'].append(mode)
                r['positions'][mode] = int(item.get('rank') or rank)
            # Matcher lemmatizes terms and avoids many malformed n-gram displays.
            if mode == 'matcher':
                r['term'] = term
            r['document_frequency'] = max(r['document_frequency'],
                                          int(item.get('document_frequency') or 0))
            for c in item.get('contexts') or []:
                if len(r['contexts']) >= 5:
                    break
                id_key = _context_key(c)
                if id_key not in r['seen_contexts']:
                    r['seen_contexts'].add(id_key)
                    r['contexts'].append(c)
            if item.get('dictionary_status') in {'exists', 'known_variant', 'possible_duplicate'}:
                r['dictionary_status'] = item['dictionary_status']
                r['matched_term'] = item.get('matched_term') or ''
                r['matched_id'] = item.get('matched_id') or ''
    result = []
    for r in data.values():
        rrf = sum(1 / (30 + pos) for pos in r['positions'].values())
        rrf_scaled = min(1., rrf / (2 / 31))
        flags, reject, domain_hit = _flags(r['term'], language, r['contexts'])
        words = len(r['term'].split())
        score = (0.50 * rrf_scaled + (0.13 if words >= 2 else -0.07)
                 + (0.16 if domain_hit else -0.07)
                 + (0.14 if len(r['positions']) == 2 else 0)
                 + (0.06 if r['document_frequency'] > 1 else 0)
                 + (0.04 if r['contexts'] else -0.04))
        if any('неполное словосочетание' in f for f in flags):
            score -= 0.18
        if any('составного слова' in f for f in flags):
            score -= 0.25
        if any('общеакадемического' in f for f in flags):
            score -= 0.14
        if reject:
            score -= 0.50
        # Domain-specific expressions must not disappear solely because they
        # occur in one abstract and consequently have a low rank. This is a
        # shortlist floor, NOT a claim of correctness.
        strongly_domain = (language == 'en' and any(
            word.startswith(stem) for word in canonical_key(r['term'],language).split()
            for stem in STRONG_DOMAIN_STEMS))
        if (strongly_domain and words >= 2 and r['contexts'] and not reject
                and not any('неполное словосочетание' in f for f in flags)
                and not any('составного слова' in f for f in flags)):
            score = max(score, 0.36)
        score = round(max(0.0, min(1.0, score)), 6)
        if reject:
            tier = 'reject'
        elif score >= 0.52 and domain_hit:
            tier = 'priority'
        elif score >= 0.31:
            tier = 'review'
        else:
            tier = 'low_priority'
        r.update(hybrid_score=score, priority=tier,
                 flags=flags, domain_signal=domain_hit,
                 ranking_mode='hybrid', n_words=words,
                 context_check='unverified' if not r['contexts'] else 'attested',
                 contexts_found=len(r['contexts']),
                 source_count=len({(c.get('source_id') or c.get('source_url') or '') for c in r['contexts']}),
                 rank_balanced=r['positions'].get('balanced'),
                 rank_matcher=r['positions'].get('matcher'))
        del r['seen_contexts']
        if score >= min_score:
            result.append(r)
    priority_order = {'priority': 0, 'review': 1, 'low_priority': 2, 'reject': 3}
    result.sort(key=lambda c:(priority_order[c['priority']],-c['hybrid_score'],
                              -len(c['source_methods']),c['term']))
    for i, r in enumerate(result[:limit], 1):
        r['rank'] = i
    return result[:limit]


def export_hybrid(rows: list[dict], output: Path, *, corpus_documents: int | None = None,
                  input_paths: list[str] | None = None) -> dict:
    """Export all, shortlist and audit. Preserve source evidence and reasons."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    public_rows = []
    for r in rows:
        ctx = (r.get('contexts') or [{}])[0]
        public_rows.append({
            'rank': r.get('rank'), 'term': r.get('term'), 'canonical_key': r.get('canonical_key'),
            'priority': r.get('priority'), 'hybrid_score': r.get('hybrid_score'),
            'initial_priority': r.get('initial_priority', ''),
            'initial_hybrid_score': r.get('initial_hybrid_score', ''),
            'methods': '+'.join(r.get('source_methods', [])),
            'rank_balanced': r.get('rank_balanced'), 'rank_matcher': r.get('rank_matcher'),
            'document_frequency': r.get('document_frequency'),
            'dictionary_status': r.get('dictionary_status'),
            'matched_term': r.get('matched_term'), 'matched_id': r.get('matched_id'),
            'reasons': '; '.join(dict.fromkeys((r.get('flags') or []) + (r.get('quality_notes') or []))),
            'source_title': ctx.get('source_title', ''),
            'source_url': ctx.get('source_url', ''),
            'example_context': ctx.get('sentence', ''),
            'expert_is_term_1_or_0': '', 'expert_approved_1_or_0': '',
        })
    fields=list(public_rows[0]) if public_rows else [
        'rank','term','canonical_key','priority','hybrid_score','initial_priority','initial_hybrid_score','methods','rank_balanced',
        'rank_matcher','document_frequency','dictionary_status','matched_term','matched_id',
        'reasons','source_title','source_url','example_context',
        'expert_is_term_1_or_0','expert_approved_1_or_0']
    def safe_csv(x):
        s='' if x is None else str(x)
        return "'" + s if s and s.lstrip().startswith(('=', '+', '-', '@')) else s
    def write_csv(name: str, selected: list[dict]):
        with (output/name).open('w',newline='',encoding='utf-8-sig') as file:
            wr=csv.DictWriter(file,fieldnames=fields,delimiter=';')
            wr.writeheader()
            for rec in selected:
                wr.writerow({k:safe_csv(rec.get(k)) for k in fields})
    # Never submit known dictionary variants for new-entry generation.
    shortlist=[r for r in public_rows if r['priority'] in {'priority','review'}
               and r['dictionary_status'] not in {'exists','known_variant','invalid'}]
    write_csv('all_candidates.csv',public_rows)
    write_csv('shortlist.csv',shortlist)
    (output/'candidates_all.json').write_text(
        json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    report={
        'corpus_documents': corpus_documents,
        'total_candidates':len(rows),
        'priority':sum(r['priority']=='priority' for r in rows),
        'review':sum(r['priority']=='review' for r in rows),
        'low_priority':sum(r['priority']=='low_priority' for r in rows),
        'reject':sum(r['priority']=='reject' for r in rows),
        'shortlist':len(shortlist),
        'ready_for_llm':sum(bool(r.get('quality_pass')) for r in rows),
        'in_both_methods':sum(len(r['source_methods'])==2 for r in rows),
        'dictionary_existing_or_variant':sum(r['dictionary_status'] in {'exists','known_variant'} for r in rows),
        'input_paths':input_paths or [],
        'interpretation':'Heuristic priority score, NOT estimated precision. No expert or external validation.',
    }
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report

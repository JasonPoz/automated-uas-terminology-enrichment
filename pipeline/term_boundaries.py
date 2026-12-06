"""DroneDic v0.9: conservative, evidence-aware term-boundary audit.

This is a post-processing stage. It never creates a new candidate or adds a
term to Django. v0.8 experiment results remain frozen. Domain and syntax
heuristics only prioritize *review*, they do not prove termhood or precision.

The rules below were developed after inspecting v0.8 holdout mistakes; thus
v0.8 cannot be reused as an independent test of v0.9 improvements.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import re

# Small cross-domain phrase-framing vocabulary. This is intentionally NOT a
# blacklist of specific drone terms observed in the holdout experiment.
SCIENTIFIC_NARRATIVE_HEADS = {
    'simulation', 'simulations', 'experiment', 'experiments',
    'result', 'results', 'study', 'studies', 'paper', 'papers',
    'problem', 'problems', 'task', 'tasks', 'challenge', 'challenges',
    'number', 'numbers', 'percentage', 'percentages',
    'window', 'windows', 'example', 'examples', 'case', 'cases',
}
SCIENTIFIC_LINKERS = {'with', 'in', 'of', 'for', 'using', 'under', 'on', 'during', 'by'}
# Head nouns can be meaningful in a phrase but generally not distinctive
# enough to support automatic drafting on one appearance alone.
BROAD_MEDIA_HEADS = {
    'video', 'videos', 'image', 'images', 'picture', 'pictures',
    'alert', 'alerts', 'dataset', 'datasets', 'sample', 'samples',
    'report', 'reports', 'example', 'examples', 'study', 'studies',
    'case', 'cases', 'result', 'results',
}
# Left/right expansions often signal that the stored phrase is just a segment
# of a longer noun phrase. Soft evidence, never automatic term rejection.
RIGHT_HEAD_EXPANSIONS = {
    'cue', 'cues', 'problem', 'problems', 'framework', 'frameworks',
    'algorithm', 'algorithms', 'method', 'methods', 'model', 'models',
    'module', 'modules', 'system', 'systems', 'task', 'tasks',
    'setting', 'settings', 'process', 'processes', 'approach', 'approaches',
    'guarantee', 'guarantees', 'issue', 'issues', 'benchmark', 'benchmarks',
}
GENERIC_DESCRIPTORS = {
    'flexible', 'early', 'novel', 'proposed', 'existing', 'various',
    'different', 'numerous', 'new', 'several', 'effective', 'efficient',
    'interesting', 'complex', 'practical', 'general',
}
# Established noun compound structure with recognizable technical heads can
# remain valuable despite only a single article.
TECHNICAL_HEADS = {
    'navigation', 'trajectory', 'trajectories', 'planning', 'control',
    'detection', 'avoidance', 'localization', 'tracking', 'odometry',
    'payload', 'payloads', 'sensor', 'sensors', 'filter', 'filters',
    'kinematics', 'failure', 'failures', 'damage', 'spoofing',
    'communication', 'communications', 'beamforming', 'sensing',
    'autonomy', 'flight', 'flights', 'drone', 'drones', 'quadrotor',
    'quadrotors', 'station', 'stations',
}
FUNCTION_ENDINGS = {'of', 'for', 'on', 'in', 'at', 'from', 'by', 'with', 'and', 'or', 'to'}
# Only a few cases are confidently malformed even without part-of-speech tags.
PREDICATIVE_WORDS = {
    'enables', 'enable', 'allows', 'allow', 'shows', 'show', 'proposes',
    'propose', 'uses', 'use', 'detects', 'detect', 'sees', 'see', 'provides',
    'provide', 'improves', 'improve', 'performs', 'perform', 'measures',
    'measure', 'requires', 'require', 'is', 'are', 'was', 'were',
}
TOKEN_RE = re.compile(r"[a-z]+(?:-[a-z]+)*|\d+", re.IGNORECASE)


def _words(term: str) -> list[str]:
    return TOKEN_RE.findall(term.casefold())


def _context_sentences(row: dict) -> list[str]:
    contexts = row.get('contexts') or []
    return [str(c.get('sentence') or '') for c in contexts if c.get('sentence')]


def _mention_bounds(sentence: str, phrase: str):
    # Match the attested *surface* exactly, with clean alphabetic boundaries.
    if not phrase.strip():
        return
    pattern = re.compile(r'(?<![\w-])' + re.escape(phrase.strip()) + r'(?![\w-])', re.I)
    yield from pattern.finditer(sentence)


def context_boundary_evidence(row: dict) -> dict:
    """Explain observed phrase boundaries, not infer facts from absent mentions.

    Counts are over saved examples (max five), not full-corpus frequencies.
    Missing context and unobserved grammatical relationships are 'unknown'.
    """
    term = str(row.get('term') or '')
    examples = _context_sentences(row)
    mentions = 0
    right_extended = 0
    left_number_unit = 0
    standalone = 0
    for s in examples:
        for hit in _mention_bounds(s, term):
            mentions += 1
            before = s[:hit.start()]
            after = s[hit.end():]
            after_match = re.match(r'^\s+([A-Za-z]+)\b', after)
            before_match = re.search(r'\b(\d+(?:\.\d+)?)\s*([A-Za-z]{1,3})\s*$', before)
            expanded = bool(after_match and after_match.group(1).casefold() in RIGHT_HEAD_EXPANSIONS)
            quantity = bool(before_match)
            right_extended += int(expanded)
            left_number_unit += int(quantity)
            standalone += int(not expanded and not quantity)
    return {
        'saved_contexts': len(examples),
        'observed_mentions': mentions,
        'right_head_expansions': right_extended,
        'left_measure_expansions': left_number_unit,
        'unextended_mentions': standalone,
    }


def audit_term_boundaries(rows: list[dict], *, limit: int | None = None) -> list[dict]:
    """Post-process v0.5 hybrid rows without changing old results.

    - A hard syntax error may reject an expression.
    - Generic or expanded noun phrases are *downgraded*, never falsely
      declared non-terms on the basis of missing evidence.
    - `boundary_input_score` and original v0.5 tier make reruns idempotent.
    - This function requires neither spaCy nor the network; provenance and
      contexts are preserved.
    """
    output = deepcopy(rows)
    for r in output:
        r.setdefault('boundary_input_score', float(r.get('hybrid_score') or 0))
        r.setdefault('boundary_input_priority', r.get('priority') or 'review')
        r.setdefault('v05_quality_notes', list(r.get('quality_notes') or []))
        original_tier = r['boundary_input_priority']
        original_score = float(r['boundary_input_score'])
        term = str(r.get('term') or '').strip()
        words = _words(term)
        findings = []
        penalty = 0.0
        hard_syntax_error = False
        block_priority = False
        if not words:
            findings.append('Пустое или нечитаемое выражение')
            hard_syntax_error = True
        else:
            if len(words) >= 2 and (words[0] in FUNCTION_ENDINGS or words[-1] in FUNCTION_ENDINGS):
                findings.append('Служебное слово на краю фразы')
                hard_syntax_error = True
            if any(w in PREDICATIVE_WORDS for w in words):
                findings.append('Внутри выражения обнаружена личная форма глагола')
                hard_syntax_error = True
            if any(len(w) == 1 and w.isalpha() for w in words):
                findings.append('Одиночная буква — возможный обрывок сокращения')
                hard_syntax_error = True
            # A technical "line of sight" / "degree of freedom" is not
            # rejected: only discourse/scaffolding heads trigger this.
            if len(words) >= 3 and words[0] in SCIENTIFIC_NARRATIVE_HEADS and words[1] in SCIENTIFIC_LINKERS:
                findings.append('Повествовательная рамка исследования вместо самостоятельного термина')
                hard_syntax_error = True
            if len(words) >= 2 and words[0] in GENERIC_DESCRIPTORS:
                findings.append('Общее оценочное определение в начале словосочетания')
                penalty += 0.10
                block_priority = True
            if len(words) >= 2 and words[-1] in BROAD_MEDIA_HEADS:
                findings.append('Общее название материала/результата; нужна отдельная предметная проверка')
                penalty += 0.12
                block_priority = True
            if len(words) >= 3 and words[0] in SCIENTIFIC_NARRATIVE_HEADS:
                findings.append('Сочетание начинается с общеисследовательского существительного')
                penalty += 0.10
                block_priority = True
        evidence = context_boundary_evidence(r)
        if evidence['observed_mentions']:
            if evidence['right_head_expansions'] == evidence['observed_mentions']:
                findings.append('Во всех сохранённых примерах после выражения стоит другое главное существительное')
                penalty += 0.14
                block_priority = True
            if evidence['left_measure_expansions'] == evidence['observed_mentions']:
                findings.append('Во всех сохранённых примерах выражение примыкает к числовой единице измерения')
                penalty += 0.12
                block_priority = True
        elif evidence['saved_contexts']:
            # A valid lemmatized candidate may differ from the observed
            # surface. Do not penalize just because string matching fails.
            findings.append('Точное написание не найдено в сохранённых примерах: требуется сверить словоформу')
        # Avoid promoting a candidate merely because both extractors found it.
        # Rare technical heads remain eligible (e.g. "LiDAR sensor").
        independent_sources = int(r.get('document_frequency') or r.get('source_count') or 1)
        if (len(words) >= 2 and independent_sources <= 1 and
                words[-1] not in TECHNICAL_HEADS and
                not bool(r.get('dictionary_status') in {'exists','known_variant'}) and
                original_tier == 'priority'):
            findings.append('Единственное употребление и неспециализированное главное слово')
            penalty += 0.07
            block_priority = True
        updated_score = round(max(0.0, min(1.0, original_score - penalty)), 6)
        # This second gate deliberately cannot promote any v0.5 result; a
        # future experimental release may assess promotion separately.
        if original_tier == 'reject' or hard_syntax_error:
            tier = 'reject'
        elif original_tier == 'low_priority':
            tier = 'low_priority'
        elif original_tier == 'review':
            tier = 'review' if updated_score >= 0.29 else 'low_priority'
        elif block_priority or updated_score < 0.45:
            tier = 'review' if updated_score >= 0.29 else 'low_priority'
        else:
            tier = 'priority'
        existing = r.get('dictionary_status') in {'exists','known_variant','invalid'}
        r.update(
            hybrid_score=updated_score, priority=tier,
            quality_pass=(tier == 'priority' and not existing),
            quality_policy='v0.9_contextual_boundary_gate_not_expert_label',
            boundary_evidence=evidence,
            boundary_findings=findings,
            boundary_changed=(tier != original_tier),
            # The normal CSV exporter shows these alongside old reasons.
            quality_notes=list(dict.fromkeys(r['v05_quality_notes'] + findings)),
        )
    order = {'priority': 0, 'review': 1, 'low_priority': 2, 'reject': 3}
    output.sort(key=lambda r: (order.get(r.get('priority'), 4), -float(r.get('hybrid_score') or 0), r.get('term','')))
    if limit is not None:
        if limit < 1:
            raise ValueError('limit must be >= 1')
        output = output[:limit]
    for i, r in enumerate(output, 1):
        r['rank'] = i
    return output


def boundary_change_summary(rows: list[dict]) -> dict:
    transitions = Counter(f"{r.get('boundary_input_priority')}->{r.get('priority')}" for r in rows)
    return {
        'boundary_policy': 'v0.9_contextual_boundary_gate_not_expert_label',
        'tier_changes': sum(bool(r.get('boundary_changed')) for r in rows),
        'transitions': dict(sorted(transitions.items())),
        'high_priority_to_review_or_reject': sum(
            r.get('boundary_input_priority') == 'priority' and r.get('priority') != 'priority'
            for r in rows),
        'limitations': 'Tuned after v0.8 labels; re-evaluation on v0.8 is diagnostic, not independent evidence.',
    }


def make_fiveway_blind_review(benchmark_dir, refined_dir, output_dir, *, evaluation_k: int = 30) -> dict:
    """Prepare label-blind top-k union for four frozen methods plus v0.9.

    This is only for a *new* independent corpus. It creates no precision values
    until someone supplies labels, and refuses to overwrite an existing review.
    """
    from hashlib import sha256
    import json
    from pathlib import Path
    from .holdout_experiment import build_blind_review

    benchmark_dir, refined_dir, output_dir = map(Path, (benchmark_dir, refined_dir, output_dir))
    if evaluation_k < 1:
        raise ValueError('evaluation_k must be positive')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f'Cannot overwrite an existing blind review: {output_dir}')
    benchmark_report = json.loads((benchmark_dir / 'benchmark_report.json').read_text(encoding='utf-8-sig'))
    if benchmark_report.get('holdout_paper_count') != 50 or benchmark_report.get('overlap_development_ids') != 0:
        raise ValueError('A verified 50-article benchmark is required')
    refined_report = json.loads((refined_dir / 'report.json').read_text(encoding='utf-8-sig'))
    if refined_report.get('boundary_policy') != 'v0.9_contextual_boundary_gate_not_expert_label':
        raise ValueError('Pass a v0.9 refined report directory')
    # The input source must be the frozen hybrid result of this same benchmark.
    original_hybrid_path = (benchmark_dir / 'hybrid' / 'candidates_all.json').resolve()
    used_paths = [Path(p).resolve() for p in (refined_report.get('input_paths') or [])]
    if original_hybrid_path not in used_paths:
        raise ValueError('v0.9 result must derive from this benchmark hybrid candidates_all.json')
    methods = {}
    digests = {}
    for name in ('baseline', 'balanced', 'matcher', 'hybrid'):
        path = benchmark_dir / name / 'candidates_all.json'
        raw = path.read_bytes()
        payload = json.loads(raw.decode('utf-8-sig'))
        rows = payload['candidates'] if isinstance(payload, dict) else payload
        if len(rows) < evaluation_k:
            raise ValueError(f'{name} has fewer than evaluation_k candidates')
        methods[name] = rows
        digests[name] = sha256(raw).hexdigest()
    path = refined_dir / 'candidates_all.json'
    raw=path.read_bytes()
    methods['hybrid_v09'] = json.loads(raw.decode('utf-8-sig'))
    if len(methods['hybrid_v09']) < evaluation_k:
        raise ValueError('hybrid_v09 has fewer than evaluation_k candidates')
    digests['hybrid_v09'] = sha256(raw).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = build_blind_review(methods, output_dir, evaluation_k=evaluation_k)
    plan.update({
        'protocol_version': 'DroneDic-boundary-fiveway-v0.9',
        'corpus_fingerprint_sha256': benchmark_report['corpus_fingerprint_sha256'],
        'source_sha256': digests,
        'labels': 'EMPTY - require blind review before computing P@k',
        'notes': 'Do not interpret v0.8 preliminary author labels as independent v0.9 evaluation.',
    })
    (output_dir/'review_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2),encoding='utf-8')
    return plan

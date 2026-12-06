"""Conservative quality gate on top of hybrid candidates (DroneDic v0.5).

Heuristics are for prioritization, not expert validation or calibrated
probabilities. The broad term lists are **development rules**; evaluate on a
new held-out corpus before reporting precision. Never writes to Django.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import re

# Very small, general syntax sets: keep technical vocabulary open-ended.
FUNCTION_WORDS = {'a', 'an', 'the', 'of', 'to', 'from', 'by', 'in', 'on', 'at',
                  'for', 'with', 'without', 'than', 'while', 'that', 'if', 'or', 'and'}
PREDICATE_WORDS = {
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'has', 'have', 'had',
    'can', 'could', 'may', 'might', 'must', 'will', 'would', 'should',
    'proposes', 'presents', 'introduces', 'achieves', 'requires', 'provides',
    'depends', 'helps', 'enables', 'allows', 'shows', 'demonstrates', 'suggests',
    'serves', 'complicating', 'carrying', 'introducing', 'concludes', 'supports',
    'admit', 'adopts', 'streams', 'evaluated', 'treated', 'estimated', 'acquired',
}
UNFINISHED_ENDINGS = {
    'unmanned', 'aerial', 'large', 'small', 'remote', 'integrated',
    'additional', 'different', 'multiple', 'proposed', 'existing', 'novel',
    'various', 'efficient', 'unknown', 'high', 'low', 'poor', 'limited',
}
DISCOURSE_STARTS = {'paper', 'study', 'article', 'we', 'our', 'this', 'these', 'those',
                    'results', 'experiments', 'approach', 'methods', 'models',
                    'contribution'}
BAD_ENDINGS = {'results', 'result', 'contribution', 'contributions', 'experiments',
               'subproblem', 'subproblems', 'performance', 'approach',
               'approaches', 'paper', 'papers', 'study', 'studies', 'cases'}
BROAD_ENDINGS = {'information', 'background', 'algorithm', 'algorithms', 'model',
                 'models', 'data', 'method', 'methods', 'framework', 'frameworks',
                 'problem', 'problems', 'subproblem', 'subproblems', 'density',
                 'position', 'positions', 'network', 'networks', 'services'}
# Association with BAS, not a closed list of terms.
DIRECT_BAS_TOKENS = {
    'uav', 'uavs', 'uas', 'drone', 'drones', 'quadrotor', 'quadrotors',
    'quadcopter', 'quadcopters', 'rotor', 'rotors', 'propeller', 'propellers',
    'aircraft', 'unmanned', 'aerial', 'airborne', 'flight', 'flights',
    'autopilot', 'autopilots', 'payload', 'payloads', 'geofence', 'geofencing',
    'waypoint', 'waypoints', 'onboard', 'navigation',
}
PRECEDING_MODIFIERS = {'remote', 'integrated', 'unmanned', 'aerial', 'multimodal',
                       'hyperspectral', 'low-altitude', 'high-altitude', 'deep',
                       'autonomous', 'visual', 'spatial'}
SPECIALIZED_CUES = {
    'lidar', 'radar', 'odometry', 'hyperspectral', 'optical', 'sampling',
    'kalman', 'inertial', 'beamforming', 'trajectory', 'trajectories',
    'tracking', 'localization', 'sensing', 'telemetry', 'gps', 'gnss',
    'obstacle', 'slung', 'path', 'avoidance',
}


def tokens(value: str) -> list[str]:
    return re.findall(r"[a-zа-яё0-9]+(?:[-][a-zа-яё0-9]+)*", value.casefold())


def _nested_only(row: dict, longer: list[str]) -> bool:
    """True when every *observable* instance is part of a longer found term.

    This is only a SOFT penalty. Standalone occurrences or insufficient
    source contexts must not be interpreted as proof of incompleteness.
    """
    contexts = row.get('contexts') or []
    if not contexts or not longer:
        return False
    needle = re.escape(row.get('term','').casefold())
    if not needle.strip():
        return False
    mentions = 0
    for ctx in contexts:
        sentence = (ctx.get('sentence') or '').casefold()
        for hit in re.finditer(r'(?<!\w)' + needle + r'(?!\w)', sentence):
            mentions += 1
            before = sentence[:hit.start()]
            after = sentence[hit.end():]
            covered = False
            for longer_term in longer:
                for long_hit in re.finditer(r'(?<!\w)' + re.escape(longer_term) + r'(?!\w)', sentence):
                    if long_hit.start() <= hit.start() and long_hit.end() >= hit.end():
                        covered = True
                        break
                if covered:
                    break
            if not covered:
                return False
    return mentions > 0


def _only_preceded_by_modifier(row: dict) -> bool:
    contexts = row.get('contexts') or []
    term = re.escape((row.get('term') or '').casefold())
    if not contexts or not term:
        return False
    n = 0
    for ctx in contexts:
        sentence = (ctx.get('sentence') or '').casefold()
        for hit in re.finditer(r'(?<!\w)' + term + r'(?!\w)', sentence):
            n += 1
            previous = re.search(r'([a-z]+(?:-[a-z]+)?)\s+$', sentence[:hit.start()])
            if not previous or previous.group(1) not in PRECEDING_MODIFIERS:
                return False
    return n > 0


def refine_candidates(rows: list[dict], *, limit: int | None = None) -> list[dict]:
    """Re-rank existing v0.4 JSON, or newly merged v0.4 candidates.

    Includes explicit reasons and preserves initial tier/score; does not
    falsely label the output as expert-validated.
    """
    result = deepcopy(rows)
    terms = [r.get('term','').casefold() for r in result]
    by_first = defaultdict(list)
    for i, t in enumerate(terms):
        ts = tokens(t)
        if ts:
            for w in set(ts):
                by_first[w].append(i)
    for i, r in enumerate(result):
        term = r.get('term') or ''
        t = tokens(term)
        original = float(r.get('initial_hybrid_score', r.get('hybrid_score', 0)))
        r.setdefault('initial_hybrid_score', original)
        r.setdefault('initial_priority', r.get('priority', 'review'))
        reasons = []
        penalty = 0.0
        hard_reject = False
        if len(t) < 2:
            reasons.append('Нужно проверить отраслевую значимость одиночного слова')
            penalty += 0.17
        if t:
            if t[0] in FUNCTION_WORDS or t[-1] in FUNCTION_WORDS:
                reasons.append('Незаконченное выражение: служебное слово на краю')
                hard_reject = True
            if t[-1] in UNFINISHED_ENDINGS:
                reasons.append('Незаконченное словосочетание: заканчивается определением')
                hard_reject = True
            if any(w in PREDICATE_WORDS for w in t):
                reasons.append('Фрагмент предложения с глаголом вместо термина')
                hard_reject = True
            if t[0] in DISCOURSE_STARTS and t[-1] in BAD_ENDINGS:
                reasons.append('Общенаучное или повествовательное выражение')
                hard_reject = True
            if t[-1] in BAD_ENDINGS and not ({'uav','drone','aerial','flight','rotor'} & set(t)):
                reasons.append('Общенаучная формулировка без специального объекта')
                penalty += 0.24
            if t[-1] in BROAD_ENDINGS:
                reasons.append('Широкое понятие — нужна предметная конкретизация')
                penalty += 0.11
            if len(t) > 5:
                reasons.append('Слишком длинное сочетание для текущих шаблонов')
                penalty += 0.12
        if term.count('(') != term.count(')') or term.count(')') > term.count('('):
            reasons.append('Повреждённая пунктуация внутри выражения')
            hard_reject = True
        if any('общеакадемическая/нетерминологическая' in x.casefold() for x in r.get('flags', [])):
            hard_reject = True
            reasons.append('Отклонено предыдущим фильтром')
        if any('фрагмент составного слова' in x.casefold() for x in r.get('flags', [])):
            reasons.append('Нужно проверить границы составного слова')
            penalty += 0.19
        direct = bool(set(t) & DIRECT_BAS_TOKENS)
        specialized = bool(set(t) & SPECIALIZED_CUES)
        if not direct and not specialized:
            reasons.append('Нет отраслевого маркера в самом выражении')
            penalty += 0.13
        # When a term only occurs as the part of an *explicitly extracted*
        # longer expression, downgrade it. This is intentionally never a hard
        # rejection, as the shorter phrase may itself be valid terminology.
        if len(t) >= 2 and _only_preceded_by_modifier(r):
            reasons.append('В контексте выражение всегда имеет дополнительное определение слева')
            penalty += 0.16
        if 2 <= len(t) <= 4 and len(result) > 1:
            longer = []
            for j in by_first.get(t[0], []):
                if j == i:
                    continue
                extended = terms[j]
                if len(tokens(extended)) <= len(t):
                    continue
                if re.search(r'(?<!\w)' + re.escape(term.casefold()) + r'(?!\w)', extended):
                    longer.append(extended)
            if longer and _nested_only(r, longer[:40]):
                reasons.append('В примерах встречается внутри более полного термина')
                penalty += 0.16
        score = round(max(0.0, min(1.0, original - penalty)), 6)
        both = len(r.get('source_methods') or []) >= 2
        good_evidence = bool(r.get('contexts'))
        existing = r.get('dictionary_status') in {'exists','known_variant','invalid'}
        # Generic terms may be meaningful for future dictionary development,
        # but are not enough for high-priority unattended LLM drafting.
        if hard_reject:
            tier = 'reject'
        elif (score >= 0.45 and (direct or specialized) and good_evidence
              and (both or score >= 0.57)
              and not any('Широкое понятие' in q or 'внутри более полного' in q
                          or 'дополнительное определение' in q
                          for q in reasons)):
            tier = 'priority'
        elif score >= 0.29:
            tier = 'review'
        else:
            tier = 'low_priority'
        r.update(hybrid_score=score, priority=tier,
                 quality_notes=reasons, quality_pass=(tier == 'priority' and not existing),
                 quality_policy='v0.5_structural_and_domain_heuristics_not_expert_label')
    order = {'priority':0, 'review':1, 'low_priority':2, 'reject':3}
    result.sort(key=lambda c:(order[c['priority']],-c['hybrid_score'],c.get('term','')))
    if limit is not None:
        result=result[:limit]
    for i,r in enumerate(result,1):
        r['rank'] = i
    return result

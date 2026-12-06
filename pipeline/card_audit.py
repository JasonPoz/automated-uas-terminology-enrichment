"""Conservative, offline quality checks for GigaChat terminology drafts.

Checks structure, potential terminology issues and unsupported-looking claims.
This does NOT independently verify evidence, translations or factual accuracy.
Human review remains mandatory before importing into DroneDic.

The small terminology hint table is a *development aid*, not an authoritative
lexicon or a gold-standard label set. Expand it only with documented decisions.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re

AUDIT_VERSION = 'v0.7'
REQUIRED_STRINGS = ('term_en', 'translation_ru', 'definition_en',
                    'definition_ru', 'confidence_note')

# Review notes based on manual inspection of the DEVELOPMENT sample; these
# suggestions are not automatic replacements and are not expert gold labels.
TRANSLATION_HINTS = {
    'aerial sensing': ('сбор данных с воздуха', 'Возможен вариант «воздушное зондирование» по контексту.'),
    'target localization': ('определение местоположения цели', 'Допустим также вариант «локализация цели».'),
    'onboard vision': ('бортовое техническое зрение', 'Не сводить весь смысл только к видеосистеме.'),
    'flight maneuvers': ('полётные манёвры', 'Проверить терминологию принятого словаря.'),
    'slung payload': ('груз на внешней подвеске', 'Возможен вариант «подвесной груз».'),
    'path planning': ('планирование пути', 'В зависимости от задачи: «планирование маршрута».'),
}
SUSPECT_PHRASES = {
    'aerial sensing': ('аэросенсинг', 'Неочевидная калька/транслитерация.'),
    'target localization': ('локация цели', 'Лучше «определение местоположения цели».'),
    'flight maneuvers': ('полёты по маневрам', 'Неестественная формулировка для технического словаря.'),
    'onboard vision': ('бортовая видеосистема', 'Может чрезмерно сузить значение технического зрения.'),
}


def _flag(flags: list[str], notes: list[str], name: str, explanation: str) -> None:
    if name not in flags:
        flags.append(name)
        notes.append(explanation)


def audit_card(card: dict) -> dict:
    """Return reproducible checks for one response, preserving the original data.

    This is NOT a second LLM judging the first; evidence is explicitly marked
    unverified even if the source model declared evidence_supported=true.
    """
    draft = card.get('llm_draft')
    flags: list[str] = []
    notes: list[str] = []
    if not isinstance(draft, dict):
        return {'status': 'not_generated', 'flags': ['no_llm_draft'],
                'notes': ['В файле нет ответа модели.'],
                'evidence_status': 'not_assessed', 'review_required': True,
                'policy': AUDIT_VERSION}

    source_term = str(card.get('term') or '').strip()
    model_term = str(draft.get('term_en') or '').strip()
    if not source_term:
        _flag(flags, notes, 'source_term_missing', 'Отсутствует исходный термин.')
    elif model_term.casefold() != source_term.casefold():
        _flag(flags, notes, 'term_changed', 'Модель подменила исходный английский термин.')
    elif model_term != source_term:
        _flag(flags, notes, 'term_case_changed',
              'Регистр отличается от исходного; допустима нормализация, но нужно сохранить оригинал.')

    for field in REQUIRED_STRINGS:
        value = draft.get(field)
        if not isinstance(value, str) or not value.strip():
            _flag(flags, notes, field + '_missing', f'Отсутствует или пусто поле {field}.')

    translation = str(draft.get('translation_ru') or '').strip()
    term_key = source_term.casefold()
    if translation and not re.search('[А-Яа-яЁё]', translation):
        _flag(flags, notes, 'translation_not_cyrillic', 'Русский перевод не содержит кириллицы.')

    hint = TRANSLATION_HINTS.get(term_key)
    suggested = None
    if hint:
        suggested = {'translation_ru': hint[0], 'note': hint[1],
                     'origin': 'development_review_hint_not_approved_dictionary'}

    suspect = SUSPECT_PHRASES.get(term_key)
    if suspect and translation.casefold() == suspect[0]:
        _flag(flags, notes, 'suspect_translation', suspect[1])

    definition_ru = str(draft.get('definition_ru') or '').strip()
    definition_en = str(draft.get('definition_en') or '').strip()
    if re.search(r'\bпаттерн\w*\b', definition_ru, re.IGNORECASE):
        _flag(flags, notes, 'translation_style',
              'Для русского определения желательно заменить кальку «паттерн».')

    context_text = ' '.join(str(x.get('sentence') or '') for x in card.get('source_contexts', [])
                            if isinstance(x, dict)).casefold()
    # Warnings about substantive *extra* claims only; never assert that every
    # other fact in the definition has been verified.
    realtime = bool(re.search(r'\breal[ -]?time\b', definition_en, re.IGNORECASE)
                    or 'реальном времени' in definition_ru.casefold())
    if realtime and not ('real-time' in context_text or 'realtime' in context_text
                         or 'real time' in context_text):
        _flag(flags, notes, 'extra_realtime_claim',
              'В определении появилось «в реальном времени», чего нет в выбранных цитатах.')

    if term_key == 'obstacle avoidance' and re.search(r'\bability\b', definition_en, re.IGNORECASE):
        _flag(flags, notes, 'definition_is_ability_not_process',
              'Термин лучше определить как процесс/действия обхода препятствий, а не способность аппарата.')
    if term_key == 'hyperspectral images' and re.search(r'\bhundreds\b', definition_en, re.IGNORECASE):
        _flag(flags, notes, 'excessively_narrow_definition',
              '«Сотни диапазонов» не являются обязательным универсальным признаком определения.')
    if term_key == 'aerial imagery' and 'typically using drones' in definition_en.casefold():
        _flag(flags, notes, 'overly_uav_specific',
              'Аэроизображения могут быть получены и с иных воздушных платформ.')
    if term_key == 'path planning' and 'траектории' in translation.casefold():
        _flag(flags, notes, 'path_trajectory_terminology',
              'Path и trajectory в некоторых задачах различаются; проверить вариант «планирование пути».')

    evidence = draft.get('evidence_supported')
    if not isinstance(evidence, bool):
        _flag(flags, notes, 'invalid_evidence_flag',
              'Поле evidence_supported должно быть булевым.')
    if not card.get('source_contexts'):
        _flag(flags, notes, 'no_source_contexts', 'Отсутствуют исходные цитаты для сопоставления.')
    evidence_status = ('llm_claim_not_independently_verified' if evidence is True
                       else 'llm_does_not_confirm' if evidence is False
                       else 'invalid_llm_claim')

    critical = {'term_changed', 'source_term_missing', 'translation_ru_missing',
                'definition_en_missing', 'definition_ru_missing',
                'translation_not_cyrillic', 'suspect_translation',
                'invalid_evidence_flag'}
    significant = {'extra_realtime_claim', 'definition_is_ability_not_process',
                   'excessively_narrow_definition', 'overly_uav_specific',
                   'path_trajectory_terminology', 'no_source_contexts'}
    if critical.intersection(flags):
        status = 'needs_revision'
    elif significant.intersection(flags):
        status = 'review_specific_claims'
    else:
        status = 'review_before_import'

    result = {'status': status, 'flags': flags, 'notes': notes,
              'evidence_status': evidence_status, 'review_required': True,
              'policy': AUDIT_VERSION}
    if suggested:
        result['translation_hint'] = suggested
    return result


def audit_file(input_file: Path, output_file: Path) -> dict:
    """Audit existing outputs locally, without network, tokens or API calls."""
    source = Path(input_file)
    destination = Path(output_file)
    if source.resolve() == destination.resolve():
        raise ValueError('Output must differ from input to preserve original LLM responses')
    obj = json.loads(source.read_text(encoding='utf-8-sig'))
    if not isinstance(obj, dict) or not isinstance(obj.get('cards'), list):
        raise ValueError('Expected JSON with a cards list')
    result = deepcopy(obj)
    summary = Counter()
    for card in result['cards']:
        if not isinstance(card, dict):
            raise ValueError('Every card must be a JSON object')
        audit = audit_card(card)
        card['audit'] = audit
        summary[audit['status']] += 1
    result['audit_version'] = AUDIT_VERSION
    result['audit_summary'] = dict(sorted(summary.items()))
    result['audit_disclaimer'] = ('Rule-based checks and development hints only. '
                                  'Model assertions of evidence are NOT independently validated. '
                                  'No cards are approved for automatic import.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result

"""Collect arXiv abstracts using the Atom API with verified HTTPS.

For Windows installations, ``truststore`` uses the operating system's
trusted root certificates rather than disabling certificate verification.
No network requests are executed during import.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

try:
    import truststore
except ImportError:  # A standard, still-verified context remains available.
    truststore = None

from .corpus import clean_text, save_document

ATOM = '{http://www.w3.org/2005/Atom}'
DEFAULT_QUERY = '(all:"unmanned aerial vehicle" OR all:"unmanned aircraft system" OR all:"UAV navigation" OR all:"drone flight control")'
ARXIV_URL = 'https://export.arxiv.org/api/query'


def _verified_ssl_context() -> ssl.SSLContext:
    """Use the OS trust store when available; never disable TLS verification."""
    if truststore is not None:
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return ssl.create_default_context()


def parse_feed(xml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    records = []
    for entry in root.findall(f'{ATOM}entry'):
        def field(name: str) -> str:
            return (entry.findtext(f'{ATOM}{name}') or '').strip()
        source_url = field('id')
        abstract = clean_text(field('summary'))
        if not source_url or not abstract:
            continue
        records.append({
            'source': 'arxiv', 'source_id': source_url.rsplit('/', 1)[-1],
            'source_url': source_url, 'title': clean_text(field('title')),
            'published': field('published'), 'language': 'en', 'text': abstract,
        })
    return records


class ArxivRateLimitError(RuntimeError):
    """The arXiv API asked this client to slow down; not a corpus error."""


def _retry_after_seconds(headers) -> float | None:
    """Honor Retry-After as either delta-seconds or an HTTP date."""
    if not headers:
        return None
    value = headers.get('Retry-After')
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (ValueError, TypeError):
        pass
    try:
        moment = parsedate_to_datetime(value)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return max(0.0, (moment - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def _pause_for_rate_limit(attempt: int, attempts: int, sleeper, headers=None) -> None:
    """Conservative exponential-ish backoff, never bypass provider limits.

    Excessively long Retry-After requests are reported to the user rather than
    making the process sleep for an unbounded interval.
    """
    if attempt >= attempts - 1:
        raise ArxivRateLimitError(
            f'arXiv API продолжает возвращать HTTP 429 после {attempts} попыток. '
            'Это ограничение на стороне arXiv. Не запускайте команду многократно; '
            'повторите позже либо используйте другой разрешённый источник публикаций.'
        )
    recommended = _retry_after_seconds(headers)
    pause = max(float(60 * (2 ** attempt)), recommended or 0.0)
    if pause > 300:
        raise ArxivRateLimitError(
            f'arXiv запросил Retry-After примерно {round(pause)} секунд. '
            'Повторный запрос сейчас не отправлен. Вернитесь к сбору позже.'
        )
    print(f'arXiv ограничил запросы (HTTP 429). Следующая попытка после паузы '
          f'{round(pause)} с; попытка {attempt + 2}/{attempts}.', file=sys.stderr)
    sleeper(pause)


def fetch_page(query: str, start: int, count: int, *, timeout: int = 30,
               max_attempts: int = 3, sleeper=None) -> list[dict]:
    """Fetch one page with TLS verification and polite arXiv rate-limit handling.

    This function cannot defeat a provider-side ban; after bounded retries it
    fails with an actionable error. No SSL verification is disabled.
    """
    if max_attempts < 1:
        raise ValueError('max_attempts must be positive')
    if count < 1:
        raise ValueError('count must be positive')
    sleeper = sleeper or time.sleep
    url = ARXIV_URL + '?' + urllib.parse.urlencode({
        'search_query': query,
        'start': start,
        'max_results': count,
        'sortBy': 'submittedDate',
        'sortOrder': 'descending',
    })
    request = urllib.request.Request(
        url,
        headers={'User-Agent': 'DroneDic-Research/0.8 (academic terminology study)'},
    )
    context = _verified_ssl_context()
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
                content = response.read()
            # Some edge servers return HTTP 200 with a plain-text rate-limit error.
            if content.strip().lower().startswith((b'rate exceeded', b'too many requests')):
                _pause_for_rate_limit(attempt, max_attempts, sleeper)
                continue
            return parse_feed(content)
        except urllib.error.HTTPError as error:
            if error.code == 429:
                _pause_for_rate_limit(attempt, max_attempts, sleeper, error.headers)
                continue
            if error.code not in (500, 502, 503, 504):
                raise RuntimeError(f'arXiv API отклонил запрос (HTTP {error.code}).') from error
            if attempt == max_attempts - 1:
                raise RuntimeError(f'arXiv API недоступен (HTTP {error.code}) '
                                   f'после {max_attempts} попыток.') from error
            # Respect a Retry-After header for temporary upstream failures too.
            pause = max(4.0 * (attempt + 1), _retry_after_seconds(error.headers) or 0.0)
            if pause > 300:
                raise RuntimeError(f'arXiv временно недоступен; Retry-After={round(pause)} с. '
                                   'Попробуйте позже.') from error
            sleeper(pause)
        except (urllib.error.URLError, TimeoutError) as error:
            reason = getattr(error, 'reason', None)
            if isinstance(error, ssl.SSLCertVerificationError) or isinstance(reason, ssl.SSLCertVerificationError):
                raise RuntimeError(
                    'Не удалось проверить SSL-сертификат arXiv. '
                    'Установите или обновите системные доверенные сертификаты, '
                    'выполните "python -m pip install -U truststore" и повторите запуск. '
                    'Проверку SSL отключать нельзя.'
                ) from error
            if attempt == max_attempts - 1:
                raise RuntimeError(f'arXiv API: сетевая ошибка после '
                                   f'{max_attempts} попыток: {error}') from error
            sleeper(4.0 * (attempt + 1))
    raise ArxivRateLimitError('arXiv API недоступен из-за ограничения частоты запросов')


def collect_arxiv(corpus_dir: Path, *, query: str = DEFAULT_QUERY,
                  limit: int = 30, batch_size: int = 20,
                  interval_seconds: float = 3.2) -> tuple[int, int]:
    if limit < 1 or batch_size < 1:
        raise ValueError('limit and batch_size must be positive')
    if interval_seconds < 3.0:
        raise ValueError('Use >= 3 seconds between arXiv API calls')
    added = skipped = 0
    for start in range(0, limit, batch_size):
        if start:
            time.sleep(interval_seconds)
        page = fetch_page(query, start, min(batch_size, limit - start))
        if not page:
            break
        for doc in page:
            _, created = save_document(corpus_dir, doc)
            added += int(created)
            skipped += int(not created)
        if len(page) < min(batch_size, limit - start):
            break
    return added, skipped

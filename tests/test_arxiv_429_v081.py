"""Offline tests for rate limits. No real arXiv request is sent."""
from io import BytesIO
from email.message import Message
from urllib.error import HTTPError
from unittest.mock import patch

import pytest
from pipeline.arxiv import ArxivRateLimitError, fetch_page, _retry_after_seconds


SAMPLE = (b'<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
          b'<id>https://arxiv.org/abs/2611.12345v1</id>'
          b'<title>UAV navigation</title>'
          b'<summary>Autonomous UAV trajectory control.</summary>'
          b'</entry></feed>')


class FakeResponse:
    def __init__(self, content):
        self.content = content
    def __enter__(self):
        return self
    def __exit__(self, *_):
        return False
    def read(self):
        return self.content


def limited(headers=None):
    return HTTPError('https://export.arxiv.org/api/query', 429,
                     'Unknown Error', headers or {}, BytesIO(b'Rate exceeded.'))


def test_429_uses_retry_after_and_then_succeeds():
    requests = [limited({'Retry-After':'75'}), FakeResponse(SAMPLE)]
    calls=[]
    def fake_open(*args, **kwargs):
        item = requests.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    with patch('pipeline.arxiv.urllib.request.urlopen', side_effect=fake_open), \
         patch('pipeline.arxiv._verified_ssl_context', return_value=object()):
        rows = fetch_page('all:UAV',0,100,sleeper=calls.append)
    assert calls == [75.0]
    assert len(rows)==1 and rows[0]['source_id']=='2611.12345v1'


def test_429_without_retry_after_gives_polite_bounded_backoff():
    calls=[]
    with patch('pipeline.arxiv.urllib.request.urlopen', side_effect=limited()), \
         patch('pipeline.arxiv._verified_ssl_context', return_value=object()):
        with pytest.raises(ArxivRateLimitError, match='429'):
            fetch_page('all:UAV',0,120,sleeper=calls.append)
    assert calls==[60.0,120.0]


def test_429_retry_after_longer_than_budget_fails_without_new_request():
    calls=[]
    with patch('pipeline.arxiv.urllib.request.urlopen', side_effect=limited({'Retry-After':'600'})) as urlopen, \
         patch('pipeline.arxiv._verified_ssl_context', return_value=object()):
        with pytest.raises(ArxivRateLimitError, match='Retry-After'):
            fetch_page('all:UAV',0,120,sleeper=calls.append)
    assert urlopen.call_count == 1
    assert calls == []


def test_200_body_rate_exceeded_is_recognized():
    calls=[]
    with patch('pipeline.arxiv.urllib.request.urlopen', side_effect=[FakeResponse(b'Rate exceeded.'), FakeResponse(SAMPLE)]), \
         patch('pipeline.arxiv._verified_ssl_context', return_value=object()):
        rows=fetch_page('all:UAV',0,50,sleeper=calls.append)
    assert calls == [60.0]
    assert len(rows)==1


def test_nonretryable_http_status_raises_without_retry():
    with patch('pipeline.arxiv.urllib.request.urlopen', side_effect=HTTPError('https://export.arxiv.org/api/query',400,'bad request',{},None)) as opener, \
         patch('pipeline.arxiv._verified_ssl_context', return_value=object()):
        with pytest.raises(RuntimeError, match='HTTP 400'):
            fetch_page('bad',0,1,sleeper=lambda x:None)
    assert opener.call_count==1


def test_retry_after_seconds_http_date():
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    header={'Retry-After':format_datetime(datetime.now(timezone.utc)+timedelta(seconds=30),usegmt=True)}
    val=_retry_after_seconds(header)
    assert val is not None and 27 <= val <= 31

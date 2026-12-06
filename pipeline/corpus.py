"""Local corpus storage adapter reconstructed for the surviving research modules.

This adapter uses simple JSON files; it is not claimed to be a byte-identical
copy of the original project corpus.py (which was not among saved sources).
"""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import json
import re


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def save_document(corpus_dir: Path, document: dict) -> tuple[Path, bool]:
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    doc = dict(document)
    doc['text'] = clean_text(doc.get('text', ''))
    doc['language'] = doc.get('language') or 'en'
    if not doc['text']:
        raise ValueError('Document abstract is empty')
    sid = str(doc.get('source_id') or doc.get('source_url') or '')
    if not sid:
        raise ValueError('Document requires a source_id or source_url')
    safe = re.sub(r'[^A-Za-z0-9._-]+', '_', sid).strip('._')
    path = corpus_dir / (safe[:90] + '.json')
    if path.exists():
        return path, False
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf8')
    return path, True


def read_documents(corpus_dir: Path, *, language: str | None = None) -> list[dict]:
    corpus_dir = Path(corpus_dir)
    docs=[]
    if not corpus_dir.exists():
        return docs
    for path in sorted(corpus_dir.glob('*.json')):
        d = json.loads(path.read_text(encoding='utf-8-sig'))
        if language and d.get('language') != language:
            continue
        if not d.get('text'):
            raise ValueError(f'No abstract text in {path}')
        docs.append(d)
    return docs


def import_files(folder: Path, corpus_dir: Path, *, language: str='en') -> tuple[int,int]:
    added=skipped=0
    folder=Path(folder)
    for path in sorted(folder.glob('*.txt')):
        doc={'source':'local','source_id':path.stem,'source_url':'',
             'title':path.stem,'language':language,'text':path.read_text(encoding='utf-8-sig')}
        _,created=save_document(corpus_dir,doc)
        added+=int(created);skipped+=int(not created)
    return added,skipped

#!/usr/bin/env python3
"""Download fixed arXiv ID sets via the public Atom API (requires network)."""
from __future__ import annotations
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from hashlib import sha256
import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
API='https://export.arxiv.org/api/query'
ATOM='{http://www.w3.org/2005/Atom}'

# Import the original parser + the recovered local corpus adapter.
sys.path.insert(0,str(ROOT))
from pipeline.arxiv import parse_feed, _verified_ssl_context
from pipeline.corpus import save_document
from pipeline.holdout_experiment import canonical_arxiv_id, hash_abstract


def load_identifiers(group):
    path=ROOT/f'data/ids/{group}_arxiv_ids.txt'
    ids=[x.strip() for x in path.read_text(encoding='utf8').splitlines() if x.strip() and not x.startswith('#')]
    if len(ids)!=50 or len(set(ids))!=50: raise ValueError(f'{group}: expected 50 unique IDs')
    return ids


def download(group,folder,chunk_size=10,pause=3.2,strict_hash=True):
    if pause<3:raise ValueError('arXiv API requests require at least 3s separation')
    ids=load_identifiers(group)
    manifest_path=ROOT/f'data/manifests/holdout_{group}_collection.json'
    metadata={}
    if manifest_path.exists():
        m=json.loads(manifest_path.read_text(encoding='utf8'))
        metadata={d['id']:d for d in m['documents']}
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.glob('*.json')):raise FileExistsError('Refusing to overwrite existing corpus: '+str(folder))
    saved=[];hash_issues=[]
    for chunk_number,start in enumerate(range(0,len(ids),chunk_size)):
        if chunk_number:time.sleep(pause)
        part=ids[start:start+chunk_size]
        requested=[metadata[i].get('source_id') or i for i in part] if metadata else part
        url=API+'?'+urlencode({'id_list':','.join(requested),'max_results':len(requested)})
        req=Request(url,headers={'User-Agent':'DroneDic-Research/0.9 academic reproducibility contact-via-repository'})
        with urlopen(req,context=_verified_ssl_context(),timeout=45) as response:
            data=response.read()
        for record in parse_feed(data):
            rid=canonical_arxiv_id(record.get('source_id'))
            if rid not in ids:continue
            expected=metadata.get(rid,{}).get('abstract_sha256')
            observed=hash_abstract(record['text'])
            if expected and expected!=observed:
                hash_issues.append({'id':rid,'expected':expected,'got':observed})
            saved.append(record)
    unique={canonical_arxiv_id(r['source_id']):r for r in saved}
    missing=sorted(set(ids)-set(unique))
    if missing:raise RuntimeError('arXiv did not return these IDs: '+', '.join(missing))
    if strict_hash and hash_issues:
        raise RuntimeError(f'{len(hash_issues)} abstract SHA-256 mismatch(es). No files written. Use --allow-hash-mismatch only if you intend a non-identical rerun.')
    for paper_id,record in sorted(unique.items()):save_document(folder,record)
    (folder.parent/(group+'_download_report.json')).write_text(json.dumps({
        'id_set':group,'count':len(unique),'hash_mismatches':hash_issues,
        'cyrillic_records':[pid for pid,r in unique.items() if any('\u0400'<=c<='\u052f' for c in r['text'])],
        'warning':'No Cyrillic characters does not independently prove source language.'
    },ensure_ascii=False,indent=2),encoding='utf8')
    print(f'{group}: {len(unique)} abstracts written to {folder}; hash mismatches={len(hash_issues)}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--set',choices=['development','v08','v09','all'],default='v09')
    p.add_argument('--output',type=Path,default=ROOT/'data/corpora')
    p.add_argument('--chunk-size',type=int,default=10)
    p.add_argument('--pause-seconds',type=float,default=3.2)
    p.add_argument('--allow-hash-mismatch',action='store_true')
    a=p.parse_args()
    if not 1<=a.chunk_size<=50:raise ValueError('chunk size must be 1..50')
    for group in (['development','v08','v09'] if a.set=='all' else [a.set]):
        download(group,a.output/group,a.chunk_size,a.pause_seconds,not a.allow_hash_mismatch)

if __name__=='__main__':main()

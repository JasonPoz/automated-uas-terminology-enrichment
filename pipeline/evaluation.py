"""Basic labelled-candidate metrics; absent labels are never negatives."""
from __future__ import annotations
from pathlib import Path
import csv
import json


def evaluate_csv(path: Path, output: Path) -> dict:
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f,delimiter=';'))
    if not rows:
        raise ValueError('Empty review CSV')
    status_key='expert_is_term_1_or_0'
    if status_key not in rows[0]:
        raise ValueError('Review CSV lacks '+status_key)
    labels=[str(r.get(status_key,'')).strip() for r in rows]
    if any(v not in ('','0','1') for v in labels):
        raise ValueError('Expected labels 0, 1 or blank')
    known=[x for x in labels if x in ('0','1')]
    result={'expert_labeled_for_termhood':len(known),
            'precision_on_labeled_candidates':sum(x=='1' for x in known)/len(known) if known else None,
            'unreviewed_candidates':len(rows)-len(known),
            'note':'Precision is conditional on labelled rows; does not estimate full-corpus recall.'}
    target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return result

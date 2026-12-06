# Frozen experimental protocol notes

- **Development:** 50 arXiv papers, used to prepare and adjust extraction rules; arXiv IDs recovered from the original v0.8/v0.9 holdout manifests.
- **v0.8 holdout:** independent 50-paper set; used to compare TF-IDF, Balanced TF-IDF, Matcher, Hybrid.
- **v0.9 holdout:** third 50-paper set, excluding the previous 100 IDs; compared the same four methods plus the fixed boundary-audit extension Hybrid v0.9.
- **Top-k:** 10, 20, 30; 5 methods × 30 ranked rows = 150 Top-30 positions, covering 99 unique canonical candidate keys.
- **Preliminary labels:** 99 keys in saved `data/annotations/v09_preliminary_labels_99.csv`: 47 technical, 16 suitable for new entry, 27 borderline; these were prepared for technical analysis, not a completed independent expert review.
- **Top-30:** Hybrid: 23/30 technical and 14/30 useful; Hybrid v0.9: 25/30 technical and 14/30 useful. Relative changes do not imply an improvement on every metric, e.g. P@10 was lower in v0.9.
- **No recall:** exhaustive true term inventory of all 50 full abstracts was not annotated.
- **Language:** English-mode extraction; no separate Russian-source corpus. See README's qualification that per-document language was not fully verified from preserved metadata.
- **Snapshot caveat:** the exact `terms_snapshot.json` used for known-term detection was not supplied; frozen dictionary statuses are retained for offline scoring but a fresh complete duplicate-matching rerun is not claimed identical.
- **LLM:** saved 12 GigaChat-2-Max draft cards are not expert-validated; their self-reported evidence confidence is not a calibrated model accuracy measure.

`benchmark-holdout` computes raw candidate lists and an intentionally **blank** blind review table. The metrics require subsequent labels, so the script `reproduce_metrics.py` deliberately uses archived preliminary labels rather than claiming the original unlabelled benchmark independently computed scientific accuracy.

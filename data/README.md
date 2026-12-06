# Datasets and frozen outputs

- `ids/`: version-independent arXiv identifiers of the 50-paper development, v0.8, and v0.9 sets; all three are disjoint.
- `manifests/`: original v0.8/v0.9 metadata, paper versions, dates, titles, and SHA-256 abstract hashes. Development manifest from the original collection was not available, only its ID list.
- `frozen/v09_rankings.csv`: original ranked outputs, including more than the first 30 rows, for the four standard methods plus the v0.9 boundary-filtered variant.
- `frozen/v09_metrics_reported.csv`: published *preliminary* P@k and Useful@k from the existing experiment. No independent validation claimed.
- `annotations/v09_preliminary_labels_99.csv`: original preliminary labels, **not expert-confirmed**.
- `annotations/v09_top30_with_context.csv`: 150 positions joined with contexts, arXiv IDs, ranks and dictionary statuses; missing provenance is blank rather than invented.
- `annotations/v09_blind_review_blank.csv`: same union without labels for independent review.
- `frozen/gigachat_12_cards_audited.json`: example LLM-generated drafts, not verified dictionary entries.

**Important:** Original complete abstracts are **not included** in the recovered saved files. Use `scripts/download_corpus.py` to retrieve articles for their fixed IDs, record/verify per-abstract SHA-256 hashes, and populate local corpus directories. Exact old-version availability and hash matches must be checked before interpreting a fresh rerun as identical to the archived experiment.

The original complete **DroneDic dictionary snapshot** used during the benchmark was also not among the supplied files. `terms_snapshot.example.json` is an *empty example*, **not** the study dictionary. The saved `dictionary_status` from the frozen rankings is preserved, but reproducing the entire candidate generation and duplicate matching requires the original snapshot.

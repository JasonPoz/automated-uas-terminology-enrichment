# Automated Enrichment of Unmanned Aircraft Systems Terminology Using a Hybrid NLP and LLM-Based Pipeline

Research prototype for extracting and evaluating candidate terminology from scientific abstracts for the DroneDic terminology dictionary. The implementation uses baseline TF-IDF, multiword-oriented Balanced TF-IDF, spaCy Matcher, a rank-fusion Hybrid method, a conservative boundary-audit extension (**Hybrid v0.9**), and optional GigaChat-assisted draft generation.

> **Status of this public-release preparation:** the original v0.9 Python modules, frozen rankings and preliminary labels were recovered from supplied research materials. The repository includes an offline metric calculation for both evaluation rounds and an executable extraction pipeline. The complete original abstract corpus and frozen DroneDic dictionary snapshot were **not** among the saved files; a fresh complete candidate-generation rerun requires recovering those inputs. The reconstructed `pipeline/corpus.py` and `pipeline/evaluation.py` are adapters rather than bit-for-bit copies of missing original modules. Do **not** claim full byte-for-byte regeneration of the five rankings until those inputs are restored and hashes validated.

## Reproduce the expert-based results (Table I)

[The released expert annotations](data/annotations/v09_expert_labels_99.csv) cover the 99 distinct candidate keys in the 150 frozen Top-30 positions across five methods. The evaluation uses the same keys to join the annotations to each ranking. The [archived expert metrics](data/frozen/v09_expert_metrics.csv) contain all 15 combinations of method and cutoff (10, 20, and 30).

| Column | Meaning |
|---|---|
| `canonical_key` | Candidate identifier used in the frozen rankings. |
| `is_term_0_or_1` | Whether the expert judged the candidate a technical term in context. |
| `entry_recommendation` | Expert recommendation for a possible new DroneDic entry. Values are `yes`, `no`, and `uncertain`. |
| `suitable_for_dronedic_0_or_1` | Binary input for Useful@k. Only `yes` becomes 1. Both `no` and `uncertain` become 0, and all top-k positions stay in the denominator. |

The expert identified 65 technical terms. Of these, 49 were recommended for a possible new entry, 14 received a negative recommendation, and two remained uncertain. The recommendations are provisional pending dictionary verification.

Run with Python 3.10+ and the standard library:

```bash
python scripts/reproduce_metrics.py --labels data/annotations/v09_expert_labels_99.csv --output results/v09_expert_metrics.csv
```

The generated CSV matches the archived expert metrics. `--check-reported` checks the separate preliminary table.

## Experiment overview and preliminary results

The project uses **three disjoint sets of 50 arXiv publications** (150 unique arXiv IDs): an initial development corpus, holdout v0.8, and holdout v0.9. Only the v0.9 holdout is used for the five-way table presented below. The same 50 v0.9 abstracts were assessed by all five pipelines.

| Method | Precision@10 | Precision@20 | Precision@30 | Useful@10 | Useful@20 | Useful@30 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline TF-IDF | 20.0% | 25.0% | 20.0% | 0.0% | 0.0% | 0.0% |
| Balanced TF-IDF | 40.0% | 35.0% | 40.0% | 10.0% | 5.0% | 13.3% |
| spaCy Matcher | 80.0% | 80.0% | 70.0% | 30.0% | 30.0% | 20.0% |
| Hybrid | 90.0% | 75.0% | 76.7% | 60.0% | 50.0% | 46.7% |
| Hybrid v0.9 | 80.0% | 80.0% | 83.3% | 60.0% | 55.0% | 46.7% |

**Interpretation:** `Precision@k` is the fraction of top-k extracted candidates judged technical terms; `Useful@k` is the fraction judged suitable for a new DroneDic entry. Both are based on **preliminary, non-independent annotations** (`data/annotations/v09_preliminary_labels_99.csv`). Numbers are descriptive of this sample, not independently validated accuracy. Recall, confidence intervals, and generalization to all arXiv papers were **not measured**. GigaChat-generated cards are drafts requiring editorial review, not ground truth.

## Reproduce the preliminary v0.9 table (offline)

The following only requires Python **3.10+ standard library** and works without internet, spaCy or a GigaChat account:

```bash
python scripts/reproduce_metrics.py --check-reported
```

This produces `results/v09_metrics_recomputed.csv` and `.json` and asserts that all 15 method/k combinations match `data/frozen/v09_metrics_reported.csv`, including counts and both ratios. For each of five methods, it evaluates top **10, 20, and 30** ranked candidates using the 99 unique preliminary labels. A human-readable join of all 150 Top-30 positions, source sentences and arXiv identifiers is in [`data/annotations/v09_top30_with_context.csv`](data/annotations/v09_top30_with_context.csv); one row is explicitly missing source provenance in the frozen materials. A blank label is treated as **missing**, never as zero; the metric then remains blank.

To compute metrics for another review, fill the two annotation columns (`is_term_0_or_1`, `suitable_for_dronedic_0_or_1`) in a copy of `data/annotations/v09_blind_review_blank.csv` and run:

```bash
python scripts/reproduce_metrics.py --labels path/to/expert_review.csv --output results/v09_expert_metrics.csv
```

Do **not** pass `--check-reported` for new expert annotations, because changes from the preliminary values are expected.

## Install full NLP pipeline

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q
```

The original standalone CLI is provided as `main.py`, with source modules in `pipeline/`. For a fully fresh reproduction of the **original candidate-generation experiment**, first provide: (1) the identical 50-document v0.9 corpus verified against recorded SHA-256 hashes; (2) the original `data/terms_snapshot.json` dictionary export; (3) the appropriate dependency/model versions. The recovered original commands are:

```bash
python main.py benchmark-holdout --corpus data/corpora/v09 --manifest data/manifests/holdout_v09_collection.json --dictionary-json data/terms_snapshot.json --output results/v09_full_benchmark --top-k 1000 --evaluation-k 30
python main.py refine-boundaries --input results/v09_full_benchmark/hybrid/candidates_all.json --output results/v09_full_benchmark_hybrid_v09 --top-k 1000
python main.py make-boundary-review --benchmark results/v09_full_benchmark --refined results/v09_full_benchmark_hybrid_v09 --output results/v09_fiveway_review --evaluation-k 30
```

**These commands are runnable**, but byte-identical output is **not guaranteed** without restoring the missing frozen inputs and original exact library versions. The original source includes standalone tests using synthetic offline corpora.

## Fixed arXiv dataset and retrieval

The three paper ID lists (50 each, 150 non-overlapping IDs) are:

- [`data/ids/development_arxiv_ids.txt`](data/ids/development_arxiv_ids.txt)
- [`data/ids/v08_arxiv_ids.txt`](data/ids/v08_arxiv_ids.txt)
- [`data/ids/v09_arxiv_ids.txt`](data/ids/v09_arxiv_ids.txt)

The v0.8 and v0.9 provenance manifests also record original paper version, title, publication date, and abstract SHA-256 hash in `data/manifests/`. This is metadata and does **not** constitute the complete abstract corpus. To retrieve exact ID-based abstracts (requires arXiv connectivity):

```bash
python scripts/download_corpus.py --set v09
# Or fetch all three sets:
python scripts/download_corpus.py --set all
```

The downloader uses the official arXiv Atom API, preserves versioned IDs for the two holdouts when available, verifies hash matches against saved manifests, and is limited to **one serial request at least every three seconds**. If the original version is no longer returned or the abstract has changed, it fails rather than silently presenting a different text as the archived experiment. The development corpus has only a frozen ID list; its original per-abstract hashes and full metadata were not available. Re-download requires network and may differ from the original corpus.

arXiv API documentation and policy: https://info.arxiv.org/help/api/tou.html . Thank you to arXiv for use of its open access interoperability. The repository does not include PDFs or full paper source files.

## Language of sources (important for the article)

The original extraction/benchmark commands explicitly used `language='en'`, and all preserved term-extraction examples and contexts in the v0.9 shortlist are in English. **Russian-language source publications were not deliberately included as a separate input group in these three experiments.** The stored metadata does **not** include an explicit verified language field for every article, and the development corpus was not retained in full; therefore it would be incorrect to claim that each of the 150 full texts was individually language-audited. The downloader creates a basic Cyrillic-script audit report after retrieval; a true language classification should be done on retrieved abstracts before a stronger claim is made. Russian-language translations generated for DroneDic are **output**, not evidence of Russian-language source inputs.

## Where to find files

```
main.py                              Original main command-line interface (v0.9)
pipeline/                            Original research modules + documented storage adapter
scripts/reproduce_metrics.py         No-network v0.9 table reproduction
scripts/download_corpus.py           Fixed-ID corpus recovery + hash check
data/ids/                            3 x 50 arXiv identifiers
data/manifests/                      Holdout metadata and abstract hashes
data/frozen/                         Original rankings, metrics, LLM draft cards
data/annotations/                    Top-30 with sentences/arXiv IDs, preliminary labels and blind-review template
tests/                              Offline unit and regression tests
```

### Methods and limitations

- Baseline TF-IDF: weighted word/phrase ranking from abstracts.
- Balanced TF-IDF: punctuation-aware phrase selection and word-length balancing.
- spaCy Matcher: candidate phrase generation by part-of-speech patterns.
- Hybrid: reciprocal-rank-based fusion plus conservative prioritization.
- Hybrid v0.9: context/boundary checks **only re-rank or downgrade** prior candidates, not generate new ones.
- GigaChat-2-Max: optional draft translation/definition stage with no automatic dictionary writes.

Frozen methodology and program notes are described in [`docs/EXPERIMENT_NOTES.md`](docs/EXPERIMENT_NOTES.md). GigaChat API use (if enabled) requires separate credentials; never upload credentials to GitHub. Results and generated labels are not independent scientific ground truth.

## Repository and reuse

Suggested GitHub repository **slug**: `automated-uas-terminology-enrichment`. Use the full study title above as the display/title of the repository and paper. The archive intentionally does not assign a software license without the owner's decision. After publication, include the exact Git commit hash and permanent link in the article. To collaborate on writing/release with [Kate-PSU](https://github.com/Kate-PSU), add that GitHub account as a collaborator if write permission is appropriate; a public repository is already readable without an invitation.

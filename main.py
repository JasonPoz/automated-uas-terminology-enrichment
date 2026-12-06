"""CLI for an isolated, read-only term extraction research prototype."""
from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.arxiv import collect_arxiv, DEFAULT_QUERY
from pipeline.corpus import import_files, read_documents
from pipeline.dictionary_match import load_translations
from pipeline.extract import attach_contexts, rank_tfidf
from pipeline.results import enrich_matches, export_results
from pipeline.evaluation import evaluate_csv

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='DroneDic: research prototype for extracting terminology')
    commands = parser.add_subparsers(dest='command', required=True)

    arxiv = commands.add_parser('collect-arxiv', help='Download English arXiv abstracts via official Atom API')
    arxiv.add_argument('--query', default=DEFAULT_QUERY)
    arxiv.add_argument('--limit', type=int, default=30)
    arxiv.add_argument('--batch-size', type=int, default=20)
    arxiv.add_argument('--corpus', type=Path, default=ROOT / 'data' / 'corpus')

    local = commands.add_parser('import-local', help='Import legally obtained TXT/PDF documents')
    local.add_argument('--folder', type=Path, required=True)
    local.add_argument('--language', choices=['en', 'ru'], default='ru')
    local.add_argument('--corpus', type=Path, default=ROOT / 'data' / 'corpus')

    extract = commands.add_parser('extract', help='TF-IDF + contextual validation + existing term comparison')
    extract.add_argument('--corpus', type=Path, default=ROOT / 'data' / 'corpus')
    extract.add_argument('--language', choices=['en', 'ru'], default='en')
    extract.add_argument('--dictionary-json', type=Path)
    extract.add_argument('--top-k', type=int, default=300)
    extract.add_argument('--min-df', type=int, default=2)
    extract.add_argument('--ranking', choices=['baseline', 'balanced'], default='balanced',
                         help='Original TF-IDF baseline or improved multiword-first ranking')
    extract.add_argument('--ngram-max', type=int, choices=[1, 2, 3, 4], default=3)
    extract.add_argument('--pos-mode', choices=['auto', 'required', 'off'], default='auto')
    extract.add_argument('--output', type=Path, default=ROOT / 'results')
    pattern = commands.add_parser('extract-patterns', help='spaCy Matcher POS patterns; independent third experimental mode')
    pattern.add_argument('--corpus', type=Path, default=ROOT / 'data' / 'corpus')
    pattern.add_argument('--language', choices=['en', 'ru'], default='en')
    pattern.add_argument('--dictionary-json', type=Path)
    pattern.add_argument('--min-df', type=int, default=2)
    pattern.add_argument('--top-k', type=int, default=300)
    pattern.add_argument('--max-words', type=int, default=5)
    pattern.add_argument('--output', type=Path, default=ROOT / 'results' / 'patterns')
    hybrid = commands.add_parser('extract-hybrid', help='TF-IDF Balanced + Matcher + rule-based ranking')
    hybrid.add_argument('--corpus', type=Path, default=ROOT / 'data' / 'corpus')
    hybrid.add_argument('--language', choices=['en', 'ru'], default='en')
    hybrid.add_argument('--dictionary-json', type=Path, default=ROOT / 'data' / 'terms_snapshot.json')
    hybrid.add_argument('--top-k', type=int, default=1000)
    hybrid.add_argument('--output', type=Path, default=ROOT / 'results' / 'hybrid')
    hybrid.add_argument('--term-boundaries-v09', action='store_true',
                        help='Apply v0.9 post-extraction boundary checks (new experiment only)')
    refine = commands.add_parser('refine-hybrid', help='Re-rank existing hybrid JSON with v0.5 quality checks (offline)')
    refine.add_argument('--input', type=Path, required=True)
    refine.add_argument('--output', type=Path, default=ROOT / 'results' / 'hybrid_v05')
    refine.add_argument('--source-report', type=Path, help='Optional v0.4 report.json to preserve corpus size')
    refine.add_argument('--top-k', type=int, default=1000)
    boundary = commands.add_parser('refine-boundaries',
        help='Apply v0.9 boundary gate to existing v0.5/v0.8 hybrid JSON, without re-extraction')
    boundary.add_argument('--input', type=Path, required=True)
    boundary.add_argument('--output', type=Path, required=True)
    boundary.add_argument('--top-k', type=int, default=1000)
    boundary_review = commands.add_parser('make-boundary-review',
        help='Blind five-method top-k union on a NEW third corpus (no scoring or API)')
    boundary_review.add_argument('--benchmark', type=Path, required=True)
    boundary_review.add_argument('--refined', type=Path, required=True)
    boundary_review.add_argument('--output', type=Path, required=True)
    boundary_review.add_argument('--evaluation-k', type=int, default=30)
    merge = commands.add_parser('fuse-csv', help='Run hybrid ranking on existing candidate CSVs (no spaCy required)')
    merge.add_argument('--balanced', type=Path, required=True)
    merge.add_argument('--matcher', type=Path, required=True)
    merge.add_argument('--language', choices=['en', 'ru'], default='en')
    merge.add_argument('--dictionary-json', type=Path)
    merge.add_argument('--top-k', type=int, default=1000)
    merge.add_argument('--output', type=Path, default=ROOT / 'results' / 'hybrid_offline')
    llm = commands.add_parser('draft-gigachat', help='Generate term card drafts (offline prompt preview by default)')
    llm.add_argument('--input', type=Path, required=True)
    llm.add_argument('--output', type=Path, default=ROOT / 'results' / 'gigachat_drafts.json')
    llm.add_argument('--dictionary-json', type=Path, default=ROOT / 'data' / 'terms_snapshot.json')
    llm.add_argument('--limit', type=int, default=10)
    llm.add_argument('--model', type=str, default='GigaChat-2-Max')
    llm.add_argument('--include-review', action='store_true', help='Explicitly include unprioritized review candidates')
    llm.add_argument('--send', action='store_true', help='Explicitly call paid/external GigaChat API; requires credentials')
    audit = commands.add_parser('audit-gigachat', help='Audit existing LLM draft JSON locally (no API calls)')
    audit.add_argument('--input', type=Path, required=True)
    audit.add_argument('--output', type=Path, required=True)
    evaluate = commands.add_parser('evaluate', help='Compute metrics from expert-annotated CSV')
    evaluate.add_argument('--csv', type=Path, required=True)
    evaluate.add_argument('--output', type=Path, default=ROOT / 'results' / 'expert_metrics.json')
    # Independent held-out experiment: do not change development rules after
    # reading test outcomes; use fresh output directories for each experiment.
    hold = commands.add_parser('collect-holdout', help='Collect 50 non-overlapping arXiv abstracts with frozen provenance')
    hold.add_argument('--exclude-candidates', type=Path, required=True,
                      help='Complete ORIGINAL development candidates_all.json (contains 50 unique source IDs)')
    hold.add_argument('--corpus', type=Path, default=ROOT / 'data' / 'corpus_holdout_v08')
    hold.add_argument('--manifest', type=Path, default=ROOT / 'results' / 'holdout_v08_collection.json')
    hold.add_argument('--query', default=DEFAULT_QUERY)
    hold.add_argument('--limit', type=int, default=50)
    hold.add_argument('--expected-dev-count', type=int, default=50)
    hold.add_argument('--exclude-manifest', type=Path, action='append', default=[],
                      help='Previously collected holdout manifest(s) to exclude for a NEW third corpus')
    hold.add_argument('--batch-size', type=int, default=50)
    hold.add_argument('--max-pages', type=int, default=30)
    bench = commands.add_parser('benchmark-holdout', help='Run 4 frozen methods on the independent corpus')
    bench.add_argument('--corpus', type=Path, default=ROOT / 'data' / 'corpus_holdout_v08')
    bench.add_argument('--manifest', type=Path, default=ROOT / 'results' / 'holdout_v08_collection.json')
    bench.add_argument('--dictionary-json', type=Path, default=ROOT / 'data' / 'terms_snapshot.json')
    bench.add_argument('--output', type=Path, default=ROOT / 'results' / 'holdout_v08')
    bench.add_argument('--top-k', type=int, default=1000)
    bench.add_argument('--evaluation-k', type=int, default=30)
    score = commands.add_parser('score-holdout', help='Compute P@k ONLY for exhaustively manually labeled top-k')
    score.add_argument('--review', type=Path, required=True)
    score.add_argument('--rankings', type=Path, required=True)
    score.add_argument('--output', type=Path, required=True)
    score.add_argument('--label-provenance', choices=['author_review','independent_expert','unspecified'], default='unspecified')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == 'collect-holdout':
        from pipeline.holdout_experiment import collect_holdout
        report = collect_holdout(args.corpus, args.manifest, args.exclude_candidates,
                                 limit=args.limit, expected_dev_count=args.expected_dev_count,
                                 query=args.query, batch_size=args.batch_size,
                                 max_pages=args.max_pages,
                                 exclude_manifests=args.exclude_manifest)
        print(f'Frozen holdout: {report["holdout_documents"]} docs, '
              f'overlap={report["overlap_development_ids"]}, '
              f'filtered_existing={report["excluded_overlapping_results"]}; '
              f'manifest={args.manifest}')
    elif args.command == 'benchmark-holdout':
        from pipeline.holdout_experiment import benchmark_holdout
        report = benchmark_holdout(args.corpus, args.manifest, args.output,
                                   args.dictionary_json, top_k=args.top_k,
                                   evaluation_k=args.evaluation_k)
        print(f'Benchmark complete: {report["holdout_paper_count"]} independent documents, '
              f'blind evaluation rows={report["evaluation"]["blind_review_unique_terms"]}, '
              f'output={args.output}. Precision requires manual labels.')
    elif args.command == 'score-holdout':
        from pipeline.holdout_experiment import score_holdout
        report = score_holdout(args.review, args.rankings, args.output,
                               provenance=args.label_provenance)
        print(f'P@k computed only where labels complete: {report["review_rows_with_termhood_label"]} '
              f'of {report["review_rows"]} annotated; output={args.output}')
    elif args.command == 'collect-arxiv':
        added, skipped = collect_arxiv(args.corpus, query=args.query,
                                        limit=args.limit, batch_size=args.batch_size)
        print(f'arXiv: added={added}, already_present={skipped}; corpus={args.corpus}')
    elif args.command == 'import-local':
        added, skipped = import_files(args.folder, args.corpus, language=args.language)
        print(f'Local: added={added}, skipped={skipped}; corpus={args.corpus}')
    elif args.command == 'evaluate':
        report = evaluate_csv(args.csv, args.output)
        print(f'Expert labels: {report["expert_labeled_for_termhood"]}; '
              f'precision on labeled: {report["precision_on_labeled_candidates"]}; '
              f'output: {args.output}')
    elif args.command == 'audit-gigachat':
        from pipeline.card_audit import audit_file
        result = audit_file(args.input, args.output)
        print(f'LLM audit: cards={len(result["cards"])}, '
              f'summary={result["audit_summary"]}, output={args.output}')
    elif args.command == 'make-boundary-review':
        from pipeline.term_boundaries import make_fiveway_blind_review
        plan = make_fiveway_blind_review(args.benchmark, args.refined, args.output,
                                        evaluation_k=args.evaluation_k)
        print(f'Blind review generated: {plan["blind_review_unique_terms"]} unique terms '
              f'from five top-{args.evaluation_k} lists; output={args.output}')
    elif args.command == 'refine-boundaries':
        import json
        from pipeline.term_boundaries import audit_term_boundaries, boundary_change_summary
        from pipeline.hybrid import export_hybrid
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError(f'v0.9 output directory must be empty: {args.output}')
        payload = json.loads(args.input.read_text(encoding='utf-8-sig'))
        rows = payload['candidates'] if isinstance(payload, dict) else payload
        if not isinstance(rows, list) or not rows:
            raise ValueError('Expected a nonempty candidates list in --input')
        candidates = audit_term_boundaries(rows, limit=args.top_k)
        stats = boundary_change_summary(candidates)
        source_report = args.input.with_name('report.json')
        count = None
        if source_report.is_file():
            count = json.loads(source_report.read_text(encoding='utf-8-sig')).get('corpus_documents')
        report = export_hybrid(candidates, args.output, corpus_documents=count, input_paths=[str(args.input)])
        report.update(stats)
        (args.output / 'report.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'v0.9 boundaries: {len(candidates)} candidates, '
              f'{report["tier_changes"]} tiers changed, '
              f'{report["ready_for_llm"]} ready for drafting; output={args.output}')
    elif args.command == 'refine-hybrid':
        import json
        from pipeline.quality_gate import refine_candidates
        from pipeline.hybrid import export_hybrid
        payload = json.loads(args.input.read_text(encoding='utf-8-sig'))
        rows = payload['candidates'] if isinstance(payload, dict) else payload
        candidates = refine_candidates(rows, limit=args.top_k)
        previous_report = args.source_report or args.input.with_name('report.json')
        corpus_count = None
        if previous_report.exists():
            try:
                corpus_count = json.loads(previous_report.read_text(encoding='utf-8-sig')).get('corpus_documents')
            except (ValueError, OSError):
                pass
        report = export_hybrid(candidates, args.output, corpus_documents=corpus_count,
                               input_paths=[str(args.input)])
        print(f'Refined: {report["total_candidates"]} candidates, {report["shortlist"]} for review; {args.output}')
    elif args.command == 'fuse-csv':
        from pipeline.hybrid import read_candidates_csv, merge_candidates, export_hybrid
        balanced = read_candidates_csv(args.balanced, mode='balanced')
        matcher = read_candidates_csv(args.matcher, mode='matcher')
        candidates = merge_candidates(balanced, matcher, language=args.language, limit=args.top_k)
        if args.dictionary_json:
            existing = load_translations(args.dictionary_json, args.language)
            enrich_matches(candidates, existing)
        from pipeline.quality_gate import refine_candidates
        candidates = refine_candidates(candidates)
        report = export_hybrid(candidates, args.output, input_paths=[str(args.balanced), str(args.matcher)])
        print(f'Hybrid offline: total={report["total_candidates"]} shortlist={report["shortlist"]}; {args.output}')
    elif args.command == 'extract-hybrid':
        from pipeline.pattern_matcher import extract_with_matcher
        from pipeline.hybrid import merge_candidates, export_hybrid
        docs = read_documents(args.corpus, language=args.language)
        if not docs:
            raise ValueError(f'No {args.language} documents found in {args.corpus}')
        # Candidate generation uses different statistics; rank fusion avoids
        # comparing the incomparable raw TF-IDF scores between two generators.
        balanced = rank_tfidf(docs, language=args.language, min_df=1,
                              top_k=args.top_k, ngram_max=4, ranking='balanced')
        balanced, model = attach_contexts(balanced, docs, language=args.language,
                                           pos_mode='required', max_contexts=3)
        matcher, _ = extract_with_matcher(docs, language=args.language,
                                          min_df=1, top_k=args.top_k)
        candidates = merge_candidates(balanced, matcher, language=args.language,
                                      limit=args.top_k)
        if args.dictionary_json and args.dictionary_json.exists():
            existing = load_translations(args.dictionary_json, args.language)
            enrich_matches(candidates, existing)
        from pipeline.quality_gate import refine_candidates
        candidates = refine_candidates(candidates)
        if args.term_boundaries_v09:
            from pipeline.term_boundaries import audit_term_boundaries
            candidates = audit_term_boundaries(candidates)
        report = export_hybrid(candidates, args.output / args.language,
                               corpus_documents=len(docs))
        if args.term_boundaries_v09:
            from pipeline.term_boundaries import boundary_change_summary
            import json
            report.update(boundary_change_summary(candidates))
            (args.output / args.language / 'report.json').write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Hybrid: {report["total_candidates"]} candidates, '
              f'{report["shortlist"]} for review; {args.output / args.language}')
    elif args.command == 'draft-gigachat':
        from pipeline.llm_drafts import produce_drafts
        report = produce_drafts(args.input, args.output,
                                 limit=args.limit, send=args.send, model=args.model,
                                 dictionary_json=args.dictionary_json,
                                 include_review=args.include_review)
        print(f'LLM: mode={report["mode"]}, cards={len(report["cards"])}, output={args.output}')
    elif args.command == 'extract-patterns':
        from pipeline.pattern_matcher import extract_with_matcher
        docs = read_documents(args.corpus, language=args.language)
        candidates, model = extract_with_matcher(
            docs, language=args.language, min_df=args.min_df,
            top_k=args.top_k, max_words=args.max_words,
        )
        existing = load_translations(args.dictionary_json, args.language)
        enrich_matches(candidates, existing)
        output = args.output / args.language
        report = export_results(candidates, output, {
            'documents': len(docs), 'language': args.language,
            'ranking_mode': 'matcher', 'spacy_model': model,
            'dictionary_file': str(args.dictionary_json) if args.dictionary_json else None,
            'note': 'Experimental spaCy Matcher patterns; not expert-validated terms',
        })
        print(f'Matcher: {report["extracted_candidates"]} candidates; '
              f'for review: {report["proposed_for_review"]}; results: {output}')
    elif args.command == 'extract':
        docs = read_documents(args.corpus, language=args.language)
        candidates = rank_tfidf(docs, language=args.language,
                                min_df=args.min_df, top_k=args.top_k,
                                ranking=args.ranking, ngram_max=args.ngram_max)
        candidates, model = attach_contexts(candidates, docs, language=args.language,
                                             pos_mode=args.pos_mode)
        existing = load_translations(args.dictionary_json, args.language)
        enrich_matches(candidates, existing)
        output = args.output / args.language
        report = export_results(candidates, output, {
            'documents': len(docs), 'language': args.language,
            'min_df': args.min_df, 'top_k': args.top_k, 'spacy_model': model,
            'ranking_mode': args.ranking, 'ngram_max': args.ngram_max,
            'dictionary_file': str(args.dictionary_json) if args.dictionary_json else None,
            'note': 'TF-IDF ranking is not expert-validated terminology precision',
        })
        print(f'Extracted: {report["extracted_candidates"]}; '
              f'for expert review: {report["proposed_for_review"]}; '
              f'known: {report["already_in_dictionary"]}')
        print(f'Context check: {model}; results: {output}')


if __name__ == '__main__':
    main()

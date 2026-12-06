# Checklist before making the repository public

- [ ] Run `python scripts/reproduce_metrics.py --check-reported` and `python -m pytest -q`.
- [ ] Verify `data/ids/*.txt` and original frozen metrics against experiment records.
- [ ] Recover original `data/terms_snapshot.json` (or explain its unavailability).
- [ ] Fetch exact abstracts, check hashes, and report language audit outcome.
- [ ] Decide whether to distribute a verified full abstract snapshot under applicable terms.
- [ ] Document exact Python, scikit-learn, spaCy and model versions used in original experiment.
- [ ] Add a license approved by the project owner. **No license is assigned by this preparation.**
- [ ] Inspect history and source for credentials (GigaChat tokens, local paths), confidential data, copyrighted files.
- [ ] Check that no paper titles / results are misrepresented as expert-validated.
- [ ] Make a public repo and grant Kate-PSU collaborator (write) access only if desired.
- [ ] Add the actual repository URL and archival release/commit hash to the manuscript.

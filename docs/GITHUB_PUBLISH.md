# Publishing this research module to GitHub

**Repository title (README):** Automated Enrichment of Unmanned Aircraft Systems Terminology Using a Hybrid NLP and LLM-Based Pipeline

**Recommended repository name (URL slug):** `automated-uas-terminology-enrichment`

The repository should be **public** so readers of the paper can inspect the code, frozen experiment data, and reproduction instructions. A GitHub user who needs to edit the code should also be invited separately as a collaborator.

## Steps using GitHub website + Windows PowerShell

1. Sign in to **your own** GitHub account.
2. Open https://github.com/new and create a repository with name `automated-uas-terminology-enrichment` and visibility **Public**. Leave **Initialize this repository with a README** and **Add .gitignore** unchecked; these files already exist locally.
3. Extract the supplied ZIP archive. Open Windows PowerShell **inside** the extracted project folder (the folder containing `README.md` and `main.py`).
4. Check the code and the saved table:

   ```powershell
   python scripts/reproduce_metrics.py --check-reported
   python -m pip install -r requirements.txt
   python -m pytest -q
   ```

5. If Git is installed, run the following; replace `YOUR_GITHUB_USERNAME` with your own login:

   ```powershell
   git init -b main
   git add .
   git commit -m "Publish reproducible DroneDic terminology research module"
   git remote add origin https://github.com/YOUR_GITHUB_USERNAME/automated-uas-terminology-enrichment.git
   git push -u origin main
   ```

   GitHub may ask you to authenticate using your credential manager/browser. Do **not** enter your password or personal token in chat or commit it to files.

6. Visit your repository → **Settings** → **Collaborators** → **Add people** (or **Manage access**, depending on the interface). Enter `Kate-PSU`, verify the exact profile `https://github.com/Kate-PSU`, and send an invitation. The invited user must accept. This gives editing access; **public read-only access works without an invitation**.
7. Copy your final `https://github.com/YOUR_GITHUB_USERNAME/automated-uas-terminology-enrichment` link and the Git commit hash into the research manuscript. A release/tag such as `v0.9-research` is recommended after the missing inputs and prepublication checklist have been addressed.

## Alternative with GitHub CLI

If `gh` is installed and authenticated (`gh auth login`), and the current folder contains the project:

```powershell
git init -b main
git add .
git commit -m "Publish DroneDic research module"
gh repo create automated-uas-terminology-enrichment --public --source=. --remote=origin --push
```

To invite `Kate-PSU` as a collaborator, use the repository **Settings** web page as above. The invite is not completed until accepted.

## Caveats for the paper

- The original **dictionary snapshot** was not available among the materials; `data/terms_snapshot.example.json` does **not** reproduce original matching statuses.
- The original **complete abstract files** were not part of this archive; only the 3 ID lists, two detailed manifests and frozen evaluation data were recovered. Use `scripts/download_corpus.py` to recover/validate abstracts.
- Preserved terms and contexts are English; a separate Russian-source experimental corpus was **not included**. This must not be phrased as proof of individual language verification for every one of the 150 full abstracts.
- The scores are based on preliminary labels, not completed independent expert review. Update the paper after the scientific supervisor re-labels the provided blind union.
- Agree on a LICENSE before advertising this as permissively reusable open-source software; public GitHub visibility is not the same as granting a software license.

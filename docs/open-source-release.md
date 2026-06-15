# Open Source Release Guide

Use this checklist when publishing the repository to GitHub.

## 1. Prepare the working tree

```bash
make clean
git status --short --ignored
```

Only source files, docs, templates, and `.gitkeep` placeholders should be tracked. Runtime files under `data/`, `models/`, `run/`, and `reports/` should remain ignored.

## 2. Initialize or confirm Git

```bash
git init
git add .
git status --short
git commit -m "Prepare PolyKlinePredictor open source project"
```

## 3. Create GitHub repository

Create an empty repository on GitHub, then push:

```bash
git branch -M main
git remote add origin git@github.com:asif0673ali/polykline-predictor.git
git push -u origin main
```

## 4. Repository settings

- Enable GitHub Actions.
- Enable Dependabot alerts.
- Protect the `main` branch.
- Require CI checks before merge.
- Add repository topics: `polymarket`, `crypto`, `lightgbm`, `forecasting`, `fastapi`, `market-microstructure`.
- Replace all `asif0673ali` placeholders in README and templates.

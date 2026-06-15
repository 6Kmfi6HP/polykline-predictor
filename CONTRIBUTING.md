# Contributing

Thanks for considering a contribution to PolyKlinePredictor. This project is a research-first crypto market prediction system, so correctness, reproducibility, and leakage prevention are more important than adding many features quickly.

## Development setup

```bash
git clone <your-fork-url>
cd polykline-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
make init
make test
```

## Before opening a pull request

Please run:

```bash
make compile
make test
```

For model or feature changes, also run an end-to-end smoke test:

```bash
make smoke
```

## Contribution standards

- Keep data leakage checks explicit. Features must only use information observable at or before the target bar timestamp.
- Do not commit databases, trained models, API keys, logs, virtual environments, or exchange credentials.
- Add or update tests when changing collectors, storage schema, feature engineering, training, inference, or API behavior.
- Document new environment variables in `.env.example` and `docs/configuration.md`.
- Prefer deterministic tests using synthetic data over tests that depend on live external APIs.

## Pull request checklist

- [ ] The change has a clear motivation and scoped implementation.
- [ ] Tests pass locally.
- [ ] Documentation is updated where needed.
- [ ] No secrets, databases, logs, or model binaries are committed.
- [ ] New prediction features are checked for time leakage.

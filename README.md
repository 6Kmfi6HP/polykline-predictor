# PolyKlinePredictor

[![CI](https://github.com/asif0673ali/polykline-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/asif0673ali/polykline-predictor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

PolyKlinePredictor is a research-first short-horizon crypto K-line prediction system. It combines Binance K-line data, Binance futures sentiment data, and Polymarket prediction-market signals to study whether market-implied probability and CLOB microstructure can improve 1 / 3 / 5 bar forecasts for BTC, ETH, SOL, and XRP.

> Status: MVP / research validation. This is not financial advice and does not place live trades by default.

## What it does

- Collects Binance spot K-lines.
- Collects Binance futures open interest, funding, and long/short sentiment.
- Collects Polymarket Gamma markets and CLOB order-book snapshots.
- Builds time-aligned feature bars for short-horizon prediction.
- Builds future-return, future-direction, and future-range labels.
- Trains LightGBM direction and return models, with a scikit-learn fallback when LightGBM is unavailable.
- Evaluates with ordered time splits and research metrics.
- Serves predictions through a FastAPI API and lightweight Chart.js dashboard.
- Provides synthetic sample data for offline smoke tests.

## Architecture

```text
External APIs
  ├─ Binance Spot K-lines
  ├─ Binance Futures sentiment
  ├─ Polymarket Gamma markets
  └─ Polymarket CLOB snapshots
        ↓
SQLite storage
        ↓
Feature builder + label builder
        ↓
LightGBM / sklearn models
        ↓
Prediction registry + FastAPI + dashboard
```

## Repository layout

```text
app/                 Python package: collectors, features, storage, training, inference, API
app/storage/schema.sql SQLite schema
scripts/             Local utility scripts and sample-data bootstrap
research/            Design notes and reference-project research
dashboard/           Static dashboard UI
tests/               Pytest suite
docs/                User and maintainer documentation
.github/             GitHub CI, issue templates, PR template
data/                Runtime SQLite database directory, ignored except .gitkeep
models/              Runtime model artifact directory, ignored except .gitkeep
run/                 Runtime logs/pids, ignored except .gitkeep
```

## Quick start

```bash
git clone https://github.com/asif0673ali/polykline-predictor.git
cd polykline-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
make smoke
make api
```

Dashboard:

```text
http://localhost:8088/
```

API health check:

```bash
curl http://localhost:8088/api/health
```

## Real data workflow

```bash
make init
python -m app.cli collect-klines --asset BTC --interval 5m --limit 1000
python -m app.cli collect-polymarket --asset BTC --limit 100 --horizons 5,15
python -m app.cli collect-clob --asset BTC --max-slots 5 --horizon 5
python -m app.cli collect-futures --asset BTC --interval 5m
python -m app.cli build-features --asset BTC --interval 5m
python -m app.cli train --asset BTC --interval 5m --kind all --feature-set all
python -m app.cli predict --asset BTC --interval 5m
```

For a one-command refresh after models exist:

```bash
python -m app.cli refresh --asset BTC --interval 5m --polymarket
```

## Docker

```bash
cp .env.example .env
docker compose up --build
```

The dashboard will be available on port `8088`.

## Feature sets

Training supports feature-set ablation through `--feature-set`:

- `kline_basic`
- `kline_ta`
- `kline_pm_prob`
- `kline_pm_orderbook`
- `kline_futures`
- `all`

The core research comparison is whether `kline_pm_prob`, `kline_pm_orderbook`, and `all` outperform pure K-line technical features under ordered validation.

## Leakage prevention rules

1. Feature rows are keyed by `bar_open_time` and should only merge data observable at or before that bar.
2. Labels are generated from future close/high/low shifts and must never be included in feature columns.
3. Training uses ordered time splits or walk-forward validation, not random shuffle splits.
4. Polymarket resolution results are not used as labels for crypto K-line direction.
5. Inference uses the saved training feature-column order.

## Useful commands

```bash
make init       # initialize SQLite schema
make sample     # create synthetic sample data
make features   # build BTC 5m features
make train      # train BTC 5m direction and return models
make predict    # run latest BTC 5m prediction
make smoke      # end-to-end offline smoke test
make api        # start FastAPI dashboard server
make test       # run pytest
make compile    # compile Python files
```

## Documentation

- [Installation](docs/installation.md)
- [Configuration](docs/configuration.md)
- [CLI usage](docs/cli.md)
- [API reference](docs/api.md)
- [Modeling notes](docs/modeling.md)
- [Maintainer checklist](docs/maintainer-checklist.md)
- [Disclaimer](DISCLAIMER.md)

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md) before opening issues or pull requests.

## License

MIT. See [LICENSE](LICENSE).

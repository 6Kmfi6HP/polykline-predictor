# AGENTS.md

## Project overview

- PolyKlinePredictor is a research-first short-horizon crypto K-line prediction system.
- It combines Binance K-line data, Binance futures sentiment, and Polymarket Gamma/CLOB signals to study 1 / 3 / 5 bar forecasts for BTC, ETH, SOL, and XRP.
- The main runtime entry points are `app.cli`, `app.api.server`, and the Docker Compose services `api`, `data-worker`, `trainer`, and `predictor`.
- This repository is research software, not financial advice and not a live trading system by default.
- Preserve leakage-prevention and reproducibility over quick metric gains.

## Tech stack

- Language: Python 3.11+.
- API/backend: FastAPI, Uvicorn, Pydantic v2.
- Data/modeling: pandas, NumPy, scikit-learn, LightGBM, joblib.
- Storage: SQLite via project SQL schema and migration helpers; no ORM is currently used.
- External data: Binance public APIs, Polymarket Gamma API, Polymarket CLOB API, optional `py-clob-client-v2` dependency.
- Frontend: static HTML/JavaScript dashboard in `dashboard/`, using Chart.js from the page; no Node build pipeline is currently defined.
- Testing/validation: pytest, `compileall`, Docker Compose smoke checks.
- Deployment/local orchestration: Dockerfile plus `docker-compose.yml`.

## Repository layout

- `app/`: Python package for collectors, feature engineering, storage, training, inference, services, CLI, and API.
- `app/storage/schema.sql`: canonical SQLite schema for new databases.
- `app/storage/migrations.py`: runtime/idempotent migration helper for existing SQLite databases.
- `dashboard/`: static dashboard served by FastAPI.
- `scripts/`: local utilities, including synthetic sample-data bootstrap.
- `tests/`: pytest suite using synthetic/local data where possible.
- `docs/`: user, maintainer, modeling, and next-step planning documents.
- `data/`, `models/`, `run/`: runtime state mounted into Docker; only `.gitkeep` should be tracked.
- `.github/workflows/ci.yml`: CI runs Python 3.11 and 3.12 with compile, test, and smoke validation.

## Development commands

Prefer project-defined `make` targets and `python -m app.cli ...` commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Core local commands:

```bash
make init        # initialize SQLite schema
make sample      # generate synthetic BTC sample data
make features    # build BTC 5m feature rows
make train       # train BTC 5m direction and return models
make predict     # run latest BTC 5m prediction
make refresh     # collect/build/predict for BTC 5m
make smoke       # offline end-to-end validation
make api         # start FastAPI/dashboard on port 8088
make test        # run pytest
make compile     # compile Python files
```

Docker commands:

```bash
cp .env.example .env
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose logs -f --tail=200
docker compose down
```

Useful container checks:

```bash
curl -fsS http://localhost:8088/api/health
curl -fsS http://localhost:8088/api/system/status
curl -fsS http://localhost:8088/api/workers/status
docker compose exec api python -m app.cli status
docker compose exec api python -m app.cli counts
docker compose exec api python -m app.cli workers
docker compose exec api python -m app.cli sync-models
```

Important Docker note: source code is baked into the image; the Compose file only mounts `data/`, `models/`, and `run/`. After code changes, rebuild affected services before validating inside containers.

## Testing and validation

- Minimum for most Python changes: `make compile && make test`.
- End-to-end local validation: `make smoke`.
- Docker/deployment validation: `docker compose config --quiet`, then rebuild/start and run health/status checks.
- Backend/API changes: run `make test`, `make compile`, start `make api` or Docker, then check `/api/health` and relevant endpoints.
- Worker changes: run targeted unit tests, then validate `docker compose ps`, `/api/workers/status`, and relevant `app.cli` status commands in the `api` container.
- Database schema/migration changes: update both `app/storage/schema.sql` and `app/storage/migrations.py`; add/adjust tests in `tests/test_storage.py`; run `make test` and, when Docker is active, `docker compose exec api python -m app.storage.migrations`.
- Feature/training/inference changes: run `make smoke`; preserve feature-column ordering and no-label leakage; use ordered or walk-forward validation, not random shuffle splits.
- Dashboard changes: no frontend build command is currently defined; validate static files through the running API/dashboard and browser-compatible JavaScript.
- Lint/typecheck: no dedicated formatter, linter, or typecheck command is currently defined. Do not invent one; use nearby code style plus `make compile` and `make test`.

## Coding conventions

- Follow nearby code style and keep changes small, explicit, and testable.
- Use Python type hints where the surrounding module already uses them.
- Prefer deterministic tests with synthetic data. Mock external APIs instead of making live network-dependent tests.
- Keep timestamp alignment explicit. Features must only use data observable at or before the feature row's `bar_open_time`.
- Do not include label columns or future values in training features.
- In inference, respect the saved training feature-column order.
- Treat exceptions in long-running workers as operational events: record useful status/error information rather than silently exiting.
- Do not remove failing tests to make validation pass unless the user explicitly approves and the reason is documented.

## Database and migrations

- `app/storage/schema.sql` is the canonical schema for new databases.
- `app/storage/migrations.py` must keep existing databases upgradeable and idempotent.
- Use `python -m app.cli init-db` or `make init` to initialize storage.
- SQLite runtime files live under `data/` and are ignored by git.
- Do not manually edit production/runtime databases as a substitute for schema or migration changes.
- Keep migrations compatible with currently running Docker workers where possible; avoid destructive schema changes without a recovery plan.

## Security and safety boundaries

- Never commit secrets, tokens, private keys, wallet keys, exchange credentials, `.env`, production databases, logs, or private model artifacts.
- `.env.example` is the only environment file that should be tracked.
- Do not commit generated/runtime state from `data/`, `models/`, `run/`, `reports/`, caches, or virtual environments.
- Be extra careful around credentials, trading/execution code, permissions, dependency updates, and production-like configuration. This project should remain research-first unless the user explicitly scopes otherwise.
- Do not hardcode API keys or private endpoints. Use environment variables documented in `.env.example` and `docs/configuration.md`.
- Treat model outputs as experimental signals; do not add live trading behavior without explicit product, risk, and safety requirements.

## Agent workflow

- Start by confirming the repository root, reading this file, checking `git status`, and identifying any user changes before editing.
- If available in the execution environment, use `coding-tools-mcp` for repository file access and modifications.
- Before changing behavior, read the relevant code, tests, and docs. Do not rely only on filenames or memory.
- For current external best practices, use Tavily. For official framework/tool documentation, use Context7 where available. Do not invent commands that are not in this repository or verified docs.
- Make a minimal, verifiable plan, then implement the smallest coherent change.
- Prefer `ast-grep` or project-aware search for structural code searches when available; otherwise use targeted text search.
- After changes, run the narrowest relevant validation first, then broader validation when the change touches shared paths.
- Final handoff should state what changed, what was validated, what was not validated, and any remaining risks.

## Pull request / commit guidance

- Keep commits scoped and explain the motivation, not just the files changed.
- Update docs when user-facing commands, APIs, environment variables, schema, or modeling assumptions change.
- Before PR/merge, run at least `make compile` and `make test`; run `make smoke` for feature, storage, model, inference, or end-to-end changes.
- Follow the existing PR checklist in `.github/pull_request_template.md`.

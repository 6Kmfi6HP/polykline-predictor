.PHONY: help init sample features train predict refresh api test compile smoke clean

help:
	@echo "PolyKlinePredictor commands:"
	@echo "  make init      Initialize SQLite schema"
	@echo "  make sample    Generate synthetic BTC sample data"
	@echo "  make features  Build BTC 5m feature rows"
	@echo "  make train     Train BTC 5m models"
	@echo "  make predict   Run latest BTC 5m prediction"
	@echo "  make refresh   Collect/build/predict for BTC 5m"
	@echo "  make smoke     Offline end-to-end validation"
	@echo "  make api       Start FastAPI dashboard"
	@echo "  make test      Run tests"
	@echo "  make compile   Compile Python files"
	@echo "  make clean     Remove generated local state"

init:
	python -m app.cli init-db

sample:
	python scripts/bootstrap_sample_data.py --asset BTC --bars 800

features:
	python -m app.cli build-features --asset BTC --interval 5m

train:
	python -m app.cli train --asset BTC --interval 5m --kind all

predict:
	python -m app.cli predict --asset BTC --interval 5m

refresh:
	python -m app.cli refresh --asset BTC --interval 5m --polymarket

api:
	uvicorn app.api.server:app --host 0.0.0.0 --port 8088

test:
	PYTHONPATH=. python -m pytest -q

compile:
	python -m compileall app scripts tests

smoke:
	python -m app.cli init-db
	python scripts/bootstrap_sample_data.py --asset BTC --bars 800
	python -m app.cli build-features --asset BTC --interval 5m
	python -m app.cli train --asset BTC --interval 5m --kind all
	python -m app.cli predict --asset BTC --interval 5m
	PYTHONPATH=. python -m pytest -q

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	rm -f data/*.db data/*.db-shm data/*.db-wal data/*.sqlite data/*.sqlite3 run/*.log run/*.pid

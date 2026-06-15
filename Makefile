.PHONY: help init sample features train predict refresh api test compile smoke clean \
	docker-up docker-down docker-logs docker-ps docker-smoke counts status workers train-all refresh-all

help:
	@echo "PolyKlinePredictor commands:"
	@echo "  make init          Initialize SQLite schema"
	@echo "  make sample        Generate synthetic BTC sample data"
	@echo "  make features      Build BTC 5m feature rows"
	@echo "  make train         Train BTC 5m models"
	@echo "  make train-all     Run one background-trainer cycle"
	@echo "  make predict       Run latest BTC 5m prediction"
	@echo "  make refresh       Collect/build/predict for BTC 5m"
	@echo "  make refresh-all   Run one data-worker + predictor cycle"
	@echo "  make counts        Show database table counts"
	@echo "  make status        Show system status"
	@echo "  make workers       Show worker heartbeats"
	@echo "  make api           Start FastAPI dashboard"
	@echo "  make test          Run pytest"
	@echo "  make compile       Compile Python files"
	@echo "  make smoke         Offline end-to-end validation"
	@echo "  make docker-up     Build and start Docker services"
	@echo "  make docker-smoke  Validate running Docker services"
	@echo "  make clean         Remove generated local state"

init:
	python3 -m app.cli init-db

sample:
	python3 scripts/bootstrap_sample_data.py --asset BTC --bars 800

features:
	python3 -m app.cli build-features --asset BTC --interval 5m

train:
	python3 -m app.cli train --asset BTC --interval 5m --kind all --feature-set all

train-all:
	python3 -m app.cli train-all --force

predict:
	python3 -m app.cli predict --asset BTC --interval 5m

refresh:
	python3 -m app.cli refresh --asset BTC --interval 5m --polymarket

refresh-all:
	python3 -m app.cli refresh-all --backfill

counts:
	python3 -m app.cli counts

status:
	python3 -m app.cli status

workers:
	python3 -m app.cli workers

api:
	uvicorn app.api.server:app --host 0.0.0.0 --port 8088

test:
	PYTHONPATH=. python3 -m pytest -q

compile:
	python3 -m compileall app scripts tests

smoke:
	python3 -m app.cli init-db
	python3 scripts/bootstrap_sample_data.py --asset BTC --bars 800
	python3 -m app.cli build-features --asset BTC --interval 5m
	python3 -m app.cli train --asset BTC --interval 5m --kind all
	python3 -m app.cli predict --asset BTC --interval 5m
	PYTHONPATH=. python3 -m pytest -q

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f --tail=200

docker-ps:
	docker compose ps

docker-smoke:
	docker compose exec api python -m app.cli status
	docker compose exec api python -m app.cli counts
	docker compose exec api python -m app.cli workers
	docker compose exec api python -m app.cli sync-models

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	rm -f data/*.db data/*.db-shm data/*.db-wal data/*.sqlite data/*.sqlite3 run/*.log run/*.pid

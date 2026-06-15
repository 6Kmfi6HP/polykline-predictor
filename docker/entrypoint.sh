#!/usr/bin/env sh
set -eu

python -m app.cli init-db >/dev/null
python -m app.cli sync-models >/dev/null 2>&1 || true

exec "$@"

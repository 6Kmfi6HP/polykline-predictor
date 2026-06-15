from __future__ import annotations

import json
from app.storage.db import fetch_all, fetch_one


def latest_model(asset: str, interval: str, target: str):
    row = fetch_one('SELECT * FROM model_registry WHERE asset=? AND interval=? AND target=? ORDER BY created_at DESC, id DESC LIMIT 1', (asset.upper(), interval, target))
    if row:
        row['feature_columns'] = json.loads(row.get('feature_columns_json') or '[]'); row['metrics'] = json.loads(row.get('metrics_json') or '{}')
    return row


def model_performance(asset: str | None = None, interval: str | None = None):
    where = []; params = []
    if asset: where.append('asset=?'); params.append(asset.upper())
    if interval: where.append('interval=?'); params.append(interval)
    sql = 'SELECT * FROM model_registry' + ((' WHERE ' + ' AND '.join(where)) if where else '') + ' ORDER BY created_at DESC, id DESC LIMIT 100'
    rows = fetch_all(sql, params)
    for r in rows:
        r['feature_columns'] = json.loads(r.get('feature_columns_json') or '[]'); r['metrics'] = json.loads(r.get('metrics_json') or '{}')
    return rows

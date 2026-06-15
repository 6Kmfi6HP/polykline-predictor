from __future__ import annotations

import json
import time
from typing import Any

from app.config import get_settings
from app.storage.db import fetch_all, fetch_one, insert_many, upsert_many

COUNT_TABLES = [
    'crypto_klines',
    'polymarket_slots',
    'polymarket_orderbook_snapshots',
    'polymarket_clob_aggregates',
    'futures_sentiment',
    'feature_bars',
    'labels',
    'model_registry',
    'active_models',
    'predictions',
    'training_runs',
    'walk_forward_runs',
    'data_quality_events',
]

WORKER_NAMES = ('data-worker', 'trainer', 'predictor')
UNHEALTHY_STATUSES = {'error'}
DEGRADED_STATUSES = {'partial', 'locked', 'starting', 'recovered'}


def table_counts() -> dict[str, int]:
    out: dict[str, int] = {}
    for table in COUNT_TABLES:
        try:
            row = fetch_one(f'SELECT COUNT(*) AS c FROM {table}')
            out[table] = int(row['c']) if row else 0
        except Exception:
            out[table] = -1
    return out


def record_worker_heartbeat(name: str, status: str = 'ok', details: dict[str, Any] | None = None, error: str | None = None) -> None:
    upsert_many(
        'worker_heartbeats',
        [{
            'name': name,
            'status': status,
            'last_seen': int(time.time()),
            'details_json': json.dumps(details or {}, ensure_ascii=False),
            'error': error,
        }],
        ['name'],
    )


def record_quality_event(source: str, message: str, severity: str = 'error', asset: str | None = None, interval: str | None = None) -> None:
    try:
        insert_many('data_quality_events', [{
            'source': source,
            'asset': asset.upper() if asset else None,
            'interval': interval,
            'severity': severity,
            'message': message,
            'ts': int(time.time()),
        }])
    except Exception:
        pass


def worker_status() -> dict[str, Any]:
    rows = fetch_all('SELECT * FROM worker_heartbeats ORDER BY name')
    now = int(time.time())
    out: dict[str, Any] = {}
    for row in rows:
        details_raw = row.get('details_json') or '{}'
        try:
            details = json.loads(details_raw)
        except Exception:
            details = {}
        last_seen = int(row.get('last_seen') or 0)
        name = row['name']
        status = row.get('status')
        stale_after = _worker_stale_after_seconds(name, details)
        age = now - last_seen if last_seen else None
        health_status = _worker_health_status(status, age, stale_after)
        out[name] = {
            'name': name,
            'status': status,
            'last_seen': last_seen,
            'age_seconds': age,
            'stale_after_seconds': stale_after,
            'is_stale': health_status == 'stale',
            'health_status': health_status,
            'details': details,
            'error': row.get('error'),
        }
    return out


def worker_health(name: str | None = None) -> dict[str, Any]:
    workers = worker_status()
    names = (name,) if name else WORKER_NAMES
    checks: dict[str, Any] = {}
    for worker_name in names:
        row = workers.get(worker_name)
        if row is None:
            checks[worker_name] = {
                'name': worker_name,
                'health_status': 'missing',
                'healthy': False,
                'reason': 'missing worker heartbeat',
            }
            continue
        healthy = row.get('health_status') not in ('missing', 'stale', 'error')
        checks[worker_name] = {
            'name': worker_name,
            'health_status': row.get('health_status'),
            'healthy': healthy,
            'status': row.get('status'),
            'age_seconds': row.get('age_seconds'),
            'stale_after_seconds': row.get('stale_after_seconds'),
            'error': row.get('error'),
        }
    overall_ok = all(row['healthy'] for row in checks.values())
    return {'ok': overall_ok, 'workers': checks}


def _worker_health_status(status: str | None, age_seconds: int | None, stale_after_seconds: int) -> str:
    if age_seconds is None:
        return 'missing'
    if age_seconds > stale_after_seconds:
        return 'stale'
    if status in UNHEALTHY_STATUSES:
        return 'error'
    if status in DEGRADED_STATUSES:
        return 'degraded'
    if status == 'disabled':
        return 'disabled'
    return 'ok'


def _worker_stale_after_seconds(name: str, details: dict[str, Any]) -> int:
    settings = get_settings()
    grace = max(30, int(getattr(settings, 'worker_heartbeat_stale_grace_seconds', 180)))
    next_sleep = details.get('next_sleep_seconds')
    if isinstance(next_sleep, (int, float)):
        return max(60, int(next_sleep) + grace)
    if name == 'data-worker':
        return max(60, int(settings.data_refresh_seconds) + grace)
    if name == 'predictor':
        return max(60, int(settings.predict_refresh_seconds) + grace)
    if name == 'trainer':
        delay = int(getattr(settings, 'training_start_delay_seconds', 0) or 0)
        interval = int(getattr(settings, 'training_interval_seconds', 3600) or 3600)
        return max(60, delay, interval) + grace
    return max(300, grace * 2)


def data_status(asset: str | None = None, interval: str | None = None) -> dict[str, Any]:
    where = []
    params: list[Any] = []
    if asset:
        where.append('asset=?')
        params.append(asset.upper())
    if interval:
        where.append('interval=?')
        params.append(interval)
    suffix = (' WHERE ' + ' AND '.join(where)) if where else ''
    latest_kline = fetch_one(f'SELECT asset, interval, MAX(open_time) AS latest_open_time, COUNT(*) AS rows FROM crypto_klines{suffix}', params)
    latest_feature = fetch_one(f'SELECT asset, interval, MAX(bar_open_time) AS latest_bar_open_time, COUNT(*) AS rows FROM feature_bars{suffix}', params)
    latest_label = fetch_one(f'SELECT asset, interval, MAX(bar_open_time) AS latest_bar_open_time, COUNT(*) AS rows FROM labels{suffix}', params)
    recent_events = fetch_all('SELECT * FROM data_quality_events ORDER BY ts DESC, id DESC LIMIT 20')
    return {
        'klines': latest_kline,
        'features': latest_feature,
        'labels': latest_label,
        'recent_events': recent_events,
    }



def data_quality_events(limit: int = 20, severity: str | None = None) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), 200))
    if severity:
        return fetch_all(
            'SELECT * FROM data_quality_events WHERE severity=? ORDER BY ts DESC, id DESC LIMIT ?',
            (severity, limit),
        )
    return fetch_all('SELECT * FROM data_quality_events ORDER BY ts DESC, id DESC LIMIT ?', (limit,))


def training_status(asset: str | None = None, interval: str | None = None) -> dict[str, Any]:
    where = []
    params: list[Any] = []
    if asset:
        where.append('asset=?')
        params.append(asset.upper())
    if interval:
        where.append('interval=?')
        params.append(interval)
    suffix = (' WHERE ' + ' AND '.join(where)) if where else ''
    return {
        'latest_runs': fetch_all(f'SELECT * FROM training_runs{suffix} ORDER BY started_at DESC, id DESC LIMIT 20', params),
        'models': fetch_all(f'SELECT asset, interval, target, model_kind, feature_set, model_version, trained_until, created_at, metrics_json FROM model_registry{suffix} ORDER BY created_at DESC, id DESC LIMIT 50', params),
    }


def prediction_status(asset: str | None = None, interval: str | None = None) -> dict[str, Any]:
    where = []
    params: list[Any] = []
    if asset:
        where.append('asset=?')
        params.append(asset.upper())
    if interval:
        where.append('interval=?')
        params.append(interval)
    suffix = (' WHERE ' + ' AND '.join(where)) if where else ''
    row = fetch_one(f'SELECT * FROM predictions{suffix} ORDER BY ts DESC, id DESC LIMIT 1', params)
    now_ms = int(time.time() * 1000)
    age_seconds = None
    if row and row.get('ts'):
        age_seconds = max(0, int((now_ms - int(row['ts'])) / 1000))
    return {'latest': row, 'latest_age_seconds': age_seconds}


def system_status() -> dict[str, Any]:
    settings = get_settings()
    counts = table_counts()
    pred = prediction_status()
    latest_pred = pred.get('latest')
    latest_training_run = fetch_one('SELECT * FROM training_runs ORDER BY started_at DESC, id DESC LIMIT 1')
    latest_quality_event = fetch_one('SELECT * FROM data_quality_events ORDER BY ts DESC, id DESC LIMIT 1')
    return {
        'ok': True,
        'db_path': str(settings.db_path),
        'model_dir': str(settings.model_dir),
        'assets': settings.assets,
        'intervals': settings.intervals,
        'counts': counts,
        'workers': worker_status(),
        'latest_prediction': latest_pred,
        'latest_prediction_age_seconds': pred.get('latest_age_seconds'),
        'latest_training_run': latest_training_run,
        'latest_quality_event': latest_quality_event,
        'models_available': counts.get('model_registry', 0) > 0,
        'data_available': counts.get('crypto_klines', 0) > 0 and counts.get('feature_bars', 0) > 0,
    }

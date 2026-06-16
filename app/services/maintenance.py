from __future__ import annotations

import os
import time
from typing import Any

from app.config import get_settings
from app.features.clob_aggregation_store import materialize_clob_aggregates
from app.services.status import record_quality_event
from app.storage.db import connect
from app.storage.retention import RetentionConfig, cleanup_retention

RETENTION_LOCK_NAME = 'retention-cleanup'
RETENTION_LAST_RUN_NAME = 'retention-cleanup:last-run'
CLOB_AGGREGATE_LOCK_PREFIX = 'clob-aggregate-materialize'
CLOB_AGGREGATE_LAST_RUN_PREFIX = 'clob-aggregate-materialize:last-run'


def maybe_run_retention_cleanup(now: int | None = None) -> dict[str, Any]:
    settings = get_settings()
    current = int(time.time() if now is None else now)
    enabled = bool(getattr(settings, 'retention_enabled', False))
    apply_changes = bool(getattr(settings, 'retention_apply', False))
    interval_seconds = max(0, int(getattr(settings, 'retention_interval_seconds', 86_400)))
    base = {
        'enabled': enabled,
        'apply': apply_changes,
        'dry_run': not apply_changes,
        'interval_seconds': interval_seconds,
    }
    if not enabled:
        return {**base, 'status': 'skipped', 'reason': 'disabled'}

    due = retention_due(interval_seconds, current)
    if not due['due']:
        return {**base, 'status': 'skipped', 'reason': 'interval_not_elapsed', **due}

    owner = f'{os.uname().nodename}:{os.getpid()}:{current}'
    lock_ttl = max(60, int(getattr(settings, 'retention_lock_ttl_seconds', 3_600)))
    if not acquire_job_lock(RETENTION_LOCK_NAME, owner, lock_ttl, current):
        return {**base, 'status': 'locked', 'reason': 'lock_held', 'lock_name': RETENTION_LOCK_NAME}

    mark_retention_attempt(current, 'running')
    try:
        cleanup = cleanup_retention(config=RetentionConfig.from_settings(), dry_run=not apply_changes, now=current)
        finished = int(time.time())
        mark_retention_attempt(finished, 'applied' if apply_changes else 'dry_run')
        return {**base, 'status': 'ok', 'started_at': current, 'finished_at': finished, 'cleanup': cleanup}
    except Exception as exc:
        finished = int(time.time())
        msg = f'{type(exc).__name__}: {exc}'
        mark_retention_attempt(finished, 'error')
        record_quality_event('retention_cleanup', msg)
        return {**base, 'status': 'error', 'started_at': current, 'finished_at': finished, 'error': msg}
    finally:
        release_job_lock(RETENTION_LOCK_NAME, owner)

def maybe_run_clob_aggregate_materialize(asset: str, interval: str, now: int | None = None) -> dict[str, Any]:
    settings = get_settings()
    asset_key = asset.upper()
    current = int(time.time() if now is None else now)
    enabled = bool(getattr(settings, 'clob_aggregate_materialize_enabled', False))
    apply_changes = bool(getattr(settings, 'clob_aggregate_materialize_apply', False))
    interval_seconds = max(0, int(getattr(settings, 'clob_aggregate_materialize_interval_seconds', 86_400)))
    limit_bars = max(1, int(getattr(settings, 'clob_aggregate_materialize_limit_bars', 288)))
    snapshot_limit = max(1, int(getattr(settings, 'clob_aggregate_materialize_snapshot_limit', 10_000)))
    base = {
        'asset': asset_key,
        'interval': interval,
        'enabled': enabled,
        'apply': apply_changes,
        'dry_run': not apply_changes,
        'interval_seconds': interval_seconds,
        'limit_bars': limit_bars,
        'snapshot_limit': snapshot_limit,
    }
    if not enabled:
        return {**base, 'status': 'skipped', 'reason': 'disabled'}

    due = clob_aggregate_due(asset_key, interval, interval_seconds, current)
    if not due['due']:
        return {**base, 'status': 'skipped', 'reason': 'interval_not_elapsed', **due}

    lock_name = clob_aggregate_lock_name(asset_key, interval)
    owner = f'{os.uname().nodename}:{os.getpid()}:{current}'
    lock_ttl = max(60, int(getattr(settings, 'clob_aggregate_materialize_lock_ttl_seconds', 3_600)))
    if not acquire_job_lock(lock_name, owner, lock_ttl, current):
        return {**base, 'status': 'locked', 'reason': 'lock_held', 'lock_name': lock_name}

    mark_clob_aggregate_attempt(asset_key, interval, current, 'running')
    try:
        materialize = materialize_clob_aggregates(
            asset_key,
            interval,
            limit_bars=limit_bars,
            snapshot_limit=snapshot_limit,
            apply=apply_changes,
        )
        finished = int(time.time())
        mark_clob_aggregate_attempt(asset_key, interval, finished, 'applied' if apply_changes else 'dry_run')
        return {**base, 'status': 'ok', 'started_at': current, 'finished_at': finished, 'materialize': materialize}
    except Exception as exc:
        finished = int(time.time())
        msg = f'{type(exc).__name__}: {exc}'
        mark_clob_aggregate_attempt(asset_key, interval, finished, 'error')
        record_quality_event('clob_aggregate_materialize', msg, asset=asset_key, interval=interval)
        return {**base, 'status': 'error', 'started_at': current, 'finished_at': finished, 'error': msg}
    finally:
        release_job_lock(lock_name, owner)


def clob_aggregate_lock_name(asset: str, interval: str) -> str:
    return f'{CLOB_AGGREGATE_LOCK_PREFIX}:{asset.upper()}:{interval}'


def clob_aggregate_last_run_name(asset: str, interval: str) -> str:
    return f'{CLOB_AGGREGATE_LAST_RUN_PREFIX}:{asset.upper()}:{interval}'


def clob_aggregate_due(asset: str, interval: str, interval_seconds: int, now: int) -> dict[str, Any]:
    last_started_at = latest_clob_aggregate_started_at(asset, interval)
    if last_started_at is None or interval_seconds <= 0:
        return {'due': True, 'last_started_at': last_started_at, 'next_due_at': None}
    next_due_at = int(last_started_at) + int(interval_seconds)
    return {'due': int(now) >= next_due_at, 'last_started_at': int(last_started_at), 'next_due_at': next_due_at}


def latest_clob_aggregate_started_at(asset: str, interval: str) -> int | None:
    with connect() as conn:
        row = conn.execute('SELECT locked_at FROM job_locks WHERE name=?', (clob_aggregate_last_run_name(asset, interval),)).fetchone()
    if not row or row['locked_at'] is None:
        return None
    return int(row['locked_at'])


def mark_clob_aggregate_attempt(asset: str, interval: str, started_at: int, status: str) -> None:
    with connect() as conn:
        conn.execute(
            '''INSERT INTO job_locks(name, locked_at, owner) VALUES(?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET locked_at=excluded.locked_at, owner=excluded.owner''',
            (clob_aggregate_last_run_name(asset, interval), int(started_at), status),
        )
        conn.commit()


def retention_due(interval_seconds: int, now: int) -> dict[str, Any]:
    last_started_at = latest_retention_started_at()
    if last_started_at is None or interval_seconds <= 0:
        return {'due': True, 'last_started_at': last_started_at, 'next_due_at': None}
    next_due_at = int(last_started_at) + int(interval_seconds)
    return {'due': int(now) >= next_due_at, 'last_started_at': int(last_started_at), 'next_due_at': next_due_at}


def latest_retention_started_at() -> int | None:
    with connect() as conn:
        row = conn.execute('SELECT locked_at FROM job_locks WHERE name=?', (RETENTION_LAST_RUN_NAME,)).fetchone()
    if not row or row['locked_at'] is None:
        return None
    return int(row['locked_at'])


def mark_retention_attempt(started_at: int, status: str) -> None:
    with connect() as conn:
        conn.execute(
            '''INSERT INTO job_locks(name, locked_at, owner) VALUES(?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET locked_at=excluded.locked_at, owner=excluded.owner''',
            (RETENTION_LAST_RUN_NAME, int(started_at), status),
        )
        conn.commit()


def acquire_job_lock(name: str, owner: str, ttl_seconds: int, now: int | None = None) -> bool:
    current = int(time.time() if now is None else now)
    with connect() as conn:
        row = conn.execute('SELECT locked_at FROM job_locks WHERE name=?', (name,)).fetchone()
        if row and current - int(row['locked_at']) < int(ttl_seconds):
            return False
        conn.execute(
            '''INSERT INTO job_locks(name, locked_at, owner) VALUES(?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET locked_at=excluded.locked_at, owner=excluded.owner''',
            (name, current, owner),
        )
        conn.commit()
        return True


def release_job_lock(name: str, owner: str) -> None:
    with connect() as conn:
        conn.execute('DELETE FROM job_locks WHERE name=? AND owner=?', (name, owner))
        conn.commit()

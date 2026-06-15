from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.storage.db import connect

SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class RetentionConfig:
    prediction_days: int = 30
    orderbook_days: int = 7
    data_quality_days: int = 30
    data_quality_max_rows: int = 1_000
    model_keep_recent: int = 3

    @classmethod
    def from_settings(cls) -> 'RetentionConfig':
        settings = get_settings()
        return cls(
            prediction_days=int(getattr(settings, 'retention_prediction_days', 30)),
            orderbook_days=int(getattr(settings, 'retention_orderbook_days', 7)),
            data_quality_days=int(getattr(settings, 'retention_data_quality_days', 30)),
            data_quality_max_rows=int(getattr(settings, 'retention_data_quality_max_rows', 1_000)),
            model_keep_recent=int(getattr(settings, 'retention_model_keep_recent', 3)),
        )


def cleanup_retention(
    *,
    config: RetentionConfig | None = None,
    dry_run: bool = True,
    now: int | None = None,
    db_path: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    cfg = config or RetentionConfig.from_settings()
    current = int(now or time.time())
    model_base = Path(model_dir) if model_dir is not None else get_settings().model_dir
    result: dict[str, Any] = {
        'dry_run': bool(dry_run),
        'now': current,
        'config': cfg.__dict__,
        'tables': {},
        'models': {},
    }
    with connect(db_path) as conn:
        result['tables']['predictions'] = _cleanup_predictions(conn, _cutoff_ms(current, cfg.prediction_days), dry_run)
        result['tables']['polymarket_orderbook_snapshots'] = _cleanup_by_cutoff(
            conn,
            table='polymarket_orderbook_snapshots',
            column='ts',
            cutoff=_cutoff_seconds(current, cfg.orderbook_days),
            dry_run=dry_run,
        )
        result['tables']['polymarket_clob_aggregates'] = _cleanup_by_cutoff(
            conn,
            table='polymarket_clob_aggregates',
            column='feature_cutoff_ms',
            cutoff=_cutoff_ms(current, cfg.orderbook_days),
            dry_run=dry_run,
        )
        result['tables']['data_quality_events'] = _cleanup_quality_events(
            conn,
            cutoff=_cutoff_seconds(current, cfg.data_quality_days),
            max_rows=max(0, cfg.data_quality_max_rows),
            dry_run=dry_run,
        )
        result['models'] = _cleanup_models(conn, model_base, max(0, cfg.model_keep_recent), dry_run)
        if not dry_run:
            conn.commit()
    return result


def _cutoff_seconds(now: int, days: int) -> int:
    return int(now - max(0, days) * SECONDS_PER_DAY)


def _cutoff_ms(now: int, days: int) -> int:
    return _cutoff_seconds(now, days) * 1_000


def _cleanup_predictions(conn, cutoff: int, dry_run: bool) -> dict[str, Any]:
    rows = conn.execute('SELECT id, asset, interval, ts FROM predictions ORDER BY asset, interval, ts DESC, id DESC').fetchall()
    latest_ids: set[int] = set()
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row['asset'], row['interval'])
        if key not in seen:
            latest_ids.add(int(row['id']))
            seen.add(key)
    ids = [int(row['id']) for row in rows if int(row['ts'] or 0) < cutoff and int(row['id']) not in latest_ids]
    deleted = _delete_ids(conn, 'predictions', ids, dry_run)
    return {'cutoff_ts_ms': cutoff, 'matched': len(ids), 'deleted': deleted, 'latest_rows_preserved': len(latest_ids)}


def _cleanup_by_cutoff(conn, *, table: str, column: str, cutoff: int, dry_run: bool) -> dict[str, Any]:
    ids = [int(row['id']) for row in conn.execute(f'SELECT id FROM {table} WHERE {column} < ?', (cutoff,)).fetchall()]
    deleted = _delete_ids(conn, table, ids, dry_run)
    return {'cutoff_ts': cutoff, 'matched': len(ids), 'deleted': deleted}


def _cleanup_quality_events(conn, *, cutoff: int, max_rows: int, dry_run: bool) -> dict[str, Any]:
    keep_ids = {
        int(row['id'])
        for row in conn.execute('SELECT id FROM data_quality_events ORDER BY ts DESC, id DESC LIMIT ?', (max_rows,)).fetchall()
    } if max_rows else set()
    rows = conn.execute('SELECT id, ts FROM data_quality_events').fetchall()
    ids = [int(row['id']) for row in rows if int(row['ts'] or 0) < cutoff or int(row['id']) not in keep_ids]
    deleted = _delete_ids(conn, 'data_quality_events', ids, dry_run)
    return {'cutoff_ts': cutoff, 'max_rows': max_rows, 'matched': len(ids), 'deleted': deleted, 'rows_preserved_by_count': len(keep_ids)}


def _cleanup_models(conn, model_dir: Path, keep_recent: int, dry_run: bool) -> dict[str, Any]:
    rows = [dict(row) for row in conn.execute('SELECT * FROM model_registry ORDER BY created_at DESC, id DESC').fetchall()]
    active = {
        (row['asset'], row['interval'], row['target'], row['model_version'])
        for row in conn.execute('SELECT asset, interval, target, model_version FROM active_models').fetchall()
    }
    kept_ids: set[int] = set()
    kept_paths: set[Path] = set()
    counts: dict[tuple[str, str, str], int] = {}
    for row in rows:
        key = (row['asset'], row['interval'], row['target'])
        model_key = (*key, row['model_version'])
        keep = model_key in active or counts.get(key, 0) < keep_recent
        if keep:
            kept_ids.add(int(row['id']))
            path = _safe_artifact_path(row.get('artifact_path'), model_dir)
            if path:
                kept_paths.add(path)
            if model_key not in active:
                counts[key] = counts.get(key, 0) + 1
    stale_rows = [row for row in rows if int(row['id']) not in kept_ids]
    stale_ids = [int(row['id']) for row in stale_rows]
    artifact_candidates: set[Path] = set()
    skipped_artifacts: list[str] = []
    for row in stale_rows:
        path = _safe_artifact_path(row.get('artifact_path'), model_dir)
        if path is None:
            raw = row.get('artifact_path')
            if raw:
                skipped_artifacts.append(str(raw))
            continue
        if path not in kept_paths and path.exists():
            artifact_candidates.add(path)
    registry_deleted = _delete_ids(conn, 'model_registry', stale_ids, dry_run)
    artifact_deleted = 0
    if not dry_run:
        for path in sorted(artifact_candidates):
            try:
                path.unlink()
                artifact_deleted += 1
            except FileNotFoundError:
                pass
    return {
        'keep_recent_per_target': keep_recent,
        'active_model_rows': len(active),
        'registry_rows_matched': len(stale_ids),
        'registry_rows_deleted': registry_deleted,
        'artifact_files_matched': len(artifact_candidates),
        'artifact_files_deleted': artifact_deleted,
        'skipped_artifacts': skipped_artifacts[:20],
    }


def _delete_ids(conn, table: str, ids: list[int], dry_run: bool) -> int:
    if not ids:
        return 0
    if dry_run:
        return 0
    deleted = 0
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        placeholders = ','.join(['?'] * len(chunk))
        cur = conn.execute(f'DELETE FROM {table} WHERE id IN ({placeholders})', chunk)
        deleted += int(cur.rowcount or 0)
    return deleted


def _safe_artifact_path(raw: Any, model_dir: Path) -> Path | None:
    if not raw:
        return None
    base = model_dir.resolve()
    candidate = Path(str(raw))
    if not candidate.is_absolute():
        candidate = (Path.cwd() / candidate).resolve()
    else:
        candidate = candidate.resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    return candidate

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import joblib

from app.config import get_settings
from app.storage.db import connect, fetch_all, fetch_one, upsert_many

_ARTIFACT_RE = re.compile(
    r'^(?P<asset>[A-Z]+)_(?P<interval>[^_]+)_(?P<target>future_(?:direction|return)_\d+)_(?P<feature_set>.+)_(?P<version>\d+)\.joblib$'
)


def latest_model(asset: str, interval: str, target: str, exclude_model_version: str | None = None):
    asset = asset.upper()
    where_extra = ' AND model_version != ?' if exclude_model_version else ''
    params = (asset, interval, target, exclude_model_version) if exclude_model_version else (asset, interval, target)
    row = fetch_one(
        f"""SELECT * FROM model_registry
           WHERE asset=? AND interval=? AND target=?{where_extra}
           ORDER BY (trained_until IS NOT NULL) DESC, created_at DESC, id DESC
           LIMIT 1""",
        params,
    )
    if not row and not exclude_model_version:
        row = _latest_model_from_artifacts(asset, interval, target)
    elif not row and exclude_model_version:
        sync_model_registry_from_artifacts()
        row = fetch_one(
            f"""SELECT * FROM model_registry
               WHERE asset=? AND interval=? AND target=?{where_extra}
               ORDER BY (trained_until IS NOT NULL) DESC, created_at DESC, id DESC
               LIMIT 1""",
            params,
        )
    if row:
        row['feature_columns'] = json.loads(row.get('feature_columns_json') or '[]')
        row['metrics'] = json.loads(row.get('metrics_json') or '{}')
    return row


def active_model(asset: str, interval: str, target: str) -> dict[str, Any] | None:
    asset = asset.upper()
    row = fetch_one(
        """SELECT * FROM active_models
           WHERE asset=? AND interval=? AND target=?
           LIMIT 1""",
        (asset, interval, target),
    )
    if row:
        row['metrics'] = _json_loads(row.get('metrics_json'), {})
        row['baseline_metrics'] = _json_loads(row.get('baseline_metrics_json'), {})
        _attach_active_artifact(row)
    return row


def _attach_active_artifact(row: dict[str, Any]) -> None:
    registry_row = fetch_one(
        'SELECT * FROM model_registry WHERE asset=? AND interval=? AND target=? AND model_version=? LIMIT 1',
        (row['asset'], row['interval'], row['target'], row['model_version']),
    )
    if not registry_row:
        return
    row['model_kind'] = registry_row.get('model_kind')
    row['artifact_path'] = registry_row.get('artifact_path')
    row['feature_columns_json'] = registry_row.get('feature_columns_json')
    row['feature_columns'] = _json_loads(registry_row.get('feature_columns_json'), [])
    row['registry_metrics'] = _json_loads(registry_row.get('metrics_json'), {})
    row['trained_until'] = registry_row.get('trained_until')
    row['created_at'] = registry_row.get('created_at')
    row['registry_id'] = registry_row.get('id')


def promote_active_model(
    asset: str,
    interval: str,
    target: str,
    model_version: str,
    feature_set: str,
    *,
    selection_status: str = 'promoted',
    selection_reason: str | None = None,
    metrics: dict[str, Any] | None = None,
    baseline_metrics: dict[str, Any] | None = None,
    selected_at: int | None = None,
) -> dict[str, Any] | None:
    if not model_version:
        raise ValueError('model_version is required')
    if not feature_set:
        raise ValueError('feature_set is required')
    row = {
        'asset': asset.upper(),
        'interval': interval,
        'target': target,
        'model_version': model_version,
        'feature_set': feature_set,
        'selected_at': int(selected_at or time.time()),
        'selection_status': selection_status,
        'selection_reason': selection_reason,
        'metrics_json': json.dumps(metrics or {}, ensure_ascii=False),
        'baseline_metrics_json': json.dumps(baseline_metrics or {}, ensure_ascii=False),
    }
    upsert_many('active_models', [row], ['asset', 'interval', 'target'])
    return active_model(asset, interval, target)


def model_performance(asset: str | None = None, interval: str | None = None):
    where = []
    params: list[Any] = []
    if asset:
        where.append('asset=?')
        params.append(asset.upper())
    if interval:
        where.append('interval=?')
        params.append(interval)
    sql = 'SELECT * FROM model_registry' + ((' WHERE ' + ' AND '.join(where)) if where else '') + ' ORDER BY (trained_until IS NOT NULL) DESC, created_at DESC, id DESC LIMIT 100'
    rows = fetch_all(sql, params)
    if not rows:
        sync_model_registry_from_artifacts()
        rows = fetch_all(sql, params)
    for r in rows:
        r['feature_columns'] = json.loads(r.get('feature_columns_json') or '[]')
        r['metrics'] = json.loads(r.get('metrics_json') or '{}')
    return rows


def model_feature_importance(
    asset: str | None = None,
    interval: str | None = None,
    target: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), 200))
    where = []
    params: list[Any] = []
    if asset:
        where.append('asset=?')
        params.append(asset.upper())
    if interval:
        where.append('interval=?')
        params.append(interval)
    if target:
        where.append('target=?')
        params.append(target)
    suffix = (' WHERE ' + ' AND '.join(where)) if where else ''
    rows = fetch_all(
        f'''SELECT asset, interval, target, model_kind, feature_set, model_version,
                  trained_until, created_at, metrics_json
            FROM model_registry{suffix}
            ORDER BY (trained_until IS NOT NULL) DESC, created_at DESC, id DESC
            LIMIT ?''',
        (*params, limit),
    )
    if not rows:
        sync_model_registry_from_artifacts()
        rows = fetch_all(
            f'''SELECT asset, interval, target, model_kind, feature_set, model_version,
                      trained_until, created_at, metrics_json
                FROM model_registry{suffix}
                ORDER BY (trained_until IS NOT NULL) DESC, created_at DESC, id DESC
                LIMIT ?''',
            (*params, limit),
        )
    out = []
    for row in rows:
        metrics = _json_loads(row.get('metrics_json'), {})
        importance = metrics.get('top_feature_importance') or metrics.get('feature_importance') or []
        out.append({
            'asset': row.get('asset'),
            'interval': row.get('interval'),
            'target': row.get('target'),
            'model_kind': row.get('model_kind'),
            'feature_set': row.get('feature_set'),
            'model_version': row.get('model_version'),
            'trained_until': row.get('trained_until'),
            'created_at': row.get('created_at'),
            'best_iteration': metrics.get('best_iteration'),
            'top_feature_importance': importance[:limit] if isinstance(importance, list) else [],
        })
    return out


def sync_model_registry_from_artifacts() -> int:
    """Rebuild model_registry rows from persisted joblib artifacts.

    This is intentionally idempotent. It fixes the common Docker/runtime case where
    data/app.db is recreated or replaced but models/ still contains trained models.
    """
    settings = get_settings()
    clean_legacy_model_registry_versions()
    rows: list[dict[str, Any]] = []
    for artifact in settings.model_dir.rglob('*.joblib'):
        meta = _artifact_metadata(artifact)
        if meta:
            rows.append(meta)
    if not rows:
        return 0
    inserted = upsert_many('model_registry', rows, ['asset', 'interval', 'target', 'model_version'])
    clean_legacy_model_registry_versions()
    return inserted


def clean_legacy_model_registry_versions() -> int:
    """Delete legacy numeric-only model_version rows created by older sync code.

    Real training versions are full artifact stems like
    BTC_5m_future_direction_1_all_1781501217. Numeric-only versions make the
    registry noisy and can confuse status pages even though the artifact path is
    the same.
    """
    rows = fetch_all('SELECT id, model_version FROM model_registry')
    ids = [int(r['id']) for r in rows if str(r.get('model_version') or '').isdigit()]
    if not ids:
        return 0
    placeholders = ','.join(['?'] * len(ids))
    with connect() as conn:
        cur = conn.execute(f'DELETE FROM model_registry WHERE id IN ({placeholders})', ids)
        conn.commit()
        return int(cur.rowcount or 0)


def _latest_model_from_artifacts(asset: str, interval: str, target: str) -> dict[str, Any] | None:
    sync_model_registry_from_artifacts()
    row = fetch_one(
        """SELECT * FROM model_registry
           WHERE asset=? AND interval=? AND target=?
           ORDER BY (trained_until IS NOT NULL) DESC, created_at DESC, id DESC
           LIMIT 1""",
        (asset, interval, target),
    )
    return row


def _artifact_metadata(path: Path) -> dict[str, Any] | None:
    m = _ARTIFACT_RE.match(path.name)
    if not m:
        return None
    target = m.group('target')
    model_kind = 'direction' if 'direction' in target else 'return'
    try:
        bundle = joblib.load(path)
        feature_columns = list(bundle.get('feature_columns') or []) if isinstance(bundle, dict) else []
        metrics = bundle.get('metrics') if isinstance(bundle, dict) else None
        trained_until = bundle.get('trained_until') if isinstance(bundle, dict) else None
    except Exception as exc:
        feature_columns = []
        metrics = {'artifact_load_error': f'{type(exc).__name__}: {exc}'}
        trained_until = None
    created_at = int(path.stat().st_mtime)
    # Keep a relative path so it works both on the host project and inside /app in Docker.
    try:
        artifact_path = str(path.relative_to(Path.cwd()))
    except ValueError:
        artifact_path = str(path)
    return {
        'asset': m.group('asset'),
        'interval': m.group('interval'),
        'target': target,
        'model_kind': model_kind,
        'feature_set': m.group('feature_set'),
        'model_version': path.stem,
        'artifact_path': artifact_path,
        'feature_columns_json': json.dumps(feature_columns),
        'metrics_json': json.dumps(metrics or {}),
        'trained_until': int(trained_until) if trained_until else None,
        'created_at': created_at or int(time.time()),
    }


def _json_loads(raw: Any, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default

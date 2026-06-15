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


def latest_model(asset: str, interval: str, target: str):
    asset = asset.upper()
    row = fetch_one(
        """SELECT * FROM model_registry
           WHERE asset=? AND interval=? AND target=?
           ORDER BY (trained_until IS NOT NULL) DESC, created_at DESC, id DESC
           LIMIT 1""",
        (asset, interval, target),
    )
    if not row:
        row = _latest_model_from_artifacts(asset, interval, target)
    if row:
        row['feature_columns'] = json.loads(row.get('feature_columns_json') or '[]')
        row['metrics'] = json.loads(row.get('metrics_json') or '{}')
    return row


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

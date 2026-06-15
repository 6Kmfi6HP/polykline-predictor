from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Mapping

from app.config import INTERVAL_MS
from app.features.clob_aggregation import DEFAULT_WINDOWS_MS, aggregate_clob_features
from app.features.clob_aggregation_preview import _recent_bars, _recent_snapshots, snapshots_to_normalized_events
from app.storage.db import upsert_many

CONFLICT_COLUMNS = ['asset', 'interval', 'horizon_minutes', 'token_id', 'feature_cutoff_ms']


def materialize_clob_aggregates(
    asset: str,
    interval: str = '5m',
    *,
    horizon_minutes: int | None = None,
    limit_bars: int = 288,
    snapshot_limit: int = 10_000,
    apply: bool = False,
    windows_ms: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    asset = asset.upper()
    interval_ms = int(INTERVAL_MS.get(interval, 300_000))
    horizon = int(horizon_minutes or interval_ms / 60_000)
    windows = dict(windows_ms or DEFAULT_WINDOWS_MS)
    bars = _recent_bars(asset, interval, max(1, int(limit_bars)))
    if not bars:
        return _result(asset, interval, horizon, windows, 'no_bars', [], 0, apply)
    max_cutoff_ms = max(int(row['open_time']) + interval_ms for row in bars)
    snapshots = _recent_snapshots(asset, horizon, int(max_cutoff_ms / 1000), max(1, int(snapshot_limit)))
    rows = build_clob_aggregate_rows(asset, interval, horizon, bars, snapshots, interval_ms, windows)
    written = upsert_many('polymarket_clob_aggregates', rows, CONFLICT_COLUMNS) if apply and rows else 0
    status = 'ok' if rows else ('no_snapshots' if not snapshots else 'no_visible_snapshots')
    result = _result(asset, interval, horizon, windows, status, rows, len(snapshots), apply)
    result['written'] = written
    return result


def build_clob_aggregate_rows(
    asset: str,
    interval: str,
    horizon_minutes: int,
    bars: list[dict[str, Any]],
    snapshots: list[dict[str, Any]],
    interval_ms: int,
    windows_ms: Mapping[str, int],
) -> list[dict[str, Any]]:
    grouped = _group_snapshots(snapshots)
    rows: list[dict[str, Any]] = []
    for bar in bars:
        bar_open = int(bar['open_time'])
        cutoff = bar_open + int(interval_ms)
        for (slot_ts, token_id), group in grouped.items():
            visible = _visible_snapshots(group, cutoff)
            if not visible:
                continue
            events = snapshots_to_normalized_events(visible)
            features = aggregate_clob_features(events, feature_cutoff_ms=cutoff, windows_ms=windows_ms)
            rows.append({
                'asset': asset.upper(),
                'interval': interval,
                'horizon_minutes': int(horizon_minutes),
                'slot_ts': slot_ts,
                'token_id': token_id,
                'bar_open_time': bar_open,
                'feature_cutoff_ms': cutoff,
                'windows_json': json.dumps(dict(windows_ms), sort_keys=True),
                'features_json': json.dumps(features, sort_keys=True),
                'non_null_feature_count': sum(1 for value in features.values() if value is not None),
                'source_snapshot_count': len(visible),
                'source_start_ts': int(visible[0]['ts']),
                'source_end_ts': int(visible[-1]['ts']),
            })
    return rows


def _group_snapshots(rows: list[dict[str, Any]]) -> dict[tuple[int | None, str], list[dict[str, Any]]]:
    grouped: dict[tuple[int | None, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        token_id = str(row.get('token_id') or '')
        if not token_id:
            continue
        slot_ts = _int_or_none(row.get('slot_ts'))
        grouped[(slot_ts, token_id)].append(row)
    return {key: sorted(value, key=lambda row: (int(row['ts']), int(row.get('id') or 0))) for key, value in grouped.items()}


def _visible_snapshots(rows: list[dict[str, Any]], cutoff_ms: int) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        source_ts = _int_or_none(row.get('ts'))
        if source_ts is None or source_ts * 1_000 > cutoff_ms:
            continue
        slot_ts = _int_or_none(row.get('slot_ts'))
        if slot_ts is not None and slot_ts * 1_000 < cutoff_ms:
            continue
        out.append(row)
    return out


def _result(
    asset: str,
    interval: str,
    horizon_minutes: int,
    windows_ms: Mapping[str, int],
    status: str,
    rows: list[dict[str, Any]],
    snapshot_count: int,
    apply: bool,
) -> dict[str, Any]:
    return {
        'asset': asset,
        'interval': interval,
        'horizon_minutes': horizon_minutes,
        'status': status,
        'bar_count': len({row['bar_open_time'] for row in rows}),
        'snapshot_count': snapshot_count,
        'aggregate_row_count': len(rows),
        'windows_ms': dict(windows_ms),
        'dry_run': not apply,
        'writes': bool(apply),
        'written': 0,
        'rows': rows,
    }


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

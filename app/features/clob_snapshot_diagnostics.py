from __future__ import annotations

from typing import Any, Mapping

from app.config import INTERVAL_MS
from app.features.clob_aggregation import DEFAULT_WINDOWS_MS
from app.features.clob_aggregation_preview import _recent_bars
from app.features.clob_snapshot_recommendation import summarize_snapshot_cutoff_diagnostics
from app.storage.db import fetch_all


def clob_snapshot_cutoff_offsets(
    asset: str,
    interval: str = '5m',
    *,
    horizon_minutes: int | None = None,
    limit_bars: int = 288,
    snapshot_limit: int = 10_000,
    windows_ms: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    asset_key = asset.upper()
    interval_ms = int(INTERVAL_MS.get(interval, 300_000))
    horizon = int(horizon_minutes or interval_ms / 60_000)
    windows = dict(windows_ms or DEFAULT_WINDOWS_MS)
    bars = _recent_bars(asset_key, interval, max(1, int(limit_bars)))
    if not bars:
        return _with_summary(_base(asset_key, interval, horizon, windows, 'no_bars', [], 0))

    max_cutoff_ms = max(int(row['open_time']) + interval_ms for row in bars)
    snapshots = _recent_snapshots_for_diagnostics(
        asset_key,
        horizon,
        int(max_cutoff_ms / 1000) + max(1, int(interval_ms / 1000)),
        max(1, int(snapshot_limit)),
    )
    rows = [_bar_offsets(row, snapshots, interval_ms, windows) for row in bars]
    status = 'ok' if snapshots and any(row['nearest_before_cutoff_ms'] is not None for row in rows) else 'no_visible_before_snapshots'
    if not snapshots:
        status = 'no_snapshots'
    result = _base(asset_key, interval, horizon, windows, status, rows, len(snapshots))
    before_lags = [row['nearest_before_cutoff_ms'] for row in rows if row['nearest_before_cutoff_ms'] is not None]
    after_lags = [row['nearest_after_cutoff_ms'] for row in rows if row['nearest_after_cutoff_ms'] is not None]
    result.update({
        'matched_bar_count': len(before_lags),
        'nearest_before_cutoff_ms': _stats(before_lags),
        'nearest_after_cutoff_ms': _stats(after_lags),
        'offset_ms': {
            'nearest_before': _stats([-int(value) for value in before_lags]),
            'nearest_after': _stats(after_lags),
        },
        'window_coverage': _window_coverage(rows, windows),
        'latest_bar': _latest_bar(rows),
    })
    return _with_summary(result)


def _with_summary(result: dict[str, Any]) -> dict[str, Any]:
    result.update(summarize_snapshot_cutoff_diagnostics(result))
    return result

def _recent_snapshots_for_diagnostics(asset: str, horizon_minutes: int, max_ts: int, limit: int) -> list[dict[str, Any]]:
    rows = fetch_all(
        '''SELECT * FROM polymarket_orderbook_snapshots
           WHERE asset=? AND COALESCE(horizon_minutes, ?) = ? AND ts <= ?
           ORDER BY ts DESC, id DESC LIMIT ?''',
        (asset, horizon_minutes, horizon_minutes, max_ts, limit),
    )
    return sorted(rows, key=lambda row: (_int_or_zero(row.get('ts')), _int_or_zero(row.get('id'))))


def _bar_offsets(
    bar: Mapping[str, Any],
    snapshots: list[dict[str, Any]],
    interval_ms: int,
    windows: Mapping[str, int],
) -> dict[str, Any]:
    bar_open = int(bar['open_time'])
    cutoff = bar_open + int(interval_ms)
    before_visible: list[tuple[int, dict[str, Any]]] = []
    before_raw_count = 0
    after: list[tuple[int, dict[str, Any]]] = []
    closed_before_count = 0
    window_rows = {
        label: {'visible_count': 0, 'raw_before_count': 0, 'closed_slot_count': 0, 'after_count': 0}
        for label in windows
    }

    for snapshot in snapshots:
        source_ts = _int_or_none(snapshot.get('ts'))
        if source_ts is None:
            continue
        source_ms = source_ts * 1_000
        if source_ms <= cutoff:
            before_raw_count += 1
            is_closed = _slot_closed(snapshot, cutoff)
            if is_closed:
                closed_before_count += 1
            else:
                before_visible.append((source_ms, snapshot))
            for label, window_ms in windows.items():
                if cutoff - int(window_ms) < source_ms <= cutoff:
                    window_rows[label]['raw_before_count'] += 1
                    if is_closed:
                        window_rows[label]['closed_slot_count'] += 1
                    else:
                        window_rows[label]['visible_count'] += 1
        else:
            after.append((source_ms, snapshot))
            for label, window_ms in windows.items():
                if cutoff < source_ms <= cutoff + int(window_ms):
                    window_rows[label]['after_count'] += 1

    nearest_before = max(before_visible, key=lambda item: item[0], default=None)
    nearest_after = min(after, key=lambda item: item[0], default=None)
    nearest_before_ms = cutoff - nearest_before[0] if nearest_before else None
    nearest_after_ms = nearest_after[0] - cutoff if nearest_after else None
    return {
        'bar_open_time': bar_open,
        'feature_cutoff_ms': cutoff,
        'visible_snapshot_count': len(before_visible),
        'before_cutoff_snapshot_count': before_raw_count,
        'closed_slot_before_count': closed_before_count,
        'after_cutoff_snapshot_count': len(after),
        'nearest_before_source_ts_ms': nearest_before[0] if nearest_before else None,
        'nearest_before_cutoff_ms': nearest_before_ms,
        'nearest_after_source_ts_ms': nearest_after[0] if nearest_after else None,
        'nearest_after_cutoff_ms': nearest_after_ms,
        'windows': window_rows,
    }


def _slot_closed(snapshot: Mapping[str, Any], cutoff_ms: int) -> bool:
    slot_ts = _int_or_none(snapshot.get('slot_ts'))
    return slot_ts is not None and slot_ts * 1_000 < cutoff_ms


def _window_coverage(rows: list[dict[str, Any]], windows: Mapping[str, int]) -> dict[str, dict[str, Any]]:
    total = len(rows)
    out: dict[str, dict[str, Any]] = {}
    for label, window_ms in windows.items():
        visible = sum(1 for row in rows if row['windows'][label]['visible_count'] > 0)
        closed = sum(1 for row in rows if row['windows'][label]['visible_count'] == 0 and row['windows'][label]['closed_slot_count'] > 0)
        after = sum(1 for row in rows if row['windows'][label]['visible_count'] == 0 and row['windows'][label]['after_count'] > 0)
        outside = sum(
            1
            for row in rows
            if row['windows'][label]['visible_count'] == 0 and row['nearest_before_cutoff_ms'] is not None
        )
        none = sum(
            1
            for row in rows
            if row['windows'][label]['visible_count'] == 0
            and row['nearest_before_cutoff_ms'] is None
            and row['windows'][label]['after_count'] == 0
        )
        out[label] = {
            'window_ms': int(window_ms),
            'visible_bar_count': visible,
            'visible_coverage': _ratio(visible, total),
            'closed_slot_bar_count': closed,
            'after_only_bar_count': after,
            'before_outside_only_bar_count': outside,
            'no_near_snapshot_bar_count': none,
        }
    return out


def _latest_bar(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    row = rows[-1]
    return {
        'bar_open_time': row['bar_open_time'],
        'feature_cutoff_ms': row['feature_cutoff_ms'],
        'nearest_before_source_ts_ms': row['nearest_before_source_ts_ms'],
        'nearest_before_cutoff_ms': row['nearest_before_cutoff_ms'],
        'nearest_after_source_ts_ms': row['nearest_after_source_ts_ms'],
        'nearest_after_cutoff_ms': row['nearest_after_cutoff_ms'],
    }

def _stats(values: list[int]) -> dict[str, float | int | None]:
    ordered = sorted(int(value) for value in values)
    if not ordered:
        return {'count': 0, 'min': None, 'mean': None, 'max': None, 'p50': None, 'p90': None, 'p95': None}
    return {
        'count': len(ordered),
        'min': ordered[0],
        'mean': sum(ordered) / len(ordered),
        'max': ordered[-1],
        'p50': _percentile(ordered, 0.50),
        'p90': _percentile(ordered, 0.90),
        'p95': _percentile(ordered, 0.95),
    }

def _percentile(ordered: list[int], quantile: float) -> float:
    if len(ordered) == 1:
        return float(ordered[0])
    rank = quantile * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _base(
    asset: str,
    interval: str,
    horizon_minutes: int,
    windows_ms: Mapping[str, int],
    status: str,
    rows: list[dict[str, Any]],
    snapshot_count: int,
) -> dict[str, Any]:
    return {
        'asset': asset,
        'interval': interval,
        'horizon_minutes': horizon_minutes,
        'status': status,
        'bar_count': len(rows),
        'snapshot_count': snapshot_count,
        'matched_bar_count': 0,
        'windows_ms': dict(windows_ms),
        'scope': 'asset_horizon_all_snapshots',
        'feature_row_selection': 'not_used_for_feature_rows',
        'no_leakage': {
            'before_or_equal_cutoff': 'feature_visible_when_slot_not_closed',
            'after_cutoff': 'diagnostic_only',
        },
        'dry_run': True,
        'writes': False,
        'rows': rows,
        'nearest_before_cutoff_ms': _stats([]),
        'nearest_after_cutoff_ms': _stats([]),
        'offset_ms': {'nearest_before': _stats([]), 'nearest_after': _stats([])},
        'window_coverage': _window_coverage(rows, windows_ms),
        'latest_bar': _latest_bar(rows),
    }


def _ratio(value: int, total: int) -> float:
    return value / total if total else 0.0


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: Any) -> int:
    parsed = _int_or_none(value)
    return parsed if parsed is not None else 0

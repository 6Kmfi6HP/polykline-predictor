from __future__ import annotations

from typing import Any, Mapping

from app.config import INTERVAL_MS
from app.features.clob_aggregation import DEFAULT_WINDOWS_MS, aggregate_clob_features
from app.storage.db import fetch_all


def preview_clob_aggregates(
    asset: str,
    interval: str = '5m',
    *,
    horizon_minutes: int | None = None,
    limit_bars: int = 5,
    snapshot_limit: int = 1_000,
    include_null: bool = False,
    windows_ms: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    asset = asset.upper()
    interval_ms = int(INTERVAL_MS.get(interval, 300_000))
    horizon = int(horizon_minutes or interval_ms / 60_000)
    windows = dict(windows_ms or DEFAULT_WINDOWS_MS)
    bars = _recent_bars(asset, interval, max(1, int(limit_bars)))
    if not bars:
        return _base(asset, interval, horizon, windows, 'no_bars', [], 0)
    max_cutoff_ms = max(int(row['open_time']) + interval_ms for row in bars)
    snapshots = _recent_snapshots(asset, horizon, int(max_cutoff_ms / 1000), max(1, int(snapshot_limit)))
    events = snapshots_to_normalized_events(snapshots)
    rows = []
    for bar in bars:
        bar_open = int(bar['open_time'])
        cutoff = bar_open + interval_ms
        features = aggregate_clob_features(events, feature_cutoff_ms=cutoff, windows_ms=windows)
        if not include_null:
            features = {key: value for key, value in features.items() if value is not None}
        rows.append({
            'asset': asset,
            'interval': interval,
            'horizon_minutes': horizon,
            'bar_open_time': bar_open,
            'feature_cutoff_ms': cutoff,
            'non_null_feature_count': sum(1 for value in features.values() if value is not None),
            'features': features,
        })
    status = 'ok' if snapshots else 'no_snapshots'
    return _base(asset, interval, horizon, windows, status, rows, len(snapshots))


def snapshots_to_normalized_events(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for row in rows:
        source_ts = _int_or_none(row.get('ts'))
        if source_ts is None:
            continue
        created_at = _int_or_none(row.get('created_at')) or source_ts
        events.append({
            'asset': row.get('asset'),
            'horizon_minutes': row.get('horizon_minutes'),
            'slot_ts': row.get('slot_ts'),
            'token_id': row.get('token_id'),
            'event_type': 'book',
            'source_ts_ms': source_ts * 1_000,
            'received_at_ms': created_at * 1_000,
            'best_bid': row.get('best_bid'),
            'best_ask': row.get('best_ask'),
            'midpoint': row.get('midpoint'),
            'spread': row.get('spread'),
            'bid_depth_1': row.get('bid_depth_1'),
            'ask_depth_1': row.get('ask_depth_1'),
            'bid_depth_5': row.get('bid_depth_5'),
            'ask_depth_5': row.get('ask_depth_5'),
            'imbalance': row.get('imbalance'),
            'book_hash': row.get('book_hash'),
        })
    return events


def _recent_bars(asset: str, interval: str, limit_bars: int) -> list[dict[str, Any]]:
    rows = fetch_all(
        '''SELECT open_time FROM crypto_klines
           WHERE exchange=? AND asset=? AND interval=?
           ORDER BY open_time DESC LIMIT ?''',
        ('binance_spot', asset, interval, limit_bars),
    )
    return sorted(rows, key=lambda row: int(row['open_time']))


def _recent_snapshots(asset: str, horizon_minutes: int, max_ts: int, limit: int) -> list[dict[str, Any]]:
    rows = fetch_all(
        '''SELECT * FROM polymarket_orderbook_snapshots
           WHERE asset=? AND COALESCE(horizon_minutes, ?) = ? AND ts <= ?
           ORDER BY ts DESC, id DESC LIMIT ?''',
        (asset, horizon_minutes, horizon_minutes, max_ts, limit),
    )
    return sorted(rows, key=lambda row: (int(row['ts']), int(row.get('id') or 0)))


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
        'windows_ms': dict(windows_ms),
        'dry_run': True,
        'writes': False,
        'rows': rows,
    }


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

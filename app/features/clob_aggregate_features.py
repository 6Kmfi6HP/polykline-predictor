from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd

from app.config import INTERVAL_MS
from app.storage.db import fetch_all

CLOB_AGG_WINDOW_LABELS = ('5s', '15s', '60s')
CLOB_AGG_WINDOW_STEMS = (
    'midpoint_change',
    'midpoint_return',
    'spread_mean',
    'spread_max',
    'spread_last',
    'imbalance_mean',
    'imbalance_last',
    'imbalance_slope',
    'quote_update_count',
    'best_bid_volatility',
    'best_ask_volatility',
    'depth_5_sum_last',
    'sample_count',
    'book_hash_changed',
)
CLOB_AGG_FEATURE_COLUMNS = tuple(
    ['pm_clob_agg_source_lag_ms']
    + [
        f'pm_clob_agg_{stem}_{window}'
        for window in CLOB_AGG_WINDOW_LABELS
        for stem in CLOB_AGG_WINDOW_STEMS
    ]
)


def load_clob_aggregate_features(asset: str, interval: str = '5m') -> pd.DataFrame:
    """Return one flattened persisted CLOB aggregate feature row per bar.

    The materialized table can contain multiple token rows for the same bar.
    Downstream feature sets use a single stable vector, so this reader chooses
    the richest visible row per bar by source snapshot count, non-null feature
    count, source end timestamp, and id. Rows whose cutoff is later than the
    feature bar close are ignored to preserve no-leakage semantics.
    """
    asset = asset.upper()
    rows = fetch_all(
        """SELECT id, asset, interval, bar_open_time, feature_cutoff_ms,
                  features_json, non_null_feature_count, source_snapshot_count,
                  source_end_ts
           FROM polymarket_clob_aggregates
           WHERE asset=? AND interval=?
           ORDER BY bar_open_time, source_snapshot_count DESC,
                    non_null_feature_count DESC, source_end_ts DESC, id DESC""",
        (asset, interval),
    )
    if not rows:
        return _empty_frame()

    interval_ms = int(INTERVAL_MS.get(interval, 300_000))
    selected: dict[int, tuple[tuple[int, int, int, int], dict[str, Any]]] = {}
    for row in rows:
        bar_open = _int_or_none(row.get('bar_open_time'))
        cutoff = _int_or_none(row.get('feature_cutoff_ms'))
        if bar_open is None or cutoff is None or cutoff > bar_open + interval_ms:
            continue
        features = _decode_features(row.get('features_json'))
        if not features:
            continue
        record: dict[str, Any] = {
            'asset': asset,
            'interval': interval,
            'bar_open_time': bar_open,
        }
        record.update({name: _number_or_none(features.get(name)) for name in CLOB_AGG_FEATURE_COLUMNS})
        key = (
            _int_or_zero(row.get('source_snapshot_count')),
            _int_or_zero(row.get('non_null_feature_count')),
            _int_or_zero(row.get('source_end_ts')),
            _int_or_zero(row.get('id')),
        )
        current = selected.get(bar_open)
        if current is None or key > current[0]:
            selected[bar_open] = (key, record)

    if not selected:
        return _empty_frame()
    records = [record for _, record in sorted((bar, item[1]) for bar, item in selected.items())]
    return pd.DataFrame(records, columns=['asset', 'interval', 'bar_open_time', *CLOB_AGG_FEATURE_COLUMNS])


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=['asset', 'interval', 'bar_open_time', *CLOB_AGG_FEATURE_COLUMNS])


def _decode_features(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(str(raw))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: Any) -> int:
    parsed = _int_or_none(value)
    return int(parsed) if parsed is not None else 0


def _number_or_none(value: Any) -> float | int | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return int(out) if out.is_integer() else out

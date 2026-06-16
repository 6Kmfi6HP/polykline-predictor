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


def clob_aggregate_feature_coverage(asset: str, interval: str = '5m') -> dict[str, Any]:
    asset_key = asset.upper()
    row = fetch_all(
        """SELECT COUNT(*) AS rows,
                  MAX(bar_open_time) AS latest_bar_open_time,
                  MAX(CASE WHEN pm_clob_agg_source_lag_ms IS NOT NULL THEN bar_open_time END) AS latest_lag_bar_open_time,
                  SUM(CASE WHEN pm_clob_agg_source_lag_ms IS NOT NULL THEN 1 ELSE 0 END) AS lag_non_null,
                  MIN(pm_clob_agg_source_lag_ms) AS lag_min,
                  AVG(pm_clob_agg_source_lag_ms) AS lag_mean,
                  MAX(pm_clob_agg_source_lag_ms) AS lag_max
           FROM feature_bars
           WHERE asset=? AND interval=?""",
        (asset_key, interval),
    )[0]
    total = int(row.get('rows') or 0)
    latest_bar = _int_or_none(row.get('latest_bar_open_time'))
    latest_lag_bar = _int_or_none(row.get('latest_lag_bar_open_time'))
    return {
        'asset': asset_key,
        'interval': interval,
        'rows': total,
        'latest_bar_open_time': latest_bar,
        'latest_source_lag_bar_open_time': latest_lag_bar,
        'source_lag_latest_age_bars': _age_bars_after(asset_key, interval, latest_lag_bar),
        'source_lag_ms': {
            'non_null': int(row.get('lag_non_null') or 0),
            'coverage': _ratio(row.get('lag_non_null'), total),
            'min': _number_or_none(row.get('lag_min')),
            'mean': _number_or_none(row.get('lag_mean')),
            'max': _number_or_none(row.get('lag_max')),
        },
        'windows': {label: _window_coverage(asset_key, interval, label, total) for label in CLOB_AGG_WINDOW_LABELS},
    }


def _window_coverage(asset: str, interval: str, label: str, total: int) -> dict[str, Any]:
    column = f'pm_clob_agg_sample_count_{label}'
    if column not in CLOB_AGG_FEATURE_COLUMNS:
        return {
            'sample_count_non_null': 0,
            'sample_count_positive': 0,
            'sample_count_coverage': 0.0,
            'positive_coverage': 0.0,
            'latest_sample_count_bar_open_time': None,
            'latest_positive_sample_count_bar_open_time': None,
        }
    rows = fetch_all(
        f"""SELECT SUM(CASE WHEN {column} IS NOT NULL THEN 1 ELSE 0 END) AS non_null,
                   SUM(CASE WHEN {column} > 0 THEN 1 ELSE 0 END) AS positive,
                   MAX(CASE WHEN {column} IS NOT NULL THEN bar_open_time END) AS latest_non_null_bar,
                   MAX(CASE WHEN {column} > 0 THEN bar_open_time END) AS latest_positive_bar
            FROM feature_bars
            WHERE asset=? AND interval=?""",
        (asset, interval),
    )
    row = rows[0] if rows else {}
    non_null = int(row.get('non_null') or 0)
    positive = int(row.get('positive') or 0)
    return {
        'sample_count_non_null': non_null,
        'sample_count_positive': positive,
        'sample_count_coverage': _ratio(non_null, total),
        'positive_coverage': _ratio(positive, total),
        'latest_sample_count_bar_open_time': _int_or_none(row.get('latest_non_null_bar')),
        'latest_positive_sample_count_bar_open_time': _int_or_none(row.get('latest_positive_bar')),
    }


def _age_bars_after(asset: str, interval: str, bar_open_time: int | None) -> int | None:
    if bar_open_time is None:
        return None
    rows = fetch_all(
        """SELECT COUNT(*) AS rows
           FROM feature_bars
           WHERE asset=? AND interval=? AND bar_open_time>?""",
        (asset, interval, int(bar_open_time)),
    )
    return int((rows[0] if rows else {}).get('rows') or 0)


def _ratio(value: Any, total: int) -> float:
    return (int(value or 0) / total) if total else 0.0

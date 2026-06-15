from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_WINDOWS_MS: dict[str, int] = {'5s': 5_000, '15s': 15_000, '60s': 60_000}
QUOTE_EVENT_TYPES = {'book', 'price_change', 'best_bid_ask'}
PREFIX = 'pm_clob_agg_'


def aggregate_clob_features(
    events: Sequence[Mapping[str, Any]],
    *,
    feature_cutoff_ms: int,
    windows_ms: Mapping[str, int] | None = None,
) -> dict[str, float | int | None]:
    windows = dict(windows_ms or DEFAULT_WINDOWS_MS)
    rows = _visible_events(events, int(feature_cutoff_ms))
    features = _empty_features(windows)
    if rows:
        features[f'{PREFIX}source_lag_ms'] = int(feature_cutoff_ms) - int(rows[-1]['source_ts_ms'])
    for label, window_ms in windows.items():
        start = int(feature_cutoff_ms) - int(window_ms)
        window_rows = [row for row in rows if int(row['source_ts_ms']) > start]
        features.update(_window_features(label, window_rows))
    return features


def _visible_events(events: Sequence[Mapping[str, Any]], cutoff_ms: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        source_ts = _number(event.get('source_ts_ms'))
        if source_ts is None or source_ts > cutoff_ms:
            continue
        slot_ts = _number(event.get('slot_ts'))
        if slot_ts is not None and int(slot_ts * 1000) < cutoff_ms:
            continue
        row = dict(event)
        row['_index'] = index
        row['source_ts_ms'] = int(source_ts)
        _derive_quote_fields(row)
        rows.append(row)
    return sorted(rows, key=lambda row: (int(row['source_ts_ms']), int(row['_index'])))


def _derive_quote_fields(row: dict[str, Any]) -> None:
    bid = _number(row.get('best_bid'))
    ask = _number(row.get('best_ask'))
    midpoint = _number(row.get('midpoint'))
    spread = _number(row.get('spread'))
    if midpoint is None and bid is not None and ask is not None:
        midpoint = (bid + ask) / 2.0
    if spread is None and bid is not None and ask is not None:
        spread = ask - bid
    row['midpoint'] = midpoint
    row['spread'] = spread
    row['best_bid'] = bid
    row['best_ask'] = ask
    bid5 = _number(row.get('bid_depth_5'))
    ask5 = _number(row.get('ask_depth_5'))
    row['bid_depth_5'] = bid5
    row['ask_depth_5'] = ask5
    imbalance = _number(row.get('imbalance'))
    if imbalance is None and bid5 is not None and ask5 is not None and bid5 + ask5:
        imbalance = (bid5 - ask5) / (bid5 + ask5)
    row['imbalance'] = imbalance


def _empty_features(windows: Mapping[str, int]) -> dict[str, float | int | None]:
    out: dict[str, float | int | None] = {f'{PREFIX}source_lag_ms': None}
    for label in windows:
        for name in _window_feature_names(label):
            out[name] = None
    return out


def _window_features(label: str, rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    names = _window_feature_names(label)
    if not rows:
        return {name: None for name in names}
    midpoints = _values(rows, 'midpoint')
    spreads = _values(rows, 'spread')
    imbalances = _values(rows, 'imbalance')
    bids = _values(rows, 'best_bid')
    asks = _values(rows, 'best_ask')
    depth_last = _last_depth_sum(rows)
    return {
        f'{PREFIX}midpoint_change_{label}': _change(midpoints),
        f'{PREFIX}midpoint_return_{label}': _return(midpoints),
        f'{PREFIX}spread_mean_{label}': _mean(spreads),
        f'{PREFIX}spread_max_{label}': max(spreads) if spreads else None,
        f'{PREFIX}spread_last_{label}': _last(spreads),
        f'{PREFIX}imbalance_mean_{label}': _mean(imbalances),
        f'{PREFIX}imbalance_last_{label}': _last(imbalances),
        f'{PREFIX}imbalance_slope_{label}': _change(imbalances),
        f'{PREFIX}quote_update_count_{label}': sum(1 for row in rows if row.get('event_type') in QUOTE_EVENT_TYPES),
        f'{PREFIX}best_bid_volatility_{label}': _pstdev(bids),
        f'{PREFIX}best_ask_volatility_{label}': _pstdev(asks),
        f'{PREFIX}depth_5_sum_last_{label}': depth_last,
        f'{PREFIX}sample_count_{label}': len(rows),
        f'{PREFIX}book_hash_changed_{label}': _book_hash_changes(rows),
    }


def _window_feature_names(label: str) -> list[str]:
    stems = [
        'midpoint_change', 'midpoint_return', 'spread_mean', 'spread_max', 'spread_last',
        'imbalance_mean', 'imbalance_last', 'imbalance_slope', 'quote_update_count',
        'best_bid_volatility', 'best_ask_volatility', 'depth_5_sum_last', 'sample_count',
        'book_hash_changed',
    ]
    return [f'{PREFIX}{stem}_{label}' for stem in stems]


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _values(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [value for row in rows if (value := _number(row.get(key))) is not None]


def _last(values: list[float]) -> float | None:
    return values[-1] if values else None


def _change(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    return values[-1] - values[0]


def _return(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    first = values[0]
    if first == 0:
        return None
    return (values[-1] - first) / first


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _pstdev(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    return statistics.pstdev(values)


def _last_depth_sum(rows: list[dict[str, Any]]) -> float | None:
    for row in reversed(rows):
        bid5 = _number(row.get('bid_depth_5'))
        ask5 = _number(row.get('ask_depth_5'))
        if bid5 is not None and ask5 is not None:
            return bid5 + ask5
    return None


def _book_hash_changes(rows: list[dict[str, Any]]) -> int | None:
    hashes = [str(row['book_hash']) for row in rows if row.get('book_hash')]
    if not hashes:
        return None
    return sum(1 for prev, cur in zip(hashes, hashes[1:]) if cur != prev)

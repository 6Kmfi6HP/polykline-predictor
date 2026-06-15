import pytest

from app.features.clob_aggregation import aggregate_clob_features

CUTOFF = 1_700_000_000_000
ACTIVE_SLOT = CUTOFF // 1000 + 300


def _event(offset_ms, **extra):
    row = {
        'asset': 'BTC',
        'horizon_minutes': 5,
        'slot_ts': ACTIVE_SLOT,
        'token_id': 'up-token',
        'event_type': 'book',
        'source_ts_ms': CUTOFF + offset_ms,
        'received_at_ms': CUTOFF + offset_ms + 20,
        'best_bid': 0.49,
        'best_ask': 0.51,
        'bid_depth_5': 30.0,
        'ask_depth_5': 20.0,
        'book_hash': 'h1',
    }
    row.update(extra)
    return row


def test_events_after_cutoff_do_not_change_features():
    base = [_event(-4_000, best_bid=0.48, best_ask=0.52), _event(0, best_bid=0.50, best_ask=0.54)]
    with_future = base + [_event(1, best_bid=0.99, best_ask=1.0, book_hash='future')]

    before = aggregate_clob_features(base, feature_cutoff_ms=CUTOFF)
    after = aggregate_clob_features(with_future, feature_cutoff_ms=CUTOFF)

    assert after == before
    assert before['pm_clob_agg_source_lag_ms'] == 0
    assert before['pm_clob_agg_midpoint_change_5s'] == pytest.approx(0.02)
    assert before['pm_clob_agg_sample_count_5s'] == 2


def test_windows_are_left_open_and_right_closed():
    events = [
        _event(-5_000, best_bid=0.10, best_ask=0.20),
        _event(-4_999, best_bid=0.20, best_ask=0.40),
        _event(0, best_bid=0.30, best_ask=0.50),
    ]

    features = aggregate_clob_features(events, feature_cutoff_ms=CUTOFF)

    assert features['pm_clob_agg_sample_count_5s'] == 2
    assert features['pm_clob_agg_midpoint_change_5s'] == pytest.approx(0.1)
    assert features['pm_clob_agg_sample_count_15s'] == 3


def test_closed_slot_and_missing_source_timestamp_are_excluded():
    events = [
        _event(-1_000, slot_ts=CUTOFF // 1000 - 1, best_bid=0.99, best_ask=1.0),
        _event(-900, source_ts_ms=None, best_bid=0.80, best_ask=0.90),
        _event(-800, best_bid=0.40, best_ask=0.60),
    ]

    features = aggregate_clob_features(events, feature_cutoff_ms=CUTOFF)

    assert features['pm_clob_agg_sample_count_5s'] == 1
    assert features['pm_clob_agg_spread_last_5s'] == pytest.approx(0.2)
    assert features['pm_clob_agg_midpoint_change_5s'] == 0.0


def test_source_timestamp_not_received_timestamp_controls_visibility():
    event = _event(-1_000, received_at_ms=CUTOFF + 60_000, best_bid=0.42, best_ask=0.50)

    features = aggregate_clob_features([event], feature_cutoff_ms=CUTOFF)

    assert features['pm_clob_agg_sample_count_5s'] == 1
    assert features['pm_clob_agg_spread_last_5s'] == pytest.approx(0.08)


def test_out_of_order_events_and_duplicate_timestamps_are_deterministic():
    events = [
        _event(-1_000, best_bid=0.60, best_ask=0.70, book_hash='h3'),
        _event(-3_000, best_bid=0.40, best_ask=0.50, book_hash='h1'),
        _event(-1_000, best_bid=0.70, best_ask=0.80, book_hash='h4'),
        _event(-2_000, best_bid=0.50, best_ask=0.60, book_hash='h2'),
    ]

    features = aggregate_clob_features(events, feature_cutoff_ms=CUTOFF)

    assert features['pm_clob_agg_midpoint_change_5s'] == pytest.approx(0.30)
    assert features['pm_clob_agg_spread_last_5s'] == pytest.approx(0.10)
    assert features['pm_clob_agg_book_hash_changed_5s'] == 3


def test_sparse_windows_return_documented_zeroes_or_nulls():
    empty = aggregate_clob_features([], feature_cutoff_ms=CUTOFF)
    single = aggregate_clob_features([_event(-1_000, imbalance=0.25)], feature_cutoff_ms=CUTOFF)

    assert empty['pm_clob_agg_source_lag_ms'] is None
    assert empty['pm_clob_agg_spread_mean_5s'] is None
    assert empty['pm_clob_agg_sample_count_5s'] is None
    assert single['pm_clob_agg_midpoint_change_5s'] == 0.0
    assert single['pm_clob_agg_midpoint_return_5s'] == 0.0
    assert single['pm_clob_agg_imbalance_slope_5s'] == 0.0
    assert single['pm_clob_agg_best_bid_volatility_5s'] == 0.0
    assert single['pm_clob_agg_depth_5_sum_last_5s'] == 50.0


def test_derived_imbalance_and_missing_depth_handling():
    events = [
        _event(-2_000, bid_depth_5=80.0, ask_depth_5=20.0),
        _event(-1_000, bid_depth_5=None, ask_depth_5=None, imbalance=None),
    ]

    features = aggregate_clob_features(events, feature_cutoff_ms=CUTOFF)

    assert features['pm_clob_agg_imbalance_mean_5s'] == pytest.approx(0.6)
    assert features['pm_clob_agg_depth_5_sum_last_5s'] == 100.0

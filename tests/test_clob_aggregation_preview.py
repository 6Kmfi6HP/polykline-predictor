import app.storage.db as storage_db
import app.storage.migrations as migrations
import pytest
from app.features import clob_aggregation_preview as preview
from app.storage.db import insert_many
from app.storage.migrations import init_db

BASE_MS = 1_700_000_000_000
INTERVAL_MS = 300_000


class _SettingsStub:
    def __init__(self, db_path):
        self.db_path = db_path
        self.model_dir = db_path.parent / 'models'


def _use_tmp_db(tmp_path, monkeypatch):
    settings = _SettingsStub(tmp_path / 'preview.db')
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    init_db(settings.db_path)
    return settings


def _seed_bar(asset='BTC', interval='5m', open_time=BASE_MS):
    insert_many('crypto_klines', [{
        'exchange': 'binance_spot',
        'asset': asset,
        'interval': interval,
        'open_time': open_time,
        'close_time': open_time + INTERVAL_MS - 1,
        'open': 100.0,
        'high': 101.0,
        'low': 99.0,
        'close': 100.5,
        'volume': 10.0,
    }])


def _snapshot(ts_offset_seconds, **extra):
    row = {
        'asset': 'BTC',
        'horizon_minutes': 5,
        'slot_ts': (BASE_MS + INTERVAL_MS) // 1000 + 300,
        'token_id': 'up-token',
        'ts': (BASE_MS + INTERVAL_MS) // 1000 + ts_offset_seconds,
        'best_bid': 0.48,
        'best_ask': 0.52,
        'bid_depth_5': 30.0,
        'ask_depth_5': 20.0,
        'created_at': (BASE_MS + INTERVAL_MS) // 1000 + ts_offset_seconds + 1,
    }
    row.update(extra)
    return row


def test_preview_reads_recent_bars_and_snapshots_without_writes(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    _seed_bar()
    insert_many('polymarket_orderbook_snapshots', [
        _snapshot(-4, best_bid=0.48, best_ask=0.52),
        _snapshot(0, best_bid=0.50, best_ask=0.54),
        _snapshot(1, best_bid=0.99, best_ask=1.0),
    ])

    result = preview.preview_clob_aggregates('btc', '5m', limit_bars=1, snapshot_limit=10)
    row = result['rows'][0]

    assert result['status'] == 'ok'
    assert result['dry_run'] is True
    assert result['writes'] is False
    assert result['snapshot_count'] == 2
    assert row['feature_cutoff_ms'] == BASE_MS + INTERVAL_MS
    assert row['features']['pm_clob_agg_sample_count_5s'] == 2
    assert row['features']['pm_clob_agg_midpoint_change_5s'] == pytest.approx(0.02)


def test_preview_include_null_keeps_empty_feature_keys(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    _seed_bar()

    result = preview.preview_clob_aggregates('BTC', '5m', limit_bars=1, include_null=True)
    features = result['rows'][0]['features']

    assert result['status'] == 'no_snapshots'
    assert features['pm_clob_agg_source_lag_ms'] is None
    assert features['pm_clob_agg_sample_count_5s'] is None


def test_snapshot_normalization_uses_ts_as_source_and_created_at_as_received():
    events = preview.snapshots_to_normalized_events([
        _snapshot(-1, midpoint=0.5, spread=0.04, created_at=(BASE_MS // 1000) + 999)
    ])

    assert events == [{
        'asset': 'BTC',
        'horizon_minutes': 5,
        'slot_ts': (BASE_MS + INTERVAL_MS) // 1000 + 300,
        'token_id': 'up-token',
        'event_type': 'book',
        'source_ts_ms': ((BASE_MS + INTERVAL_MS) // 1000 - 1) * 1000,
        'received_at_ms': ((BASE_MS // 1000) + 999) * 1000,
        'best_bid': 0.48,
        'best_ask': 0.52,
        'midpoint': 0.5,
        'spread': 0.04,
        'bid_depth_1': None,
        'ask_depth_1': None,
        'bid_depth_5': 30.0,
        'ask_depth_5': 20.0,
        'imbalance': None,
        'book_hash': None,
    }]


def test_preview_reports_no_bars_without_querying_snapshots(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)

    result = preview.preview_clob_aggregates('BTC', '5m')

    assert result['status'] == 'no_bars'
    assert result['rows'] == []
    assert result['snapshot_count'] == 0

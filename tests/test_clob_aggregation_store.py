import json

import app.storage.db as storage_db
import pytest
import app.storage.migrations as migrations
from app.features import clob_aggregation_store as store
from app.storage.db import fetch_all, insert_many
from app.storage.migrations import init_db
from app.services.status import table_counts

BASE_MS = 1_700_000_000_000
INTERVAL_MS = 300_000


class _SettingsStub:
    def __init__(self, db_path):
        self.db_path = db_path
        self.model_dir = db_path.parent / 'models'


def _use_tmp_db(tmp_path, monkeypatch):
    settings = _SettingsStub(tmp_path / 'store.db')
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    init_db(settings.db_path)
    return settings


def _seed_bar(open_time=BASE_MS):
    insert_many('crypto_klines', [{
        'exchange': 'binance_spot',
        'asset': 'BTC',
        'interval': '5m',
        'open_time': open_time,
        'close_time': open_time + INTERVAL_MS - 1,
        'open': 100.0,
        'high': 101.0,
        'low': 99.0,
        'close': 100.5,
        'volume': 10.0,
    }])


def _snapshot(ts_offset_seconds, token_id='up-token', slot_offset_seconds=300, **extra):
    cutoff_s = (BASE_MS + INTERVAL_MS) // 1000
    row = {
        'asset': 'BTC',
        'horizon_minutes': 5,
        'slot_ts': cutoff_s + slot_offset_seconds,
        'token_id': token_id,
        'ts': cutoff_s + ts_offset_seconds,
        'best_bid': 0.48,
        'best_ask': 0.52,
        'bid_depth_5': 30.0,
        'ask_depth_5': 20.0,
        'created_at': cutoff_s + ts_offset_seconds + 1,
    }
    row.update(extra)
    return row


def test_materialize_dry_run_builds_rows_without_writes(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    _seed_bar()
    insert_many('polymarket_orderbook_snapshots', [
        _snapshot(-4, best_bid=0.48, best_ask=0.52),
        _snapshot(0, best_bid=0.50, best_ask=0.54),
        _snapshot(1, token_id='future-token', best_bid=0.70, best_ask=0.80),
    ])

    result = store.materialize_clob_aggregates('btc', '5m', limit_bars=1, snapshot_limit=10)
    persisted = fetch_all('SELECT * FROM polymarket_clob_aggregates')
    row = result['rows'][0]
    features = json.loads(row['features_json'])

    assert result['status'] == 'ok'
    assert result['dry_run'] is True
    assert result['writes'] is False
    assert result['written'] == 0
    assert persisted == []
    assert row['token_id'] == 'up-token'
    assert row['source_snapshot_count'] == 2
    assert features['pm_clob_agg_sample_count_5s'] == 2
    assert features['pm_clob_agg_midpoint_change_5s'] == pytest.approx(0.02)


def test_materialize_apply_upserts_rows(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    _seed_bar()
    insert_many('polymarket_orderbook_snapshots', [_snapshot(-1), _snapshot(0)])

    first = store.materialize_clob_aggregates('BTC', '5m', limit_bars=1, apply=True)
    second = store.materialize_clob_aggregates('BTC', '5m', limit_bars=1, apply=True)
    persisted = fetch_all('SELECT * FROM polymarket_clob_aggregates')

    assert first['written'] == 1
    assert second['written'] == 1
    assert len(persisted) == 1
    assert json.loads(persisted[0]['features_json'])['pm_clob_agg_sample_count_5s'] == 2


def test_build_rows_groups_by_token_and_excludes_closed_slots():
    bars = [{'open_time': BASE_MS}]
    snapshots = [
        _snapshot(-1, token_id='near-token', slot_offset_seconds=300),
        _snapshot(-1, token_id='closed-token', slot_offset_seconds=-1),
        _snapshot(-1, token_id='far-token', slot_offset_seconds=900),
    ]

    rows = store.build_clob_aggregate_rows('BTC', '5m', 5, bars, snapshots, INTERVAL_MS, {'5s': 5_000})

    assert {row['token_id'] for row in rows} == {'near-token', 'far-token'}
    assert all(row['feature_cutoff_ms'] == BASE_MS + INTERVAL_MS for row in rows)


def test_materialize_reports_no_bars(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)

    result = store.materialize_clob_aggregates('BTC', '5m')

    assert result['status'] == 'no_bars'
    assert result['aggregate_row_count'] == 0
    assert result['rows'] == []


def test_table_counts_include_materialized_aggregates(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    _seed_bar()
    insert_many('polymarket_orderbook_snapshots', [_snapshot(0)])

    store.materialize_clob_aggregates('BTC', '5m', limit_bars=1, apply=True)

    assert table_counts()['polymarket_clob_aggregates'] == 1

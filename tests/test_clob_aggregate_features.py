import json
import sqlite3

import pytest

import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.features import build_feature_bar
from app.features.clob_aggregate_features import CLOB_AGG_FEATURE_COLUMNS, clob_aggregate_feature_coverage, load_clob_aggregate_features
from app.storage.db import fetch_one, insert_many
from app.storage.migrations import init_db
from app.training.build_dataset import FEATURE_SETS

BASE_MS = 1_700_000_000_000
INTERVAL_MS = 300_000


class _SettingsStub:
    def __init__(self, db_path):
        self.db_path = db_path
        self.model_dir = db_path.parent / 'models'


def _use_tmp_db(tmp_path, monkeypatch):
    settings = _SettingsStub(tmp_path / 'features.db')
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    init_db(settings.db_path)
    return settings


def _kline(open_time, close=100.0):
    return {
        'exchange': 'binance_spot',
        'asset': 'BTC',
        'interval': '5m',
        'open_time': open_time,
        'close_time': open_time + INTERVAL_MS - 1,
        'open': close - 0.5,
        'high': close + 1.0,
        'low': close - 1.0,
        'close': close,
        'volume': 10.0,
    }


def _aggregate_row(token_id, bar_open_time=BASE_MS, cutoff_ms=BASE_MS + INTERVAL_MS, sample_count=2, midpoint_change=0.02, snapshots=2):
    return {
        'asset': 'BTC',
        'interval': '5m',
        'horizon_minutes': 5,
        'slot_ts': int((BASE_MS + INTERVAL_MS) / 1000) + 300,
        'token_id': token_id,
        'bar_open_time': bar_open_time,
        'feature_cutoff_ms': cutoff_ms,
        'windows_json': json.dumps({'5s': 5000}),
        'features_json': json.dumps({
            'pm_clob_agg_sample_count_5s': sample_count,
            'pm_clob_agg_midpoint_change_5s': midpoint_change,
            'pm_clob_agg_source_lag_ms': 1000,
        }),
        'non_null_feature_count': 3,
        'source_snapshot_count': snapshots,
        'source_start_ts': int(cutoff_ms / 1000) - 4,
        'source_end_ts': int(cutoff_ms / 1000),
    }


def test_feature_set_registry_adds_clob_aggregate_candidate_without_changing_all():
    assert 'kline_pm_clob_agg' in FEATURE_SETS
    assert 'pm_clob_agg_sample_count_5s' in FEATURE_SETS['kline_pm_clob_agg']
    assert set(CLOB_AGG_FEATURE_COLUMNS) <= set(FEATURE_SETS['kline_pm_clob_agg'])
    assert not any(column.startswith('pm_clob_agg_') for column in FEATURE_SETS['all'])


def test_load_clob_aggregate_features_flattens_best_visible_row(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    insert_many('polymarket_clob_aggregates', [
        _aggregate_row('weaker-token', sample_count=1, midpoint_change=0.01, snapshots=1),
        _aggregate_row('stronger-token', sample_count=2, midpoint_change=0.04, snapshots=2),
        _aggregate_row('future-cutoff-token', cutoff_ms=BASE_MS + INTERVAL_MS + 1, sample_count=99, midpoint_change=9.9, snapshots=99),
    ])

    df = load_clob_aggregate_features('btc', '5m')
    row = df.iloc[0]

    assert len(df) == 1
    assert row['bar_open_time'] == BASE_MS
    assert row['pm_clob_agg_sample_count_5s'] == 2
    assert row['pm_clob_agg_midpoint_change_5s'] == pytest.approx(0.04)
    assert row['pm_clob_agg_source_lag_ms'] == 1000


def test_build_and_store_writes_clob_aggregate_columns(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    insert_many('crypto_klines', [_kline(BASE_MS + i * INTERVAL_MS, close=100.0 + i) for i in range(8)])
    insert_many('polymarket_clob_aggregates', [_aggregate_row('up-token')])

    result = build_feature_bar.build_and_store('btc', '5m')
    row = fetch_one('SELECT pm_clob_agg_sample_count_5s, pm_clob_agg_midpoint_change_5s FROM feature_bars WHERE asset=? AND interval=? AND bar_open_time=?', ('BTC', '5m', BASE_MS))

    assert result['feature_bars'] == 8
    assert row['pm_clob_agg_sample_count_5s'] == 2
    assert row['pm_clob_agg_midpoint_change_5s'] == pytest.approx(0.02)


def test_migration_adds_clob_aggregate_feature_columns_to_legacy_feature_bars(tmp_path):
    db = tmp_path / 'legacy_feature_bars.db'
    with sqlite3.connect(db) as conn:
        conn.execute('''CREATE TABLE feature_bars (
            id INTEGER PRIMARY KEY,
            asset TEXT NOT NULL,
            interval TEXT NOT NULL,
            bar_open_time INTEGER NOT NULL,
            UNIQUE(asset, interval, bar_open_time)
        )''')
        conn.commit()

    init_db(db)
    init_db(db)

    with sqlite3.connect(db) as conn:
        cols = {r[1] for r in conn.execute('PRAGMA table_info(feature_bars)').fetchall()}

    assert set(CLOB_AGG_FEATURE_COLUMNS) <= cols


def test_clob_aggregate_feature_coverage_reports_lag_and_window_density(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    insert_many('feature_bars', [
        {
            'asset': 'BTC',
            'interval': '5m',
            'bar_open_time': BASE_MS,
            'pm_clob_agg_source_lag_ms': 1000,
            'pm_clob_agg_sample_count_5s': 2,
            'pm_clob_agg_sample_count_15s': 3,
            'pm_clob_agg_sample_count_60s': 4,
        },
        {
            'asset': 'BTC',
            'interval': '5m',
            'bar_open_time': BASE_MS + INTERVAL_MS,
            'pm_clob_agg_source_lag_ms': 61000,
            'pm_clob_agg_sample_count_5s': None,
            'pm_clob_agg_sample_count_15s': 0,
            'pm_clob_agg_sample_count_60s': None,
        },
        {
            'asset': 'BTC',
            'interval': '5m',
            'bar_open_time': BASE_MS + 2 * INTERVAL_MS,
            'pm_clob_agg_source_lag_ms': None,
            'pm_clob_agg_sample_count_5s': 0,
            'pm_clob_agg_sample_count_15s': 2,
            'pm_clob_agg_sample_count_60s': None,
        },
    ])

    result = clob_aggregate_feature_coverage('btc', '5m')

    assert result['rows'] == 3
    assert result['latest_bar_open_time'] == BASE_MS + 2 * INTERVAL_MS
    assert result['latest_source_lag_bar_open_time'] == BASE_MS + INTERVAL_MS
    assert result['source_lag_latest_age_bars'] == 1
    assert result['source_lag_ms']['non_null'] == 2
    assert result['source_lag_ms']['mean'] == 31000.0
    assert result['windows']['5s']['sample_count_non_null'] == 2
    assert result['windows']['5s']['sample_count_positive'] == 1
    assert result['windows']['5s']['latest_sample_count_bar_open_time'] == BASE_MS + 2 * INTERVAL_MS
    assert result['windows']['5s']['latest_positive_sample_count_bar_open_time'] == BASE_MS
    assert result['windows']['15s']['sample_count_non_null'] == 3
    assert result['windows']['15s']['sample_count_positive'] == 2
    assert result['windows']['15s']['latest_positive_sample_count_bar_open_time'] == BASE_MS + 2 * INTERVAL_MS
    assert result['windows']['60s']['sample_count_coverage'] == pytest.approx(1 / 3)


def test_clob_aggregate_feature_coverage_reports_empty_freshness(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)

    result = clob_aggregate_feature_coverage('btc', '5m')

    assert result['rows'] == 0
    assert result['latest_bar_open_time'] is None
    assert result['latest_source_lag_bar_open_time'] is None
    assert result['source_lag_latest_age_bars'] is None
    assert result['windows']['5s']['latest_sample_count_bar_open_time'] is None
    assert result['windows']['5s']['latest_positive_sample_count_bar_open_time'] is None

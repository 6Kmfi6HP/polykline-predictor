import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.features.clob_snapshot_diagnostics import clob_snapshot_cutoff_offsets
from app.storage.db import insert_many
from app.storage.migrations import init_db

BASE_MS = 1_700_000_000_000
INTERVAL_MS = 300_000
CUTOFF_S = (BASE_MS + INTERVAL_MS) // 1000


class _SettingsStub:
    def __init__(self, db_path):
        self.db_path = db_path
        self.model_dir = db_path.parent / 'models'


def _use_tmp_db(tmp_path, monkeypatch):
    settings = _SettingsStub(tmp_path / 'snapshot_diagnostics.db')
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    init_db(settings.db_path)
    return settings


def _bar(open_time=BASE_MS, asset='BTC'):
    return {
        'exchange': 'binance_spot',
        'asset': asset,
        'interval': '5m',
        'open_time': open_time,
        'close_time': open_time + INTERVAL_MS - 1,
        'open': 100.0,
        'high': 101.0,
        'low': 99.0,
        'close': 100.5,
        'volume': 10.0,
    }


def _snapshot(ts_offset_seconds, token_id='up-token', slot_offset_seconds=300, **extra):
    row = {
        'asset': 'BTC',
        'horizon_minutes': 5,
        'slot_ts': CUTOFF_S + slot_offset_seconds,
        'token_id': token_id,
        'ts': CUTOFF_S + ts_offset_seconds,
        'best_bid': 0.48,
        'best_ask': 0.52,
        'created_at': CUTOFF_S + ts_offset_seconds + 1,
    }
    row.update(extra)
    return row


def test_cutoff_diagnostics_reports_visible_window_coverage(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    insert_many('crypto_klines', [_bar()])
    insert_many('polymarket_orderbook_snapshots', [
        _snapshot(-4),
        _snapshot(-10, token_id='down-token'),
        _snapshot(-59),
    ])

    result = clob_snapshot_cutoff_offsets('btc', '5m', limit_bars=1, snapshot_limit=10)

    assert result['status'] == 'ok'
    assert result['bar_count'] == 1
    assert result['snapshot_count'] == 3
    assert result['matched_bar_count'] == 1
    assert result['nearest_before_cutoff_ms']['min'] == 4000
    assert result['nearest_after_cutoff_ms']['count'] == 0
    assert result['window_coverage']['5s']['visible_bar_count'] == 1
    assert result['window_coverage']['5s']['visible_coverage'] == 1.0
    assert result['window_coverage']['15s']['visible_bar_count'] == 1
    assert result['window_coverage']['60s']['visible_bar_count'] == 1
    assert result['latest_bar']['nearest_before_cutoff_ms'] == 4000
    assert result['scope'] == 'asset_horizon_all_snapshots'
    assert result['feature_row_selection'] == 'not_used_for_feature_rows'


def test_after_cutoff_snapshots_are_diagnostics_only(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    insert_many('crypto_klines', [_bar()])
    insert_many('polymarket_orderbook_snapshots', [_snapshot(1), _snapshot(8)])

    result = clob_snapshot_cutoff_offsets('BTC', '5m', limit_bars=1, snapshot_limit=10)

    assert result['status'] == 'no_visible_before_snapshots'
    assert result['matched_bar_count'] == 0
    assert result['nearest_before_cutoff_ms']['count'] == 0
    assert result['nearest_after_cutoff_ms']['min'] == 1000
    assert result['window_coverage']['5s']['visible_bar_count'] == 0
    assert result['window_coverage']['5s']['after_only_bar_count'] == 1
    assert result['latest_bar']['nearest_after_cutoff_ms'] == 1000
    assert result['no_leakage']['after_cutoff'] == 'diagnostic_only'


def test_cutoff_boundary_uses_before_or_equal_only(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    insert_many('crypto_klines', [_bar()])
    insert_many('polymarket_orderbook_snapshots', [_snapshot(0), _snapshot(1)])

    result = clob_snapshot_cutoff_offsets('BTC', '5m', limit_bars=1, snapshot_limit=10)

    row = result['rows'][0]

    assert result['matched_bar_count'] == 1
    assert result['nearest_before_cutoff_ms']['min'] == 0
    assert result['nearest_after_cutoff_ms']['min'] == 1000
    assert result['window_coverage']['5s']['visible_bar_count'] == 1
    assert row['visible_snapshot_count'] == 1
    assert row['after_cutoff_snapshot_count'] == 1


def test_closed_slot_snapshot_is_not_visible_but_reported(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    insert_many('crypto_klines', [_bar()])
    insert_many('polymarket_orderbook_snapshots', [
        _snapshot(-1, token_id='closed-token', slot_offset_seconds=-1),
        _snapshot(-70, token_id='visible-token', slot_offset_seconds=300),
    ])

    result = clob_snapshot_cutoff_offsets('BTC', '5m', limit_bars=1, snapshot_limit=10)

    assert result['matched_bar_count'] == 1
    assert result['nearest_before_cutoff_ms']['min'] == 70000
    assert result['window_coverage']['5s']['closed_slot_bar_count'] == 1
    assert result['window_coverage']['5s']['before_outside_only_bar_count'] == 1
    assert result['rows'][0]['closed_slot_before_count'] == 1


def test_cutoff_diagnostics_reports_no_bars(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)

    result = clob_snapshot_cutoff_offsets('BTC', '5m')

    assert result['status'] == 'no_bars'
    assert result['bar_count'] == 0
    assert result['snapshot_count'] == 0
    assert result['rows'] == []


def test_cutoff_diagnostics_reports_no_snapshots(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    insert_many('crypto_klines', [_bar()])

    result = clob_snapshot_cutoff_offsets('BTC', '5m', limit_bars=1)

    assert result['status'] == 'no_snapshots'
    assert result['bar_count'] == 1
    assert result['snapshot_count'] == 0
    assert result['matched_bar_count'] == 0
    assert result['window_coverage']['5s']['visible_bar_count'] == 0

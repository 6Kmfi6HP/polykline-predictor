from pathlib import Path

import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.services import data_worker, maintenance
from app.storage.db import fetch_one
from app.storage.migrations import init_db

NOW = 1_700_000_000


class _SettingsStub:
    def __init__(
        self,
        db_path: Path,
        model_dir: Path,
        *,
        polymarket_enabled: bool = False,
        materialize_enabled: bool = False,
        materialize_apply: bool = False,
        materialize_interval_seconds: int = 86_400,
        materialize_prefetch_enabled: bool = False,
        materialize_prefetch_max_slots: int = 8,
        cutoff_aligned_collect_enabled: bool = True,
        cutoff_target_lag_seconds: int = 5,
        cutoff_collect_tolerance_seconds: int = 2,
    ):
        self.db_path = db_path
        self.model_dir = model_dir
        self.assets = ['BTC']
        self.intervals = ['5m']
        self.backfill_limit = 1
        self.recent_kline_limit = 1
        self.polymarket_enabled = polymarket_enabled
        self.polymarket_horizons = [5]
        self.clob_aggregate_materialize_enabled = materialize_enabled
        self.clob_aggregate_materialize_apply = materialize_apply
        self.clob_aggregate_materialize_interval_seconds = materialize_interval_seconds
        self.clob_aggregate_materialize_lock_ttl_seconds = 3_600
        self.clob_aggregate_materialize_limit_bars = 12
        self.clob_aggregate_materialize_snapshot_limit = 345
        self.clob_aggregate_materialize_prefetch_enabled = materialize_prefetch_enabled
        self.clob_aggregate_materialize_prefetch_max_slots = materialize_prefetch_max_slots
        self.clob_cutoff_aligned_collect_enabled = cutoff_aligned_collect_enabled
        self.clob_cutoff_target_lag_seconds = cutoff_target_lag_seconds
        self.clob_cutoff_collect_tolerance_seconds = cutoff_collect_tolerance_seconds
        self.retention_enabled = False
        self.retention_apply = False
        self.retention_interval_seconds = 86_400
        self.retention_lock_ttl_seconds = 3_600
        self.retention_prediction_days = 30
        self.retention_orderbook_days = 7
        self.retention_data_quality_days = 30
        self.retention_data_quality_max_rows = 1_000
        self.retention_model_keep_recent = 3


def _use_tmp_settings(tmp_path, monkeypatch, **kwargs):
    settings = _SettingsStub(tmp_path / 'clob_maintenance.db', tmp_path / 'models', **kwargs)
    for module in (storage_db, migrations, maintenance, data_worker):
        monkeypatch.setattr(module, 'get_settings', lambda: settings)
    init_db(settings.db_path)
    return settings


def test_clob_aggregate_materialize_maintenance_default_disabled_skips(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch)

    def fail_materialize(*args, **kwargs):
        raise AssertionError('disabled CLOB aggregate materialize should not run')

    monkeypatch.setattr(maintenance, 'materialize_clob_aggregates', fail_materialize)

    result = maintenance.maybe_run_clob_aggregate_materialize('btc', '5m', now=NOW)

    assert result['asset'] == 'BTC'
    assert result['status'] == 'skipped'
    assert result['reason'] == 'disabled'
    assert result['dry_run'] is True


def test_clob_aggregate_materialize_maintenance_runs_dry_run_and_marks_attempt(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, materialize_enabled=True)
    calls = []

    def fake_materialize(*args, **kwargs):
        calls.append((args, kwargs))
        return {'status': 'ok', 'aggregate_row_count': 3, 'written': 0, 'dry_run': True}

    monkeypatch.setattr(maintenance, 'materialize_clob_aggregates', fake_materialize)

    result = maintenance.maybe_run_clob_aggregate_materialize('btc', '5m', now=NOW)
    last = fetch_one('SELECT * FROM job_locks WHERE name=?', (maintenance.clob_aggregate_last_run_name('BTC', '5m'),))
    lock = fetch_one('SELECT * FROM job_locks WHERE name=?', (maintenance.clob_aggregate_lock_name('BTC', '5m'),))

    assert result['status'] == 'ok'
    assert result['dry_run'] is True
    assert calls[0][0] == ('BTC', '5m')
    assert calls[0][1]['limit_bars'] == 12
    assert calls[0][1]['snapshot_limit'] == 345
    assert calls[0][1]['apply'] is False
    assert last['owner'] == 'dry_run'
    assert lock is None


def test_clob_aggregate_materialize_maintenance_passes_apply_mode(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, materialize_enabled=True, materialize_apply=True)
    calls = []

    def fake_materialize(*args, **kwargs):
        calls.append((args, kwargs))
        return {'status': 'ok', 'aggregate_row_count': 3, 'written': 3, 'dry_run': False}

    monkeypatch.setattr(maintenance, 'materialize_clob_aggregates', fake_materialize)

    result = maintenance.maybe_run_clob_aggregate_materialize('btc', '5m', now=NOW)
    last = fetch_one('SELECT * FROM job_locks WHERE name=?', (maintenance.clob_aggregate_last_run_name('BTC', '5m'),))

    assert result['status'] == 'ok'
    assert result['apply'] is True
    assert result['dry_run'] is False
    assert result['materialize']['dry_run'] is False
    assert calls[0][0] == ('BTC', '5m')
    assert calls[0][1]['apply'] is True
    assert last['owner'] == 'applied'


def test_clob_aggregate_materialize_maintenance_skips_before_interval(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, materialize_enabled=True, materialize_interval_seconds=86_400)
    maintenance.mark_clob_aggregate_attempt('BTC', '5m', NOW - 100, 'dry_run')

    def fail_materialize(*args, **kwargs):
        raise AssertionError('materialize should not run before interval elapses')

    monkeypatch.setattr(maintenance, 'materialize_clob_aggregates', fail_materialize)

    result = maintenance.maybe_run_clob_aggregate_materialize('BTC', '5m', now=NOW)

    assert result['status'] == 'skipped'
    assert result['reason'] == 'interval_not_elapsed'
    assert result['next_due_at'] == NOW - 100 + 86_400


def test_clob_aggregate_materialize_maintenance_records_error(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, materialize_enabled=True)

    def fail_materialize(*args, **kwargs):
        raise RuntimeError('boom')

    monkeypatch.setattr(maintenance, 'materialize_clob_aggregates', fail_materialize)

    result = maintenance.maybe_run_clob_aggregate_materialize('BTC', '5m', now=NOW)
    event = fetch_one('SELECT * FROM data_quality_events ORDER BY id DESC LIMIT 1')
    last = fetch_one('SELECT * FROM job_locks WHERE name=?', (maintenance.clob_aggregate_last_run_name('BTC', '5m'),))

    assert result['status'] == 'error'
    assert 'RuntimeError' in result['error']
    assert event['source'] == 'clob_aggregate_materialize'
    assert last['owner'] == 'error'


def test_data_worker_includes_clob_aggregate_materialize_summary(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, materialize_enabled=True)
    monkeypatch.setattr(data_worker, 'BinanceKlinesCollector', lambda timeout=20: type('K', (), {'collect_recent': lambda self, asset, interval, limit: 1})())
    monkeypatch.setattr(data_worker, 'BinanceFuturesSentimentCollector', lambda timeout=20: type('F', (), {'collect': lambda self, asset, interval: 1})())
    monkeypatch.setattr(data_worker, 'PolymarketGammaCollector', lambda timeout=10: object())
    monkeypatch.setattr(data_worker, 'PolymarketClobCollector', lambda timeout=10: object())
    monkeypatch.setattr(data_worker, 'build_and_store', lambda asset, interval: {'rows': 1})
    monkeypatch.setattr(data_worker, 'maybe_run_retention_cleanup', lambda: {'enabled': False, 'status': 'skipped', 'reason': 'disabled'})
    monkeypatch.setattr(data_worker, 'maybe_run_clob_aggregate_materialize', lambda asset, interval: {'enabled': True, 'status': 'ok', 'asset': asset, 'interval': interval})

    result = data_worker.run_once(backfill=False)
    step = result['assets']['BTC']['5m']

    assert result['errors'] == []
    assert step['clob_aggregate_materialize']['status'] == 'ok'
    assert result['retention']['status'] == 'skipped'


def test_data_worker_prefetches_clob_before_materialize_when_enabled(tmp_path, monkeypatch):
    _use_tmp_settings(
        tmp_path,
        monkeypatch,
        polymarket_enabled=True,
        materialize_enabled=True,
        materialize_prefetch_enabled=True,
        materialize_prefetch_max_slots=3,
    )
    calls = []

    class ClobCollector:
        def collect_for_asset(self, asset, max_slots=8, horizon_minutes=None):
            calls.append(('prefetch', asset, max_slots, horizon_minutes))
            return 2

    monkeypatch.setattr(data_worker, 'BinanceKlinesCollector', lambda timeout=20: type('K', (), {'collect_recent': lambda self, asset, interval, limit: 1})())
    monkeypatch.setattr(data_worker, 'BinanceFuturesSentimentCollector', lambda timeout=20: type('F', (), {'collect': lambda self, asset, interval: 1})())
    monkeypatch.setattr(data_worker, 'PolymarketGammaCollector', lambda timeout=10: object())
    monkeypatch.setattr(data_worker, 'PolymarketClobCollector', lambda timeout=10: ClobCollector())
    monkeypatch.setattr(data_worker, 'build_and_store', lambda asset, interval: {'rows': 1})
    monkeypatch.setattr(data_worker, 'maybe_run_retention_cleanup', lambda: {'enabled': False, 'status': 'skipped', 'reason': 'disabled'})

    def fake_materialize(asset, interval):
        calls.append(('materialize', asset, interval))
        return {'enabled': True, 'status': 'ok', 'asset': asset, 'interval': interval}

    monkeypatch.setattr(data_worker, 'maybe_run_clob_aggregate_materialize', fake_materialize)

    result = data_worker.run_once(backfill=False, collect_polymarket=False, collect_clob=False)
    step = result['assets']['BTC']['5m']

    assert result['errors'] == []
    assert step['clob_aggregate_prefetch_snapshots_saved'] == 2
    assert calls == [('prefetch', 'BTC', 3, 5), ('materialize', 'BTC', '5m')]


def test_data_worker_does_not_prefetch_clob_before_materialize_by_default(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, polymarket_enabled=True, materialize_enabled=True)
    calls = []

    class ClobCollector:
        def collect_for_asset(self, *args, **kwargs):
            calls.append(('prefetch', args, kwargs))
            return 2

    monkeypatch.setattr(data_worker, 'BinanceKlinesCollector', lambda timeout=20: type('K', (), {'collect_recent': lambda self, asset, interval, limit: 1})())
    monkeypatch.setattr(data_worker, 'BinanceFuturesSentimentCollector', lambda timeout=20: type('F', (), {'collect': lambda self, asset, interval: 1})())
    monkeypatch.setattr(data_worker, 'PolymarketGammaCollector', lambda timeout=10: object())
    monkeypatch.setattr(data_worker, 'PolymarketClobCollector', lambda timeout=10: ClobCollector())
    monkeypatch.setattr(data_worker, 'build_and_store', lambda asset, interval: {'rows': 1})
    monkeypatch.setattr(data_worker, 'maybe_run_retention_cleanup', lambda: {'enabled': False, 'status': 'skipped', 'reason': 'disabled'})
    monkeypatch.setattr(data_worker, 'maybe_run_clob_aggregate_materialize', lambda asset, interval: {'enabled': True, 'status': 'ok'})

    result = data_worker.run_once(backfill=False, collect_polymarket=False, collect_clob=False)
    step = result['assets']['BTC']['5m']

    assert result['errors'] == []
    assert 'clob_aggregate_prefetch_snapshots_saved' not in step
    assert calls == []



def test_cutoff_aligned_clob_helpers_wake_before_bar_close(tmp_path, monkeypatch):
    settings = _use_tmp_settings(tmp_path, monkeypatch)

    assert data_worker._next_sleep_seconds(settings, now=1140.0, default_sleep=60) == 55
    assert data_worker._cutoff_aligned_clob_due(settings, now=1194.0) is True
    assert data_worker._cutoff_aligned_clob_due(settings, now=1180.0) is False


def test_cutoff_aligned_clob_helpers_can_be_disabled(tmp_path, monkeypatch):
    settings = _use_tmp_settings(tmp_path, monkeypatch, cutoff_aligned_collect_enabled=False)

    assert data_worker._next_sleep_seconds(settings, now=1140.0, default_sleep=60) == 60
    assert data_worker._cutoff_aligned_clob_due(settings, now=1194.0) is False

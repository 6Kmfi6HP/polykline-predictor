from pathlib import Path

import app.storage.db as storage_db
import app.storage.migrations as migrations
import app.storage.retention as retention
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
        retention_enabled: bool = False,
        retention_apply: bool = False,
        retention_interval_seconds: int = 86_400,
    ):
        self.db_path = db_path
        self.model_dir = model_dir
        self.assets = ['BTC']
        self.intervals = ['5m']
        self.backfill_limit = 1
        self.recent_kline_limit = 1
        self.polymarket_enabled = False
        self.polymarket_horizons = [5]
        self.retention_enabled = retention_enabled
        self.retention_apply = retention_apply
        self.retention_interval_seconds = retention_interval_seconds
        self.retention_lock_ttl_seconds = 3_600
        self.retention_prediction_days = 30
        self.retention_orderbook_days = 7
        self.retention_data_quality_days = 30
        self.retention_data_quality_max_rows = 1_000
        self.retention_model_keep_recent = 3


def _use_tmp_settings(tmp_path, monkeypatch, **kwargs):
    settings = _SettingsStub(tmp_path / 'maintenance.db', tmp_path / 'models', **kwargs)
    for module in (storage_db, migrations, retention, maintenance, data_worker):
        monkeypatch.setattr(module, 'get_settings', lambda: settings)
    init_db(settings.db_path)
    return settings


def test_retention_maintenance_default_disabled_skips(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch)
    called = {'value': False}

    def fake_cleanup(*args, **kwargs):
        called['value'] = True
        return {}

    monkeypatch.setattr(maintenance, 'cleanup_retention', fake_cleanup)

    result = maintenance.maybe_run_retention_cleanup(now=NOW)

    assert result['status'] == 'skipped'
    assert result['reason'] == 'disabled'
    assert result['dry_run'] is True
    assert called['value'] is False


def test_retention_maintenance_runs_dry_run_and_marks_last_attempt(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, retention_enabled=True)
    calls = []

    def fake_cleanup(**kwargs):
        calls.append(kwargs)
        return {'dry_run': kwargs['dry_run'], 'tables': {}, 'models': {}}

    monkeypatch.setattr(maintenance, 'cleanup_retention', fake_cleanup)

    result = maintenance.maybe_run_retention_cleanup(now=NOW)
    last = fetch_one('SELECT * FROM job_locks WHERE name=?', (maintenance.RETENTION_LAST_RUN_NAME,))
    lock = fetch_one('SELECT * FROM job_locks WHERE name=?', (maintenance.RETENTION_LOCK_NAME,))

    assert result['status'] == 'ok'
    assert result['dry_run'] is True
    assert calls[0]['dry_run'] is True
    assert calls[0]['now'] == NOW
    assert last['owner'] == 'dry_run'
    assert lock is None


def test_retention_maintenance_skips_before_interval_elapses(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, retention_enabled=True, retention_interval_seconds=86_400)
    maintenance.mark_retention_attempt(NOW - 100, 'dry_run')

    def fail_cleanup(*args, **kwargs):
        raise AssertionError('retention cleanup should not run before interval elapses')

    monkeypatch.setattr(maintenance, 'cleanup_retention', fail_cleanup)

    result = maintenance.maybe_run_retention_cleanup(now=NOW)

    assert result['status'] == 'skipped'
    assert result['reason'] == 'interval_not_elapsed'
    assert result['next_due_at'] == NOW - 100 + 86_400


def test_retention_maintenance_respects_lock(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, retention_enabled=True)
    assert maintenance.acquire_job_lock(maintenance.RETENTION_LOCK_NAME, 'other', 3_600, NOW) is True

    def fail_cleanup(*args, **kwargs):
        raise AssertionError('locked retention cleanup should not run')

    monkeypatch.setattr(maintenance, 'cleanup_retention', fail_cleanup)

    result = maintenance.maybe_run_retention_cleanup(now=NOW + 1)

    assert result['status'] == 'locked'
    assert result['reason'] == 'lock_held'


def test_retention_maintenance_records_error_without_raising(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch, retention_enabled=True)

    def fail_cleanup(*args, **kwargs):
        raise RuntimeError('boom')

    monkeypatch.setattr(maintenance, 'cleanup_retention', fail_cleanup)

    result = maintenance.maybe_run_retention_cleanup(now=NOW)
    event = fetch_one('SELECT * FROM data_quality_events ORDER BY id DESC LIMIT 1')
    last = fetch_one('SELECT * FROM job_locks WHERE name=?', (maintenance.RETENTION_LAST_RUN_NAME,))

    assert result['status'] == 'error'
    assert 'RuntimeError' in result['error']
    assert event['source'] == 'retention_cleanup'
    assert last['owner'] == 'error'


def test_data_worker_includes_retention_summary_without_marking_error(tmp_path, monkeypatch):
    _use_tmp_settings(tmp_path, monkeypatch)
    monkeypatch.setattr(data_worker, 'BinanceKlinesCollector', lambda timeout=20: type('K', (), {'collect_recent': lambda self, asset, interval, limit: 1})())
    monkeypatch.setattr(data_worker, 'BinanceFuturesSentimentCollector', lambda timeout=20: type('F', (), {'collect': lambda self, asset, interval: 1})())
    monkeypatch.setattr(data_worker, 'PolymarketGammaCollector', lambda timeout=10: object())
    monkeypatch.setattr(data_worker, 'PolymarketClobCollector', lambda timeout=10: object())
    monkeypatch.setattr(data_worker, 'build_and_store', lambda asset, interval: {'rows': 1})
    monkeypatch.setattr(data_worker, 'maybe_run_retention_cleanup', lambda: {'enabled': False, 'status': 'skipped', 'reason': 'disabled'})

    result = data_worker.run_once(backfill=False)

    assert result['errors'] == []
    assert result['retention']['status'] == 'skipped'

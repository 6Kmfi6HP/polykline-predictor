import json
import time
from pathlib import Path

import app.services.status as status
import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.storage.db import connect
from app.storage.migrations import init_db


class _SettingsStub:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.model_dir = db_path.parent / 'models'
        self.assets = ['BTC']
        self.intervals = ['5m']
        self.data_refresh_seconds = 60
        self.predict_refresh_seconds = 60
        self.training_interval_seconds = 3600
        self.training_start_delay_seconds = 120
        self.worker_heartbeat_stale_grace_seconds = 30


def _use_tmp_db(tmp_path, monkeypatch):
    settings = _SettingsStub(tmp_path / 'worker-health.db')
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    monkeypatch.setattr(status, 'get_settings', lambda: settings)
    init_db(settings.db_path)
    return settings


def _heartbeat(db_path: Path, name: str, worker_status: str, last_seen: int, details: dict | None = None, error: str | None = None):
    with connect(db_path) as conn:
        conn.execute(
            '''INSERT INTO worker_heartbeats(name, status, last_seen, details_json, error)
               VALUES(?, ?, ?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET
                 status=excluded.status,
                 last_seen=excluded.last_seen,
                 details_json=excluded.details_json,
                 error=excluded.error''',
            (name, worker_status, int(last_seen), json.dumps(details or {}), error),
        )
        conn.commit()


def test_worker_status_marks_stale_and_uses_worker_specific_thresholds(tmp_path, monkeypatch):
    settings = _use_tmp_db(tmp_path, monkeypatch)
    now = int(time.time())
    _heartbeat(settings.db_path, 'data-worker', 'ok', now - 20, {'next_sleep_seconds': 60})
    _heartbeat(settings.db_path, 'trainer', 'ok', now - 3000)
    _heartbeat(settings.db_path, 'predictor', 'ok', now - 1000)

    rows = status.worker_status()

    assert rows['data-worker']['health_status'] == 'ok'
    assert rows['data-worker']['stale_after_seconds'] == 90
    assert rows['trainer']['health_status'] == 'ok'
    assert rows['trainer']['stale_after_seconds'] == 3630
    assert rows['predictor']['health_status'] == 'stale'
    assert rows['predictor']['is_stale'] is True


def test_worker_health_treats_partial_as_degraded_but_healthy(tmp_path, monkeypatch):
    settings = _use_tmp_db(tmp_path, monkeypatch)
    _heartbeat(settings.db_path, 'data-worker', 'partial', int(time.time()), error='external api timeout')

    health = status.worker_health('data-worker')

    assert health['ok'] is True
    assert health['workers']['data-worker']['healthy'] is True
    assert health['workers']['data-worker']['health_status'] == 'degraded'


def test_worker_health_fails_missing_stale_and_error_workers(tmp_path, monkeypatch):
    settings = _use_tmp_db(tmp_path, monkeypatch)
    now = int(time.time())
    _heartbeat(settings.db_path, 'trainer', 'error', now, error='boom')
    _heartbeat(settings.db_path, 'predictor', 'ok', now - 1000)

    missing = status.worker_health('data-worker')
    errored = status.worker_health('trainer')
    stale = status.worker_health('predictor')

    assert missing['ok'] is False
    assert missing['workers']['data-worker']['health_status'] == 'missing'
    assert errored['ok'] is False
    assert errored['workers']['trainer']['health_status'] == 'error'
    assert stale['ok'] is False
    assert stale['workers']['predictor']['health_status'] == 'stale'

import json
from pathlib import Path

import joblib
import numpy as np

import app.storage.db as storage_db
import app.storage.migrations as migrations
import app.models.registry as model_registry
from app.inference.predictor import predict_latest
from app.models.registry import promote_active_model
from app.storage.db import fetch_one, insert_many
from app.storage.migrations import init_db


class _ProbModel:
    def __init__(self, probability: float):
        self.probability = probability

    def predict_proba(self, X):
        p = np.full(len(X), self.probability, dtype=float)
        return np.column_stack([1.0 - p, p])


class _ReturnModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


def _use_tmp_db(tmp_path, monkeypatch, name: str):
    db_path = tmp_path / name
    settings = type('SettingsStub', (), {'db_path': db_path, 'model_dir': tmp_path / 'models'})()
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    monkeypatch.setattr(model_registry, 'get_settings', lambda: settings)
    init_db(db_path)
    return settings


def _seed_feature_and_price():
    ts = 1700000000000
    insert_many('feature_bars', [{
        'asset': 'BTC',
        'interval': '5m',
        'bar_open_time': ts,
        'ret_1': 0.01,
        'pm_up_prob': 0.55,
        'pm_prob_edge': 0.03,
    }])
    insert_many('crypto_klines', [{
        'exchange': 'binance_spot',
        'asset': 'BTC',
        'interval': '5m',
        'open_time': ts,
        'close_time': ts + 299999,
        'open': 100.0,
        'high': 101.0,
        'low': 99.0,
        'close': 100.0,
        'volume': 1.0,
    }])


def _register_model(settings, target: str, version: str, model, *, created_at: int):
    kind = 'direction' if 'direction' in target else 'return'
    artifact = settings.model_dir / kind / target / f'{version}.joblib'
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        'model': model,
        'feature_columns': ['ret_1'],
        'target': target,
        'feature_set': 'kline_basic',
        'kind': kind,
        'metrics': {},
        'trained_until': 1700000000000,
    }, artifact)
    insert_many('model_registry', [{
        'asset': 'BTC',
        'interval': '5m',
        'target': target,
        'model_kind': kind,
        'feature_set': 'kline_basic',
        'model_version': version,
        'artifact_path': str(artifact),
        'feature_columns_json': json.dumps(['ret_1']),
        'metrics_json': '{}',
        'trained_until': 1700000000000,
        'created_at': created_at,
    }])
    return artifact


def test_predict_latest_prefers_active_model_over_newer_latest(tmp_path, monkeypatch):
    settings = _use_tmp_db(tmp_path, monkeypatch, 'predict-active.db')
    _seed_feature_and_price()
    _register_model(settings, 'future_direction_1', 'active-v1', _ProbModel(0.8), created_at=100)
    _register_model(settings, 'future_direction_1', 'latest-v2', _ProbModel(0.2), created_at=200)
    promote_active_model('BTC', '5m', 'future_direction_1', 'active-v1', 'kline_basic')

    out = predict_latest('BTC', '5m')

    assert out['prob_up_1'] == 0.8
    assert 'active:active-v1' in out['model_version']
    assert 'latest:latest-v2' not in out['model_version']
    row = fetch_one('SELECT * FROM predictions WHERE asset=? AND interval=?', ('BTC', '5m'))
    assert row['prob_up_1'] == 0.8
    assert 'active:active-v1' in row['model_version']


def test_predict_latest_falls_back_when_active_artifact_missing(tmp_path, monkeypatch):
    settings = _use_tmp_db(tmp_path, monkeypatch, 'predict-fallback.db')
    _seed_feature_and_price()
    _register_model(settings, 'future_direction_1', 'latest-v2', _ProbModel(0.7), created_at=200)
    promote_active_model('BTC', '5m', 'future_direction_1', 'missing-active-v1', 'kline_basic')

    out = predict_latest('BTC', '5m')

    assert out['prob_up_1'] == 0.7
    assert 'fallback_latest:latest-v2' in out['model_version']
    event = fetch_one('SELECT * FROM data_quality_events ORDER BY id DESC LIMIT 1')
    assert event['source'] == 'prediction_model_fallback'
    assert event['severity'] == 'warning'
    assert 'missing artifact_path' in event['message']


def test_predict_latest_uses_pm_fallback_when_no_models(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'predict-pm.db')
    _seed_feature_and_price()

    out = predict_latest('BTC', '5m')

    assert out['prob_up_1'] == 0.55
    assert out['prob_up_3'] == 0.55
    assert out['prob_up_5'] == 0.55
    assert out['model_version'] == 'fallback_pm_only'

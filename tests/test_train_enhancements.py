import json

import numpy as np

import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.storage.db import fetch_one, insert_many
from app.storage.migrations import init_db
from app.training import train as train_mod
from app.training.build_dataset import FEATURE_SETS


class _SettingsStub:
    def __init__(self, db_path, model_dir):
        self.db_path = db_path
        self.model_dir = model_dir
        self.lightgbm_n_estimators = 123
        self.lightgbm_early_stopping_rounds = 7
        self.lightgbm_learning_rate = 0.05
        self.lightgbm_num_leaves = 17
        self.lightgbm_n_jobs = 2


class _FakeClassifier:
    last_instance = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.best_iteration_ = 11
        self.evals_result_ = {'valid_0': {'binary_logloss': [0.7, 0.5]}}
        self.feature_importances_ = np.asarray([3, 10, 1, 0, 2, 5, 4, 6, 7, 8, 9, 11, 12], dtype=float)
        self.fit_kwargs = None
        _FakeClassifier.last_instance = self

    def fit(self, X, y, **kwargs):
        self.fit_kwargs = kwargs
        return self

    def predict_proba(self, X):
        p = np.where(np.arange(len(X)) % 2 == 0, 0.65, 0.35)
        return np.column_stack([1.0 - p, p])


class _FakeRegressor:
    last_instance = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.best_iteration_ = 13
        self.evals_result_ = {'valid_0': {'rmse': [0.02, 0.01]}}
        self.feature_importances_ = np.asarray([float(i) for i in range(13)], dtype=float)
        self.fit_kwargs = None
        _FakeRegressor.last_instance = self

    def fit(self, X, y, **kwargs):
        self.fit_kwargs = kwargs
        return self

    def predict(self, X):
        return np.where(np.arange(len(X)) % 2 == 0, 0.001, -0.001)


def _use_tmp_db(tmp_path, monkeypatch, name: str):
    settings = _SettingsStub(tmp_path / name, tmp_path / 'models')
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    monkeypatch.setattr(train_mod, 'get_settings', lambda: settings)
    init_db(settings.db_path)
    return settings


def _seed_rows(n: int = 140):
    base = 1700000000000
    feature_cols = FEATURE_SETS['kline_basic']
    features = []
    labels = []
    for i in range(n):
        feature = {'asset': 'BTC', 'interval': '5m', 'bar_open_time': base + i * 300000}
        for j, col in enumerate(feature_cols):
            feature[col] = float((i + j) % 11) / 10.0
        features.append(feature)
        labels.append({
            'asset': 'BTC',
            'interval': '5m',
            'bar_open_time': base + i * 300000,
            'future_direction_1': 1 if i % 2 else 0,
            'future_return_1': (1 if i % 2 else -1) * 0.001,
        })
    insert_many('feature_bars', features)
    insert_many('labels', labels)


def test_direction_training_uses_lightgbm_early_stopping_and_records_audit_metrics(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'train-direction.db')
    _seed_rows()
    monkeypatch.setattr(train_mod, 'LGBMClassifier', _FakeClassifier)
    monkeypatch.setattr(train_mod, 'early_stopping', lambda rounds, verbose=False: {'rounds': rounds, 'verbose': verbose})
    monkeypatch.setattr(train_mod, 'log_evaluation', lambda period=0: {'period': period})

    result = train_mod.train_direction_model('BTC', '5m', 1, 'kline_basic')

    model = _FakeClassifier.last_instance
    assert model.kwargs['n_estimators'] == 123
    assert model.kwargs['learning_rate'] == 0.05
    assert model.kwargs['num_leaves'] == 17
    assert model.kwargs['n_jobs'] == 2
    assert model.fit_kwargs['eval_metric'] == 'binary_logloss'
    assert model.fit_kwargs['callbacks'][0]['rounds'] == 7

    metrics = result['metrics']
    assert 'accuracy' in metrics
    assert metrics['best_iteration'] == 11
    assert metrics['evals_result']['valid_0']['binary_logloss'] == [0.7, 0.5]
    assert 'train_metrics' in metrics
    assert 'validation_metrics' in metrics
    assert 'test_metrics' in metrics
    assert metrics['top_feature_importance'][0]['feature'] == 'is_us_session'

    row = fetch_one('SELECT * FROM model_registry WHERE model_version=?', (result['model_version'],))
    saved_metrics = json.loads(row['metrics_json'])
    assert saved_metrics['best_iteration'] == 11
    assert saved_metrics['top_feature_importance'][0]['feature'] == 'is_us_session'


def test_return_training_records_regression_audit_metrics(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'train-return.db')
    _seed_rows()
    monkeypatch.setattr(train_mod, 'LGBMRegressor', _FakeRegressor)
    monkeypatch.setattr(train_mod, 'early_stopping', lambda rounds, verbose=False: {'rounds': rounds, 'verbose': verbose})
    monkeypatch.setattr(train_mod, 'log_evaluation', lambda period=0: {'period': period})

    result = train_mod.train_return_model('BTC', '5m', 1, 'kline_basic')

    model = _FakeRegressor.last_instance
    assert model.fit_kwargs['eval_metric'] == 'rmse'
    assert model.fit_kwargs['callbacks'][0]['rounds'] == 7
    metrics = result['metrics']
    assert 'rmse' in metrics
    assert metrics['best_iteration'] == 13
    assert metrics['evals_result']['valid_0']['rmse'] == [0.02, 0.01]
    assert metrics['top_feature_importance'][0]['importance'] == 12.0

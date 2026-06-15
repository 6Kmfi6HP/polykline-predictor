import json

import numpy as np

import app.storage.db as storage_db
from app.storage.db import fetch_one, insert_many
import app.storage.migrations as migrations
from app.storage.migrations import init_db
from app.training import walk_forward as wf
from app.training.build_dataset import FEATURE_SETS


class _DummyClassifier:
    def __init__(self, *args, **kwargs):
        pass

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        p = np.where(np.arange(len(X)) % 2 == 0, 0.35, 0.65)
        return np.column_stack([1.0 - p, p])


class _DummyRegressor:
    def __init__(self, *args, **kwargs):
        pass

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.where(np.arange(len(X)) % 2 == 0, -0.001, 0.001)


def _seed_rows(n: int = 36):
    base = 1700000000000
    feature_cols = FEATURE_SETS['kline_basic']
    features = []
    labels = []
    for i in range(n):
        row = {
            'asset': 'BTC',
            'interval': '5m',
            'bar_open_time': base + i * 300000,
        }
        for j, col in enumerate(feature_cols):
            row[col] = float((i + j) % 7) / 10.0
        features.append(row)
        labels.append({
            'asset': 'BTC',
            'interval': '5m',
            'bar_open_time': base + i * 300000,
            'future_direction_1': 1 if i % 3 else 0,
            'future_return_1': (1 if i % 2 else -1) * 0.001 * (1 + i % 5),
        })
    insert_many('feature_bars', features)
    insert_many('labels', labels)


def _use_tmp_db(tmp_path, monkeypatch, name: str):
    db_path = tmp_path / name
    settings = type('SettingsStub', (), {'db_path': db_path, 'model_dir': tmp_path / 'models'})()
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    init_db(db_path)
    return db_path


def test_walk_forward_persists_successful_run(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'wf.db')
    monkeypatch.setattr(wf, 'LGBMClassifier', _DummyClassifier)
    _seed_rows()

    result = wf.walk_forward_validate(
        'btc',
        '5m',
        'future_direction_1',
        feature_set='kline_basic',
        train_size=12,
        test_size=6,
        step_size=6,
        gap_bars=1,
        persist=True,
        model_version='candidate-test',
    )

    assert result['run_id'] > 0
    assert result['fold_count'] == 3
    assert result['folds'][0]['test_start_index'] == 13
    assert result['folds'][0]['train_end_time'] < result['folds'][0]['test_start_time']
    assert 'accuracy' in result['summary']
    assert 'mean' in result['summary']['accuracy']
    assert {'constant_0_5_prob', 'majority_class', 'last_direction'} <= set(result['baseline_metrics']['summary'])
    assert result['baseline_metrics']['summary']['constant_0_5_prob']['brier_score']['mean'] == 0.25
    assert 'candidate_vs_baseline' in result['summary']
    assert 'brier_score' in result['candidate_vs_baseline']

    row = fetch_one('SELECT * FROM walk_forward_runs WHERE id=?', (result['run_id'],))
    assert row['asset'] == 'BTC'
    assert row['status'] == 'ok'
    assert row['fold_count'] == 3
    assert row['model_version'] == 'candidate-test'
    assert json.loads(row['summary_metrics_json'])['accuracy']['mean'] is not None
    assert json.loads(row['baseline_metrics_json'])['summary']['constant_0_5_prob']['brier_score']['mean'] == 0.25

    runs = wf.recent_walk_forward_runs(asset='BTC', interval='5m', target='future_direction_1')
    assert runs[0]['id'] == result['run_id']
    assert runs[0]['summary_metrics']['accuracy']['mean'] is not None
    assert runs[0]['baseline_metrics']['summary']['majority_class']['accuracy']['mean'] is not None


def test_walk_forward_return_baselines(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'wf-return.db')
    monkeypatch.setattr(wf, 'LGBMRegressor', _DummyRegressor)
    _seed_rows()

    result = wf.walk_forward_validate(
        'BTC',
        '5m',
        'future_return_1',
        feature_set='kline_basic',
        train_size=12,
        test_size=6,
        step_size=6,
        gap_bars=1,
        persist=True,
        model_version='return-candidate-test',
    )

    assert {'zero_return', 'last_return'} <= set(result['baseline_metrics']['summary'])
    assert result['baseline_metrics']['summary']['zero_return']['rmse']['mean'] is not None
    assert result['baseline_metrics']['summary']['last_return']['directional_hit_rate']['mean'] is not None
    assert 'rmse' in result['candidate_vs_baseline']

    row = fetch_one('SELECT * FROM walk_forward_runs WHERE id=?', (result['run_id'],))
    baseline = json.loads(row['baseline_metrics_json'])
    assert baseline['summary']['zero_return']['rmse']['mean'] is not None
    assert baseline['candidate_vs_baseline']['rmse']['best_baseline'] in {'zero_return', 'last_return'}


def test_walk_forward_persists_error_run(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'wf-error.db')
    _seed_rows(n=10)

    try:
        wf.walk_forward_validate(
            'BTC',
            '5m',
            'future_direction_1',
            feature_set='kline_basic',
            train_size=12,
            test_size=6,
            persist=True,
        )
    except ValueError as exc:
        assert 'need' in str(exc)
    else:
        raise AssertionError('expected ValueError for insufficient rows')

    row = fetch_one('SELECT * FROM walk_forward_runs ORDER BY id DESC LIMIT 1')
    assert row['status'] == 'error'
    assert row['fold_count'] == 0
    assert 'ValueError' in row['error']

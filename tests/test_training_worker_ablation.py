import time
from pathlib import Path

import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.services import training_worker as tw
from app.storage.db import fetch_one
from app.storage.migrations import init_db
from app.training.feature_set_recommendations import recommend_feature_sets
from app.training.walk_forward import _insert_walk_forward_run


def _stat(mean):
    return {'mean': mean, 'std': 0.0, 'min': mean, 'max': mean}


class _SettingsStub:
    def __init__(self, db_path: Path, model_dir: Path, *, ablation_enabled: bool = False, interval_seconds: int = 86400):
        self.db_path = db_path
        self.model_dir = model_dir
        self.min_train_rows = 500
        self.train_feature_set = 'all'
        self.train_kinds = ['direction']
        self.train_horizons = [1]
        self.walk_forward_enabled = False
        self.walk_forward_train_size = 12
        self.walk_forward_test_size = 6
        self.walk_forward_step_size = 6
        self.walk_forward_gap_bars = 1
        self.walk_forward_min_folds = 2
        self.walk_forward_max_train_size = None
        self.walk_forward_expanding = False
        self.ablation_enabled = ablation_enabled
        self.ablation_interval_seconds = interval_seconds
        self.ablation_feature_sets = ['kline_ta', 'all']
        self.ablation_targets = ['future_direction_1']
        self.ablation_baseline_feature_set = 'kline_ta'


def _use_tmp_db(tmp_path, monkeypatch, name: str, **settings_kwargs):
    settings = _SettingsStub(tmp_path / name, tmp_path / 'models', **settings_kwargs)
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    monkeypatch.setattr(tw, 'get_settings', lambda: settings)
    init_db(settings.db_path)
    return settings


def _insert_ablation_row(asset: str, interval: str, target: str, feature_set: str, auc: float, started_at: int | None = None):
    started = int(started_at or time.time())
    return _insert_walk_forward_run(
        asset=asset,
        interval=interval,
        target=target,
        feature_set=feature_set,
        model_version=f'ablation:{feature_set}',
        train_size=12,
        test_size=6,
        step_size=6,
        gap_bars=1,
        fold_count=2,
        summary_metrics={'auc': _stat(auc), 'brier_score': _stat(0.24)},
        fold_metrics=[],
        baseline_metrics={},
        status='ok',
        error=None,
        started_at=started,
        finished_at=started,
    )


def test_periodic_ablation_default_disabled_skips_without_running(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'ablation-disabled.db', ablation_enabled=False)
    called = {'value': False}

    def fake_ablation(*args, **kwargs):
        called['value'] = True
        return {}

    monkeypatch.setattr(tw, 'walk_forward_feature_set_ablation', fake_ablation)

    result = tw._maybe_run_feature_set_ablation('BTC', '5m', rows=600)

    assert result == {'enabled': False, 'status': 'skipped', 'reason': 'disabled'}
    assert called['value'] is False


def test_periodic_ablation_runs_when_enabled_and_due(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'ablation-due.db', ablation_enabled=True)
    calls = []

    def fake_ablation(asset, interval, target, **kwargs):
        calls.append((asset, interval, target, kwargs))
        baseline_id = _insert_ablation_row(asset, interval, target, 'kline_ta', 0.53)
        all_id = _insert_ablation_row(asset, interval, target, 'all', 0.57)
        return {
            'runs': [
                {'feature_set': 'kline_ta', 'status': 'ok', 'run_id': baseline_id},
                {'feature_set': 'all', 'status': 'ok', 'run_id': all_id},
            ],
            'comparison': {'status': 'ok'},
            'best_by_metric': {'auc': {'feature_set': 'all', 'mean': 0.57}},
        }

    monkeypatch.setattr(tw, 'walk_forward_feature_set_ablation', fake_ablation)

    result = tw._maybe_run_feature_set_ablation('BTC', '5m', rows=600)
    rec = recommend_feature_sets(asset='BTC', interval='5m', target='future_direction_1', baseline_feature_set='kline_ta')[0]

    assert result['status'] == 'ok'
    assert result['runs'][0]['run_ids']
    assert calls[0][3]['persist'] is True
    assert calls[0][3]['feature_sets'] == ['kline_ta', 'all']
    assert rec['recommended_feature_set'] == 'all'
    assert rec['baseline_score'] == 0.53
    assert round(rec['improvement_vs_baseline'], 6) == 0.04


def test_periodic_ablation_skips_before_interval_elapses(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'ablation-skip.db', ablation_enabled=True, interval_seconds=86400)
    _insert_ablation_row('BTC', '5m', 'future_direction_1', 'kline_ta', 0.53, started_at=int(time.time()))

    def fail_ablation(*args, **kwargs):
        raise AssertionError('ablation should not run before interval elapses')

    monkeypatch.setattr(tw, 'walk_forward_feature_set_ablation', fail_ablation)

    result = tw._maybe_run_feature_set_ablation('BTC', '5m', rows=600)

    assert result['status'] == 'skipped'
    assert result['reason'] == 'interval_not_elapsed'
    assert result['skipped'][0]['target'] == 'future_direction_1'


def test_periodic_ablation_records_error_without_raising(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'ablation-error.db', ablation_enabled=True)

    def fail_ablation(*args, **kwargs):
        raise RuntimeError('boom')

    monkeypatch.setattr(tw, 'walk_forward_feature_set_ablation', fail_ablation)

    result = tw._maybe_run_feature_set_ablation('BTC', '5m', rows=600)

    assert result['status'] == 'error'
    assert 'RuntimeError' in result['errors'][0]['error']
    run = fetch_one('SELECT * FROM walk_forward_runs ORDER BY id DESC LIMIT 1')
    assert run['model_version'] == 'ablation:error'
    assert run['status'] == 'error'
    event = fetch_one('SELECT * FROM data_quality_events ORDER BY id DESC LIMIT 1')
    assert event['source'] == 'training_worker'
    assert 'ablation' in event['message']


def test_ablation_error_does_not_break_training_flow(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'ablation-train-flow.db', ablation_enabled=True)
    monkeypatch.setattr(tw, '_joined_row_count', lambda asset, interval: 600)
    monkeypatch.setattr(tw, 'build_and_store', lambda asset, interval: {'rows': 600})
    monkeypatch.setattr(tw, '_should_train_target', lambda asset, interval, target: True)
    monkeypatch.setattr(tw, 'train_direction_model', lambda asset, interval, horizon, feature_set: {'model_version': 'candidate-v1'})
    monkeypatch.setattr(tw, '_maybe_evaluate_and_promote', lambda *args, **kwargs: None)
    monkeypatch.setattr(tw, '_maybe_run_feature_set_ablation', lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('boom')))

    result = tw._train_asset_interval('BTC', '5m', force=True)

    assert result['models_trained'] == 1
    assert result['errors'] == []
    assert result['ablation']['status'] == 'error'
    row = fetch_one('SELECT status FROM training_runs ORDER BY id DESC LIMIT 1')
    assert row['status'] == 'ok'

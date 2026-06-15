from pathlib import Path

import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.models.registry import active_model
from app.services import training_worker as tw
from app.storage.db import fetch_one
from app.storage.migrations import init_db


def _stat(mean):
    return {'mean': mean, 'std': 0.0, 'min': mean, 'max': mean}


class _SettingsStub:
    def __init__(self, db_path: Path, model_dir: Path, *, walk_forward_enabled: bool = True, min_folds: int = 2):
        self.db_path = db_path
        self.model_dir = model_dir
        self.walk_forward_enabled = walk_forward_enabled
        self.walk_forward_train_size = 12
        self.walk_forward_test_size = 6
        self.walk_forward_step_size = 6
        self.walk_forward_gap_bars = 1
        self.walk_forward_min_folds = min_folds
        self.walk_forward_max_train_size = None
        self.walk_forward_expanding = False
        self.model_gate_enabled = True
        self.gate_min_auc = 0.52
        self.gate_min_directional_hit_rate = 0.52
        self.gate_max_brier_delta = 0.0
        self.gate_min_top_conf_precision_delta = 0.01
        self.gate_min_rmse_improvement = 0.0
        self.gate_max_sharpe_decline = 0.0


def _use_tmp_db(tmp_path, monkeypatch, name: str, **settings_kwargs):
    db_path = tmp_path / name
    settings = _SettingsStub(db_path, tmp_path / 'models', **settings_kwargs)
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    monkeypatch.setattr(tw, 'get_settings', lambda: settings)
    init_db(db_path)
    return settings


def _passing_direction_run():
    return {
        'run_id': 42,
        'fold_count': 3,
        'summary': {
            'brier_score': _stat(0.23),
            'auc': _stat(0.56),
            'precision_top_conf_20pct': _stat(0.63),
        },
        'baseline_metrics': {
            'summary': {
                'constant_0_5_prob': {
                    'brier_score': _stat(0.25),
                    'auc': _stat(0.5),
                    'precision_top_conf_20pct': _stat(0.55),
                },
                'majority_class': {
                    'brier_score': _stat(0.33),
                    'auc': _stat(0.5),
                    'precision_top_conf_20pct': _stat(0.56),
                },
            }
        },
    }


def _rejected_direction_run():
    run = _passing_direction_run()
    run['run_id'] = 43
    run['summary'] = {
        'brier_score': _stat(0.27),
        'auc': _stat(0.58),
        'precision_top_conf_20pct': _stat(0.64),
    }
    return run


def test_training_worker_promotes_after_passing_walk_forward_gate(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'trainer-promote.db')
    calls = []

    def fake_walk_forward(*args, **kwargs):
        calls.append((args, kwargs))
        return _passing_direction_run()

    monkeypatch.setattr(tw, 'walk_forward_validate', fake_walk_forward)

    result = tw._maybe_evaluate_and_promote(
        'BTC',
        '5m',
        'future_direction_1',
        'candidate-v1',
        'kline_basic',
        rows=100,
        target_index=1,
        target_total=1,
    )

    assert result['status'] == 'promoted'
    assert result['promoted'] is True
    assert result['run_id'] == 42
    assert calls[0][1]['persist'] is True
    assert calls[0][1]['model_version'] == 'candidate-v1'
    current = active_model('BTC', '5m', 'future_direction_1')
    assert current is not None
    assert current['model_version'] == 'candidate-v1'
    assert current['selection_reason'].startswith('promoted:')
    assert current['metrics']['auc']['mean'] == 0.56


def test_training_worker_does_not_promote_rejected_candidate(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'trainer-reject.db')
    monkeypatch.setattr(tw, 'walk_forward_validate', lambda *args, **kwargs: _rejected_direction_run())

    result = tw._maybe_evaluate_and_promote(
        'BTC',
        '5m',
        'future_direction_1',
        'candidate-v2',
        'kline_basic',
    )

    assert result['status'] == 'rejected'
    assert result['promoted'] is False
    assert 'brier_score' in result['selection_reason']
    assert active_model('BTC', '5m', 'future_direction_1') is None


def test_training_worker_records_walk_forward_error_without_raising(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'trainer-error.db')

    def fail_walk_forward(*args, **kwargs):
        raise ValueError('not enough rows')

    monkeypatch.setattr(tw, 'walk_forward_validate', fail_walk_forward)

    result = tw._maybe_evaluate_and_promote(
        'BTC',
        '5m',
        'future_direction_1',
        'candidate-v3',
        'kline_basic',
    )

    assert result['status'] == 'error'
    assert result['promoted'] is False
    assert 'ValueError' in result['error']
    row = fetch_one('SELECT * FROM data_quality_events ORDER BY id DESC LIMIT 1')
    assert row['source'] == 'training_worker'
    assert 'walk_forward' in row['message']


def test_training_worker_skips_gate_when_walk_forward_disabled(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'trainer-disabled.db', walk_forward_enabled=False)
    called = {'walk_forward': False}

    def fake_walk_forward(*args, **kwargs):
        called['walk_forward'] = True
        return _passing_direction_run()

    monkeypatch.setattr(tw, 'walk_forward_validate', fake_walk_forward)

    result = tw._maybe_evaluate_and_promote(
        'BTC',
        '5m',
        'future_direction_1',
        'candidate-v4',
        'kline_basic',
    )

    assert result is None
    assert called['walk_forward'] is False
    assert active_model('BTC', '5m', 'future_direction_1') is None

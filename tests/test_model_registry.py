import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.models.registry import active_model, promote_active_model
from app.storage.db import insert_many
from app.storage.migrations import init_db


def _use_tmp_db(tmp_path, monkeypatch, name: str):
    db_path = tmp_path / name
    settings = type('SettingsStub', (), {'db_path': db_path, 'model_dir': tmp_path / 'models'})()
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    init_db(db_path)
    return db_path


def test_promote_and_read_active_model(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'registry.db')

    promoted = promote_active_model(
        'btc',
        '5m',
        'future_direction_1',
        'candidate-v1',
        'kline_basic',
        selection_reason='synthetic gate pass',
        metrics={'accuracy': {'mean': 0.55}},
        baseline_metrics={'summary': {'constant_0_5_prob': {'brier_score': {'mean': 0.25}}}},
        selected_at=1700000000,
    )

    assert promoted is not None
    assert promoted['asset'] == 'BTC'
    assert promoted['model_version'] == 'candidate-v1'
    assert promoted['feature_set'] == 'kline_basic'
    assert promoted['selected_at'] == 1700000000
    assert promoted['selection_status'] == 'promoted'
    assert promoted['metrics']['accuracy']['mean'] == 0.55
    assert promoted['baseline_metrics']['summary']['constant_0_5_prob']['brier_score']['mean'] == 0.25

    current = active_model('BTC', '5m', 'future_direction_1')
    assert current is not None
    assert current['model_version'] == 'candidate-v1'


def test_promote_active_model_replaces_same_target(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'registry-replace.db')

    promote_active_model('BTC', '5m', 'future_return_1', 'candidate-v1', 'all', selected_at=1700000000)
    promote_active_model(
        'BTC',
        '5m',
        'future_return_1',
        'candidate-v2',
        'kline_ta',
        selection_status='manual_promoted',
        selection_reason='newer audited model',
        metrics={'rmse': {'mean': 0.001}},
        selected_at=1700000300,
    )

    current = active_model('BTC', '5m', 'future_return_1')
    assert current is not None
    assert current['model_version'] == 'candidate-v2'
    assert current['feature_set'] == 'kline_ta'
    assert current['selection_status'] == 'manual_promoted'
    assert current['selection_reason'] == 'newer audited model'
    assert current['selected_at'] == 1700000300
    assert current['metrics']['rmse']['mean'] == 0.001


def test_active_model_includes_registry_artifact_metadata(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'registry-artifact.db')
    insert_many('model_registry', [{
        'asset': 'BTC',
        'interval': '5m',
        'target': 'future_direction_1',
        'model_kind': 'direction',
        'feature_set': 'kline_basic',
        'model_version': 'candidate-v1',
        'artifact_path': 'models/direction/future_direction_1/candidate-v1.joblib',
        'feature_columns_json': '["ret_1"]',
        'metrics_json': '{"accuracy": 0.55}',
        'trained_until': 1700000000000,
        'created_at': 1700000300,
    }])
    promote_active_model('BTC', '5m', 'future_direction_1', 'candidate-v1', 'kline_basic')

    current = active_model('BTC', '5m', 'future_direction_1')

    assert current is not None
    assert current['artifact_path'] == 'models/direction/future_direction_1/candidate-v1.joblib'
    assert current['feature_columns'] == ['ret_1']
    assert current['registry_metrics']['accuracy'] == 0.55
    assert current['trained_until'] == 1700000000000

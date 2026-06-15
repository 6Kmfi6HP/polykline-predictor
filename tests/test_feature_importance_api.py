import json

import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.models.registry import model_feature_importance
from app.storage.db import insert_many
from app.storage.migrations import init_db


def _use_tmp_db(tmp_path, monkeypatch, name: str):
    db_path = tmp_path / name
    settings = type('SettingsStub', (), {'db_path': db_path, 'model_dir': tmp_path / 'models'})()
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    init_db(db_path)
    return settings


def test_model_feature_importance_reads_latest_registry_metrics(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'feature-importance.db')
    insert_many('model_registry', [
        {
            'asset': 'BTC',
            'interval': '5m',
            'target': 'future_direction_1',
            'model_kind': 'direction',
            'feature_set': 'kline_basic',
            'model_version': 'old-v1',
            'artifact_path': 'models/old.joblib',
            'feature_columns_json': json.dumps(['ret_1']),
            'metrics_json': json.dumps({'top_feature_importance': [{'feature': 'ret_1', 'importance': 1.0}], 'best_iteration': 2}),
            'trained_until': 100,
            'created_at': 100,
        },
        {
            'asset': 'BTC',
            'interval': '5m',
            'target': 'future_direction_1',
            'model_kind': 'direction',
            'feature_set': 'kline_basic',
            'model_version': 'new-v2',
            'artifact_path': 'models/new.joblib',
            'feature_columns_json': json.dumps(['ret_1', 'rsi_14']),
            'metrics_json': json.dumps({
                'top_feature_importance': [
                    {'feature': 'rsi_14', 'importance': 12.0},
                    {'feature': 'ret_1', 'importance': 3.0},
                ],
                'best_iteration': 17,
            }),
            'trained_until': 200,
            'created_at': 200,
        },
    ])

    rows = model_feature_importance('BTC', '5m', 'future_direction_1', limit=1)

    assert len(rows) == 1
    assert rows[0]['model_version'] == 'new-v2'
    assert rows[0]['best_iteration'] == 17
    assert rows[0]['top_feature_importance'] == [{'feature': 'rsi_14', 'importance': 12.0}]


def test_model_feature_importance_falls_back_to_full_importance(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'feature-importance-full.db')
    insert_many('model_registry', [{
        'asset': 'ETH',
        'interval': '15m',
        'target': 'future_return_1',
        'model_kind': 'return',
        'feature_set': 'all',
        'model_version': 'return-v1',
        'artifact_path': 'models/return.joblib',
        'feature_columns_json': json.dumps(['ret_1']),
        'metrics_json': json.dumps({'feature_importance': [{'feature': 'ret_1', 'importance': 4.0}]}),
        'trained_until': 300,
        'created_at': 300,
    }])

    rows = model_feature_importance('ETH', '15m', 'future_return_1')

    assert rows[0]['top_feature_importance'] == [{'feature': 'ret_1', 'importance': 4.0}]

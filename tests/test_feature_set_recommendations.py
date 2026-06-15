import json

import pytest

import app.storage.db as storage_db
import app.storage.migrations as migrations
from app.storage.migrations import init_db
from app.training.feature_set_recommendations import recommend_feature_sets


def _use_tmp_db(tmp_path, monkeypatch, name: str):
    db_path = tmp_path / name
    settings = type('SettingsStub', (), {'db_path': db_path, 'model_dir': tmp_path / 'models'})()
    monkeypatch.setattr(storage_db, 'get_settings', lambda: settings)
    monkeypatch.setattr(migrations, 'get_settings', lambda: settings)
    init_db(db_path)
    return settings


def _summary(**metrics):
    return {name: {'mean': value, 'std': 0.0, 'min': value, 'max': value} for name, value in metrics.items()}


def _insert_run(
    *,
    asset='BTC',
    interval='5m',
    target='future_direction_1',
    feature_set='all',
    model_version='ablation:all',
    summary=None,
    status='ok',
    started_at=100,
):
    with storage_db.connect() as conn:
        cur = conn.execute('''INSERT INTO walk_forward_runs
            (asset, interval, target, feature_set, model_version, train_size, test_size,
             step_size, gap_bars, fold_count, summary_metrics_json, fold_metrics_json,
             baseline_metrics_json, status, error, started_at, finished_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', (
                asset, interval, target, feature_set, model_version, 20, 5, 5, 1, 2,
                json.dumps(summary or {}, ensure_ascii=False), '[]', '{}', status,
                None if status == 'ok' else 'boom', started_at, started_at + 1,
            ))
        conn.commit()
        return int(cur.lastrowid)


def test_recommend_feature_sets_defaults_to_direction_auc_and_prefers_ablation(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'feature-set-rec-direction.db')
    _insert_run(feature_set='kline_ta', model_version='ablation:kline_ta', summary=_summary(auc=0.52, accuracy=0.90), started_at=100)
    all_id = _insert_run(feature_set='all', model_version='ablation:all', summary=_summary(auc=0.61, accuracy=0.70), started_at=101)
    _insert_run(feature_set='kline_futures', model_version='regular-v1', summary=_summary(auc=0.99, accuracy=0.99), started_at=200)
    _insert_run(feature_set='kline_pm_prob', model_version='ablation:kline_pm_prob', summary=_summary(auc=1.0), status='error', started_at=300)

    rows = recommend_feature_sets('btc', '5m', 'future_direction_1')

    assert len(rows) == 1
    row = rows[0]
    assert row['metric'] == 'auc'
    assert row['metric_direction'] == 'higher_is_better'
    assert row['recommended_feature_set'] == 'all'
    assert row['source_run_id'] == all_id
    assert row['baseline_score'] == 0.52
    assert row['improvement_vs_baseline'] == pytest.approx(0.09)
    assert {candidate['feature_set'] for candidate in row['candidate_runs']} == {'kline_ta', 'all'}


def test_recommend_feature_sets_defaults_to_return_rmse_and_uses_lower_is_better(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'feature-set-rec-return.db')
    _insert_run(target='future_return_1', feature_set='kline_ta', model_version='ablation:kline_ta', summary=_summary(rmse=0.10), started_at=100)
    _insert_run(target='future_return_1', feature_set='all', model_version='ablation:all', summary=_summary(rmse=0.08), started_at=101)

    row = recommend_feature_sets('BTC', '5m', 'future_return_1')[0]

    assert row['metric'] == 'rmse'
    assert row['metric_direction'] == 'lower_is_better'
    assert row['recommended_feature_set'] == 'all'
    assert row['score'] == 0.08
    assert row['improvement_vs_baseline'] == pytest.approx(0.02)


def test_recommend_feature_sets_returns_structured_result_when_baseline_missing(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'feature-set-rec-missing-baseline.db')
    _insert_run(feature_set='all', model_version='ablation:all', summary=_summary(auc=0.60))

    row = recommend_feature_sets('BTC', '5m', 'future_direction_1', baseline_feature_set='kline_ta')[0]

    assert row['status'] == 'ok'
    assert row['recommended_feature_set'] == 'all'
    assert row['baseline_score'] is None
    assert row['improvement_vs_baseline'] is None
    assert 'baseline kline_ta' in row['reason']


def test_recommend_feature_sets_returns_structured_result_when_metric_missing(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch, 'feature-set-rec-missing-metric.db')
    _insert_run(feature_set='all', model_version='ablation:all', summary=_summary(auc=0.60))

    row = recommend_feature_sets('BTC', '5m', 'future_direction_1', metric='rmse')[0]

    assert row['status'] == 'no_recommendation'
    assert row['recommended_feature_set'] is None
    assert row['score'] is None
    assert row['source_run_id'] is None
    assert row['candidate_runs'][0]['metric_available'] is False
    assert 'metric rmse' in row['reason']

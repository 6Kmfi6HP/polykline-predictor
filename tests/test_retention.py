from pathlib import Path

from app.storage.db import fetch_all, insert_many
from app.storage.migrations import init_db
from app.storage.retention import RetentionConfig, cleanup_retention

NOW = 1_700_000_000
OLD_SECONDS = NOW - 60 * 86_400
NEW_SECONDS = NOW - 2 * 86_400


def test_retention_cleanup_tables_dry_run_then_apply(tmp_path):
    db = tmp_path / 'retention.db'
    model_dir = tmp_path / 'models'
    init_db(db)
    insert_many('predictions', [
        {'asset': 'BTC', 'interval': '5m', 'ts': OLD_SECONDS * 1000, 'created_at': OLD_SECONDS},
        {'asset': 'BTC', 'interval': '5m', 'ts': NEW_SECONDS * 1000, 'created_at': NEW_SECONDS},
        {'asset': 'ETH', 'interval': '5m', 'ts': OLD_SECONDS * 1000, 'created_at': OLD_SECONDS},
    ], db_path=db)
    insert_many('polymarket_orderbook_snapshots', [
        {'asset': 'BTC', 'horizon_minutes': 5, 'token_id': 'old', 'ts': OLD_SECONDS},
        {'asset': 'BTC', 'horizon_minutes': 5, 'token_id': 'new', 'ts': NEW_SECONDS},
    ], db_path=db)
    insert_many('data_quality_events', [
        {'source': 'old', 'severity': 'warning', 'message': 'old', 'ts': OLD_SECONDS},
        {'source': 'newer', 'severity': 'warning', 'message': 'newer', 'ts': NEW_SECONDS},
        {'source': 'newest', 'severity': 'warning', 'message': 'newest', 'ts': NOW - 100},
    ], db_path=db)
    insert_many('polymarket_clob_aggregates', [
        {
            'asset': 'BTC', 'interval': '5m', 'horizon_minutes': 5, 'slot_ts': OLD_SECONDS,
            'token_id': 'old-agg', 'bar_open_time': OLD_SECONDS * 1000 - 300000,
            'feature_cutoff_ms': OLD_SECONDS * 1000, 'windows_json': '{}', 'features_json': '{}',
            'non_null_feature_count': 0, 'source_snapshot_count': 1,
        },
        {
            'asset': 'BTC', 'interval': '5m', 'horizon_minutes': 5, 'slot_ts': NEW_SECONDS,
            'token_id': 'new-agg', 'bar_open_time': NEW_SECONDS * 1000 - 300000,
            'feature_cutoff_ms': NEW_SECONDS * 1000, 'windows_json': '{}', 'features_json': '{}',
            'non_null_feature_count': 0, 'source_snapshot_count': 1,
        },
    ], db_path=db)
    cfg = RetentionConfig(prediction_days=30, orderbook_days=30, data_quality_days=30, data_quality_max_rows=2)

    dry = cleanup_retention(config=cfg, dry_run=True, now=NOW, db_path=db, model_dir=model_dir)

    assert dry['dry_run'] is True
    assert dry['tables']['predictions']['matched'] == 1
    assert dry['tables']['predictions']['deleted'] == 0
    assert dry['tables']['polymarket_orderbook_snapshots']['matched'] == 1
    assert dry['tables']['polymarket_clob_aggregates']['matched'] == 1
    assert dry['tables']['data_quality_events']['matched'] == 1
    assert len(fetch_all('SELECT * FROM predictions', db_path=db)) == 3

    applied = cleanup_retention(config=cfg, dry_run=False, now=NOW, db_path=db, model_dir=model_dir)

    assert applied['tables']['predictions']['deleted'] == 1
    assert applied['tables']['polymarket_orderbook_snapshots']['deleted'] == 1
    assert applied['tables']['polymarket_clob_aggregates']['deleted'] == 1
    assert applied['tables']['data_quality_events']['deleted'] == 1
    predictions = fetch_all('SELECT asset, ts FROM predictions ORDER BY asset, ts', db_path=db)
    assert predictions == [
        {'asset': 'BTC', 'ts': NEW_SECONDS * 1000},
        {'asset': 'ETH', 'ts': OLD_SECONDS * 1000},
    ]
    assert [r['token_id'] for r in fetch_all('SELECT token_id FROM polymarket_orderbook_snapshots', db_path=db)] == ['new']
    assert [r['token_id'] for r in fetch_all('SELECT token_id FROM polymarket_clob_aggregates', db_path=db)] == ['new-agg']
    assert [r['source'] for r in fetch_all('SELECT source FROM data_quality_events ORDER BY ts', db_path=db)] == ['newer', 'newest']


def test_retention_preserves_active_model_artifact_and_recent_candidates(tmp_path):
    db = tmp_path / 'models.db'
    model_dir = tmp_path / 'models'
    init_db(db)
    artifacts = {version: model_dir / f'{version}.joblib' for version in ('v1', 'v2', 'v3', 'v4')}
    model_dir.mkdir()
    for version, path in artifacts.items():
        path.write_text(version, encoding='utf-8')
    rows = []
    for idx, version in enumerate(('v1', 'v2', 'v3', 'v4'), start=1):
        rows.append({
            'asset': 'BTC',
            'interval': '5m',
            'target': 'future_direction_1',
            'model_kind': 'direction',
            'feature_set': 'all',
            'model_version': version,
            'artifact_path': str(artifacts[version]),
            'feature_columns_json': '[]',
            'metrics_json': '{}',
            'trained_until': idx,
            'created_at': idx,
        })
    insert_many('model_registry', rows, db_path=db)
    insert_many('active_models', [{
        'asset': 'BTC',
        'interval': '5m',
        'target': 'future_direction_1',
        'model_version': 'v1',
        'feature_set': 'all',
        'selected_at': NOW,
        'selection_status': 'promoted',
    }], db_path=db)

    result = cleanup_retention(
        config=RetentionConfig(model_keep_recent=2),
        dry_run=False,
        now=NOW,
        db_path=db,
        model_dir=model_dir,
    )

    remaining = {r['model_version'] for r in fetch_all('SELECT model_version FROM model_registry', db_path=db)}
    assert remaining == {'v1', 'v3', 'v4'}
    assert result['models']['registry_rows_deleted'] == 1
    assert result['models']['artifact_files_deleted'] == 1
    assert artifacts['v1'].exists()
    assert not artifacts['v2'].exists()
    assert artifacts['v3'].exists()
    assert artifacts['v4'].exists()

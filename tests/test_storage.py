import sqlite3

from app.storage.db import fetch_one
from app.storage.migrations import init_db

def test_init_db(tmp_path):
    db=tmp_path/'test.db'; init_db(db); row=fetch_one('SELECT COUNT(*) AS c FROM sqlite_master WHERE type="table"', db_path=db); assert row['c'] >= 8


def test_evaluation_schema_migration_is_idempotent(tmp_path):
    db = tmp_path / 'legacy.db'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE crypto_klines (id INTEGER PRIMARY KEY)')
        conn.commit()

    init_db(db)
    init_db(db)

    with sqlite3.connect(db) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        wf_cols = {r[1]: r for r in conn.execute('PRAGMA table_info(walk_forward_runs)').fetchall()}
        active_cols = {r[1]: r for r in conn.execute('PRAGMA table_info(active_models)').fetchall()}

    assert {'walk_forward_runs', 'active_models'} <= tables
    assert 'idx_walk_forward_runs_asset_interval_target_started' in indexes
    assert {'asset', 'interval', 'target', 'feature_set', 'status', 'started_at', 'finished_at'} <= set(wf_cols)
    assert active_cols['asset'][5] == 1
    assert active_cols['interval'][5] == 2
    assert active_cols['target'][5] == 3

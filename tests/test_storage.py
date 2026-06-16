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


def test_clob_aggregate_schema_migration_is_idempotent(tmp_path):
    db = tmp_path / 'legacy_clob.db'

    init_db(db)
    init_db(db)

    with sqlite3.connect(db) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        cols = {r[1]: r for r in conn.execute('PRAGMA table_info(polymarket_clob_aggregates)').fetchall()}
        orderbook_cols = {r[1]: r for r in conn.execute('PRAGMA table_info(polymarket_orderbook_snapshots)').fetchall()}
        conn.execute('''INSERT INTO polymarket_clob_aggregates (
            asset, interval, horizon_minutes, slot_ts, token_id, bar_open_time,
            feature_cutoff_ms, windows_json, features_json, non_null_feature_count,
            source_snapshot_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', (
            'BTC', '5m', 5, 1000, 'token', 100000, 400000, '{}', '{}', 0, 0,
        ))
        try:
            conn.execute('''INSERT INTO polymarket_clob_aggregates (
                asset, interval, horizon_minutes, slot_ts, token_id, bar_open_time,
                feature_cutoff_ms, windows_json, features_json, non_null_feature_count,
                source_snapshot_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', (
                'BTC', '5m', 5, 1001, 'token', 200000, 400000, '{}', '{}', 0, 0,
            ))
        except sqlite3.IntegrityError:
            duplicate_rejected = True
        else:
            duplicate_rejected = False

    assert 'polymarket_clob_aggregates' in tables
    assert 'idx_pm_clob_aggregates_asset_interval_cutoff' in indexes
    assert 'idx_pm_clob_aggregates_slot_token_cutoff' in indexes
    assert {'asset', 'interval', 'horizon_minutes', 'token_id', 'feature_cutoff_ms', 'features_json'} <= set(cols)
    assert 'book_hash' in orderbook_cols
    assert duplicate_rejected



def test_orderbook_snapshot_migration_adds_book_hash_to_legacy_table(tmp_path):
    db = tmp_path / 'legacy_orderbook.db'
    with sqlite3.connect(db) as conn:
        conn.execute('''CREATE TABLE polymarket_orderbook_snapshots (
            id INTEGER PRIMARY KEY,
            asset TEXT NOT NULL,
            slot_ts INTEGER,
            token_id TEXT NOT NULL,
            ts INTEGER NOT NULL
        )''')
        conn.commit()

    init_db(db)
    init_db(db)

    with sqlite3.connect(db) as conn:
        cols = {r[1]: r for r in conn.execute('PRAGMA table_info(polymarket_orderbook_snapshots)').fetchall()}

    assert 'horizon_minutes' in cols
    assert 'book_hash' in cols

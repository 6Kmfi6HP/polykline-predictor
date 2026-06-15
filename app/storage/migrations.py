from __future__ import annotations

import argparse
from pathlib import Path

from app.config import get_settings
from app.storage.db import connect, execute_script


def init_db(db_path: str | Path | None = None) -> Path:
    target = Path(db_path) if db_path else get_settings().db_path
    schema = Path(__file__).with_name('schema.sql').read_text(encoding='utf-8')
    execute_script(schema, target)
    _ensure_runtime_columns(target)
    return target


def _ensure_runtime_columns(db_path: Path) -> None:
    with connect(db_path) as conn:
        cols = {row[1] for row in conn.execute('PRAGMA table_info(polymarket_slots)').fetchall()}
        if 'horizon_minutes' not in cols:
            conn.execute('ALTER TABLE polymarket_slots ADD COLUMN horizon_minutes INTEGER NOT NULL DEFAULT 5')
        if 'source' not in cols:
            conn.execute("ALTER TABLE polymarket_slots ADD COLUMN source TEXT DEFAULT 'clob_sampling_markets'")
        conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_pm_slots_asset_horizon_slot ON polymarket_slots(asset, horizon_minutes, slot_ts)')
        cols = {row[1] for row in conn.execute('PRAGMA table_info(polymarket_orderbook_snapshots)').fetchall()}
        if 'horizon_minutes' not in cols:
            conn.execute('ALTER TABLE polymarket_orderbook_snapshots ADD COLUMN horizon_minutes INTEGER DEFAULT 5')
        conn.execute('''CREATE TABLE IF NOT EXISTS polymarket_clob_aggregates (
            id INTEGER PRIMARY KEY,
            asset TEXT NOT NULL,
            interval TEXT NOT NULL,
            horizon_minutes INTEGER NOT NULL DEFAULT 5,
            slot_ts INTEGER,
            token_id TEXT NOT NULL,
            bar_open_time INTEGER NOT NULL,
            feature_cutoff_ms INTEGER NOT NULL,
            windows_json TEXT NOT NULL,
            features_json TEXT NOT NULL,
            non_null_feature_count INTEGER NOT NULL,
            source_snapshot_count INTEGER NOT NULL,
            source_start_ts INTEGER,
            source_end_ts INTEGER,
            created_at INTEGER DEFAULT (strftime('%s','now')),
            UNIQUE(asset, interval, horizon_minutes, token_id, feature_cutoff_ms)
        )''')
        conn.execute('''CREATE INDEX IF NOT EXISTS idx_pm_clob_aggregates_asset_interval_cutoff
            ON polymarket_clob_aggregates(asset, interval, feature_cutoff_ms DESC)''')
        conn.execute('''CREATE INDEX IF NOT EXISTS idx_pm_clob_aggregates_slot_token_cutoff
            ON polymarket_clob_aggregates(asset, horizon_minutes, slot_ts, token_id, feature_cutoff_ms DESC)''')
        cols = {row[1] for row in conn.execute('PRAGMA table_info(predictions)').fetchall()}
        for name in ['latest_price', 'pred_price_1', 'pred_price_3', 'pred_price_5']:
            if name not in cols:
                conn.execute(f'ALTER TABLE predictions ADD COLUMN {name} REAL')
        for name in ['data_status', 'refresh_error']:
            if name not in cols:
                conn.execute(f'ALTER TABLE predictions ADD COLUMN {name} TEXT')
        conn.execute('''CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY, asset TEXT NOT NULL, interval TEXT NOT NULL, feature_set TEXT NOT NULL,
            status TEXT NOT NULL, started_at INTEGER, finished_at INTEGER, rows_used INTEGER,
            models_trained INTEGER, error TEXT)''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_training_runs_asset_interval_started ON training_runs(asset, interval, started_at DESC)')
        conn.execute('''CREATE TABLE IF NOT EXISTS walk_forward_runs (
            id INTEGER PRIMARY KEY,
            asset TEXT NOT NULL,
            interval TEXT NOT NULL,
            target TEXT NOT NULL,
            feature_set TEXT NOT NULL,
            model_version TEXT,
            train_size INTEGER,
            test_size INTEGER,
            step_size INTEGER,
            gap_bars INTEGER,
            fold_count INTEGER,
            summary_metrics_json TEXT,
            fold_metrics_json TEXT,
            baseline_metrics_json TEXT,
            status TEXT NOT NULL,
            error TEXT,
            started_at INTEGER,
            finished_at INTEGER
        )''')
        conn.execute('''CREATE INDEX IF NOT EXISTS idx_walk_forward_runs_asset_interval_target_started
            ON walk_forward_runs(asset, interval, target, started_at DESC)''')
        conn.execute('''CREATE TABLE IF NOT EXISTS active_models (
            asset TEXT NOT NULL,
            interval TEXT NOT NULL,
            target TEXT NOT NULL,
            model_version TEXT NOT NULL,
            feature_set TEXT NOT NULL,
            selected_at INTEGER NOT NULL,
            selection_status TEXT NOT NULL,
            selection_reason TEXT,
            metrics_json TEXT,
            baseline_metrics_json TEXT,
            PRIMARY KEY(asset, interval, target)
        )''')
        conn.execute('''CREATE TABLE IF NOT EXISTS worker_heartbeats (
            name TEXT PRIMARY KEY, status TEXT NOT NULL, last_seen INTEGER NOT NULL, details_json TEXT, error TEXT)''')
        conn.execute('''CREATE TABLE IF NOT EXISTS job_locks (
            name TEXT PRIMARY KEY, locked_at INTEGER NOT NULL, owner TEXT)''')
        conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--db')
    args = parser.parse_args()
    print(init_db(args.db))

if __name__ == '__main__':
    main()

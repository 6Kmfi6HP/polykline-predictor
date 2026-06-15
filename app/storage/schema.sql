CREATE TABLE IF NOT EXISTS crypto_klines (
    id INTEGER PRIMARY KEY,
    exchange TEXT NOT NULL,
    asset TEXT NOT NULL,
    interval TEXT NOT NULL,
    open_time INTEGER NOT NULL,
    close_time INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL,
    quote_volume REAL,
    trades INTEGER,
    taker_buy_volume REAL,
    taker_buy_quote_volume REAL,
    created_at INTEGER DEFAULT (strftime('%s','now')),
    UNIQUE(exchange, asset, interval, open_time)
);
CREATE TABLE IF NOT EXISTS polymarket_slots (
    id INTEGER PRIMARY KEY,
    asset TEXT NOT NULL,
    horizon_minutes INTEGER NOT NULL DEFAULT 5,
    source TEXT DEFAULT 'clob_sampling_markets',
    slot_ts INTEGER NOT NULL,
    slug TEXT,
    question TEXT,
    condition_id TEXT,
    up_token_id TEXT,
    down_token_id TEXT,
    up_price REAL,
    down_price REAL,
    volume REAL,
    liquidity REAL,
    active INTEGER,
    closed INTEGER,
    created_at INTEGER DEFAULT (strftime('%s','now')),
    UNIQUE(asset, horizon_minutes, slot_ts)
);
CREATE TABLE IF NOT EXISTS polymarket_orderbook_snapshots (
    id INTEGER PRIMARY KEY,
    asset TEXT NOT NULL,
    horizon_minutes INTEGER DEFAULT 5,
    slot_ts INTEGER,
    token_id TEXT NOT NULL,
    ts INTEGER NOT NULL,
    best_bid REAL,
    best_ask REAL,
    midpoint REAL,
    spread REAL,
    bid_depth_1 REAL,
    ask_depth_1 REAL,
    bid_depth_5 REAL,
    ask_depth_5 REAL,
    imbalance REAL,
    created_at INTEGER DEFAULT (strftime('%s','now'))
);
CREATE INDEX IF NOT EXISTS idx_pm_orderbook_asset_ts ON polymarket_orderbook_snapshots(asset, ts);
CREATE TABLE IF NOT EXISTS polymarket_clob_aggregates (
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
);
CREATE INDEX IF NOT EXISTS idx_pm_clob_aggregates_asset_interval_cutoff
    ON polymarket_clob_aggregates(asset, interval, feature_cutoff_ms DESC);
CREATE INDEX IF NOT EXISTS idx_pm_clob_aggregates_slot_token_cutoff
    ON polymarket_clob_aggregates(asset, horizon_minutes, slot_ts, token_id, feature_cutoff_ms DESC);
CREATE TABLE IF NOT EXISTS futures_sentiment (
    id INTEGER PRIMARY KEY,
    exchange TEXT NOT NULL,
    asset TEXT NOT NULL,
    interval TEXT NOT NULL,
    ts INTEGER NOT NULL,
    open_interest REAL,
    open_interest_change REAL,
    funding_rate REAL,
    top_trader_long_ratio REAL,
    top_trader_short_ratio REAL,
    long_short_account_ratio REAL,
    taker_buy_sell_ratio REAL,
    created_at INTEGER DEFAULT (strftime('%s','now')),
    UNIQUE(exchange, asset, interval, ts)
);
CREATE TABLE IF NOT EXISTS feature_bars (
    id INTEGER PRIMARY KEY,
    asset TEXT NOT NULL,
    interval TEXT NOT NULL,
    bar_open_time INTEGER NOT NULL,
    ret_1 REAL,
    ret_3 REAL,
    ret_5 REAL,
    ret_10 REAL,
    high_low_range REAL,
    close_position_in_range REAL,
    volume_zscore REAL,
    volatility_5 REAL,
    volatility_20 REAL,
    rsi_14 REAL,
    macd_hist REAL,
    ema_fast_minus_slow REAL,
    bollinger_position REAL,
    pm_up_prob REAL,
    pm_down_prob REAL,
    pm_prob_edge REAL,
    pm_prob_change_30s REAL,
    pm_prob_change_60s REAL,
    pm_spread REAL,
    pm_midpoint REAL,
    pm_depth_bid_1 REAL,
    pm_depth_ask_1 REAL,
    pm_depth_bid_5 REAL,
    pm_depth_ask_5 REAL,
    pm_depth_imbalance REAL,
    pm_liquidity REAL,
    pm_volume REAL,
    slot_age_seconds REAL,
    futures_open_interest REAL,
    futures_oi_change REAL,
    top_long_short_ratio REAL,
    funding_rate REAL,
    hour_of_day REAL,
    day_of_week REAL,
    is_weekend REAL,
    is_asia_session REAL,
    is_eu_session REAL,
    is_us_session REAL,
    minutes_to_slot_close REAL,
    created_at INTEGER DEFAULT (strftime('%s','now')),
    UNIQUE(asset, interval, bar_open_time)
);
CREATE TABLE IF NOT EXISTS labels (
    id INTEGER PRIMARY KEY,
    asset TEXT NOT NULL,
    interval TEXT NOT NULL,
    bar_open_time INTEGER NOT NULL,
    future_return_1 REAL,
    future_return_3 REAL,
    future_return_5 REAL,
    future_direction_1 INTEGER,
    future_direction_3 INTEGER,
    future_direction_5 INTEGER,
    future_high_3 REAL,
    future_low_3 REAL,
    future_range_3 REAL,
    created_at INTEGER DEFAULT (strftime('%s','now')),
    UNIQUE(asset, interval, bar_open_time)
);
CREATE TABLE IF NOT EXISTS model_registry (
    id INTEGER PRIMARY KEY,
    asset TEXT NOT NULL,
    interval TEXT NOT NULL,
    target TEXT NOT NULL,
    model_kind TEXT NOT NULL,
    feature_set TEXT NOT NULL,
    model_version TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    feature_columns_json TEXT NOT NULL,
    metrics_json TEXT,
    trained_until INTEGER,
    created_at INTEGER DEFAULT (strftime('%s','now')),
    UNIQUE(asset, interval, target, model_version)
);

CREATE TABLE IF NOT EXISTS active_models (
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
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    asset TEXT NOT NULL,
    interval TEXT NOT NULL,
    ts INTEGER NOT NULL,
    model_version TEXT,
    prob_up_1 REAL,
    prob_up_3 REAL,
    prob_up_5 REAL,
    pred_return_1 REAL,
    pred_return_3 REAL,
    pred_return_5 REAL,
    latest_price REAL,
    pred_price_1 REAL,
    pred_price_3 REAL,
    pred_price_5 REAL,
    data_status TEXT,
    refresh_error TEXT,
    confidence REAL,
    pm_up_prob REAL,
    pm_edge REAL,
    created_at INTEGER DEFAULT (strftime('%s','now'))
);
CREATE INDEX IF NOT EXISTS idx_predictions_asset_interval_ts ON predictions(asset, interval, ts DESC);
CREATE TABLE IF NOT EXISTS data_quality_events (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    asset TEXT,
    interval TEXT,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    ts INTEGER DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS training_runs (
    id INTEGER PRIMARY KEY,
    asset TEXT NOT NULL,
    interval TEXT NOT NULL,
    feature_set TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at INTEGER,
    finished_at INTEGER,
    rows_used INTEGER,
    models_trained INTEGER,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_training_runs_asset_interval_started ON training_runs(asset, interval, started_at DESC);

CREATE TABLE IF NOT EXISTS walk_forward_runs (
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
);
CREATE INDEX IF NOT EXISTS idx_walk_forward_runs_asset_interval_target_started
    ON walk_forward_runs(asset, interval, target, started_at DESC);

CREATE TABLE IF NOT EXISTS worker_heartbeats (
    name TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    last_seen INTEGER NOT NULL,
    details_json TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS job_locks (
    name TEXT PRIMARY KEY,
    locked_at INTEGER NOT NULL,
    owner TEXT
);

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _csv_env(name: str, default: str) -> list[str]:
    return [x.strip().upper() for x in os.getenv(name, default).split(',') if x.strip()]


def _csv_text_env(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(',') if x.strip()]


def _csv_lower_env(name: str, default: str) -> list[str]:
    return [x.strip().lower() for x in os.getenv(name, default).split(',') if x.strip()]


def _csv_int_env(name: str, default: str) -> list[int]:
    values: list[int] = []
    for raw in os.getenv(name, default).split(','):
        raw = raw.strip()
        if not raw:
            continue
        try:
            values.append(int(raw))
        except ValueError:
            continue
    return values


def _bool_env(name: str, default: str = '0') -> bool:
    return os.getenv(name, default).strip().lower() not in ('0', 'false', 'no', 'off', '')


def _int_env(name: str, default: str) -> int:
    try:
        return int(os.getenv(name, default))
    except Exception:
        return int(default)


def _optional_int_env(name: str) -> int | None:
    raw = os.getenv(name, '').strip()
    if not raw:
        return None
    try:
        return int(raw)
    except Exception:
        return None


def _float_env(name: str, default: str) -> float:
    try:
        return float(os.getenv(name, default))
    except Exception:
        return float(default)


@dataclass(frozen=True)
class Settings:
    db_path: Path = Path(os.getenv('POLYKLINE_DB_PATH', 'data/app.db'))
    model_dir: Path = Path(os.getenv('POLYKLINE_MODEL_DIR', 'models'))
    assets: list[str] = field(default_factory=lambda: _csv_env('POLYKLINE_ASSETS', 'BTC,ETH,SOL,XRP'))
    interval: str = os.getenv('POLYKLINE_INTERVAL', '5m')
    intervals: list[str] = field(default_factory=lambda: _csv_text_env('POLYKLINE_INTERVALS', os.getenv('POLYKLINE_INTERVAL', '5m')))

    binance_spot_base_url: str = os.getenv('BINANCE_SPOT_BASE_URL', 'https://api.binance.com')
    binance_futures_base_url: str = os.getenv('BINANCE_FUTURES_BASE_URL', 'https://fapi.binance.com')
    polymarket_gamma_base_url: str = os.getenv('POLYMARKET_GAMMA_BASE_URL', 'https://gamma-api.polymarket.com')
    polymarket_clob_base_url: str = os.getenv('POLYMARKET_CLOB_BASE_URL', 'https://clob.polymarket.com')
    log_level: str = os.getenv('LOG_LEVEL', 'INFO')

    # Legacy API in-process loop. Docker deployment should keep this disabled
    # because dedicated worker services handle refresh/training/prediction.
    realtime_enabled: bool = _bool_env('POLYKLINE_REALTIME_ENABLED', '0')
    realtime_refresh_seconds: int = _int_env('POLYKLINE_REFRESH_SECONDS', '60')
    realtime_assets: list[str] = field(default_factory=lambda: _csv_env('POLYKLINE_REALTIME_ASSETS', 'BTC,ETH,SOL,XRP'))

    # Data worker
    data_worker_enabled: bool = _bool_env('POLYKLINE_DATA_WORKER_ENABLED', '1')
    data_refresh_seconds: int = _int_env('POLYKLINE_DATA_REFRESH_SECONDS', '60')
    backfill_on_start: bool = _bool_env('POLYKLINE_BACKFILL_ON_START', '1')
    backfill_limit: int = _int_env('POLYKLINE_BACKFILL_LIMIT', '1000')
    recent_kline_limit: int = _int_env('POLYKLINE_RECENT_KLINE_LIMIT', '240')
    polymarket_enabled: bool = _bool_env('POLYKLINE_POLYMARKET_ENABLED', '1')
    polymarket_refresh_seconds: int = _int_env('POLYKLINE_POLYMARKET_REFRESH_SECONDS', '180')
    clob_refresh_seconds: int = _int_env('POLYKLINE_CLOB_REFRESH_SECONDS', '60')
    clob_cutoff_aligned_collect_enabled: bool = _bool_env('POLYKLINE_CLOB_CUTOFF_ALIGNED_COLLECT_ENABLED', '1')
    clob_cutoff_target_lag_seconds: int = _int_env('POLYKLINE_CLOB_CUTOFF_TARGET_LAG_SECONDS', '5')
    clob_cutoff_collect_tolerance_seconds: int = _int_env('POLYKLINE_CLOB_CUTOFF_COLLECT_TOLERANCE_SECONDS', '2')
    polymarket_horizons: list[int] = field(default_factory=lambda: _csv_int_env('POLYKLINE_POLYMARKET_HORIZONS', '5,15'))

    # Training worker
    training_enabled: bool = _bool_env('POLYKLINE_TRAINING_ENABLED', '1')
    training_interval_seconds: int = _int_env('POLYKLINE_TRAINING_INTERVAL_SECONDS', '3600')
    training_start_delay_seconds: int = _int_env('POLYKLINE_TRAINING_START_DELAY_SECONDS', '120')
    worker_heartbeat_stale_grace_seconds: int = _int_env('POLYKLINE_WORKER_HEARTBEAT_STALE_GRACE_SECONDS', '180')
    min_train_rows: int = _int_env('POLYKLINE_MIN_TRAIN_ROWS', '500')
    retrain_min_new_rows: int = _int_env('POLYKLINE_RETRAIN_MIN_NEW_ROWS', '100')
    train_assets: list[str] = field(default_factory=lambda: _csv_env('POLYKLINE_TRAIN_ASSETS', os.getenv('POLYKLINE_ASSETS', 'BTC,ETH,SOL,XRP')))
    train_intervals: list[str] = field(default_factory=lambda: _csv_text_env('POLYKLINE_TRAIN_INTERVALS', os.getenv('POLYKLINE_INTERVALS', os.getenv('POLYKLINE_INTERVAL', '5m'))))
    train_feature_set: str = os.getenv('POLYKLINE_TRAIN_FEATURE_SET', 'all')
    train_kinds: list[str] = field(default_factory=lambda: _csv_lower_env('POLYKLINE_TRAIN_KINDS', 'direction,return'))
    train_horizons: list[int] = field(default_factory=lambda: _csv_int_env('POLYKLINE_TRAIN_HORIZONS', '1,3,5'))

    # LightGBM training quality/resource controls.
    lightgbm_n_estimators: int = _int_env('POLYKLINE_LIGHTGBM_N_ESTIMATORS', '1000')
    lightgbm_early_stopping_rounds: int = _int_env('POLYKLINE_LIGHTGBM_EARLY_STOPPING_ROUNDS', '50')
    lightgbm_learning_rate: float = _float_env('POLYKLINE_LIGHTGBM_LEARNING_RATE', '0.03')
    lightgbm_num_leaves: int = _int_env('POLYKLINE_LIGHTGBM_NUM_LEAVES', '31')
    lightgbm_n_jobs: int = _int_env('POLYKLINE_LIGHTGBM_N_JOBS', '1')

    # Candidate model gating. Pure selection rules are implemented in
    # app.models.selection; workers will consume these settings in a later step.
    model_gate_enabled: bool = _bool_env('POLYKLINE_MODEL_GATE_ENABLED', '1')
    gate_min_auc: float = _float_env('POLYKLINE_GATE_MIN_AUC', '0.52')
    gate_min_directional_hit_rate: float = _float_env('POLYKLINE_GATE_MIN_DIRECTIONAL_HIT_RATE', '0.52')
    gate_max_brier_delta: float = _float_env('POLYKLINE_GATE_MAX_BRIER_DELTA', '0.0')
    gate_min_top_conf_precision_delta: float = _float_env('POLYKLINE_GATE_MIN_TOP_CONF_PRECISION_DELTA', '0.01')
    gate_min_rmse_improvement: float = _float_env('POLYKLINE_GATE_MIN_RMSE_IMPROVEMENT', '0.0')
    gate_max_sharpe_decline: float = _float_env('POLYKLINE_GATE_MAX_SHARPE_DECLINE', '0.0')

    # Optional post-training walk-forward evaluation. Keep disabled by default
    # until fold sizes are tuned for the deployment's CPU budget.
    walk_forward_enabled: bool = _bool_env('POLYKLINE_WALK_FORWARD_ENABLED', '0')
    walk_forward_train_size: int = _int_env('POLYKLINE_WALK_FORWARD_TRAIN_SIZE', '2000')
    walk_forward_test_size: int = _int_env('POLYKLINE_WALK_FORWARD_TEST_SIZE', '288')
    walk_forward_step_size: int = _int_env('POLYKLINE_WALK_FORWARD_STEP_SIZE', '288')
    walk_forward_gap_bars: int = _int_env('POLYKLINE_WALK_FORWARD_GAP_BARS', '5')
    walk_forward_min_folds: int = _int_env('POLYKLINE_WALK_FORWARD_MIN_FOLDS', '2')
    walk_forward_max_train_size: int | None = _optional_int_env('POLYKLINE_WALK_FORWARD_MAX_TRAIN_SIZE')
    walk_forward_expanding: bool = _bool_env('POLYKLINE_WALK_FORWARD_EXPANDING', '0')

    # Optional periodic feature-set ablation. Results are persisted to
    # walk_forward_runs for the existing recommendation/candidate logic.
    ablation_enabled: bool = _bool_env('POLYKLINE_ABLATION_ENABLED', '0')
    ablation_interval_seconds: int = _int_env('POLYKLINE_ABLATION_INTERVAL_SECONDS', '86400')
    ablation_feature_sets: list[str] = field(default_factory=lambda: _csv_text_env(
        'POLYKLINE_ABLATION_FEATURE_SETS',
        'kline_ta,kline_pm_prob,kline_pm_orderbook,kline_pm_clob_agg,kline_futures,all',
    ))
    ablation_targets: list[str] = field(default_factory=lambda: _csv_text_env('POLYKLINE_ABLATION_TARGETS', ''))
    ablation_baseline_feature_set: str = os.getenv('POLYKLINE_ABLATION_BASELINE_FEATURE_SET', 'kline_ta')


    # Optional CLOB aggregate materialization. Keep disabled by default; apply
    # must also be enabled before automated maintenance persists aggregate rows.
    clob_aggregate_materialize_enabled: bool = _bool_env('POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_ENABLED', '0')
    clob_aggregate_materialize_apply: bool = _bool_env('POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_APPLY', '0')
    clob_aggregate_materialize_interval_seconds: int = _int_env('POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_INTERVAL_SECONDS', '86400')
    clob_aggregate_materialize_lock_ttl_seconds: int = _int_env('POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_LOCK_TTL_SECONDS', '3600')
    clob_aggregate_materialize_limit_bars: int = _int_env('POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_LIMIT_BARS', '288')
    clob_aggregate_materialize_snapshot_limit: int = _int_env('POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_SNAPSHOT_LIMIT', '10000')
    clob_aggregate_materialize_prefetch_enabled: bool = _bool_env('POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_ENABLED', '0')
    clob_aggregate_materialize_prefetch_max_slots: int = _int_env('POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_MAX_SLOTS', '8')

    # Retention cleanup. The CLI defaults to dry-run; automated maintenance is
    # disabled by default and still dry-runs unless apply is explicitly enabled.
    retention_enabled: bool = _bool_env('POLYKLINE_RETENTION_ENABLED', '0')
    retention_apply: bool = _bool_env('POLYKLINE_RETENTION_APPLY', '0')
    retention_interval_seconds: int = _int_env('POLYKLINE_RETENTION_INTERVAL_SECONDS', '86400')
    retention_lock_ttl_seconds: int = _int_env('POLYKLINE_RETENTION_LOCK_TTL_SECONDS', '3600')
    retention_prediction_days: int = _int_env('POLYKLINE_RETENTION_PREDICTION_DAYS', '30')
    retention_orderbook_days: int = _int_env('POLYKLINE_RETENTION_ORDERBOOK_DAYS', '7')
    retention_data_quality_days: int = _int_env('POLYKLINE_RETENTION_DATA_QUALITY_DAYS', '30')
    retention_data_quality_max_rows: int = _int_env('POLYKLINE_RETENTION_DATA_QUALITY_MAX_ROWS', '1000')
    retention_model_keep_recent: int = _int_env('POLYKLINE_RETENTION_MODEL_KEEP_RECENT', '3')

    # Prediction worker
    predictor_enabled: bool = _bool_env('POLYKLINE_PREDICTOR_ENABLED', '1')
    predict_refresh_seconds: int = _int_env('POLYKLINE_PREDICT_REFRESH_SECONDS', '60')
    predict_assets: list[str] = field(default_factory=lambda: _csv_env('POLYKLINE_PREDICT_ASSETS', os.getenv('POLYKLINE_ASSETS', 'BTC,ETH,SOL,XRP')))
    predict_intervals: list[str] = field(default_factory=lambda: _csv_text_env('POLYKLINE_PREDICT_INTERVALS', os.getenv('POLYKLINE_INTERVALS', os.getenv('POLYKLINE_INTERVAL', '5m'))))


def get_settings() -> Settings:
    s = Settings()
    s.db_path.parent.mkdir(parents=True, exist_ok=True)
    s.model_dir.mkdir(parents=True, exist_ok=True)
    return s


ASSET_SYMBOLS = {'BTC': 'BTCUSDT', 'ETH': 'ETHUSDT', 'SOL': 'SOLUSDT', 'XRP': 'XRPUSDT'}
INTERVAL_MS = {'1m': 60_000, '3m': 180_000, '5m': 300_000, '15m': 900_000, '30m': 1_800_000, '1h': 3_600_000}


def symbol_for_asset(asset: str) -> str:
    asset = asset.upper()
    if asset not in ASSET_SYMBOLS:
        raise ValueError(f'Unsupported asset {asset}; supported={sorted(ASSET_SYMBOLS)}')
    return ASSET_SYMBOLS[asset]

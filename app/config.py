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
    polymarket_horizons: list[int] = field(default_factory=lambda: _csv_int_env('POLYKLINE_POLYMARKET_HORIZONS', '5,15'))

    # Training worker
    training_enabled: bool = _bool_env('POLYKLINE_TRAINING_ENABLED', '1')
    training_interval_seconds: int = _int_env('POLYKLINE_TRAINING_INTERVAL_SECONDS', '3600')
    training_start_delay_seconds: int = _int_env('POLYKLINE_TRAINING_START_DELAY_SECONDS', '120')
    min_train_rows: int = _int_env('POLYKLINE_MIN_TRAIN_ROWS', '500')
    retrain_min_new_rows: int = _int_env('POLYKLINE_RETRAIN_MIN_NEW_ROWS', '100')
    train_assets: list[str] = field(default_factory=lambda: _csv_env('POLYKLINE_TRAIN_ASSETS', os.getenv('POLYKLINE_ASSETS', 'BTC,ETH,SOL,XRP')))
    train_intervals: list[str] = field(default_factory=lambda: _csv_text_env('POLYKLINE_TRAIN_INTERVALS', os.getenv('POLYKLINE_INTERVALS', os.getenv('POLYKLINE_INTERVAL', '5m'))))
    train_feature_set: str = os.getenv('POLYKLINE_TRAIN_FEATURE_SET', 'all')
    train_kinds: list[str] = field(default_factory=lambda: _csv_lower_env('POLYKLINE_TRAIN_KINDS', 'direction,return'))
    train_horizons: list[int] = field(default_factory=lambda: _csv_int_env('POLYKLINE_TRAIN_HORIZONS', '1,3,5'))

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

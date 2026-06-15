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


@dataclass(frozen=True)
class Settings:
    db_path: Path = Path(os.getenv('POLYKLINE_DB_PATH', 'data/app.db'))
    model_dir: Path = Path(os.getenv('POLYKLINE_MODEL_DIR', 'models'))
    assets: list[str] = field(default_factory=lambda: _csv_env('POLYKLINE_ASSETS', 'BTC,ETH,SOL,XRP'))
    interval: str = os.getenv('POLYKLINE_INTERVAL', '5m')
    binance_spot_base_url: str = os.getenv('BINANCE_SPOT_BASE_URL', 'https://api.binance.com')
    binance_futures_base_url: str = os.getenv('BINANCE_FUTURES_BASE_URL', 'https://fapi.binance.com')
    polymarket_gamma_base_url: str = os.getenv('POLYMARKET_GAMMA_BASE_URL', 'https://gamma-api.polymarket.com')
    polymarket_clob_base_url: str = os.getenv('POLYMARKET_CLOB_BASE_URL', 'https://clob.polymarket.com')
    log_level: str = os.getenv('LOG_LEVEL', 'INFO')
    realtime_enabled: bool = os.getenv('POLYKLINE_REALTIME_ENABLED', '1').lower() not in ('0', 'false', 'no')
    realtime_refresh_seconds: int = int(os.getenv('POLYKLINE_REFRESH_SECONDS', '60'))
    realtime_assets: list[str] = field(default_factory=lambda: _csv_env('POLYKLINE_REALTIME_ASSETS', 'BTC,ETH,SOL,XRP'))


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

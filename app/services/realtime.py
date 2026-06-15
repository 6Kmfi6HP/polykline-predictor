from __future__ import annotations

import asyncio
import time
from typing import Any

from app.collectors.binance_klines import BinanceKlinesCollector
from app.collectors.futures_sentiment import BinanceFuturesSentimentCollector
from app.collectors.polymarket_clob import PolymarketClobCollector
from app.collectors.polymarket_gamma import PolymarketGammaCollector
from app.config import INTERVAL_MS, get_settings
from app.features.build_feature_bar import build_and_store
from app.inference.predictor import predict_latest
from app.storage.db import fetch_one, insert_many


def refresh_and_predict(asset: str, interval: str = '5m', collect_polymarket: bool = False) -> dict[str, Any]:
    """Pull fresh market data, rebuild latest features, and write a current prediction."""
    asset = asset.upper()
    started = time.time()
    steps: dict[str, Any] = {}
    errors: list[str] = []

    try:
        steps['klines_saved'] = BinanceKlinesCollector(timeout=15).collect_recent(asset, interval, limit=240)
    except Exception as exc:
        errors.append(f'binance_klines: {type(exc).__name__}: {exc}')

    try:
        steps['futures_saved'] = BinanceFuturesSentimentCollector(timeout=15).collect(asset, interval)
    except Exception as exc:
        errors.append(f'futures: {type(exc).__name__}: {exc}')

    # Polymarket short 5m/15m market discovery can be slower and often returns 0.
    # Keep it optional on every refresh so the dashboard remains timely even when
    # short Polymarket markets are absent or discovery is slow.
    if collect_polymarket:
        try:
            horizon_minutes = int(INTERVAL_MS.get(interval, 300_000) / 60_000)
            steps['polymarket_slots_saved'] = PolymarketGammaCollector(timeout=8).collect(asset, limit=100, horizons=[horizon_minutes])
            steps['clob_snapshots_saved'] = PolymarketClobCollector(timeout=8).collect_for_asset(asset, max_slots=6, horizon_minutes=horizon_minutes)
        except Exception as exc:
            errors.append(f'polymarket: {type(exc).__name__}: {exc}')

    try:
        steps['features_labels'] = build_and_store(asset, interval)
    except Exception as exc:
        errors.append(f'features: {type(exc).__name__}: {exc}')

    try:
        pred = predict_latest(asset, interval)
    except Exception as exc:
        # Return latest stale prediction if prediction cannot be regenerated.
        pred = fetch_one('SELECT * FROM predictions WHERE asset=? AND interval=? ORDER BY ts DESC, id DESC LIMIT 1', (asset, interval)) or {'asset': asset, 'interval': interval}
        errors.append(f'predict: {type(exc).__name__}: {exc}')

    status = 'ok' if not errors else 'partial'
    pred['data_status'] = status
    pred['refresh_error'] = '; '.join(errors) if errors else None
    pred['refresh_steps'] = steps
    pred['refresh_seconds'] = round(time.time() - started, 3)
    return pred


async def realtime_loop() -> None:
    settings = get_settings()
    interval = settings.interval
    # Refresh often enough that the page is not stale; collecting recent 240 bars
    # is idempotent because crypto_klines has a uniqueness constraint.
    sleep_seconds = max(15, int(settings.realtime_refresh_seconds))
    await asyncio.sleep(2)
    while True:
        for asset in settings.realtime_assets:
            try:
                # Do not scan Polymarket on every loop; it is sparse and slower.
                await asyncio.to_thread(refresh_and_predict, asset, interval, False)
            except Exception as exc:
                try:
                    insert_many('data_quality_events', [{
                        'source': 'realtime_loop', 'asset': asset, 'interval': interval,
                        'severity': 'error', 'message': f'{type(exc).__name__}: {exc}', 'ts': int(time.time()),
                    }])
                except Exception:
                    pass
            await asyncio.sleep(1)
        await asyncio.sleep(sleep_seconds)

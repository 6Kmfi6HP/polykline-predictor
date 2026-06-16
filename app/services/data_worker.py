from __future__ import annotations

import argparse
import time
from typing import Any

from app.collectors.binance_klines import BinanceKlinesCollector
from app.collectors.futures_sentiment import BinanceFuturesSentimentCollector
from app.collectors.polymarket_clob import PolymarketClobCollector
from app.collectors.polymarket_gamma import PolymarketGammaCollector
from app.config import INTERVAL_MS, get_settings
from app.features.build_feature_bar import build_and_store
from app.services.maintenance import maybe_run_clob_aggregate_materialize, maybe_run_retention_cleanup
from app.services.status import record_quality_event, record_worker_heartbeat
from app.storage.migrations import init_db

WORKER_NAME = 'data-worker'


def run_once(backfill: bool = False, collect_polymarket: bool = True, collect_clob: bool = True) -> dict[str, Any]:
    settings = get_settings()
    limit = settings.backfill_limit if backfill else settings.recent_kline_limit
    started = time.time()
    summary: dict[str, Any] = {'backfill': backfill, 'assets': {}, 'errors': []}
    kline_collector = BinanceKlinesCollector(timeout=20)
    futures_collector = BinanceFuturesSentimentCollector(timeout=20)
    gamma_collector = PolymarketGammaCollector(timeout=10)
    clob_collector = PolymarketClobCollector(timeout=10)

    for asset in settings.assets:
        asset_summary: dict[str, Any] = {}
        summary['assets'][asset] = asset_summary
        for interval in settings.intervals:
            key = f'{asset}:{interval}'
            step: dict[str, Any] = {}
            asset_summary[interval] = step
            try:
                step['klines_saved'] = kline_collector.collect_recent(asset, interval, limit=limit)
            except Exception as exc:
                _record_error(summary, 'binance_klines', asset, interval, exc)
            try:
                step['futures_saved'] = futures_collector.collect(asset, interval)
            except Exception as exc:
                _record_error(summary, 'futures_sentiment', asset, interval, exc)
            horizon = _horizon_minutes(interval)
            if settings.polymarket_enabled and horizon in settings.polymarket_horizons:
                if collect_polymarket:
                    try:
                        step['polymarket_slots_saved'] = gamma_collector.collect(asset, limit=100, horizons=[horizon])
                    except Exception as exc:
                        _record_error(summary, 'polymarket_gamma', asset, interval, exc)
                if collect_clob:
                    try:
                        step['clob_snapshots_saved'] = clob_collector.collect_for_asset(asset, max_slots=8, horizon_minutes=horizon)
                    except Exception as exc:
                        _record_error(summary, 'polymarket_clob', asset, interval, exc)
                elif _should_prefetch_clob_before_materialize(settings, horizon):
                    try:
                        slots = max(1, int(getattr(settings, 'clob_aggregate_materialize_prefetch_max_slots', 8)))
                        step['clob_aggregate_prefetch_snapshots_saved'] = clob_collector.collect_for_asset(
                            asset,
                            max_slots=slots,
                            horizon_minutes=horizon,
                        )
                    except Exception as exc:
                        _record_error(summary, 'clob_aggregate_prefetch', asset, interval, exc)
            step['clob_aggregate_materialize'] = maybe_run_clob_aggregate_materialize(asset, interval)
            try:
                step['features_labels'] = build_and_store(asset, interval)
            except Exception as exc:
                _record_error(summary, 'feature_builder', asset, interval, exc)
            step['key'] = key

    summary['retention'] = maybe_run_retention_cleanup()
    summary['elapsed_seconds'] = round(time.time() - started, 3)
    status = 'partial' if summary['errors'] else 'ok'
    record_worker_heartbeat(WORKER_NAME, status=status, details=summary, error='; '.join(summary['errors'][:3]) if summary['errors'] else None)
    return summary


def _horizon_minutes(interval: str) -> int | None:
    ms = INTERVAL_MS.get(interval)
    return int(ms / 60_000) if ms else None


def _should_prefetch_clob_before_materialize(settings: Any, horizon: int | None) -> bool:
    return (
        bool(getattr(settings, 'clob_aggregate_materialize_enabled', False))
        and bool(getattr(settings, 'clob_aggregate_materialize_prefetch_enabled', False))
        and horizon in getattr(settings, 'polymarket_horizons', [])
    )


def _cutoff_aligned_clob_due(settings: Any, now: float) -> bool:
    if not bool(getattr(settings, 'clob_cutoff_aligned_collect_enabled', True)):
        return False
    tolerance = max(0, int(getattr(settings, 'clob_cutoff_collect_tolerance_seconds', 2)))
    target_lag = max(0, int(getattr(settings, 'clob_cutoff_target_lag_seconds', 5)))
    for interval in getattr(settings, 'intervals', []):
        interval_seconds = _interval_seconds(interval)
        if interval_seconds is None:
            continue
        next_close = _next_interval_close(now, interval_seconds)
        seconds_to_close = next_close - now
        if 0 < seconds_to_close <= target_lag + tolerance:
            return True
    return False


def _next_sleep_seconds(settings: Any, *, now: float, default_sleep: int) -> int:
    base = max(1, int(default_sleep))
    if not bool(getattr(settings, 'clob_cutoff_aligned_collect_enabled', True)):
        return base
    target_lag = max(0, int(getattr(settings, 'clob_cutoff_target_lag_seconds', 5)))
    candidates: list[int] = []
    for interval in getattr(settings, 'intervals', []):
        interval_seconds = _interval_seconds(interval)
        if interval_seconds is None:
            continue
        target = _next_interval_close(now, interval_seconds) - target_lag
        while target <= now + 0.5:
            target += interval_seconds
        candidates.append(max(1, int(target - now)))
    return min([base, *candidates]) if candidates else base


def _next_interval_close(now: float, interval_seconds: int) -> int:
    current = int(now)
    return ((current // interval_seconds) + 1) * interval_seconds


def _interval_seconds(interval: str) -> int | None:
    ms = INTERVAL_MS.get(interval)
    return int(ms / 1000) if ms else None


def _record_error(summary: dict[str, Any], source: str, asset: str, interval: str, exc: Exception) -> None:
    msg = f'{source}: {type(exc).__name__}: {exc}'
    summary.setdefault('errors', []).append(f'{asset}:{interval}:{msg}')
    record_quality_event(source, msg, asset=asset, interval=interval)


def loop() -> None:
    init_db()
    settings = get_settings()
    if not settings.data_worker_enabled:
        record_worker_heartbeat(WORKER_NAME, status='disabled', details={})
        return
    last_pm = 0.0
    last_clob = 0.0
    if settings.backfill_on_start:
        run_once(backfill=True, collect_polymarket=True, collect_clob=True)
        last_pm = time.time()
        last_clob = last_pm
    while True:
        now = time.time()
        collect_pm = settings.polymarket_enabled and (now - last_pm >= settings.polymarket_refresh_seconds)
        aligned_clob_due = _cutoff_aligned_clob_due(settings, now)
        collect_clob = settings.polymarket_enabled and (
            now - last_clob >= settings.clob_refresh_seconds or aligned_clob_due
        )
        summary = run_once(backfill=False, collect_polymarket=collect_pm, collect_clob=collect_clob)
        summary['clob_cutoff_aligned_collect_due'] = aligned_clob_due
        if collect_pm:
            last_pm = now
        if collect_clob:
            last_clob = now
        default_sleep = max(15, int(settings.data_refresh_seconds))
        sleep_seconds = _next_sleep_seconds(settings, now=time.time(), default_sleep=default_sleep)
        record_worker_heartbeat(WORKER_NAME, status='ok' if not summary.get('errors') else 'partial', details={'next_sleep_seconds': sleep_seconds, **summary})
        time.sleep(sleep_seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--backfill', action='store_true')
    parser.add_argument('--no-polymarket', action='store_true')
    args = parser.parse_args()
    init_db()
    if args.once:
        print(run_once(backfill=args.backfill, collect_polymarket=not args.no_polymarket, collect_clob=not args.no_polymarket))
    else:
        loop()


if __name__ == '__main__':
    main()

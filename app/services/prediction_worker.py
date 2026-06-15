from __future__ import annotations

import argparse
import time
from typing import Any

from app.config import get_settings
from app.features.build_feature_bar import build_and_store
from app.inference.predictor import predict_latest
from app.models.registry import sync_model_registry_from_artifacts
from app.services.status import record_quality_event, record_worker_heartbeat
from app.storage.migrations import init_db

WORKER_NAME = 'predictor'


def run_once() -> dict[str, Any]:
    init_db()
    sync_model_registry_from_artifacts()
    settings = get_settings()
    started = time.time()
    summary: dict[str, Any] = {'assets': {}, 'errors': [], 'predictions': 0}
    for asset in settings.predict_assets:
        summary['assets'].setdefault(asset, {})
        for interval in settings.predict_intervals:
            item: dict[str, Any] = {}
            summary['assets'][asset][interval] = item
            try:
                item['features_labels'] = build_and_store(asset, interval)
            except Exception as exc:
                _record_error(summary, 'prediction_feature_builder', asset, interval, exc)
            try:
                pred = predict_latest(asset, interval)
                item['prediction'] = {
                    'ts': pred.get('ts'),
                    'model_version': pred.get('model_version'),
                    'data_status': pred.get('data_status'),
                    'latest_price': pred.get('latest_price'),
                    'prob_up_1': pred.get('prob_up_1'),
                }
                summary['predictions'] += 1
            except Exception as exc:
                _record_error(summary, 'prediction_worker', asset, interval, exc)
    summary['elapsed_seconds'] = round(time.time() - started, 3)
    status = 'partial' if summary['errors'] else 'ok'
    record_worker_heartbeat(WORKER_NAME, status=status, details=summary, error='; '.join(summary['errors'][:3]) if summary['errors'] else None)
    return summary


def _record_error(summary: dict[str, Any], source: str, asset: str, interval: str, exc: Exception) -> None:
    msg = f'{source}: {type(exc).__name__}: {exc}'
    summary.setdefault('errors', []).append(f'{asset}:{interval}:{msg}')
    record_quality_event(source, msg, asset=asset, interval=interval)


def loop() -> None:
    init_db()
    settings = get_settings()
    if not settings.predictor_enabled:
        record_worker_heartbeat(WORKER_NAME, status='disabled', details={})
        return
    while True:
        try:
            summary = run_once()
            status = 'partial' if summary.get('errors') else 'ok'
            record_worker_heartbeat(WORKER_NAME, status=status, details={**summary, 'next_sleep_seconds': settings.predict_refresh_seconds})
        except Exception as exc:
            msg = f'{type(exc).__name__}: {exc}'
            record_quality_event('prediction_worker', msg)
            record_worker_heartbeat(WORKER_NAME, status='error', details={}, error=msg)
        time.sleep(max(15, int(settings.predict_refresh_seconds)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.once:
        print(run_once())
    else:
        loop()


if __name__ == '__main__':
    main()

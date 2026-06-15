from __future__ import annotations

import asyncio
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import get_settings
from app.features.build_feature_bar import build_and_store
from app.inference.predictor import predict_latest
from app.models.registry import clean_legacy_model_registry_versions, model_feature_importance, model_performance, sync_model_registry_from_artifacts
from app.services.realtime import realtime_loop, refresh_and_predict
from app.services.status import data_quality_events, data_status, prediction_status, system_status, table_counts, training_status, worker_health, worker_status
from app.storage.db import fetch_all, fetch_one
from app.storage.migrations import init_db
from app.training.feature_set_candidates import resolve_feature_set_candidates
from app.training.feature_set_recommendations import recommend_feature_sets
from app.training.train import train_direction_model, train_return_model
from app.training.walk_forward import DEFAULT_ABLATION_FEATURE_SETS, recent_walk_forward_runs, walk_forward_feature_set_ablation, walk_forward_validate

app = FastAPI(title='PolyKlinePredictor', version='0.1.0')
init_db()
sync_model_registry_from_artifacts()
DASH = Path(__file__).resolve().parents[2] / 'dashboard'
app.mount('/static', StaticFiles(directory=str(DASH)), name='static')


@app.on_event('startup')
async def start_realtime_refresh():
    # Docker deployment uses dedicated worker services. This legacy in-process
    # loop is kept only for single-process local development.
    if get_settings().realtime_enabled:
        asyncio.create_task(realtime_loop())


@app.get('/')
def index():
    return FileResponse(DASH / 'index.html')


@app.get('/api/health')
def health():
    return {'ok': True}


@app.get('/api/counts')
def counts():
    return table_counts()


@app.get('/api/system/status')
def system_status_endpoint():
    return system_status()


@app.get('/api/workers/status')
def workers_status_endpoint():
    return worker_status()


@app.get('/api/workers/health')
def workers_health_endpoint(name: str | None = None):
    return worker_health(name)


@app.get('/api/data/status')
def data_status_endpoint(asset: str | None = None, interval: str | None = None):
    return data_status(asset, interval)


@app.get('/api/data-quality/events')
def data_quality_events_endpoint(limit: int = 20, severity: str | None = None):
    return data_quality_events(limit=limit, severity=severity)


@app.get('/api/training/status')
def training_status_endpoint(asset: str | None = None, interval: str | None = None):
    return training_status(asset, interval)


@app.get('/api/predictions/status')
def predictions_status_endpoint(asset: str | None = None, interval: str | None = None):
    return prediction_status(asset, interval)


@app.get('/api/predictions/latest')
def latest_prediction(asset: str = Query('BTC'), interval: str = Query('5m'), refresh: bool = Query(False)):
    if refresh:
        try:
            return refresh_and_predict(asset, interval, collect_polymarket=True)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    row = fetch_one('SELECT * FROM predictions WHERE asset=? AND interval=? ORDER BY ts DESC, id DESC LIMIT 1', (asset.upper(), interval))
    if row:
        return row
    try:
        return predict_latest(asset, interval)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post('/api/predictions/refresh')
def refresh_prediction(asset: str = Query('BTC'), interval: str = Query('5m'), collect_polymarket: bool = Query(True)):
    try:
        return refresh_and_predict(asset, interval, collect_polymarket=collect_polymarket)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/api/predictions/history')
def prediction_history(asset: str = 'BTC', interval: str = '5m', limit: int = 100):
    return fetch_all('SELECT * FROM predictions WHERE asset=? AND interval=? ORDER BY ts DESC, id DESC LIMIT ?', (asset.upper(), interval, min(limit, 1000)))


@app.get('/api/features/latest')
def latest_features(asset: str = 'BTC', interval: str = '5m'):
    row = fetch_one('SELECT * FROM feature_bars WHERE asset=? AND interval=? ORDER BY bar_open_time DESC LIMIT 1', (asset.upper(), interval))
    if not row:
        raise HTTPException(status_code=404, detail='no feature rows')
    return row


class TrainingRequest(BaseModel):
    asset: str = 'BTC'
    interval: str = '5m'
    target: str | None = None
    kind: str = 'all'
    feature_set: str = 'all'


@app.post('/api/training/run')
def training(req: TrainingRequest):
    build_and_store(req.asset, req.interval)
    results = []
    horizons = [1, 3, 5]
    if req.target:
        horizons = [int(req.target.rsplit('_', 1)[-1])]
        req.kind = 'direction' if 'direction' in req.target else 'return'
    for h in horizons:
        if req.kind in ('direction', 'all'):
            results.append(train_direction_model(req.asset, req.interval, h, req.feature_set))
        if req.kind in ('return', 'all'):
            results.append(train_return_model(req.asset, req.interval, h, req.feature_set))
    return {'results': results}


@app.get('/api/models/performance')
def performance(asset: str | None = None, interval: str | None = None):
    return model_performance(asset, interval)


@app.get('/api/models/feature-importance')
def feature_importance(asset: str | None = None, interval: str | None = None, target: str | None = None, limit: int = 20):
    return model_feature_importance(asset, interval, target, limit)


@app.get('/api/models/feature-set-recommendations')
def feature_set_recommendations(
    asset: str | None = None,
    interval: str | None = None,
    target: str | None = None,
    baseline_feature_set: str = 'kline_ta',
    metric: str | None = None,
    limit: int = 100,
):
    return recommend_feature_sets(asset, interval, target, baseline_feature_set, metric, limit)


@app.get('/api/models/feature-set-candidates')
def feature_set_candidates(
    asset: str | None = None,
    interval: str | None = None,
    target: str | None = None,
    baseline_feature_set: str = 'kline_ta',
    metric: str | None = None,
    limit: int = 100,
    require_gate_pass: bool = False,
):
    recommendations = recommend_feature_sets(asset, interval, target, baseline_feature_set, metric, limit)
    return resolve_feature_set_candidates(recommendations, require_gate_pass=require_gate_pass)


@app.post('/api/models/sync')
def sync_models():
    return {'synced': sync_model_registry_from_artifacts(), 'legacy_deleted': clean_legacy_model_registry_versions()}


@app.get('/api/models/walk-forward')
def walk_forward_runs_endpoint(
    asset: str | None = None,
    interval: str | None = None,
    target: str | None = None,
    limit: int = 20,
):
    return recent_walk_forward_runs(asset, interval, target, limit)


@app.post('/api/models/walk-forward')
def wf(
    asset: str,
    interval: str,
    target: str,
    feature_set: str = 'all',
    train_size: int = 2000,
    test_size: int = 288,
    step_size: int = 288,
    gap_bars: int = 0,
    max_train_size: int | None = None,
    expanding: bool = False,
    persist: bool = True,
    model_version: str | None = None,
):
    return walk_forward_validate(
        asset,
        interval,
        target,
        feature_set=feature_set,
        train_size=train_size,
        test_size=test_size,
        step_size=step_size,
        gap_bars=gap_bars,
        max_train_size=max_train_size,
        expanding=expanding,
        persist=persist,
        model_version=model_version,
    )


@app.post('/api/models/walk-forward/ablation')
def walk_forward_ablation_endpoint(
    asset: str,
    interval: str,
    target: str,
    feature_sets: str = ','.join(DEFAULT_ABLATION_FEATURE_SETS),
    baseline_feature_set: str = 'kline_ta',
    train_size: int = 2000,
    test_size: int = 288,
    step_size: int = 288,
    gap_bars: int = 0,
    max_train_size: int | None = None,
    expanding: bool = False,
    persist: bool = False,
):
    selected = [x.strip() for x in feature_sets.split(',') if x.strip()]
    return walk_forward_feature_set_ablation(
        asset,
        interval,
        target,
        feature_sets=selected,
        baseline_feature_set=baseline_feature_set,
        train_size=train_size,
        test_size=test_size,
        step_size=step_size,
        gap_bars=gap_bars,
        max_train_size=max_train_size,
        expanding=expanding,
        persist=persist,
    )

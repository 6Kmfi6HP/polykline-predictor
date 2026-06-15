from __future__ import annotations

import time
import joblib
import pandas as pd

from app.models.registry import latest_model
from app.storage.db import fetch_one, insert_many, update_one


def predict_latest(asset: str, interval: str = '5m'):
    asset = asset.upper(); feature = fetch_one('SELECT * FROM feature_bars WHERE asset=? AND interval=? ORDER BY bar_open_time DESC LIMIT 1', (asset, interval))
    if not feature: raise ValueError(f'no feature row for {asset} {interval}')
    latest_kline = fetch_one(
        "SELECT close, close_time FROM crypto_klines WHERE exchange='binance_spot' AND asset=? AND interval=? ORDER BY open_time DESC LIMIT 1",
        (asset, interval),
    )
    latest_price = float(latest_kline['close']) if latest_kline and latest_kline.get('close') is not None else None
    out = {
        'asset': asset, 'interval': interval, 'ts': int(feature['bar_open_time']), 'model_version': None,
        'prob_up_1': None, 'prob_up_3': None, 'prob_up_5': None,
        'pred_return_1': None, 'pred_return_3': None, 'pred_return_5': None,
        'latest_price': latest_price, 'pred_price_1': None, 'pred_price_3': None, 'pred_price_5': None,
        'data_status': 'ok', 'refresh_error': None,
        'confidence': None, 'pm_up_prob': feature.get('pm_up_prob'), 'pm_edge': feature.get('pm_prob_edge'),
        'created_at': int(time.time()),
    }
    versions = []; conf = []
    for h in (1,3,5):
        dm = latest_model(asset, interval, f'future_direction_{h}')
        if dm:
            p = _one(dm, feature, prob=True); out[f'prob_up_{h}'] = p; conf.append(abs((p or 0.5)-0.5)*2); versions.append(dm['model_version'])
        elif feature.get('pm_up_prob') is not None:
            out[f'prob_up_{h}'] = feature.get('pm_up_prob')
        rm = latest_model(asset, interval, f'future_return_{h}')
        if rm:
            out[f'pred_return_{h}'] = _one(rm, feature, prob=False); versions.append(rm['model_version'])
        if latest_price is not None and out.get(f'pred_return_{h}') is not None:
            out[f'pred_price_{h}'] = latest_price * (1.0 + float(out[f'pred_return_{h}']))
    out['confidence'] = sum(conf)/len(conf) if conf else None; out['model_version'] = ','.join(versions) if versions else 'fallback_pm_only'
    existing = fetch_one('SELECT id FROM predictions WHERE asset=? AND interval=? AND ts=? ORDER BY id DESC LIMIT 1', (asset, interval, out['ts']))
    if existing:
        update_one('predictions', {k: v for k, v in out.items() if k not in ('asset', 'interval', 'ts')}, 'id=?', (existing['id'],))
    else:
        insert_many('predictions', [out])
    return out


def _one(registry_row, feature, prob: bool):
    bundle = joblib.load(registry_row['artifact_path']); cols = bundle['feature_columns']; model = bundle['model']
    X = pd.DataFrame([{c: feature.get(c, 0.0) for c in cols}], columns=cols)
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(0.0).astype(float)
    if prob and hasattr(model, 'predict_proba'):
        p = model.predict_proba(X); return float(p[0][1]) if p.shape[1] > 1 else float(p[0][0])
    return float(model.predict(X)[0])

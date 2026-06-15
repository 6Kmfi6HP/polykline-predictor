from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from app.config import get_settings
from app.storage.db import upsert_many
from app.training.build_dataset import load_dataset, time_ordered_split
from app.training.evaluate import evaluate_classifier, evaluate_regressor

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except Exception:
    LGBMClassifier = None
    LGBMRegressor = None


def train_direction_model(asset: str, interval: str, horizon: int, feature_set: str = 'all') -> dict[str, Any]:
    return _train(asset, interval, f'future_direction_{horizon}', 'direction', feature_set)


def train_return_model(asset: str, interval: str, horizon: int, feature_set: str = 'all') -> dict[str, Any]:
    return _train(asset, interval, f'future_return_{horizon}', 'return', feature_set)


def _train(asset: str, interval: str, target: str, kind: str, feature_set: str):
    X, y, cols, meta = load_dataset(asset, interval, target, feature_set)
    if len(X) < 100: raise ValueError(f'not enough rows for {target}: {len(X)}')
    Xtr, ytr, Xv, yv, Xte, yte = time_ordered_split(X, y)
    if kind == 'direction':
        model = LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8, reg_lambda=0.5, random_state=42, verbosity=-1) if LGBMClassifier else HistGradientBoostingClassifier(max_iter=250, learning_rate=0.03, max_leaf_nodes=31, random_state=42)
        model.fit(Xtr, ytr.astype(int)); pred = _prob_up(model, Xte); metrics = evaluate_classifier(yte, pred)
    else:
        model = LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8, reg_lambda=0.5, random_state=42, verbosity=-1) if LGBMRegressor else HistGradientBoostingRegressor(max_iter=250, learning_rate=0.03, max_leaf_nodes=31, random_state=42)
        model.fit(Xtr, ytr.astype(float)); pred = model.predict(Xte); metrics = evaluate_regressor(yte, pred)
    settings = get_settings(); version = f'{asset.upper()}_{interval}_{target}_{feature_set}_{int(time.time())}'
    trained_until = int(meta['bar_open_time'].iloc[int(len(X)*0.85)-1])
    artifact_dir = settings.model_dir / kind / target; artifact_dir.mkdir(parents=True, exist_ok=True); artifact = artifact_dir / f'{version}.joblib'
    joblib.dump({'model': model, 'feature_columns': cols, 'target': target, 'feature_set': feature_set, 'kind': kind, 'metrics': metrics, 'trained_until': trained_until}, artifact)
    upsert_many('model_registry', [{'asset': asset.upper(), 'interval': interval, 'target': target, 'model_kind': kind, 'feature_set': feature_set, 'model_version': version, 'artifact_path': str(artifact), 'feature_columns_json': json.dumps(cols), 'metrics_json': json.dumps(metrics), 'trained_until': trained_until, 'created_at': int(time.time())}], ['asset','interval','target','model_version'])
    return {'target': target, 'model_version': version, 'artifact_path': str(artifact), 'metrics': metrics, 'trained_until': trained_until}


def _prob_up(model, X):
    if hasattr(model, 'predict_proba'):
        p = model.predict_proba(X)
        return p[:, 1] if p.shape[1] > 1 else np.repeat(float(p[0][0]), len(X))
    return np.asarray(model.predict(X), dtype=float)

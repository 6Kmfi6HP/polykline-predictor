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
    from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
except Exception:
    LGBMClassifier = None
    LGBMRegressor = None
    early_stopping = None
    log_evaluation = None


def train_direction_model(asset: str, interval: str, horizon: int, feature_set: str = 'all') -> dict[str, Any]:
    return _train(asset, interval, f'future_direction_{horizon}', 'direction', feature_set)


def train_return_model(asset: str, interval: str, horizon: int, feature_set: str = 'all') -> dict[str, Any]:
    return _train(asset, interval, f'future_return_{horizon}', 'return', feature_set)


def _train(asset: str, interval: str, target: str, kind: str, feature_set: str):
    settings = get_settings()
    X, y, cols, meta = load_dataset(asset, interval, target, feature_set)
    if len(X) < 100: raise ValueError(f'not enough rows for {target}: {len(X)}')
    Xtr, ytr, Xv, yv, Xte, yte = time_ordered_split(X, y)
    if kind == 'direction':
        model = LGBMClassifier(n_estimators=settings.lightgbm_n_estimators, learning_rate=settings.lightgbm_learning_rate, num_leaves=settings.lightgbm_num_leaves, subsample=0.8, colsample_bytree=0.8, reg_lambda=0.5, random_state=42, verbosity=-1, n_jobs=settings.lightgbm_n_jobs) if LGBMClassifier else HistGradientBoostingClassifier(max_iter=min(settings.lightgbm_n_estimators, 250), learning_rate=settings.lightgbm_learning_rate, max_leaf_nodes=settings.lightgbm_num_leaves, random_state=42)
        fit_kwargs = _lightgbm_fit_kwargs('binary_logloss', Xv, yv.astype(int), settings.lightgbm_early_stopping_rounds) if LGBMClassifier else {}
        model.fit(Xtr, ytr.astype(int), **fit_kwargs); pred = _prob_up(model, Xte); test_metrics = evaluate_classifier(yte, pred)
        train_metrics = evaluate_classifier(ytr, _prob_up(model, Xtr)); validation_metrics = evaluate_classifier(yv, _prob_up(model, Xv))
    else:
        model = LGBMRegressor(n_estimators=settings.lightgbm_n_estimators, learning_rate=settings.lightgbm_learning_rate, num_leaves=settings.lightgbm_num_leaves, subsample=0.8, colsample_bytree=0.8, reg_lambda=0.5, random_state=42, verbosity=-1, n_jobs=settings.lightgbm_n_jobs) if LGBMRegressor else HistGradientBoostingRegressor(max_iter=min(settings.lightgbm_n_estimators, 250), learning_rate=settings.lightgbm_learning_rate, max_leaf_nodes=settings.lightgbm_num_leaves, random_state=42)
        fit_kwargs = _lightgbm_fit_kwargs('rmse', Xv, yv.astype(float), settings.lightgbm_early_stopping_rounds) if LGBMRegressor else {}
        model.fit(Xtr, ytr.astype(float), **fit_kwargs); pred = model.predict(Xte); test_metrics = evaluate_regressor(yte, pred)
        train_metrics = evaluate_regressor(ytr, model.predict(Xtr)); validation_metrics = evaluate_regressor(yv, model.predict(Xv))
    metrics = _training_metrics(model, cols, test_metrics, train_metrics, validation_metrics)
    version = f'{asset.upper()}_{interval}_{target}_{feature_set}_{int(time.time())}'
    trained_until = int(meta['bar_open_time'].iloc[int(len(X)*0.85)-1])
    artifact_dir = settings.model_dir / kind / target; artifact_dir.mkdir(parents=True, exist_ok=True); artifact = artifact_dir / f'{version}.joblib'
    joblib.dump({'model': model, 'feature_columns': cols, 'target': target, 'feature_set': feature_set, 'kind': kind, 'metrics': metrics, 'trained_until': trained_until}, artifact)
    upsert_many('model_registry', [{'asset': asset.upper(), 'interval': interval, 'target': target, 'model_kind': kind, 'feature_set': feature_set, 'model_version': version, 'artifact_path': str(artifact), 'feature_columns_json': json.dumps(cols), 'metrics_json': json.dumps(metrics), 'trained_until': trained_until, 'created_at': int(time.time())}], ['asset','interval','target','model_version'])
    return {'target': target, 'model_version': version, 'artifact_path': str(artifact), 'metrics': metrics, 'trained_until': trained_until}


def _lightgbm_fit_kwargs(eval_metric: str, Xv, yv, early_stopping_rounds: int) -> dict[str, Any]:
    if early_stopping_rounds <= 0 or early_stopping is None or log_evaluation is None or len(Xv) == 0:
        return {}
    return {
        'eval_set': [(Xv, yv)],
        'eval_metric': eval_metric,
        'callbacks': [early_stopping(int(early_stopping_rounds), verbose=False), log_evaluation(period=0)],
    }


def _training_metrics(model, cols: list[str], test_metrics: dict[str, Any], train_metrics: dict[str, Any], validation_metrics: dict[str, Any]) -> dict[str, Any]:
    feature_importance = _feature_importance(model, cols)
    return {
        **test_metrics,
        'train_metrics': train_metrics,
        'validation_metrics': validation_metrics,
        'test_metrics': test_metrics,
        'best_iteration': _best_iteration(model),
        'evals_result': _evals_result(model),
        'feature_importance': feature_importance,
        'top_feature_importance': feature_importance[:20],
    }


def _best_iteration(model) -> int | None:
    value = getattr(model, 'best_iteration_', None)
    return int(value) if value is not None else None


def _evals_result(model) -> dict[str, Any]:
    value = getattr(model, 'evals_result_', None)
    return value if isinstance(value, dict) else {}


def _feature_importance(model, cols: list[str]) -> list[dict[str, Any]]:
    values = getattr(model, 'feature_importances_', None)
    if values is None:
        return []
    rows = [{'feature': col, 'importance': float(value)} for col, value in zip(cols, values)]
    return sorted(rows, key=lambda row: row['importance'], reverse=True)


def _prob_up(model, X):
    if hasattr(model, 'predict_proba'):
        p = model.predict_proba(X)
        return p[:, 1] if p.shape[1] > 1 else np.repeat(float(p[0][0]), len(X))
    return np.asarray(model.predict(X), dtype=float)

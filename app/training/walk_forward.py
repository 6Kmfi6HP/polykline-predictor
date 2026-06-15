from __future__ import annotations

import numpy as np
from app.training.build_dataset import load_dataset
from app.training.evaluate import evaluate_classifier, evaluate_regressor
from app.training.train import LGBMClassifier, LGBMRegressor, _prob_up
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def walk_forward_validate(asset: str, interval: str, target: str, feature_set: str = 'all', train_size: int = 2000, test_size: int = 288, step_size: int = 288):
    X, y, cols, meta = load_dataset(asset, interval, target, feature_set)
    if len(X) < train_size + test_size: raise ValueError(f'need {train_size + test_size} rows, got {len(X)}')
    folds = []; is_dir = target.startswith('future_direction')
    for start in range(0, len(X) - train_size - test_size + 1, step_size):
        tr = slice(start, start+train_size); te = slice(start+train_size, start+train_size+test_size)
        if is_dir:
            model = LGBMClassifier(n_estimators=150, learning_rate=0.04, random_state=42, verbosity=-1) if LGBMClassifier else HistGradientBoostingClassifier(max_iter=150, random_state=42)
            model.fit(X.iloc[tr], y.iloc[tr].astype(int)); metrics = evaluate_classifier(y.iloc[te], _prob_up(model, X.iloc[te]))
        else:
            model = LGBMRegressor(n_estimators=150, learning_rate=0.04, random_state=42, verbosity=-1) if LGBMRegressor else HistGradientBoostingRegressor(max_iter=150, random_state=42)
            model.fit(X.iloc[tr], y.iloc[tr].astype(float)); metrics = evaluate_regressor(y.iloc[te], model.predict(X.iloc[te]))
        folds.append({'fold_start': start, 'metrics': metrics})
    keys = sorted({k for f in folds for k in f['metrics']}); summary = {k: (float(np.mean([f['metrics'][k] for f in folds if f['metrics'].get(k) is not None])) if any(f['metrics'].get(k) is not None for f in folds) else None) for k in keys}
    return {'target': target, 'feature_set': feature_set, 'fold_count': len(folds), 'summary': summary, 'folds': folds}

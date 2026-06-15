from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, mean_absolute_error, mean_squared_error, precision_score, recall_score, roc_auc_score


def evaluate_classifier(y_true, prob_up):
    y = np.asarray(y_true).astype(int); p = np.asarray(prob_up).astype(float); pred = (p >= 0.5).astype(int)
    out = {'accuracy': float(accuracy_score(y, pred)), 'precision': float(precision_score(y, pred, zero_division=0)), 'recall': float(recall_score(y, pred, zero_division=0)), 'brier_score': float(brier_score_loss(y, p)), 'precision_top_conf_20pct': precision_at_top_confidence(y, p)}
    out['auc'] = float(roc_auc_score(y, p)) if len(set(y)) > 1 else None
    return out


def evaluate_regressor(y_true, y_pred):
    y = np.asarray(y_true).astype(float); p = np.asarray(y_pred).astype(float)
    corr = float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 and np.std(p) > 0 else None
    pnl = np.where(p >= 0, 1, -1) * y; sharpe = float(np.mean(pnl)/np.std(pnl)*np.sqrt(365*24*12)) if len(pnl) > 2 and np.std(pnl) > 0 else None
    return {'mae': float(mean_absolute_error(y, p)), 'rmse': float(mean_squared_error(y, p) ** 0.5), 'directional_hit_rate': float(np.mean(np.sign(y) == np.sign(p))), 'corr_pred_actual': corr, 'sharpe_proxy': sharpe}


def precision_at_top_confidence(y, p, top_fraction=0.2):
    if len(y) == 0: return None
    n = max(1, int(len(y)*top_fraction)); idx = np.argsort(np.abs(p-0.5))[-n:]
    return float(precision_score(y[idx], (p[idx] >= 0.5).astype(int), zero_division=0))

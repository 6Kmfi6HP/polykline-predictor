from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from app.storage.db import connect, fetch_all
from app.training.build_dataset import FEATURE_SETS, load_dataset
from app.training.evaluate import evaluate_classifier, evaluate_regressor
from app.training.train import LGBMClassifier, LGBMRegressor, _prob_up
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

DEFAULT_ABLATION_FEATURE_SETS = ('kline_basic', 'kline_ta', 'kline_pm_prob', 'kline_pm_orderbook', 'kline_pm_clob_agg', 'kline_futures', 'all')
LOWER_IS_BETTER_METRICS = {'brier_score', 'mae', 'rmse'}


def walk_forward_validate(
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
    persist: bool = False,
    model_version: str | None = None,
):
    asset = asset.upper()
    started_at = int(time.time())
    try:
        result = _walk_forward_validate(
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
        )
    except Exception as exc:
        if persist:
            _insert_walk_forward_run(
                asset=asset,
                interval=interval,
                target=target,
                feature_set=feature_set,
                model_version=model_version,
                train_size=train_size,
                test_size=test_size,
                step_size=step_size,
                gap_bars=gap_bars,
                fold_count=0,
                summary_metrics=None,
                fold_metrics=None,
                baseline_metrics=None,
                status='error',
                error=f'{type(exc).__name__}: {exc}',
                started_at=started_at,
                finished_at=int(time.time()),
            )
        raise
    if persist:
        result['run_id'] = _insert_walk_forward_run(
            asset=asset,
            interval=interval,
            target=target,
            feature_set=feature_set,
            model_version=model_version,
            train_size=train_size,
            test_size=test_size,
            step_size=step_size,
            gap_bars=gap_bars,
            fold_count=int(result['fold_count']),
            summary_metrics=result.get('summary'),
            fold_metrics=result.get('folds'),
            baseline_metrics=result.get('baseline_metrics'),
            status='ok',
            error=None,
            started_at=started_at,
            finished_at=int(time.time()),
        )
    return result


def recent_walk_forward_runs(asset: str | None = None, interval: str | None = None, target: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), 200))
    where = []
    params: list[Any] = []
    if asset:
        where.append('asset=?')
        params.append(asset.upper())
    if interval:
        where.append('interval=?')
        params.append(interval)
    if target:
        where.append('target=?')
        params.append(target)
    suffix = (' WHERE ' + ' AND '.join(where)) if where else ''
    rows = fetch_all(f'SELECT * FROM walk_forward_runs{suffix} ORDER BY started_at DESC, id DESC LIMIT ?', (*params, limit))
    for row in rows:
        _decode_metrics(row)
    return rows


def walk_forward_feature_set_ablation(
    asset: str,
    interval: str,
    target: str,
    feature_sets: list[str] | tuple[str, ...] | None = None,
    baseline_feature_set: str = 'kline_ta',
    train_size: int = 2000,
    test_size: int = 288,
    step_size: int = 288,
    gap_bars: int = 0,
    max_train_size: int | None = None,
    expanding: bool = False,
    persist: bool = False,
) -> dict[str, Any]:
    asset = asset.upper()
    selected = list(feature_sets or DEFAULT_ABLATION_FEATURE_SETS)
    if baseline_feature_set not in selected:
        selected.insert(0, baseline_feature_set)
    selected = list(dict.fromkeys(selected))
    unknown = [feature_set for feature_set in selected if feature_set not in FEATURE_SETS]
    if unknown:
        raise ValueError(f'unknown feature_set(s): {unknown}')
    runs: list[dict[str, Any]] = []
    for feature_set in selected:
        try:
            run = walk_forward_validate(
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
                model_version=f'ablation:{feature_set}',
            )
            runs.append({
                'feature_set': feature_set,
                'status': 'ok',
                'run_id': run.get('run_id'),
                'fold_count': run.get('fold_count'),
                'summary': run.get('summary') or {},
                'baseline_metrics': run.get('baseline_metrics') or {},
                'candidate_vs_baseline': run.get('candidate_vs_baseline') or {},
                'fold_signature': _ablation_fold_signature(run.get('folds') or []),
            })
        except Exception as exc:
            runs.append({
                'feature_set': feature_set,
                'status': 'error',
                'error': f'{type(exc).__name__}: {exc}',
            })
    comparison = _compare_ablation_runs(runs, baseline_feature_set)
    return {
        'asset': asset,
        'interval': interval,
        'target': target,
        'feature_sets': selected,
        'baseline_feature_set': baseline_feature_set,
        'train_size': int(train_size),
        'test_size': int(test_size),
        'step_size': int(step_size),
        'gap_bars': int(gap_bars),
        'max_train_size': int(max_train_size) if max_train_size is not None else None,
        'expanding': bool(expanding),
        'persist': bool(persist),
        'runs': runs,
        'comparison': comparison,
        'best_by_metric': _best_ablation_by_metric(runs),
    }


def _compare_ablation_runs(runs: list[dict[str, Any]], baseline_feature_set: str) -> dict[str, Any]:
    baseline = next((row for row in runs if row.get('feature_set') == baseline_feature_set and row.get('status') == 'ok'), None)
    if not baseline:
        return {'status': 'error', 'error': f'baseline feature_set {baseline_feature_set} did not produce an ok run'}
    baseline_means = _summary_metric_means(baseline.get('summary') or {})
    out: dict[str, Any] = {'status': 'ok', 'baseline_feature_set': baseline_feature_set, 'feature_sets': {}}
    for row in runs:
        feature_set = row.get('feature_set')
        if row.get('status') != 'ok':
            out['feature_sets'][feature_set] = {'status': 'error', 'error': row.get('error')}
            continue
        means = _summary_metric_means(row.get('summary') or {})
        metrics: dict[str, Any] = {}
        for metric, value in means.items():
            baseline_value = baseline_means.get(metric)
            if baseline_value is None:
                continue
            if metric in LOWER_IS_BETTER_METRICS:
                delta = baseline_value - value
                improved = value <= baseline_value
                direction = 'lower_is_better'
            else:
                delta = value - baseline_value
                improved = value >= baseline_value
                direction = 'higher_is_better'
            metrics[metric] = {
                'candidate_mean': value,
                'baseline_mean': baseline_value,
                'delta_vs_baseline_feature_set': float(delta),
                'candidate_improved': bool(improved),
                'direction': direction,
            }
        out['feature_sets'][feature_set] = {'status': 'ok', 'metrics': metrics}
    return out


def _best_ablation_by_metric(runs: list[dict[str, Any]]) -> dict[str, Any]:
    metric_values: dict[str, list[tuple[str, float]]] = {}
    for row in runs:
        if row.get('status') != 'ok':
            continue
        for metric, value in _summary_metric_means(row.get('summary') or {}).items():
            metric_values.setdefault(metric, []).append((row['feature_set'], value))
    best: dict[str, Any] = {}
    for metric, values in metric_values.items():
        if metric in LOWER_IS_BETTER_METRICS:
            feature_set, value = min(values, key=lambda x: x[1])
            direction = 'lower_is_better'
        else:
            feature_set, value = max(values, key=lambda x: x[1])
            direction = 'higher_is_better'
        best[metric] = {'feature_set': feature_set, 'mean': value, 'direction': direction}
    return best


def _summary_metric_means(summary: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for metric, stats in summary.items():
        if metric == 'candidate_vs_baseline':
            continue
        if isinstance(stats, dict) and stats.get('mean') is not None:
            out[metric] = float(stats['mean'])
    return out


def _ablation_fold_signature(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'train_start_index': row.get('train_start_index'),
            'train_end_index': row.get('train_end_index'),
            'test_start_index': row.get('test_start_index'),
            'test_end_index': row.get('test_end_index'),
            'test_start_time': row.get('test_start_time'),
            'test_end_time': row.get('test_end_time'),
        }
        for row in folds
    ]


def _walk_forward_validate(
    asset: str,
    interval: str,
    target: str,
    feature_set: str,
    train_size: int,
    test_size: int,
    step_size: int,
    gap_bars: int,
    max_train_size: int | None,
    expanding: bool,
) -> dict[str, Any]:
    train_size = int(train_size)
    test_size = int(test_size)
    step_size = int(step_size)
    gap_bars = int(gap_bars)
    max_train_size = int(max_train_size) if max_train_size is not None else None
    if train_size <= 0 or test_size <= 0 or step_size <= 0:
        raise ValueError('train_size, test_size and step_size must be positive')
    if gap_bars < 0:
        raise ValueError('gap_bars must be non-negative')
    if max_train_size is not None and max_train_size <= 0:
        raise ValueError('max_train_size must be positive when set')

    X, y, cols, meta = load_dataset(asset, interval, target, feature_set)
    required = train_size + gap_bars + test_size
    if len(X) < required:
        raise ValueError(f'need {required} rows, got {len(X)}')
    folds = []
    is_dir = target.startswith('future_direction')
    last_train_end = len(X) - gap_bars - test_size
    for train_end in range(train_size, last_train_end + 1, step_size):
        train_start = 0 if expanding else train_end - train_size
        if max_train_size is not None:
            train_start = max(train_start, train_end - max_train_size)
        test_start = train_end + gap_bars
        test_end = test_start + test_size
        tr = slice(train_start, train_end)
        te = slice(test_start, test_end)
        if is_dir:
            model = LGBMClassifier(n_estimators=150, learning_rate=0.04, random_state=42, verbosity=-1, n_jobs=1) if LGBMClassifier else HistGradientBoostingClassifier(max_iter=150, random_state=42)
            model.fit(X.iloc[tr], y.iloc[tr].astype(int)); metrics = evaluate_classifier(y.iloc[te], _prob_up(model, X.iloc[te]))
            baseline_metrics = _direction_baselines(y, tr, te)
        else:
            model = LGBMRegressor(n_estimators=150, learning_rate=0.04, random_state=42, verbosity=-1, n_jobs=1) if LGBMRegressor else HistGradientBoostingRegressor(max_iter=150, random_state=42)
            model.fit(X.iloc[tr], y.iloc[tr].astype(float)); metrics = evaluate_regressor(y.iloc[te], model.predict(X.iloc[te]))
            baseline_metrics = _return_baselines(y, tr, te)
        folds.append({
            'fold_start': train_start,
            'train_start_index': train_start,
            'train_end_index': train_end - 1,
            'test_start_index': test_start,
            'test_end_index': test_end - 1,
            'train_start_time': _time_at(meta, train_start),
            'train_end_time': _time_at(meta, train_end - 1),
            'test_start_time': _time_at(meta, test_start),
            'test_end_time': _time_at(meta, test_end - 1),
            'metrics': metrics,
            'baseline_metrics': baseline_metrics,
        })
    if not folds:
        raise ValueError('no walk-forward folds produced')
    summary = _summarize_metrics([f['metrics'] for f in folds])
    baseline_summary = _summarize_baselines([f['baseline_metrics'] for f in folds])
    candidate_vs_baseline = _compare_candidate_to_baselines(summary, baseline_summary)
    summary['candidate_vs_baseline'] = candidate_vs_baseline
    baseline_metrics = {
        'summary': baseline_summary,
        'candidate_vs_baseline': candidate_vs_baseline,
    }
    return {
        'asset': asset,
        'interval': interval,
        'target': target,
        'feature_set': feature_set,
        'train_size': train_size,
        'test_size': test_size,
        'step_size': step_size,
        'gap_bars': gap_bars,
        'max_train_size': max_train_size,
        'expanding': expanding,
        'feature_columns': cols,
        'fold_count': len(folds),
        'summary': summary,
        'baseline_metrics': baseline_metrics,
        'candidate_vs_baseline': candidate_vs_baseline,
        'folds': folds,
    }


def _direction_baselines(y, tr: slice, te: slice) -> dict[str, dict[str, Any]]:
    train_y = y.iloc[tr].astype(int)
    test_y = y.iloc[te].astype(int)
    majority = 1 if float(np.mean(train_y)) >= 0.5 else 0
    last_direction = _previous_values(y, te, default=float(majority)).astype(float)
    return {
        'constant_0_5_prob': evaluate_classifier(test_y, np.full(len(test_y), 0.5, dtype=float)),
        'majority_class': evaluate_classifier(test_y, np.full(len(test_y), float(majority), dtype=float)),
        'last_direction': evaluate_classifier(test_y, last_direction),
    }


def _return_baselines(y, tr: slice, te: slice) -> dict[str, dict[str, Any]]:
    _ = tr
    test_y = y.iloc[te].astype(float)
    return {
        'zero_return': evaluate_regressor(test_y, np.zeros(len(test_y), dtype=float)),
        'last_return': evaluate_regressor(test_y, _previous_values(y, te, default=0.0).astype(float)),
    }


def _previous_values(y, te: slice, default: float) -> np.ndarray:
    values = []
    for index in range(int(te.start or 0), int(te.stop or 0)):
        prev = index - 1
        values.append(float(y.iloc[prev]) if prev >= 0 else float(default))
    return np.asarray(values, dtype=float)


def _summarize_baselines(baseline_rows: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
    names = sorted({name for row in baseline_rows for name in row})
    return {
        name: _summarize_metrics([row[name] for row in baseline_rows if name in row])
        for name in names
    }


def _compare_candidate_to_baselines(candidate_summary: dict[str, Any], baseline_summary: dict[str, Any]) -> dict[str, Any]:
    lower_is_better = {'brier_score', 'mae', 'rmse'}
    comparison: dict[str, Any] = {}
    for metric, candidate_stats in candidate_summary.items():
        candidate_mean = _summary_mean(candidate_stats)
        if candidate_mean is None:
            continue
        baseline_means = []
        for baseline_name, metrics in baseline_summary.items():
            baseline_mean = _summary_mean(metrics.get(metric) if isinstance(metrics, dict) else None)
            if baseline_mean is not None:
                baseline_means.append((baseline_name, baseline_mean))
        if not baseline_means:
            continue
        if metric in lower_is_better:
            best_name, best_mean = min(baseline_means, key=lambda x: x[1])
            delta = best_mean - candidate_mean
            improved = candidate_mean <= best_mean
            direction = 'lower_is_better'
        else:
            best_name, best_mean = max(baseline_means, key=lambda x: x[1])
            delta = candidate_mean - best_mean
            improved = candidate_mean >= best_mean
            direction = 'higher_is_better'
        comparison[metric] = {
            'candidate_mean': candidate_mean,
            'best_baseline': best_name,
            'best_baseline_mean': best_mean,
            'delta_vs_best_baseline': float(delta),
            'candidate_improved': bool(improved),
            'direction': direction,
        }
    return comparison


def _summary_mean(value: Any) -> float | None:
    if not isinstance(value, dict) or value.get('mean') is None:
        return None
    return float(value['mean'])


def _summarize_metrics(metrics_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    keys = sorted({k for row in metrics_rows for k in row})
    for key in keys:
        values = [float(row[key]) for row in metrics_rows if row.get(key) is not None]
        if not values:
            summary[key] = None
            continue
        arr = np.asarray(values, dtype=float)
        summary[key] = {
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
        }
    return summary


def _time_at(meta, index: int) -> int | None:
    try:
        return int(meta.iloc[index]['bar_open_time'])
    except Exception:
        return None


def _insert_walk_forward_run(
    *,
    asset: str,
    interval: str,
    target: str,
    feature_set: str,
    model_version: str | None,
    train_size: int,
    test_size: int,
    step_size: int,
    gap_bars: int,
    fold_count: int,
    summary_metrics: Any,
    fold_metrics: Any,
    baseline_metrics: Any,
    status: str,
    error: str | None,
    started_at: int,
    finished_at: int,
) -> int:
    with connect() as conn:
        cur = conn.execute('''INSERT INTO walk_forward_runs
            (asset, interval, target, feature_set, model_version, train_size, test_size, step_size,
             gap_bars, fold_count, summary_metrics_json, fold_metrics_json, baseline_metrics_json,
             status, error, started_at, finished_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (
                asset.upper(), interval, target, feature_set, model_version, int(train_size), int(test_size),
                int(step_size), int(gap_bars), int(fold_count), _json_dumps(summary_metrics),
                _json_dumps(fold_metrics), _json_dumps(baseline_metrics), status, error, int(started_at), int(finished_at),
            ))
        conn.commit()
        return int(cur.lastrowid)


def _json_dumps(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def _decode_metrics(row: dict[str, Any]) -> None:
    for raw_key, parsed_key, default in [
        ('summary_metrics_json', 'summary_metrics', {}),
        ('fold_metrics_json', 'fold_metrics', []),
        ('baseline_metrics_json', 'baseline_metrics', {}),
    ]:
        raw = row.get(raw_key)
        try:
            row[parsed_key] = json.loads(raw) if raw else default
        except Exception:
            row[parsed_key] = default

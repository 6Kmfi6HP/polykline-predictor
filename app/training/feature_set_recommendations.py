from __future__ import annotations

import json
from typing import Any

from app.storage.db import fetch_all
from app.training.walk_forward import LOWER_IS_BETTER_METRICS


def recommend_feature_sets(
    asset: str | None = None,
    interval: str | None = None,
    target: str | None = None,
    baseline_feature_set: str = 'kline_ta',
    metric: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    rows = _recent_ok_walk_forward_runs(asset, interval, target, limit)
    if not rows:
        if asset and interval and target:
            selected_metric = metric or _default_metric_name(target, [])
            return [_empty_recommendation(asset.upper(), interval, target, baseline_feature_set, selected_metric)]
        return []

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        _decode_walk_forward_row(row)
        key = (row['asset'], row['interval'], row['target'])
        groups.setdefault(key, []).append(row)

    return [
        _recommend_group(key, group_rows, baseline_feature_set, metric)
        for key, group_rows in groups.items()
    ]


def _recent_ok_walk_forward_runs(
    asset: str | None,
    interval: str | None,
    target: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    safe_limit = max(1, min(int(limit), 500))
    where = ['status=?']
    params: list[Any] = ['ok']
    if asset:
        where.append('asset=?')
        params.append(asset.upper())
    if interval:
        where.append('interval=?')
        params.append(interval)
    if target:
        where.append('target=?')
        params.append(target)
    sql = f'''
        SELECT * FROM walk_forward_runs
        WHERE {' AND '.join(where)}
        ORDER BY started_at DESC, id DESC
        LIMIT ?
    '''
    return fetch_all(sql, (*params, safe_limit))


def _recommend_group(
    key: tuple[str, str, str],
    rows: list[dict[str, Any]],
    baseline_feature_set: str,
    requested_metric: str | None,
) -> dict[str, Any]:
    asset, interval, target = key
    source_rows = _preferred_source_rows(rows)
    latest_by_feature_set: dict[str, dict[str, Any]] = {}
    for row in source_rows:
        feature_set = row.get('feature_set')
        if feature_set and feature_set not in latest_by_feature_set:
            latest_by_feature_set[feature_set] = row

    candidate_rows = list(latest_by_feature_set.values())
    selected_metric = requested_metric or _default_metric_name(target, candidate_rows)
    metric_direction = _metric_direction(selected_metric)
    candidates = [_candidate_run(row, selected_metric) for row in candidate_rows]
    scored = [row for row in candidates if row['score'] is not None]
    baseline = next((row for row in candidates if row['feature_set'] == baseline_feature_set), None)
    baseline_score = baseline['score'] if baseline else None

    if not scored:
        return {
            'status': 'no_recommendation',
            'asset': asset,
            'interval': interval,
            'target': target,
            'recommended_feature_set': None,
            'metric': selected_metric,
            'metric_direction': metric_direction,
            'score': None,
            'baseline_feature_set': baseline_feature_set,
            'baseline_score': baseline_score,
            'improvement_vs_baseline': None,
            'source_run_id': None,
            'candidate_runs': candidates,
            'reason': f'no recent ok walk-forward runs include metric {selected_metric}',
        }

    best = _best_candidate(scored, selected_metric)
    improvement = _improvement(best['score'], baseline_score, selected_metric)
    return {
        'status': 'ok',
        'asset': asset,
        'interval': interval,
        'target': target,
        'recommended_feature_set': best['feature_set'],
        'metric': selected_metric,
        'metric_direction': metric_direction,
        'score': best['score'],
        'baseline_feature_set': baseline_feature_set,
        'baseline_score': baseline_score,
        'improvement_vs_baseline': improvement,
        'source_run_id': best['run_id'],
        'candidate_runs': candidates,
        'reason': _recommendation_reason(best, baseline_feature_set, baseline_score, improvement, selected_metric),
    }


def _default_metric_name(target: str, rows: list[dict[str, Any]]) -> str:
    if target.startswith('future_direction'):
        if any(_metric_score(row, 'auc') is not None for row in rows):
            return 'auc'
        return 'accuracy'
    return 'rmse'


def _preferred_source_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ablation_rows = [row for row in rows if _is_ablation_row(row)]
    return ablation_rows or rows


def _candidate_run(row: dict[str, Any], metric: str) -> dict[str, Any]:
    score = _metric_score(row, metric)
    return {
        'run_id': row.get('id'),
        'feature_set': row.get('feature_set'),
        'model_version': row.get('model_version'),
        'source_type': 'ablation' if _is_ablation_row(row) else 'walk_forward',
        'started_at': row.get('started_at'),
        'finished_at': row.get('finished_at'),
        'fold_count': row.get('fold_count'),
        'metric': metric,
        'metric_direction': _metric_direction(metric),
        'score': score,
        'metric_available': score is not None,
    }


def _best_candidate(candidates: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    key = lambda row: float(row['score'])
    return min(candidates, key=key) if metric in LOWER_IS_BETTER_METRICS else max(candidates, key=key)


def _metric_score(row: dict[str, Any], metric: str) -> float | None:
    summary = row.get('summary_metrics') or {}
    stats = summary.get(metric)
    if isinstance(stats, dict):
        value = stats.get('mean')
    else:
        value = stats
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _improvement(score: float | None, baseline_score: float | None, metric: str) -> float | None:
    if score is None or baseline_score is None:
        return None
    if metric in LOWER_IS_BETTER_METRICS:
        return float(baseline_score - score)
    return float(score - baseline_score)


def _metric_direction(metric: str) -> str:
    return 'lower_is_better' if metric in LOWER_IS_BETTER_METRICS else 'higher_is_better'


def _is_ablation_row(row: dict[str, Any]) -> bool:
    model_version = str(row.get('model_version') or '').lower()
    feature_set = str(row.get('feature_set') or '').lower()
    return model_version == f'ablation:{feature_set}' or 'ablation' in model_version


def _recommendation_reason(
    best: dict[str, Any],
    baseline_feature_set: str,
    baseline_score: float | None,
    improvement: float | None,
    metric: str,
) -> str:
    score = _format_score(best['score'])
    if baseline_score is None:
        return (
            f"selected {best['feature_set']} from recent {best['source_type']} runs because "
            f'{metric}={score} is the best available score; baseline {baseline_feature_set} '
            'is missing for this metric, so improvement is unavailable'
        )
    return (
        f"selected {best['feature_set']} from recent {best['source_type']} runs because "
        f'{metric}={score} is best; improvement vs {baseline_feature_set} is {_format_score(improvement)}'
    )


def _empty_recommendation(
    asset: str,
    interval: str,
    target: str,
    baseline_feature_set: str,
    metric: str,
) -> dict[str, Any]:
    return {
        'status': 'no_recommendation',
        'asset': asset,
        'interval': interval,
        'target': target,
        'recommended_feature_set': None,
        'metric': metric,
        'metric_direction': _metric_direction(metric),
        'score': None,
        'baseline_feature_set': baseline_feature_set,
        'baseline_score': None,
        'improvement_vs_baseline': None,
        'source_run_id': None,
        'candidate_runs': [],
        'reason': 'no recent ok walk-forward runs match the requested asset, interval and target',
    }


def _format_score(value: float | None) -> str:
    return 'n/a' if value is None else f'{float(value):.6g}'

def _decode_walk_forward_row(row: dict[str, Any]) -> None:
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

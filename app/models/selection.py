from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class GateConfig:
    enabled: bool = True
    min_auc: float = 0.52
    min_directional_hit_rate: float = 0.52
    max_brier_delta: float = 0.0
    min_top_conf_precision_delta: float = 0.01
    min_rmse_improvement: float = 0.0
    max_sharpe_decline: float = 0.0

    @classmethod
    def from_settings(cls, settings: Any) -> 'GateConfig':
        return cls(
            enabled=bool(getattr(settings, 'model_gate_enabled', True)),
            min_auc=float(getattr(settings, 'gate_min_auc', 0.52)),
            min_directional_hit_rate=float(getattr(settings, 'gate_min_directional_hit_rate', 0.52)),
            max_brier_delta=float(getattr(settings, 'gate_max_brier_delta', 0.0)),
            min_top_conf_precision_delta=float(getattr(settings, 'gate_min_top_conf_precision_delta', 0.01)),
            min_rmse_improvement=float(getattr(settings, 'gate_min_rmse_improvement', 0.0)),
            max_sharpe_decline=float(getattr(settings, 'gate_max_sharpe_decline', 0.0)),
        )


LOWER_IS_BETTER = {'brier_score', 'mae', 'rmse'}


def gate_model_candidate(
    target: str,
    candidate_summary: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
    config: GateConfig | None = None,
) -> dict[str, Any]:
    """Evaluate whether a candidate model is safe to promote.

    This function is intentionally pure: it does not read artifacts, update
    active_models, or make prediction-path decisions. It consumes the summary
    shape emitted by walk_forward_validate() and returns an auditable decision
    that later services can persist or apply.
    """
    cfg = config or GateConfig()
    if not cfg.enabled:
        return _decision(True, 'disabled', 'model gate disabled', [])
    if target.startswith('future_direction'):
        checks = _direction_checks(candidate_summary, baseline_metrics, cfg)
    elif target.startswith('future_return'):
        checks = _return_checks(candidate_summary, baseline_metrics, cfg)
    else:
        checks = [_check('target_supported', False, f'unsupported target {target}', None, None, 'higher_is_better')]
    passed = all(check['passed'] for check in checks if check['status'] == 'checked')
    reason = _selection_reason(passed, checks)
    return _decision(passed, 'promoted' if passed else 'rejected', reason, checks)


def _direction_checks(candidate_summary: Mapping[str, Any], baseline_metrics: Mapping[str, Any], cfg: GateConfig) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    candidate_brier = _candidate_mean(candidate_summary, 'brier_score')
    baseline_brier = _best_baseline_mean(baseline_metrics, 'brier_score', lower_is_better=True)
    checks.append(_threshold_check(
        'brier_score',
        candidate_brier,
        baseline_brier,
        candidate_brier is not None and baseline_brier is not None and candidate_brier <= baseline_brier + cfg.max_brier_delta,
        f'candidate brier_score <= best baseline + {cfg.max_brier_delta:g}',
        'lower_is_better',
    ))

    candidate_auc = _candidate_mean(candidate_summary, 'auc')
    baseline_auc = _best_baseline_mean(baseline_metrics, 'auc', lower_is_better=False)
    if candidate_auc is not None and baseline_auc is not None:
        threshold = max(cfg.min_auc, baseline_auc)
        checks.append(_threshold_check(
            'auc',
            candidate_auc,
            threshold,
            candidate_auc >= threshold,
            f'candidate auc >= max(min_auc={cfg.min_auc:g}, best baseline auc)',
            'higher_is_better',
        ))
    else:
        candidate_accuracy = _candidate_mean(candidate_summary, 'accuracy')
        baseline_accuracy = _best_baseline_mean(baseline_metrics, 'accuracy', lower_is_better=False)
        threshold = max(cfg.min_directional_hit_rate, baseline_accuracy) if baseline_accuracy is not None else cfg.min_directional_hit_rate
        checks.append(_threshold_check(
            'accuracy_auc_fallback',
            candidate_accuracy,
            threshold,
            candidate_accuracy is not None and candidate_accuracy >= threshold,
            f'auc unavailable; candidate accuracy >= max(min_directional_hit_rate={cfg.min_directional_hit_rate:g}, best baseline accuracy)',
            'higher_is_better',
        ))

    candidate_top_conf = _candidate_mean(candidate_summary, 'precision_top_conf_20pct')
    baseline_top_conf = _best_baseline_mean(baseline_metrics, 'precision_top_conf_20pct', lower_is_better=False)
    threshold = baseline_top_conf + cfg.min_top_conf_precision_delta if baseline_top_conf is not None else None
    checks.append(_threshold_check(
        'precision_top_conf_20pct',
        candidate_top_conf,
        threshold,
        candidate_top_conf is not None and threshold is not None and candidate_top_conf >= threshold,
        f'candidate top-confidence precision >= best baseline + {cfg.min_top_conf_precision_delta:g}',
        'higher_is_better',
    ))
    return checks


def _return_checks(candidate_summary: Mapping[str, Any], baseline_metrics: Mapping[str, Any], cfg: GateConfig) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    candidate_rmse = _candidate_mean(candidate_summary, 'rmse')
    baseline_rmse = _best_baseline_mean(baseline_metrics, 'rmse', lower_is_better=True)
    threshold = baseline_rmse - cfg.min_rmse_improvement if baseline_rmse is not None else None
    checks.append(_threshold_check(
        'rmse',
        candidate_rmse,
        threshold,
        candidate_rmse is not None and threshold is not None and candidate_rmse <= threshold,
        f'candidate rmse <= best baseline - {cfg.min_rmse_improvement:g}',
        'lower_is_better',
    ))

    candidate_hit_rate = _candidate_mean(candidate_summary, 'directional_hit_rate')
    baseline_hit_rate = _best_baseline_mean(baseline_metrics, 'directional_hit_rate', lower_is_better=False)
    threshold = max(cfg.min_directional_hit_rate, baseline_hit_rate) if baseline_hit_rate is not None else cfg.min_directional_hit_rate
    checks.append(_threshold_check(
        'directional_hit_rate',
        candidate_hit_rate,
        threshold,
        candidate_hit_rate is not None and candidate_hit_rate >= threshold,
        f'candidate directional_hit_rate >= max(min_directional_hit_rate={cfg.min_directional_hit_rate:g}, best baseline hit rate)',
        'higher_is_better',
    ))

    candidate_sharpe = _candidate_mean(candidate_summary, 'sharpe_proxy')
    baseline_sharpe = _best_baseline_mean(baseline_metrics, 'sharpe_proxy', lower_is_better=False)
    if candidate_sharpe is None or baseline_sharpe is None:
        checks.append(_skipped_check('sharpe_proxy', 'candidate or baseline sharpe_proxy unavailable'))
    else:
        threshold = baseline_sharpe - cfg.max_sharpe_decline
        checks.append(_threshold_check(
            'sharpe_proxy',
            candidate_sharpe,
            threshold,
            candidate_sharpe >= threshold,
            f'candidate sharpe_proxy >= best baseline - {cfg.max_sharpe_decline:g}',
            'higher_is_better',
        ))
    return checks


def _candidate_mean(candidate_summary: Mapping[str, Any], metric: str) -> float | None:
    value = candidate_summary.get(metric)
    if isinstance(value, Mapping):
        raw = value.get('mean')
        return float(raw) if raw is not None else None
    return None


def _best_baseline_mean(baseline_metrics: Mapping[str, Any], metric: str, *, lower_is_better: bool) -> float | None:
    summary = baseline_metrics.get('summary') if isinstance(baseline_metrics, Mapping) else None
    if not isinstance(summary, Mapping):
        return None
    values: list[float] = []
    for metrics in summary.values():
        if not isinstance(metrics, Mapping):
            continue
        metric_stats = metrics.get(metric)
        if not isinstance(metric_stats, Mapping):
            continue
        raw = metric_stats.get('mean')
        if raw is not None:
            values.append(float(raw))
    if not values:
        return None
    return min(values) if lower_is_better else max(values)


def _threshold_check(
    name: str,
    candidate_value: float | None,
    threshold_value: float | None,
    passed: bool,
    requirement: str,
    direction: str,
) -> dict[str, Any]:
    if candidate_value is None or threshold_value is None:
        return _check(name, False, f'missing metric for requirement: {requirement}', candidate_value, threshold_value, direction)
    return _check(name, passed, requirement, candidate_value, threshold_value, direction)


def _check(
    name: str,
    passed: bool,
    requirement: str,
    candidate_value: float | None,
    threshold_value: float | None,
    direction: str,
) -> dict[str, Any]:
    return {
        'name': name,
        'status': 'checked',
        'passed': bool(passed),
        'candidate_value': candidate_value,
        'threshold_value': threshold_value,
        'requirement': requirement,
        'direction': direction,
    }


def _skipped_check(name: str, reason: str) -> dict[str, Any]:
    return {
        'name': name,
        'status': 'skipped',
        'passed': True,
        'candidate_value': None,
        'threshold_value': None,
        'requirement': reason,
        'direction': 'not_applicable',
    }


def _decision(passed: bool, status: str, reason: str, checks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'passed': bool(passed),
        'selection_status': status,
        'selection_reason': reason,
        'checks': checks,
    }


def _selection_reason(passed: bool, checks: list[dict[str, Any]]) -> str:
    checked = [c for c in checks if c.get('status') == 'checked']
    failed = [c for c in checked if not c.get('passed')]
    if failed:
        details = ', '.join(_format_check(c) for c in failed)
        return f'rejected: {details}'
    details = ', '.join(_format_check(c) for c in checked)
    return f'promoted: {details}' if passed else 'rejected: no checks passed'


def _format_check(check: Mapping[str, Any]) -> str:
    name = check.get('name')
    candidate = check.get('candidate_value')
    threshold = check.get('threshold_value')
    if candidate is None or threshold is None:
        return f'{name} missing'
    op = '<=' if check.get('direction') == 'lower_is_better' else '>='
    return f'{name} {candidate:.6g} {op} {threshold:.6g}'

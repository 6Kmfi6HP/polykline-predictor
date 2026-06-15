from __future__ import annotations

from typing import Any, Mapping, Sequence


def select_gate_candidate_feature_set(
    recommendation: Mapping[str, Any],
    *,
    gate_decision: Mapping[str, Any] | None = None,
    require_gate_pass: bool = False,
    min_improvement: float = 0.0,
) -> dict[str, Any]:
    """Select a feature_set candidate from a read-only recommendation.

    The function is intentionally pure. It consumes the shape returned by
    recommend_feature_sets() plus an optional precomputed gate_model_candidate()
    decision, and never reads or writes project state.
    """
    candidate = _recommended_candidate(recommendation)
    result = _base_result(recommendation, candidate, gate_decision)

    checks = [
        _check('recommendation_status', recommendation.get('status') == 'ok', 'recommendation status must be ok'),
        _check('recommended_feature_set', bool(recommendation.get('recommended_feature_set')), 'recommended feature_set must exist'),
        _check('metric', bool(recommendation.get('metric')), 'recommended metric must exist'),
        _check('metric_score', _float_or_none(recommendation.get('score')) is not None, 'recommended metric score must exist'),
        _check('baseline_score', _float_or_none(recommendation.get('baseline_score')) is not None, 'baseline_score must exist'),
    ]

    improvement = _float_or_none(recommendation.get('improvement_vs_baseline'))
    checks.append(_check(
        'improvement_vs_baseline',
        improvement is not None and improvement > float(min_improvement),
        f'improvement_vs_baseline must be > {float(min_improvement):g}',
    ))
    if candidate is not None:
        checks.append(_check('candidate_metric_available', bool(candidate.get('metric_available')), 'candidate run metric must be available'))
    else:
        checks.append(_check('candidate_run', False, 'recommended candidate run must be present'))

    if gate_decision is not None:
        checks.append(_check('gate_decision', bool(gate_decision.get('passed')), 'gate decision must pass'))
    elif require_gate_pass:
        checks.append(_check('gate_decision', False, 'gate decision is required'))

    failed = [row for row in checks if not row['passed']]
    result['checks'] = checks
    if failed:
        result['status'] = 'rejected'
        result['selected_feature_set'] = None
        result['reason'] = 'rejected: ' + ', '.join(row['reason'] for row in failed)
        return result

    selected = str(recommendation['recommended_feature_set'])
    result['status'] = 'selected'
    result['selected_feature_set'] = selected
    result['reason'] = _selected_reason(recommendation, candidate, gate_decision)
    return result


def resolve_feature_set_candidates(
    recommendations: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    require_gate_pass: bool = False,
    min_improvement: float = 0.0,
) -> list[dict[str, Any]]:
    rows = [recommendations] if isinstance(recommendations, Mapping) else list(recommendations)
    return [
        select_gate_candidate_feature_set(
            row,
            require_gate_pass=require_gate_pass,
            min_improvement=min_improvement,
        )
        for row in rows
    ]


def _base_result(
    recommendation: Mapping[str, Any],
    candidate: Mapping[str, Any] | None,
    gate_decision: Mapping[str, Any] | None,
) -> dict[str, Any]:
    source_type = candidate.get('source_type') if candidate else None
    return {
        'status': 'rejected',
        'asset': recommendation.get('asset'),
        'interval': recommendation.get('interval'),
        'target': recommendation.get('target'),
        'selected_feature_set': None,
        'recommended_feature_set': recommendation.get('recommended_feature_set'),
        'metric': recommendation.get('metric'),
        'metric_direction': recommendation.get('metric_direction'),
        'score': recommendation.get('score'),
        'baseline_feature_set': recommendation.get('baseline_feature_set'),
        'baseline_score': recommendation.get('baseline_score'),
        'improvement_vs_baseline': recommendation.get('improvement_vs_baseline'),
        'source_run_id': recommendation.get('source_run_id'),
        'source_type': source_type,
        'source_preference': 'preferred_ablation' if source_type == 'ablation' else 'fallback_walk_forward',
        'gate_status': gate_decision.get('selection_status') if gate_decision else 'not_evaluated',
        'gate_passed': gate_decision.get('passed') if gate_decision else None,
        'gate_decision': gate_decision,
        'recommendation': recommendation,
        'reason': '',
        'checks': [],
    }


def _recommended_candidate(recommendation: Mapping[str, Any]) -> Mapping[str, Any] | None:
    candidates = recommendation.get('candidate_runs') or []
    recommended = recommendation.get('recommended_feature_set')
    source_run_id = recommendation.get('source_run_id')
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        if source_run_id is not None and candidate.get('run_id') == source_run_id:
            return candidate
        if candidate.get('feature_set') == recommended:
            return candidate
    return None


def _check(name: str, passed: bool, reason: str) -> dict[str, Any]:
    return {'name': name, 'passed': bool(passed), 'reason': reason}


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _selected_reason(
    recommendation: Mapping[str, Any],
    candidate: Mapping[str, Any] | None,
    gate_decision: Mapping[str, Any] | None,
) -> str:
    feature_set = recommendation.get('recommended_feature_set')
    metric = recommendation.get('metric')
    improvement = _float_or_none(recommendation.get('improvement_vs_baseline'))
    source = candidate.get('source_type') if candidate else 'unknown'
    gate = ''
    if gate_decision is not None:
        gate = f"; gate={gate_decision.get('selection_status')}"
    return f'selected {feature_set} from {source} recommendation; {metric} improvement={improvement:.6g}{gate}'

import pytest

from app.training.feature_set_candidates import (
    resolve_feature_set_candidates,
    select_gate_candidate_feature_set,
)


def _recommendation(
    *,
    target='future_direction_1',
    feature_set='all',
    metric='auc',
    direction='higher_is_better',
    score=0.61,
    baseline_score=0.52,
    improvement=0.09,
    status='ok',
    source_type='ablation',
):
    return {
        'status': status,
        'asset': 'BTC',
        'interval': '5m',
        'target': target,
        'recommended_feature_set': feature_set,
        'metric': metric,
        'metric_direction': direction,
        'score': score,
        'baseline_feature_set': 'kline_ta',
        'baseline_score': baseline_score,
        'improvement_vs_baseline': improvement,
        'source_run_id': 2,
        'candidate_runs': [
            {
                'run_id': 1,
                'feature_set': 'kline_ta',
                'source_type': source_type,
                'metric': metric,
                'metric_direction': direction,
                'score': baseline_score,
                'metric_available': baseline_score is not None,
            },
            {
                'run_id': 2,
                'feature_set': feature_set,
                'source_type': source_type,
                'metric': metric,
                'metric_direction': direction,
                'score': score,
                'metric_available': score is not None,
            },
        ],
        'reason': 'test recommendation',
    }


def test_selects_direction_feature_set_when_baseline_and_positive_gain_exist():
    result = select_gate_candidate_feature_set(_recommendation())

    assert result['status'] == 'selected'
    assert result['selected_feature_set'] == 'all'
    assert result['metric_direction'] == 'higher_is_better'
    assert result['source_type'] == 'ablation'
    assert result['improvement_vs_baseline'] == pytest.approx(0.09)


def test_rejects_when_baseline_score_is_missing():
    result = select_gate_candidate_feature_set(_recommendation(baseline_score=None, improvement=None))

    assert result['status'] == 'rejected'
    assert result['selected_feature_set'] is None
    assert 'baseline_score must exist' in result['reason']


def test_rejects_when_improvement_is_not_positive():
    result = select_gate_candidate_feature_set(_recommendation(score=0.51, baseline_score=0.52, improvement=-0.01))

    assert result['status'] == 'rejected'
    assert 'improvement_vs_baseline must be > 0' in result['reason']


def test_rejects_when_metric_is_missing():
    result = select_gate_candidate_feature_set(_recommendation(score=None, status='no_recommendation'))

    assert result['status'] == 'rejected'
    assert result['selected_feature_set'] is None
    assert 'recommended metric score must exist' in result['reason']
    assert 'candidate run metric must be available' in result['reason']


def test_selects_return_feature_set_using_lower_is_better_gain():
    result = select_gate_candidate_feature_set(_recommendation(
        target='future_return_1',
        metric='rmse',
        direction='lower_is_better',
        score=0.08,
        baseline_score=0.10,
        improvement=0.02,
    ))

    assert result['status'] == 'selected'
    assert result['selected_feature_set'] == 'all'
    assert result['metric'] == 'rmse'
    assert result['metric_direction'] == 'lower_is_better'


def test_can_require_existing_gate_decision_to_pass():
    rejected = select_gate_candidate_feature_set(
        _recommendation(),
        require_gate_pass=True,
    )
    selected = select_gate_candidate_feature_set(
        _recommendation(),
        gate_decision={'passed': True, 'selection_status': 'promoted'},
        require_gate_pass=True,
    )

    assert rejected['status'] == 'rejected'
    assert 'gate decision is required' in rejected['reason']
    assert selected['status'] == 'selected'
    assert selected['gate_status'] == 'promoted'


def test_resolves_multiple_candidates_without_side_effects():
    results = resolve_feature_set_candidates([_recommendation(), _recommendation(improvement=0.0)])

    assert [row['status'] for row in results] == ['selected', 'rejected']

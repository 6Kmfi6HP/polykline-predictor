from app.models.selection import GateConfig, gate_model_candidate


def _stat(mean):
    return {'mean': mean, 'std': 0.0, 'min': mean, 'max': mean}


def test_direction_gate_promotes_candidate_that_beats_baselines():
    decision = gate_model_candidate(
        'future_direction_1',
        {
            'brier_score': _stat(0.23),
            'auc': _stat(0.56),
            'precision_top_conf_20pct': _stat(0.63),
        },
        {
            'summary': {
                'constant_0_5_prob': {
                    'brier_score': _stat(0.25),
                    'auc': _stat(0.5),
                    'precision_top_conf_20pct': _stat(0.55),
                },
                'majority_class': {
                    'brier_score': _stat(0.34),
                    'auc': _stat(0.5),
                    'precision_top_conf_20pct': _stat(0.57),
                },
            }
        },
    )

    assert decision['passed'] is True
    assert decision['selection_status'] == 'promoted'
    assert {c['name'] for c in decision['checks']} == {'brier_score', 'auc', 'precision_top_conf_20pct'}


def test_direction_gate_rejects_worse_brier_even_with_good_auc():
    decision = gate_model_candidate(
        'future_direction_1',
        {
            'brier_score': _stat(0.27),
            'auc': _stat(0.60),
            'precision_top_conf_20pct': _stat(0.70),
        },
        {
            'summary': {
                'constant_0_5_prob': {
                    'brier_score': _stat(0.25),
                    'auc': _stat(0.5),
                    'precision_top_conf_20pct': _stat(0.50),
                }
            }
        },
    )

    assert decision['passed'] is False
    assert decision['selection_status'] == 'rejected'
    assert 'brier_score' in decision['selection_reason']


def test_direction_gate_uses_accuracy_when_auc_unavailable():
    decision = gate_model_candidate(
        'future_direction_3',
        {
            'brier_score': _stat(0.22),
            'auc': None,
            'accuracy': _stat(0.58),
            'precision_top_conf_20pct': _stat(0.61),
        },
        {
            'summary': {
                'constant_0_5_prob': {
                    'brier_score': _stat(0.25),
                    'accuracy': _stat(0.52),
                    'precision_top_conf_20pct': _stat(0.55),
                }
            }
        },
    )

    assert decision['passed'] is True
    assert any(c['name'] == 'accuracy_auc_fallback' and c['passed'] for c in decision['checks'])


def test_return_gate_promotes_candidate_that_beats_baselines():
    decision = gate_model_candidate(
        'future_return_1',
        {
            'rmse': _stat(0.0010),
            'directional_hit_rate': _stat(0.56),
            'sharpe_proxy': _stat(1.2),
        },
        {
            'summary': {
                'zero_return': {
                    'rmse': _stat(0.0014),
                    'directional_hit_rate': _stat(0.50),
                    'sharpe_proxy': _stat(0.1),
                },
                'last_return': {
                    'rmse': _stat(0.0013),
                    'directional_hit_rate': _stat(0.51),
                    'sharpe_proxy': _stat(0.8),
                },
            }
        },
    )

    assert decision['passed'] is True
    assert decision['selection_status'] == 'promoted'


def test_return_gate_rejects_worse_rmse():
    decision = gate_model_candidate(
        'future_return_5',
        {
            'rmse': _stat(0.0016),
            'directional_hit_rate': _stat(0.60),
            'sharpe_proxy': _stat(1.0),
        },
        {
            'summary': {
                'zero_return': {
                    'rmse': _stat(0.0014),
                    'directional_hit_rate': _stat(0.50),
                    'sharpe_proxy': _stat(0.0),
                }
            }
        },
    )

    assert decision['passed'] is False
    assert 'rmse' in decision['selection_reason']


def test_gate_can_be_disabled_for_manual_experiments():
    decision = gate_model_candidate('future_direction_1', {}, {}, GateConfig(enabled=False))

    assert decision == {
        'passed': True,
        'selection_status': 'disabled',
        'selection_reason': 'model gate disabled',
        'checks': [],
    }

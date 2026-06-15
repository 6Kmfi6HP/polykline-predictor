from app.training import walk_forward as wf


def _summary(metric, mean):
    return {metric: {'mean': mean, 'std': 0.0, 'min': mean, 'max': mean}}


def test_walk_forward_feature_set_ablation_compares_against_baseline(monkeypatch):
    calls = []

    def fake_validate(asset, interval, target, **kwargs):
        feature_set = kwargs['feature_set']
        calls.append(feature_set)
        values = {
            'kline_ta': {'accuracy': 0.52, 'brier_score': 0.25},
            'all': {'accuracy': 0.56, 'brier_score': 0.22},
            'kline_futures': {'accuracy': 0.50, 'brier_score': 0.27},
        }[feature_set]
        return {
            'fold_count': 2,
            'summary': {
                'accuracy': {'mean': values['accuracy'], 'std': 0.0, 'min': values['accuracy'], 'max': values['accuracy']},
                'brier_score': {'mean': values['brier_score'], 'std': 0.0, 'min': values['brier_score'], 'max': values['brier_score']},
            },
            'baseline_metrics': {},
            'candidate_vs_baseline': {},
        }

    monkeypatch.setattr(wf, 'walk_forward_validate', fake_validate)

    result = wf.walk_forward_feature_set_ablation(
        'btc',
        '5m',
        'future_direction_1',
        feature_sets=['all', 'kline_futures'],
        baseline_feature_set='kline_ta',
        train_size=10,
        test_size=5,
        step_size=5,
        gap_bars=1,
        persist=True,
    )

    assert result['asset'] == 'BTC'
    assert result['feature_sets'] == ['kline_ta', 'all', 'kline_futures']
    assert calls == ['kline_ta', 'all', 'kline_futures']
    all_accuracy = result['comparison']['feature_sets']['all']['metrics']['accuracy']
    assert all_accuracy['delta_vs_baseline_feature_set'] == 0.040000000000000036
    assert all_accuracy['candidate_improved'] is True
    all_brier = result['comparison']['feature_sets']['all']['metrics']['brier_score']
    assert round(all_brier['delta_vs_baseline_feature_set'], 6) == 0.03
    assert all_brier['candidate_improved'] is True
    futures_accuracy = result['comparison']['feature_sets']['kline_futures']['metrics']['accuracy']
    assert futures_accuracy['candidate_improved'] is False
    assert result['best_by_metric']['accuracy']['feature_set'] == 'all'
    assert result['best_by_metric']['brier_score']['feature_set'] == 'all'


def test_walk_forward_feature_set_ablation_keeps_errors_isolated(monkeypatch):
    def fake_validate(asset, interval, target, **kwargs):
        if kwargs['feature_set'] == 'all':
            raise ValueError('boom')
        return {'fold_count': 2, 'summary': _summary('accuracy', 0.52)}

    monkeypatch.setattr(wf, 'walk_forward_validate', fake_validate)

    result = wf.walk_forward_feature_set_ablation(
        'BTC',
        '5m',
        'future_direction_1',
        feature_sets=['kline_ta', 'all'],
        baseline_feature_set='kline_ta',
    )

    assert result['runs'][0]['status'] == 'ok'
    assert result['runs'][1]['status'] == 'error'
    assert 'ValueError: boom' in result['runs'][1]['error']
    assert result['comparison']['feature_sets']['all']['status'] == 'error'


def test_walk_forward_feature_set_ablation_reports_missing_baseline(monkeypatch):
    monkeypatch.setattr(wf, 'walk_forward_validate', lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('no rows')))

    result = wf.walk_forward_feature_set_ablation(
        'BTC',
        '5m',
        'future_direction_1',
        feature_sets=['all'],
        baseline_feature_set='kline_ta',
    )

    assert result['comparison']['status'] == 'error'
    assert 'baseline feature_set kline_ta' in result['comparison']['error']

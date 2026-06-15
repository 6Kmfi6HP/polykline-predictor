import pandas as pd
from app.features.kline_features import build_kline_features
from app.features.label_builder import build_labels
from app.features import build_feature_bar as feature_builder


def sample(n=40):
    base=1700000000000; rows=[]
    for i in range(n): rows.append({'asset':'BTC','interval':'5m','open_time':base+i*300000,'close_time':base+i*300000+299999,'open':100+i,'high':101+i,'low':99+i,'close':100+i+0.1,'volume':1000+i})
    return pd.DataFrame(rows)

def test_features_no_future():
    f=build_kline_features(sample()); assert 'ret_1' in f.columns; assert 'future_return_1' not in f.columns; assert len(f)==40

def test_labels():
    l=build_labels(sample()); assert 'future_return_1' in l.columns; assert 'future_direction_5' in l.columns; assert l['future_direction_1'].iloc[0] == 1


def test_pm_slots_do_not_use_future_observations(monkeypatch):
    base = 1700000000000
    close_s = (base + 300000) // 1000
    f = pd.DataFrame([{'asset': 'BTC', 'interval': '5m', 'bar_open_time': base}])

    def fake_fetch_all(sql, params=()):
        if 'polymarket_slots' in sql:
            return [{
                'asset': 'BTC',
                'horizon_minutes': 5,
                'slot_ts': close_s + 300,
                'created_at': close_s + 60,
                'up_price': 0.91,
                'down_price': 0.09,
                'liquidity': 100.0,
                'volume': 10.0,
            }]
        return []

    monkeypatch.setattr(feature_builder, 'fetch_all', fake_fetch_all)

    out = feature_builder._pm(f, 'BTC', '5m')

    assert pd.isna(out['pm_up_prob'].iloc[0])
    assert pd.isna(out['slot_age_seconds'].iloc[0])


def test_pm_slots_use_latest_past_observation(monkeypatch):
    base = 1700000000000
    close_s = (base + 300000) // 1000
    f = pd.DataFrame([{'asset': 'BTC', 'interval': '5m', 'bar_open_time': base}])

    def fake_fetch_all(sql, params=()):
        if 'polymarket_slots' in sql:
            return [{
                'asset': 'BTC',
                'horizon_minutes': 5,
                'slot_ts': close_s + 300,
                'created_at': close_s - 30,
                'up_price': 0.61,
                'down_price': 0.39,
                'liquidity': 100.0,
                'volume': 10.0,
            }]
        return []

    monkeypatch.setattr(feature_builder, 'fetch_all', fake_fetch_all)

    out = feature_builder._pm(f, 'BTC', '5m')

    assert out['pm_up_prob'].iloc[0] == 0.61
    assert round(out['pm_prob_edge'].iloc[0], 6) == 0.11
    assert out['slot_age_seconds'].iloc[0] == 30
    assert out['minutes_to_slot_close'].iloc[0] == 5


def test_pm_orderbook_uses_backward_snapshot_only(monkeypatch):
    base = 1700000000000
    close_s = (base + 300000) // 1000
    f = pd.DataFrame([{'asset': 'BTC', 'interval': '5m', 'bar_open_time': base}])

    def fake_fetch_all(sql, params=()):
        if 'polymarket_orderbook_snapshots' in sql:
            return [
                {'asset': 'BTC', 'horizon_minutes': 5, 'slot_ts': close_s + 300, 'token_id': 'up', 'ts': close_s - 10, 'midpoint': 0.52, 'spread': 0.02, 'bid_depth_1': 1.0, 'ask_depth_1': 2.0, 'bid_depth_5': 3.0, 'ask_depth_5': 4.0, 'imbalance': 0.1},
                {'asset': 'BTC', 'horizon_minutes': 5, 'slot_ts': close_s + 300, 'token_id': 'up', 'ts': close_s + 10, 'midpoint': 0.99, 'spread': 0.99, 'bid_depth_1': 9.0, 'ask_depth_1': 9.0, 'bid_depth_5': 9.0, 'ask_depth_5': 9.0, 'imbalance': 0.9},
            ]
        return []

    monkeypatch.setattr(feature_builder, 'fetch_all', fake_fetch_all)

    out = feature_builder._pm(f, 'BTC', '5m')
    assert out['pm_midpoint'].iloc[0] == 0.52
    assert out['pm_spread'].iloc[0] == 0.02
    assert out['pm_depth_imbalance'].iloc[0] == 0.1

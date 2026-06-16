from __future__ import annotations

import pandas as pd
from app.features.clob_aggregate_features import CLOB_AGG_FEATURE_COLUMNS
from app.storage.db import fetch_all

KLINE_BASIC = ['ret_1','ret_3','ret_5','ret_10','high_low_range','close_position_in_range','volume_zscore']
KLINE_TA = KLINE_BASIC + ['volatility_5','volatility_20','rsi_14','macd_hist','ema_fast_minus_slow','bollinger_position']
PM_PROB = ['pm_up_prob','pm_down_prob','pm_prob_edge','pm_prob_change_30s','pm_prob_change_60s','pm_liquidity','pm_volume','slot_age_seconds','minutes_to_slot_close']
PM_ORDERBOOK = PM_PROB + ['pm_spread','pm_midpoint','pm_depth_bid_1','pm_depth_ask_1','pm_depth_bid_5','pm_depth_ask_5','pm_depth_imbalance']
FUTURES = ['futures_open_interest','futures_oi_change','top_long_short_ratio','funding_rate']
PM_CLOB_AGG = list(CLOB_AGG_FEATURE_COLUMNS)
TIME = ['hour_of_day','day_of_week','is_weekend','is_asia_session','is_eu_session','is_us_session']
FEATURE_SETS = {'kline_basic': KLINE_BASIC+TIME, 'kline_ta': KLINE_TA+TIME, 'kline_pm_prob': KLINE_TA+PM_PROB+TIME, 'kline_pm_orderbook': KLINE_TA+PM_ORDERBOOK+TIME, 'kline_pm_clob_agg': KLINE_TA+PM_CLOB_AGG+TIME, 'kline_futures': KLINE_TA+FUTURES+TIME, 'all': KLINE_TA+PM_ORDERBOOK+FUTURES+TIME}


def load_dataset(asset: str, interval: str, target: str, feature_set: str = 'all'):
    if feature_set not in FEATURE_SETS: raise ValueError(f'unknown feature_set {feature_set}')
    rows = fetch_all('''SELECT f.*, l.future_return_1, l.future_return_3, l.future_return_5, l.future_direction_1, l.future_direction_3, l.future_direction_5 FROM feature_bars f JOIN labels l USING(asset, interval, bar_open_time) WHERE f.asset=? AND f.interval=? ORDER BY f.bar_open_time''', (asset.upper(), interval))
    df = pd.DataFrame(rows)
    columns = [c for c in FEATURE_SETS[feature_set] if c in df.columns] if not df.empty else FEATURE_SETS[feature_set]
    if df.empty: return pd.DataFrame(), pd.Series(dtype=float), columns, pd.DataFrame()
    clean = df[columns + [target, 'bar_open_time']].copy()
    for c in columns + [target]: clean[c] = pd.to_numeric(clean[c], errors='coerce')
    clean = clean.dropna(subset=[target]); clean[columns] = clean[columns].ffill().fillna(0.0)
    return clean[columns], clean[target], columns, clean[['bar_open_time']]


def time_ordered_split(X, y, train_ratio=0.70, val_ratio=0.15):
    n = len(X); tr = int(n*train_ratio); va = int(n*(train_ratio+val_ratio))
    return X.iloc[:tr], y.iloc[:tr], X.iloc[tr:va], y.iloc[tr:va], X.iloc[va:], y.iloc[va:]

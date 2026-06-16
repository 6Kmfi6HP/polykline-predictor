from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from app.config import INTERVAL_MS
from app.features.clob_aggregate_features import CLOB_AGG_FEATURE_COLUMNS, load_clob_aggregate_features
from app.features.kline_features import build_kline_features
from app.features.label_builder import build_labels
from app.storage.db import fetch_all, upsert_many

BASE_FEATURE_COLUMNS = ['ret_1','ret_3','ret_5','ret_10','high_low_range','close_position_in_range','volume_zscore','volatility_5','volatility_20','rsi_14','macd_hist','ema_fast_minus_slow','bollinger_position','pm_up_prob','pm_down_prob','pm_prob_edge','pm_prob_change_30s','pm_prob_change_60s','pm_spread','pm_midpoint','pm_depth_bid_1','pm_depth_ask_1','pm_depth_bid_5','pm_depth_ask_5','pm_depth_imbalance','pm_liquidity','pm_volume','slot_age_seconds','futures_open_interest','futures_oi_change','top_long_short_ratio','funding_rate','hour_of_day','day_of_week','is_weekend','is_asia_session','is_eu_session','is_us_session','minutes_to_slot_close']
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + list(CLOB_AGG_FEATURE_COLUMNS)


def build_and_store(asset: str, interval: str = '5m') -> dict[str, int]:
    asset = asset.upper(); klines = pd.DataFrame(fetch_all("SELECT * FROM crypto_klines WHERE exchange='binance_spot' AND asset=? AND interval=? ORDER BY open_time", (asset, interval)))
    if klines.empty: return {'feature_bars': 0, 'labels': 0}
    f = build_kline_features(klines); f = _pm(f, asset, interval); f = _clob_aggregates(f, asset, interval); f = _futures(f, asset, interval); f = _time(f)
    f = _clean(f); feature_rows = f[['asset','interval','bar_open_time'] + FEATURE_COLUMNS].to_dict(orient='records')
    n_features = upsert_many('feature_bars', feature_rows, ['asset','interval','bar_open_time'])
    lab = _clean(build_labels(klines)); label_cols = ['asset','interval','bar_open_time','future_return_1','future_return_3','future_return_5','future_direction_1','future_direction_3','future_direction_5','future_high_3','future_low_3','future_range_3']
    n_labels = upsert_many('labels', lab[label_cols].to_dict(orient='records'), ['asset','interval','bar_open_time'])
    return {'feature_bars': n_features, 'labels': n_labels}


def _pm(f: pd.DataFrame, asset: str, interval: str) -> pd.DataFrame:
    out = f.copy(); interval_ms = INTERVAL_MS.get(interval, 300_000)
    for c in ['pm_up_prob','pm_down_prob','pm_prob_edge','pm_prob_change_30s','pm_prob_change_60s','pm_spread','pm_midpoint','pm_depth_bid_1','pm_depth_ask_1','pm_depth_bid_5','pm_depth_ask_5','pm_depth_imbalance','pm_liquidity','pm_volume','slot_age_seconds','minutes_to_slot_close']:
        out[c] = np.nan
    horizon_minutes = int(interval_ms / 60_000)
    slots = pd.DataFrame(fetch_all('SELECT * FROM polymarket_slots WHERE asset=? AND horizon_minutes=? ORDER BY slot_ts', (asset, horizon_minutes)))
    if not slots.empty:
        slots['slot_ts'] = pd.to_numeric(slots['slot_ts'], errors='coerce')
        observed_ts = pd.to_numeric(slots['created_at'], errors='coerce') if 'created_at' in slots else pd.Series(np.nan, index=slots.index)
        slots['observed_ts'] = observed_ts.fillna(slots['slot_ts'])
        slots = slots.dropna(subset=['slot_ts', 'observed_ts'])
        slots['observed_ms'] = slots['observed_ts'].astype('int64') * 1000
        left = pd.DataFrame({'bar_open_time': out['bar_open_time'], 'bar_close': out['bar_open_time'] + interval_ms}).sort_values('bar_close')
        m = pd.merge_asof(left, slots.sort_values('observed_ms'), left_on='bar_close', right_on='observed_ms', direction='backward', tolerance=interval_ms).set_index('bar_open_time')
        valid = m.get('slot_ts').notna() & (m.get('slot_ts') >= (m.get('bar_close') / 1000))
        out = out.set_index('bar_open_time')
        out['pm_up_prob'] = m.get('up_price').where(valid); out['pm_down_prob'] = m.get('down_price').where(valid); out['pm_prob_edge'] = out['pm_up_prob'] - 0.5
        out['pm_liquidity'] = m.get('liquidity').where(valid); out['pm_volume'] = m.get('volume').where(valid); out['slot_age_seconds'] = ((m.get('bar_close') / 1000) - m.get('observed_ts')).where(valid); out['minutes_to_slot_close'] = ((m.get('slot_ts') - (m.get('bar_close') / 1000)) / 60).where(valid)
        out = out.reset_index(); out['pm_prob_change_30s'] = out['pm_up_prob'].diff(); out['pm_prob_change_60s'] = out['pm_up_prob'].diff()
    books = pd.DataFrame(fetch_all('SELECT * FROM polymarket_orderbook_snapshots WHERE asset=? AND COALESCE(horizon_minutes, ?) = ? ORDER BY ts', (asset, horizon_minutes, horizon_minutes)))
    if not books.empty:
        rename = {'spread':'pm_spread','midpoint':'pm_midpoint','bid_depth_1':'pm_depth_bid_1','ask_depth_1':'pm_depth_ask_1','bid_depth_5':'pm_depth_bid_5','ask_depth_5':'pm_depth_ask_5','imbalance':'pm_depth_imbalance'}
        books['source_ms'] = pd.to_numeric(books['ts'], errors='coerce') * 1000
        books = books.dropna(subset=['source_ms'])
        books['source_ms'] = books['source_ms'].astype('int64')
        left = pd.DataFrame({'bar_open_time': out['bar_open_time'], 'bar_close': out['bar_open_time'] + interval_ms}).sort_values('bar_close')
        m = pd.merge_asof(left, books.sort_values('source_ms'), left_on='bar_close', right_on='source_ms', direction='backward', tolerance=interval_ms).set_index('bar_open_time')
        valid = m.get('source_ms').notna()
        if 'slot_ts' in m:
            valid = valid & (m.get('slot_ts').isna() | (m.get('slot_ts') >= (m.get('bar_close') / 1000)))
        out = out.set_index('bar_open_time')
        for raw, c in rename.items():
            out[c] = m.get(raw).where(valid).combine_first(out[c])
        out = out.reset_index()
    return out


def _clob_aggregates(f: pd.DataFrame, asset: str, interval: str) -> pd.DataFrame:
    out = f.copy()
    rows = load_clob_aggregate_features(asset, interval)
    if not rows.empty:
        out = out.merge(rows[['bar_open_time', *CLOB_AGG_FEATURE_COLUMNS]], how='left', on='bar_open_time')
    for column in CLOB_AGG_FEATURE_COLUMNS:
        if column not in out:
            out[column] = np.nan
    return out


def _futures(f: pd.DataFrame, asset: str, interval: str) -> pd.DataFrame:
    out = f.copy()
    for c in ['futures_open_interest','futures_oi_change','top_long_short_ratio','funding_rate']: out[c] = np.nan
    rows = pd.DataFrame(fetch_all('SELECT * FROM futures_sentiment WHERE asset=? AND interval=? ORDER BY ts', (asset, interval)))
    if rows.empty: return out
    rows['ts_ms'] = rows['ts'].astype('int64') * 1000
    m = pd.merge_asof(out[['bar_open_time']].sort_values('bar_open_time'), rows.sort_values('ts_ms'), left_on='bar_open_time', right_on='ts_ms', direction='backward').set_index('bar_open_time')
    out = out.set_index('bar_open_time'); out['futures_open_interest'] = m.get('open_interest'); out['futures_oi_change'] = m.get('open_interest_change'); out['top_long_short_ratio'] = m.get('long_short_account_ratio'); out['funding_rate'] = m.get('funding_rate')
    return out.reset_index()


def _time(f: pd.DataFrame) -> pd.DataFrame:
    out = f.copy(); dt = pd.to_datetime(out['bar_open_time'], unit='ms', utc=True)
    out['hour_of_day'] = dt.dt.hour; out['day_of_week'] = dt.dt.dayofweek; out['is_weekend'] = out['day_of_week'].isin([5,6]).astype(float); out['is_asia_session'] = out['hour_of_day'].between(0,7).astype(float); out['is_eu_session'] = out['hour_of_day'].between(7,15).astype(float); out['is_us_session'] = out['hour_of_day'].between(13,21).astype(float)
    return out


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace({pd.NA: None}).replace([np.inf, -np.inf], np.nan).where(pd.notnull(df), None)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--asset', required=True); p.add_argument('--interval', default='5m')
    a = p.parse_args(); print(build_and_store(a.asset, a.interval))

if __name__ == '__main__': main()

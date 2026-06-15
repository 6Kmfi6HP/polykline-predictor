from __future__ import annotations

import numpy as np
import pandas as pd


def build_kline_features(klines: pd.DataFrame) -> pd.DataFrame:
    if klines.empty: return pd.DataFrame()
    df = klines.sort_values('open_time').copy()
    close = df['close'].astype(float); high = df['high'].astype(float); low = df['low'].astype(float); volume = df['volume'].astype(float)
    out = pd.DataFrame({'asset': df['asset'].values, 'interval': df['interval'].values, 'bar_open_time': df['open_time'].astype('int64').values})
    out['ret_1'] = close.pct_change(1); out['ret_3'] = close.pct_change(3); out['ret_5'] = close.pct_change(5); out['ret_10'] = close.pct_change(10)
    out['high_low_range'] = high / low - 1
    out['close_position_in_range'] = (close - low) / (high - low).replace(0, np.nan)
    out['volume_zscore'] = (volume - volume.rolling(20, min_periods=5).mean()) / volume.rolling(20, min_periods=5).std()
    out['volatility_5'] = out['ret_1'].rolling(5, min_periods=3).std(); out['volatility_20'] = out['ret_1'].rolling(20, min_periods=5).std()
    out['rsi_14'] = rsi(close, 14)
    ema_fast = close.ewm(span=12, adjust=False).mean(); ema_slow = close.ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow; signal = macd.ewm(span=9, adjust=False).mean()
    out['macd_hist'] = macd - signal; out['ema_fast_minus_slow'] = ema_fast / ema_slow - 1
    mean = close.rolling(20, min_periods=5).mean(); std = close.rolling(20, min_periods=5).std()
    out['bollinger_position'] = (close - mean) / (2 * std).replace(0, np.nan)
    return out


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff(); gain = delta.clip(lower=0); loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/window, min_periods=window, adjust=False).mean(); avg_loss = loss.ewm(alpha=1/window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

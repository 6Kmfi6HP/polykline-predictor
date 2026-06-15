from __future__ import annotations

import pandas as pd


def build_labels(klines: pd.DataFrame, horizons: tuple[int, ...] = (1, 3, 5)) -> pd.DataFrame:
    if klines.empty: return pd.DataFrame()
    df = klines.sort_values('open_time').copy(); close = df['close'].astype(float); high = df['high'].astype(float); low = df['low'].astype(float)
    labels = pd.DataFrame({'asset': df['asset'].values, 'interval': df['interval'].values, 'bar_open_time': df['open_time'].astype('int64').values})
    for h in horizons:
        fc = close.shift(-h); labels[f'future_return_{h}'] = fc / close - 1
        direction = (fc > close).where(fc.notna())
        labels[f'future_direction_{h}'] = direction.astype('Int64')
    labels['future_high_3'] = pd.concat([high.shift(-i) for i in range(1, 4)], axis=1).max(axis=1)
    labels['future_low_3'] = pd.concat([low.shift(-i) for i in range(1, 4)], axis=1).min(axis=1)
    labels['future_range_3'] = labels['future_high_3'] / labels['future_low_3'] - 1
    return labels

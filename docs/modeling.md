# Modeling Notes

## Targets

For each asset and interval, the system builds labels for future horizons of 1, 3, and 5 bars:

- `future_return_h`: future close-to-close return.
- `future_direction_h`: binary direction label.
- `future_range_3`: short future high/low range label.

## Feature families

- Basic K-line features: OHLCV-derived returns and volatility.
- Technical features: rolling indicators derived from past bars.
- Polymarket probability features: implied prices/probabilities from relevant markets.
- Polymarket order-book features: midpoint, spread, depth, imbalance.
- Futures sentiment: funding, open interest, long/short metrics.
- Time/session features.

## Validation philosophy

Financial time series should not be randomly shuffled. Use ordered splits or walk-forward validation to reduce leakage and regime-overfitting risk.

The main research question is not whether the model can fit historical data, but whether Polymarket probability and CLOB features improve out-of-sample prediction quality compared with K-line-only baselines.

## Metrics

Direction models should track accuracy, AUC, Brier score, and precision at high-confidence buckets. Return models should track MAE, RMSE, directional hit rate, and a simple Sharpe proxy.

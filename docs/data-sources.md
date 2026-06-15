# Data Sources

PolyKlinePredictor currently uses public market-data endpoints.

## Binance Spot

Used for OHLCV K-line history. These bars are the base timeline for feature construction and label generation.

## Binance Futures

Used for sentiment and derivatives-market context, including funding, open interest, and long/short metrics when available.

## Polymarket Gamma

Used to discover relevant prediction markets, especially short-horizon crypto up/down markets.

## Polymarket CLOB

Used to collect order-book snapshots, midpoint, spread, depth, and imbalance features.

## Operational notes

- External APIs can rate limit, change response formats, or become unavailable.
- Store raw observations with timestamps so features can be rebuilt reproducibly.
- Keep live data collection separate from deterministic tests.

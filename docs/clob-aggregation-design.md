# CLOB aggregation feature design

日期：2026-06-16  
范围：F2 design only。本文只定义 Polymarket CLOB 聚合特征、source timestamp 和 no-leakage 规则；不修改生产 worker、数据库 schema 或训练路径。

## 1. Goal

Current production features use one latest CLOB snapshot per K-line bar. The next useful step is to test whether short-window CLOB microstructure signals add stable out-of-sample value beyond `kline_ta` and current point-in-time Polymarket features.

The design targets BTC / ETH / SOL / XRP short-horizon Up/Down markets with 5m and 15m intervals. It must remain research-first and read-only: no trading, no order placement, no private keys, no wallet functionality.

## 2. Source events

Expected event classes from REST and WebSocket spike:

- `book`: full order book snapshot with bids, asks, market id, token id / asset id, source timestamp, hash, tick size, last trade price.
- `price_change`: incremental order book change with asset id, side, price, size, best bid, best ask, hash, source timestamp.
- `best_bid_ask`: optional custom top-of-book event if enabled by subscription.
- `last_trade_price`: optional trade-price event. Treat this as advisory until trade side and size semantics are verified.

The initial implementation should accept a normalized event stream rather than SDK-specific objects.

Minimum normalized fields:

| Field | Required | Meaning |
|---|---:|---|
| `asset` | yes | BTC / ETH / SOL / XRP |
| `horizon_minutes` | yes | 5 or 15 |
| `slot_ts` | yes | market close / resolution slot timestamp, seconds |
| `token_id` | yes | canonical UP / YES token id |
| `event_type` | yes | `book`, `price_change`, `best_bid_ask`, `last_trade_price` |
| `source_ts_ms` | yes | upstream event timestamp in milliseconds |
| `received_at_ms` | yes | local arrival timestamp, diagnostics only |
| `book_hash` | recommended | upstream book hash when present |
| `best_bid`, `best_ask` | recommended | top-of-book prices after applying the event |
| `bid_depth_1`, `ask_depth_1` | recommended | level-1 size after applying the event |
| `bid_depth_5`, `ask_depth_5` | recommended | top-5 cumulative size after applying the event |
| `midpoint`, `spread`, `imbalance` | derived | computed from the reconstructed state |

## 3. Canonical market side

Use the UP / YES token as the canonical CLOB side, matching `app/collectors/polymarket_clob.py`. Do not mix UP and DOWN order books inside the same feature unless a later design explicitly models pair consistency.

Rationale:

- UP and DOWN order books are complementary but not identical.
- Mixing sides can double-count liquidity and make midpoint / spread ambiguous.
- Current feature names already imply one canonical `pm_midpoint`, `pm_spread`, and `pm_depth_imbalance`.

## 4. Feature cutoff and no-leakage rule

For a K-line row with `bar_open_time` and interval length `interval_ms`:

```text
bar_close_time = bar_open_time + interval_ms
feature_cutoff_ms = bar_close_time
```

A CLOB event is visible to that feature row only when:

```text
event.source_ts_ms <= feature_cutoff_ms
```

Additional constraints:

- `received_at_ms` must never determine feature visibility.
- If `source_ts_ms` is missing, the event must be excluded from training features.
- Events with `slot_ts * 1000 < feature_cutoff_ms` must be excluded because the market slot has already closed.
- If multiple events have the same `source_ts_ms`, preserve ingestion order for state reconstruction but never look past `feature_cutoff_ms`.
- Aggregation windows are right-closed and left-open: `(feature_cutoff_ms - window_ms, feature_cutoff_ms]`.
- Walk-forward evaluation remains ordered; no random split is allowed.

## 5. Aggregation windows

Define three windows for both 5m and 15m K-line intervals:

| Window | Duration | Purpose |
|---|---:|---|
| `5s` | 5,000 ms | very recent order book pressure |
| `15s` | 15,000 ms | short microstructure trend |
| `60s` | 60,000 ms | smoother pre-close liquidity context |

For each feature row, compute aggregations from normalized CLOB state samples whose `source_ts_ms` falls in the window and whose market slot is still active at cutoff.

## 6. Candidate feature set

Use prefix `pm_clob_agg_`. Candidate features:

| Feature | Windowed | Definition |
|---|---:|---|
| `pm_clob_agg_midpoint_change_{w}` | yes | last midpoint in window minus first midpoint in window |
| `pm_clob_agg_midpoint_return_{w}` | yes | midpoint change divided by first midpoint, null if first midpoint is zero/missing |
| `pm_clob_agg_spread_mean_{w}` | yes | mean spread over samples in window |
| `pm_clob_agg_spread_max_{w}` | yes | max spread over samples in window |
| `pm_clob_agg_spread_last_{w}` | yes | latest spread at or before cutoff within window |
| `pm_clob_agg_imbalance_mean_{w}` | yes | mean top-5 depth imbalance over samples |
| `pm_clob_agg_imbalance_last_{w}` | yes | latest imbalance in window |
| `pm_clob_agg_imbalance_slope_{w}` | yes | last imbalance minus first imbalance |
| `pm_clob_agg_quote_update_count_{w}` | yes | count of `book`, `price_change`, or `best_bid_ask` events |
| `pm_clob_agg_best_bid_volatility_{w}` | yes | standard deviation of best bid in window |
| `pm_clob_agg_best_ask_volatility_{w}` | yes | standard deviation of best ask in window |
| `pm_clob_agg_depth_5_sum_last_{w}` | yes | latest `bid_depth_5 + ask_depth_5` |
| `pm_clob_agg_sample_count_{w}` | yes | count of valid reconstructed book samples |
| `pm_clob_agg_source_lag_ms` | no | `feature_cutoff_ms - latest_source_ts_ms` for latest visible CLOB sample |
| `pm_clob_agg_book_hash_changed_{w}` | yes | count of distinct book hash changes, if hash exists |

Optional later features after trade semantics are verified:

- `pm_clob_agg_last_trade_count_{w}`。
- `pm_clob_agg_last_trade_price_change_{w}`。
- `pm_clob_agg_trade_direction_imbalance_{w}`。

Do not implement trade-direction features until event side and size mapping are validated with recorded samples.

## 7. Null and sparse-data handling

- If a window has no valid samples, all windowed features for that window are null.
- If only one sample exists, change / return / slope should be `0.0`, volatility should be `0.0`, and sample count should be `1`.
- If best bid or best ask is missing, midpoint and spread are null unless a trusted REST fallback supplied them with a valid source timestamp.
- If depth is missing, depth-derived features are null, not zero.
- Downstream feature-set ablation should compare `kline_ta` vs `kline_pm_orderbook` vs a later `kline_pm_clob_agg` feature set before any trainer default change.

## 8. Proposed storage design

Do not add schema in this task. A later implementation may add one of these options:

### Option A: raw normalized events + derived aggregate table

- `polymarket_clob_events`: append-only normalized events.
- `polymarket_clob_aggregates`: one row per `asset, horizon_minutes, slot_ts, token_id, feature_cutoff_ms`.

Pros: reproducible aggregation, can replay events.  
Cons: more storage, needs retention.

### Option B: aggregate-only table

- Only persist aggregate rows, not raw events.

Pros: lower storage.  
Cons: harder to debug and replay after feature definition changes.

Preferred path for research: Option A with retention, then prune raw events after aggregates and validation stabilize.

## 9. Implementation sequence

1. Add a pure aggregation module with synthetic inputs; no network calls.
2. Add tests for no-leakage cutoff, duplicate timestamps, sparse windows, closed slot exclusion, and out-of-order event ordering.
3. Add an offline CLI to aggregate existing `polymarket_orderbook_snapshots` into the proposed feature names for smoke evaluation.
4. Add feature-set registry entry `kline_pm_clob_agg` only after tests and schema are stable.
5. Run walk-forward ablation for `BTC 5m future_direction_1` against `kline_ta` before broad rollout.
6. Only after stable offline results, prototype a WebSocket ingestion worker behind a default-off flag.

## 10. Acceptance criteria for later implementation

- Every aggregate feature can be traced to source events with `source_ts_ms <= feature_cutoff_ms`.
- Synthetic tests prove events after cutoff do not change features.
- Aggregates can be recomputed deterministically from the same source events.
- Missing / sparse windows produce explicit nulls or documented zero values.
- Feature ablation can answer whether CLOB aggregation improves over `kline_ta` and current point-in-time orderbook features.
- Predictor continues to work when no aggregate feature exists for the latest bar.

## 11. Current decision

Proceed with design only. Do not modify production worker behavior or feature table schema in this step. The next code step should be a pure aggregation module and synthetic tests, not a WebSocket worker.

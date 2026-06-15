# Design notes

## 数据对齐

- Binance K 线以 `open_time` 作为 bar key。
- Polymarket slot 优先以 Gamma `endDate` 解析为 `slot_ts`。
- CLOB snapshot 以 `ts` floor 到 5m bar，取该 bar 最新 snapshot。
- Futures sentiment 用 `merge_asof(direction='backward')`，只合并历史最近值。

## MVP 模型

- `future_direction_1/3/5`：LightGBMClassifier。
- `future_return_1/3/5`：LightGBMRegressor。
- fallback：如果服务器未安装 LightGBM，用 sklearn histogram boosting 保证 pipeline 可验证。

## 需要重点观察的增益

- `accuracy(all) - accuracy(kline_ta)`。
- `brier_score(all) < brier_score(kline_ta)`。
- `precision_top_conf_20pct` 是否提升。
- return 模型的 `directional_hit_rate`、`corr_pred_actual`、`sharpe_proxy` 是否提升。

## 当前限制

- REST CLOB snapshot 适合 MVP，不适合最终高频版本。
- `pm_prob_change_30s/60s` 目前是 bar 级近似，生产应改为秒级 snapshot 聚合。
- Gamma market discovery 需要随着 Polymarket 短周期市场命名变化持续维护。

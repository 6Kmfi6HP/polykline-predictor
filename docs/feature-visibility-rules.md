# Feature visibility and no-leakage rules

状态：执行规则  
创建日期：2026-06-15  
适用范围：`app/features/`、`app/training/`、`app/inference/` 中所有用于模型训练和预测的特征。

## 1. 核心原则

每一行 `feature_bars` 只能包含在该行预测时点已经可见的数据。默认预测时点定义为：

```text
bar_close_time = bar_open_time + interval_ms
```

对任意观测型特征，必须满足：

```text
source_observed_time <= bar_close_time
```

不允许为了提高样本覆盖率使用未来观测值、未来盘口、未来概率价格或未来 label 派生值。

## 2. 时间字段语义

### `bar_open_time`

K 线开始时间，单位为毫秒。`feature_bars.bar_open_time` 使用它作为主键的一部分。

### `bar_close_time`

当前 feature row 的可见性截止点，计算为：

```text
bar_close_time = bar_open_time + interval_ms
```

训练和预测特征可以使用 `bar_close_time` 之前已经观测到的数据，但不能使用其之后才采集到的数据。

### `observed_ts`

外部数据源实际被系统观察到的时间，单位为秒。对于 Polymarket REST snapshot，当前实现使用 `polymarket_slots.created_at` 作为 `observed_ts`。

如果旧数据缺少 `created_at`，实现会保守 fallback 到 `slot_ts`，这可能减少可用历史 PM 特征，但避免把未来 slot 价格贴到过去 bar。

### `slot_ts`

Polymarket short-horizon market 的结算 / 到期时间，单位为秒。它不是价格被观测到的时间，不能直接作为 `pm_up_prob`、`pm_midpoint` 等观测价格的 source time。

`slot_ts` 可以用于计算：

```text
minutes_to_slot_close = (slot_ts - bar_close_time_seconds) / 60
```

前提是该 slot 的价格或盘口已在 `bar_close_time` 前被观测到。

## 3. Polymarket slot 概率特征规则

这些字段属于观测型市场数据：

- `pm_up_prob`
- `pm_down_prob`
- `pm_prob_edge`
- `pm_prob_change_30s`
- `pm_prob_change_60s`
- `pm_liquidity`
- `pm_volume`

写入这些字段时必须满足：

```text
observed_ts <= bar_close_time_seconds
slot_ts >= bar_close_time_seconds
```

含义：

1. 价格数据已经在当前 bar close 前被系统看到。
2. 该 Polymarket market 对当前预测时点仍是当前或未来要结算的 short-horizon market。

禁止使用 `pd.merge_asof(... direction='nearest')` 直接按 `slot_ts` 对齐，因为这可能把未来才可见的 market price 贴到过去的 feature row。

当前实现要求：

```text
left_on = bar_close_time
right_on = observed_time
merge direction = backward
```

## 4. Polymarket orderbook 特征规则

这些字段属于观测型盘口数据：

- `pm_spread`
- `pm_midpoint`
- `pm_depth_bid_1`
- `pm_depth_ask_1`
- `pm_depth_bid_5`
- `pm_depth_ask_5`
- `pm_depth_imbalance`

写入这些字段时必须满足：

```text
orderbook_snapshot_ts <= bar_close_time_seconds
```

如果 orderbook snapshot 带有 `slot_ts`，还必须满足：

```text
slot_ts >= bar_close_time_seconds
```

禁止把 orderbook `ts` floor 到 `bar_open_time` 后直接 merge，因为未来 10 秒、30 秒甚至几分钟后的快照可能被 floor 到当前 bar，从而形成 look-ahead leakage。

当前实现要求按 snapshot `ts` 对 `bar_close_time` 做 backward asof。

## 5. Futures sentiment 特征规则

Binance futures sentiment / funding / OI 类特征也属于观测型数据。它们必须使用 backward asof：

```text
futures_ts <= bar_open_time_or_bar_close_time
```

当前实现使用 `direction='backward'`，避免随机或 nearest split 引入未来值。后续如改用更精确的 `bar_close_time`，也必须保持 backward 约束。

## 6. Label 与训练切分规则

label 可以引用未来价格，但 label 只能存在于 `labels` 表，不能进入 `feature_bars` 或训练特征列。

训练 / walk-forward 评估必须保持 ordered split，不使用随机 shuffle split。对 horizon 为 `h` 的 target，应保留足够的 gap，避免训练 label 的未来窗口与测试 feature 的起点重叠。

当前 walk-forward 支持：

- `gap_bars`
- `step_size`
- `max_train_size`
- sliding window
- expanding window

后续 trainer 自动评估开启时，应按 target horizon 设置 `gap_bars >= horizon`，或者显式证明更小 gap 不会造成 label overlap。

## 7. 测试要求

任何修改 `app/features/build_feature_bar.py` 中外部数据对齐逻辑的 PR / commit，都应至少覆盖：

1. 过去观测值可以进入当前 feature row。
2. 未来观测值不能进入当前 feature row。
3. orderbook 快照使用 backward 对齐。
4. 等距或 nearest 场景不会选择未来值。
5. 缺少 source timestamp 时采用保守策略，而不是扩大未来数据使用范围。

当前 synthetic tests 位于 `tests/test_features.py`，覆盖 Polymarket slot 和 orderbook 的 backward 对齐行为。

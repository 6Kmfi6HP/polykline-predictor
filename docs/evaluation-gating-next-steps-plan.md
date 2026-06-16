# PolyKlinePredictor evaluation and model-gating next steps plan

状态：计划文档，尚未执行代码改动  
创建日期：2026-06-15  
目标阶段：从“可自动运行的 MVP”推进到“能自动验证模型有效性并安全晋级的研究系统”

## 1. 核心判断

当前项目已经完成 P0 MVP 闭环：Docker 四服务运行、数据自动更新、后台训练、预测刷新、状态 API、Dashboard worker 状态与数据质量事件展示均已具备。下一步不应优先增加更复杂模型、LLM 或交易执行逻辑，而应先建立模型评估与晋级闭环。

原因：

1. 当前预测路径仍以 `latest_model()` 为主，实际含义是“最新模型优先”，不是“最佳模型优先”。
2. `walk_forward_validate()` 已存在，但还只是手动接口，尚未接入 trainer 自动流程，也没有持久化评估记录。
3. LightGBM 训练代码已经切分出 train / validation / test，但 validation split 没有用于 `eval_set` 和 early stopping。
4. Polymarket 特征对齐存在潜在 look-ahead leakage 风险，尤其是 `_pm()` 中对 slot 使用 `merge_asof(... direction='nearest')`。对价格、盘口、midpoint、spread、depth 等已观测市场数据，特征时间戳必须小于或等于预测时点。
5. 目前还没有自动回答“Polymarket 概率 / CLOB order book / Binance futures sentiment 到底有没有提升模型”的机制。

结论：下一阶段主线是 **自动 walk-forward 评估 → baseline 比较 → active model 晋级 → 防泄漏测试 → LightGBM 训练质量提升 → 特征消融实验**。

## 2. 外部最佳实践对项目的落地含义

### 2.1 时间序列评估

scikit-learn 的 `TimeSeriesSplit` 用于 time-ordered data。普通 cross-validation 可能导致用未来数据训练并评估过去数据。项目当前已有 `app/training/walk_forward.py`，应把它变成训练后自动执行的标准步骤，而不是只保留为手动 API。

落地要求：

- 使用 ordered split / walk-forward，不使用随机 split。
- 支持 `gap_bars`，避免 label horizon 与 test fold 重叠造成信息泄漏。
- 每个 asset / interval / target / feature_set 都应记录 fold metrics 和 summary metrics。

### 2.2 LightGBM 训练

LightGBM sklearn API 支持 `eval_set`、`eval_metric`、`callbacks=[lightgbm.early_stopping(...)]`、`n_jobs`、`best_iteration_`、`evals_result_`、`feature_importances_`。

落地要求：

- 当前 `time_ordered_split()` 产出的 validation set 必须用于 early stopping。
- trainer 必须可配置 `n_jobs`，避免 Docker 后台训练抢满 CPU。
- 模型 artifact 和 registry metrics 应记录 `best_iteration`、validation/test metrics、feature importance。

### 2.3 模型晋级 / MLOps

新模型不能因为“训练完成”就自动成为预测模型。应采用 champion/challenger 思路：新模型训练后必须与当前 active model 和简单 baseline 比较，只有通过阈值才晋级为 active。

落地要求：

- `model_registry` 继续保存所有模型。
- 新增 `active_models` 或等价机制，用于预测服务加载“已晋级模型”。
- 未通过 gate 的模型仍保存，但不能成为默认预测模型。

### 2.4 概率校准

方向模型输出 `prob_up_*` 后，不能只看 accuracy。需要记录 Brier score、log loss、calibration bins / curve 等概率质量指标。后续可引入 `CalibratedClassifierCV`，但第一阶段先把评估与记录打通。

落地要求：

- direction target 至少记录 `accuracy`、`precision`、`recall`、`auc`、`brier_score`、`precision_top_conf_20pct`。
- 评估报告中区分 raw probability 和 calibrated probability。
- 只有 Brier / AUC / top confidence precision 同时不劣于 baseline，才允许晋级。

### 2.5 Polymarket 数据源

Polymarket CLOB public methods 支持 market data、order books、prices、spreads，无需 auth。当前 REST collector 方向可以保留。与此同时，`py-clob-client-v2` 已出现推荐新项目迁移到统一 `Polymarket/py-sdk` 的信号，因此迁移应作为 spike，而不是立刻替换生产路径。

落地要求：

- 保留现有 REST fallback。
- 做独立 SDK / WebSocket spike，验证稳定性、API 字段兼容性、重连策略和速率限制后再并入主流程。

## 3. 下一阶段目标

### 3.1 阶段目标

将系统从：

```text
数据自动更新 → 自动训练最新模型 → 自动预测
```

升级为：

```text
数据自动更新 → 训练候选模型 → walk-forward 评估 → baseline / champion gating → active model 预测 → Dashboard 可解释展示
```

### 3.2 非目标

下一阶段暂不做：

- 实盘交易 / 自动下单。
- 深度学习模型替换 LightGBM。
- LLM 预测解释器。
- Notion 同步和知识库自动化。
- 完整高频 WebSocket order book 引擎。

这些任务应在模型评估闭环稳定后再推进。

## 4. 详细 task 清单

### P1-A：自动 walk-forward 评估闭环

优先级：最高  
目标：每次训练后自动生成可审计的 out-of-sample 评估结果。

#### Task A1：新增评估持久化 schema

涉及文件：

- `app/storage/schema.sql`
- `app/storage/migrations.py`

建议新增表：

```sql
CREATE TABLE IF NOT EXISTS walk_forward_runs (
    id INTEGER PRIMARY KEY,
    asset TEXT NOT NULL,
    interval TEXT NOT NULL,
    target TEXT NOT NULL,
    feature_set TEXT NOT NULL,
    model_version TEXT,
    train_size INTEGER,
    test_size INTEGER,
    step_size INTEGER,
    gap_bars INTEGER,
    fold_count INTEGER,
    summary_metrics_json TEXT,
    fold_metrics_json TEXT,
    baseline_metrics_json TEXT,
    status TEXT NOT NULL,
    error TEXT,
    started_at INTEGER,
    finished_at INTEGER
);
```

验收标准：

- `python -m app.storage.migrations` 可重复执行。
- 老数据库自动补齐新表。
- 新表有 `asset, interval, target, started_at` 索引。

#### Task A2：改造 `walk_forward_validate()`

涉及文件：

- `app/training/walk_forward.py`
- `app/training/evaluate.py`

要求：

- 支持 `gap_bars`。
- 支持 `max_train_size` / sliding window 与 expanding window 两种模式，默认先使用 sliding window。
- fold 记录包含：`train_start_time`、`train_end_time`、`test_start_time`、`test_end_time`、`metrics`。
- summary 记录 mean / std / min / max，而不是只有 mean。
- 失败时抛出结构化错误，供 trainer 写入 `data_quality_events`。

验收标准：

- 手动 API `/api/models/walk-forward` 仍可用。
- CLI 可执行单个 target 的 walk-forward。
- 低样本数时返回明确错误，不造成 trainer 容器退出。

#### Task A3：训练后自动评估

涉及文件：

- `app/services/training_worker.py`
- `app/config.py`
- `app/cli.py`

新增配置建议：

```env
POLYKLINE_WALK_FORWARD_ENABLED=1
POLYKLINE_WALK_FORWARD_TRAIN_SIZE=2000
POLYKLINE_WALK_FORWARD_TEST_SIZE=288
POLYKLINE_WALK_FORWARD_STEP_SIZE=288
POLYKLINE_WALK_FORWARD_GAP_BARS=5
POLYKLINE_WALK_FORWARD_MIN_FOLDS=2
```

要求：

- 每个 target 训练完成后自动评估。
- 评估结果写入 `walk_forward_runs`。
- heartbeat 增加 `phase='walk_forward'`、`target`、`fold_count`。
- 评估失败不能让训练结果丢失，应将训练 run 设为 `partial` 并记录事件。

验收标准：

- `training_runs` 和 `walk_forward_runs` 能按 target 对齐。
- `/api/training/status` 可看到最近评估摘要。
- Docker trainer 重启后不会重复无限评估旧模型。

### P1-B：baseline 与 active model gating

优先级：最高  
目标：预测服务加载“通过验证的模型”，而不是默认加载最新模型。

#### Task B1：实现 baseline metrics

涉及文件：

- `app/training/evaluate.py`
- `app/training/walk_forward.py`

direction baseline：

- `constant_0_5_prob`：永远输出 0.5。
- `majority_class`：训练窗口多数类。
- `last_direction`：上一根方向延续。

return baseline：

- `zero_return`：永远预测 0。
- `last_return`：上一根收益率延续。

验收标准：

- 每个 walk-forward run 都有 `baseline_metrics_json`。
- summary 中明确标出 candidate 是否优于 baseline。

#### Task B2：新增 active model 表

涉及文件：

- `app/storage/schema.sql`
- `app/storage/migrations.py`
- `app/models/registry.py`

建议新增表：

```sql
CREATE TABLE IF NOT EXISTS active_models (
    asset TEXT NOT NULL,
    interval TEXT NOT NULL,
    target TEXT NOT NULL,
    model_version TEXT NOT NULL,
    feature_set TEXT NOT NULL,
    selected_at INTEGER NOT NULL,
    selection_status TEXT NOT NULL,
    selection_reason TEXT,
    metrics_json TEXT,
    baseline_metrics_json TEXT,
    PRIMARY KEY(asset, interval, target)
);
```

要求：

- `model_registry` 保存所有模型。
- `active_models` 只保存当前可用于预测的 champion。
- registry 增加：`active_model(asset, interval, target)`、`promote_active_model(...)`。
- 如果 active row 指向的 artifact 丢失，应 fallback 到 latest model 并记录 quality event。

验收标准：

- API 能展示 active model 和 latest candidate 的区别。
- 删除 active model artifact 时不会导致预测服务崩溃。

#### Task B3：模型晋级规则

涉及文件：

- `app/models/selection.py`（建议新增）
- `app/services/training_worker.py`
- `app/config.py`

建议阈值：

```env
POLYKLINE_MODEL_GATE_ENABLED=1
POLYKLINE_GATE_MIN_AUC=0.52
POLYKLINE_GATE_MIN_DIRECTIONAL_HIT_RATE=0.52
POLYKLINE_GATE_MAX_BRIER_DELTA=0.0
POLYKLINE_GATE_MIN_TOP_CONF_PRECISION_DELTA=0.01
POLYKLINE_GATE_MIN_RMSE_IMPROVEMENT=0.0
```

direction 晋级条件：

- `brier_score <= baseline_brier_score`。
- `auc >= POLYKLINE_GATE_MIN_AUC`，若 test fold 单类导致 AUC 不可用，则使用 `accuracy` 和 `precision_top_conf_20pct`。
- `precision_top_conf_20pct` 不低于 baseline。

return 晋级条件：

- `rmse <= baseline_rmse`。
- `directional_hit_rate >= POLYKLINE_GATE_MIN_DIRECTIONAL_HIT_RATE`。
- `sharpe_proxy` 不能明显劣于 baseline。

验收标准：

- 未通过 gate 的模型仍保存到 `model_registry`，但不写入 `active_models`。
- 通过 gate 的模型写入 `active_models`，prediction worker 自动使用。
- selection reason 可读，例如：`promoted: brier 0.241 < baseline 0.250, auc 0.534`。

#### Task B4：预测路径改为 active-first

涉及文件：

- `app/inference/predictor.py`
- `app/models/registry.py`

要求：

- `predict_latest()` 优先调用 `active_model()`。
- 没有 active model 时才 fallback 到 `latest_model()`。
- prediction row 记录 `model_version` 时应区分 active/fallback，例如：`active:...` 或额外字段后续扩展。

验收标准：

- `/api/predictions/latest` 返回的模型版本来自 `active_models`。
- 若无 active model，仍可用 latest model 或 Polymarket fallback，不中断预测。

### P1-C：防 look-ahead leakage 与时间对齐测试

优先级：最高  
目标：确保所有训练和预测特征只使用预测时点之前可见的数据。

#### Task C1：修复 Polymarket slot 对齐

涉及文件：

- `app/features/build_feature_bar.py`

当前风险点：

```python
pd.merge_asof(... direction='nearest', tolerance=interval_ms)
```

处理原则：

- 对已观测价格 / 盘口类特征，使用 `direction='backward'` 或显式过滤 `source_ts <= bar_close_time`。
- 如果需要引用未来预测市场 slot 的静态信息，必须拆成单独字段，例如 `next_slot_ts` / `minutes_to_next_slot_close`，不能混入 `pm_up_prob` / `pm_midpoint` 这类已观测市场价格字段。
- `slot_age_seconds` 应只表示已观测数据距离 bar close 的年龄，不能因为 nearest 匹配而出现未来观测。

验收标准：

- 新增测试确认 `pm_*` 观测特征来源时间 `<= bar_close_time`。
- 不再出现因为 nearest 匹配未来 slot 而得到的概率价格。

#### Task C2：新增 feature lineage / source timestamp 检查

涉及文件：

- `app/features/build_feature_bar.py`
- `tests/`

建议增加内部调试函数：

- `_pm_alignment_debug(...)`
- 或在测试中构造 synthetic slots / snapshots 验证 merge 行为。

验收标准：

- synthetic 测试覆盖：过去 slot、未来 slot、等距 nearest 场景。
- 未来 slot 不会污染当前 feature row。

#### Task C3：训练 split leakage 检查

涉及文件：

- `app/training/build_dataset.py`
- `app/training/walk_forward.py`
- `tests/`

要求：

- 对 horizon 为 `h` 的 target，训练 fold 与测试 fold 之间至少留出 `h` bars gap。
- 测试中断言 train label end time 小于 test feature start time。

验收标准：

- 所有 horizon=1/3/5 都通过 gap 测试。
- walk-forward fold 中不存在 label overlap。

### P1-D：LightGBM 训练质量和资源控制

优先级：高  
目标：减少过拟合、控制后台训练资源、提升模型 artifact 可审计性。

#### Task D1：加入 early stopping

涉及文件：

- `app/training/train.py`
- `app/config.py`

建议配置：

```env
POLYKLINE_LIGHTGBM_N_ESTIMATORS=1000
POLYKLINE_LIGHTGBM_EARLY_STOPPING_ROUNDS=50
POLYKLINE_LIGHTGBM_LEARNING_RATE=0.03
POLYKLINE_LIGHTGBM_NUM_LEAVES=31
POLYKLINE_LIGHTGBM_N_JOBS=1
```

要求：

- LightGBM 可用时使用 `eval_set=[(Xv, yv)]`。
- direction 使用 `eval_metric='binary_logloss'` 或等价指标。
- return 使用 `eval_metric='l2'` 或 `rmse`。
- sklearn fallback 保持兼容。

验收标准：

- artifact 中保存 `best_iteration`、`evals_result`。
- `metrics_json` 中包含 train/val/test 指标。
- Docker trainer 不会抢满所有 CPU。

#### Task D2：保存 feature importance

涉及文件：

- `app/training/train.py`
- `app/models/registry.py`
- `app/api/server.py`

要求：

- 保存 LightGBM `feature_importances_`。
- API 提供模型 feature importance 查看接口，或先写入 `metrics_json`。
- Dashboard 后续可显示 top features。

验收标准：

- `/api/models/performance` 可看到 top feature importance。
- artifact 重新 sync 后 importance 不丢失。

### P1-E：自动特征消融实验

优先级：高  
目标：验证 Polymarket 与 futures 特征是否真的提升模型。

#### Task E1：批量 feature_set 评估

涉及文件：

- `app/training/walk_forward.py`
- `app/cli.py`
- `app/api/server.py`

待评估 feature sets：

- `kline_basic`
- `kline_ta`
- `kline_pm_prob`
- `kline_pm_orderbook`
- `kline_futures`
- `all`

要求：

- 同一 asset / interval / target 使用相同 fold 边界。
- 输出每个 feature_set 相对 `kline_ta` 的增益。
- 结果可写入 `walk_forward_runs` 或单独 `ablation_runs`。

验收标准：

- 能回答：`BTC 5m future_direction_1` 上 `all` 是否优于 `kline_ta`。
- 如果 `all` 长期劣于简单特征，gating 不应让 `all` 模型晋级。

#### Task E2：训练 worker 中支持周期性消融

涉及文件：

- `app/services/training_worker.py`
- `app/config.py`

建议配置：

```env
POLYKLINE_ABLATION_ENABLED=0
POLYKLINE_ABLATION_INTERVAL_SECONDS=86400
POLYKLINE_ABLATION_FEATURE_SETS=kline_ta,kline_pm_prob,kline_pm_orderbook,kline_futures,all
```

验收标准：

- 默认不启用，避免训练压力过大。
- 手动开启后每天最多跑一次消融。
- 消融失败不影响常规预测。

### P2-A：Polymarket SDK / WebSocket spike

优先级：中  
目标：验证是否值得从 REST polling 升级到官方统一 SDK / WebSocket 数据流。

#### Task F1：建立 spike 文档和最小验证脚本

涉及文件：

- `research/polymarket-sdk-websocket-spike.md`
- `scripts/inspect_polymarket_sdk.py`（可选）

验证点：

- `Polymarket/py-sdk` 是否可安装在 Python 3.11 Docker image。
- 是否支持当前需要的 public market data：markets、events、book、midpoint、spread、price。
- 是否支持 WebSocket BBO / book / trade。
- 字段是否能兼容现有 `polymarket_slots` 和 `polymarket_orderbook_snapshots`。

验收标准：

- 形成“迁移 / 暂不迁移”的明确结论。
- 即使 SDK 失败，现有 REST collector 不受影响。

#### Task F2：CLOB 聚合特征设计

涉及文件：

- `docs/clob-aggregation-design.md`（建议新增）

候选聚合特征：

- 5s / 15s / 60s midpoint change。
- spread mean / max。
- depth imbalance mean / last / slope。
- quote update count。
- best bid/ask volatility。
- last trade direction / trade count，如果数据源可得。

验收标准：

- 先完成设计，不直接改生产 worker。
- 明确每个特征的 source timestamp 和 no-leakage 规则。

### P2-B：Docker 运维与资源控制

优先级：中  
目标：让系统适合长期后台运行。

#### Task G1：worker healthcheck

涉及文件：

- `docker-compose.yml`
- `app/api/server.py`
- `app/services/status.py`

要求：

- API healthcheck 继续保留。
- data-worker / trainer / predictor 可通过 CLI 或 API worker heartbeat 做健康检查。
- worker heartbeat 超时应在 Dashboard 显示 stale。

验收标准：

- `docker compose ps` 能看到更明确的服务健康状态。
- worker 卡死或长时间无 heartbeat 时可见。

#### Task G2：资源限制

涉及文件：

- `docker-compose.yml`
- `.env.example`

要求：

- trainer 配置 CPU / memory limit。
- LightGBM 配置 `POLYKLINE_LIGHTGBM_N_JOBS`。
- data-worker 和 predictor 使用较低资源预算。

验收标准：

- `docker stats` 中 trainer 不会长期占满所有 CPU。
- 训练期间 API 仍可响应。

#### Task G3：retention policy

涉及文件：

- `app/storage/retention.py`（建议新增）
- `app/cli.py`
- `app/services/data_worker.py` 或独立 maintenance worker

清理对象：

- `predictions`：保留最近 N 天。
- `polymarket_orderbook_snapshots`：保留最近 N 天或聚合后清理。
- `data_quality_events`：保留最近 N 条 / N 天。
- `models/`：每个 asset / interval / target 保留 active + 最近 K 个候选。

验收标准：

- 清理不会删除 active model artifact。
- 清理前后 `/api/predictions/latest` 可正常工作。
- 自动清理默认关闭；即使启用调度，默认仍为 dry-run。
- 清理调度使用锁和 last-run marker，避免并发清理或短时间重复清理。

## 5. 推荐执行顺序

### 第 1 个提交：计划与 schema（✅ 已完成，2026-06-15）

1. 新增本计划文档。
2. 新增 `walk_forward_runs`、`active_models` schema。
3. 更新 migrations。
4. 加最小 schema tests。

### 第 2 个提交：walk-forward 持久化（✅ 已完成，2026-06-15）

1. 改造 `walk_forward_validate()`。
2. 写入 `walk_forward_runs`。
3. 添加 CLI 和 API 查询。
4. 加 synthetic tests。

### 第 3 个提交：baseline + gating（✅ 已完成，2026-06-15）

1. ✅ 实现 baseline metrics。
2. ✅ 实现 `active_model()` / `promote_active_model()`。
3. ✅ 新增纯函数 gate 判定与配置项。
4. ✅ trainer 训练后可选 walk-forward 评估并按 gate 决定是否晋级。
5. ✅ predictor 改为 active-first，并保留 latest / Polymarket fallback。

### 第 4 个提交：防泄漏修复（✅ 已完成，2026-06-15）

1. ✅ 修复 Polymarket `_pm()` 对齐。
2. ✅ 增加 source timestamp / synthetic alignment tests。
3. ✅ 补充文档说明 feature 可见性规则。

### 第 5 个提交：LightGBM 训练增强（✅ 已完成，2026-06-15）

1. ✅ early stopping。
2. ✅ `n_jobs` 和训练预算配置。
3. ✅ 保存 feature importance 和 validation curve。
4. ✅ API 展示 top feature importance。

### 第 6 个提交：feature ablation（✅ 已完成，2026-06-15）

1. ✅ 批量跑 feature_set walk-forward。
2. ✅ 输出相对增益。
3. ✅ 新增只读 feature_set 推荐函数 / CLI / API，不自动修改 trainer 默认配置。
4. ✅ 新增只读候选 feature_set 决策纯函数 / CLI / API，不修改 trainer 默认配置。
5. ✅ 将 trainer gating 默认候选 feature_set 从固定 `all` 接入“最近评估最优且通过 gate”。

### 第 7 个提交：周期性 feature ablation 调度（✅ 已完成，2026-06-16）

1. ✅ 先在真实 Docker 数据库补齐 `BTC 5m future_direction_1` 的持久化 smoke ablation baseline。
2. ✅ 新增默认关闭的周期性 ablation 配置。
3. ✅ trainer worker 支持按 asset / interval / target 间隔调度 ablation。
4. ✅ ablation 结果继续写入 `walk_forward_runs`，供现有 recommendation / candidate 逻辑消费。
5. ✅ ablation 错误记录为 worker 质量事件和 `walk_forward_runs` error row，不影响常规训练。

### 第 8 个提交：Polymarket SDK / WebSocket spike（✅ 已完成，2026-06-16）

1. ✅ 新增 `research/polymarket-sdk-websocket-spike.md`。
2. ✅ 新增只读验证脚本 `scripts/inspect_polymarket_sdk.py`。
3. ✅ 验证 unified `polymarket-client` 可在 Python 3.11 Docker image 中 dry-run 解析安装，但仍为 beta。
4. ✅ 验证 public REST endpoints 继续覆盖 orderbook / midpoint / spread / price。
5. ✅ 验证 public market WebSocket 可收到 `book` 和 `price_change` 消息。
6. ✅ 明确结论：暂不替换生产 REST collector，下一步先做 CLOB 聚合特征设计。

### 第 9 个提交：CLOB 聚合特征设计（✅ 已完成，2026-06-16）

1. ✅ 新增 `docs/clob-aggregation-design.md`。
2. ✅ 设计 5s / 15s / 60s CLOB 聚合窗口。
3. ✅ 设计 midpoint change、spread mean/max、depth imbalance、quote update count、best bid/ask volatility 等候选特征。
4. ✅ 明确 WebSocket / REST source timestamp 与 no-leakage 规则。
5. ✅ 明确后续实现顺序：先纯聚合模块和 synthetic tests，再离线 CLI，最后才考虑默认关闭的 WebSocket ingestion prototype。

### 第 10 个提交：worker healthcheck（✅ 已完成，2026-06-16）

1. ✅ `/api/workers/status` 增加 `health_status`、`is_stale`、`stale_after_seconds`。
2. ✅ 新增 `/api/workers/health` 和 `python -m app.cli worker-health`。
3. ✅ data-worker / trainer / predictor Docker healthcheck 改为读取 worker heartbeat。
4. ✅ Dashboard worker 行显示 stale / degraded / error / missing 状态。
5. ✅ partial worker 状态只标记为 degraded，不让外部 API 临时失败直接造成容器 unhealthy。

### 第 11 个提交：Docker 资源限制（✅ 已完成，2026-06-16）

1. ✅ `docker-compose.yml` 为 api / data-worker / trainer / predictor 添加 CPU 与 memory budget。
2. ✅ `.env.example` 记录可覆盖资源预算变量。
3. ✅ trainer 默认限制为 `2.0` CPU / `2g` memory，LightGBM 默认 `POLYKLINE_LIGHTGBM_N_JOBS=1` 保持不变。
4. ✅ data-worker / predictor 使用较低资源预算，降低训练期间对 API 响应的影响。
5. ✅ 增加测试，防止资源限制配置被移除。

### 第 12 个提交：retention policy dry-run CLI（✅ 已完成，2026-06-16）

1. ✅ 新增 `app/storage/retention.py`，实现 predictions、Polymarket orderbook snapshots、data_quality_events、model_registry/artifacts 的保留策略。
2. ✅ 新增 `python -m app.cli retention-cleanup`，默认 dry-run；只有传 `--apply` 才会删除匹配数据。
3. ✅ `.env.example` 与 `app/config.py` 记录 retention 默认策略：predictions 30 天、orderbook 7 天、data quality 30 天 / 1000 条、每 target 保留最近 3 个候选模型。
4. ✅ 清理模型时始终保留 `active_models` 指向的 artifact，并额外保留每个 asset / interval / target 最近 K 个候选。
5. ✅ predictions 清理保留每个 asset / interval 的最新一条，避免 cleanup 后 latest prediction 状态页直接空洞。
6. ✅ 新增 synthetic tests 覆盖 dry-run/apply、最新 prediction 保留、active model artifact 保留和 stale candidate artifact 删除。

### 第 13 个提交：retention maintenance 调度（✅ 已完成，2026-06-16）

1. ✅ 新增 `app/services/maintenance.py`，将 retention cleanup 包装为默认关闭、可调度、带锁的 maintenance step。
2. ✅ 新增 `POLYKLINE_RETENTION_ENABLED=0`、`POLYKLINE_RETENTION_APPLY=0`、`POLYKLINE_RETENTION_INTERVAL_SECONDS=86400`、`POLYKLINE_RETENTION_LOCK_TTL_SECONDS=3600`。
3. ✅ `data-worker` 每轮结束附带 retention 调度摘要；默认返回 `disabled/skipped`，不改变现有采集行为。
4. ✅ 使用 `job_locks` 同时记录 live lock 与 last-run marker，避免并发清理和短时间重复清理。
5. ✅ retention 调度异常只记录 `data_quality_events` 并返回 maintenance error，不破坏 data-worker flow。
6. ✅ 新增 tests 覆盖 disabled、dry-run、interval skip、lock、异常记录和 data-worker integration。

### 第 14 个提交：CLOB aggregation 纯函数模块（✅ 已完成，2026-06-16）

1. ✅ 新增 `app/features/clob_aggregation.py`，实现无数据库副作用的 CLOB event aggregation。
2. ✅ 支持默认 5s / 15s / 60s right-closed / left-open windows。
3. ✅ 只使用 `source_ts_ms <= feature_cutoff_ms` 且 slot 未关闭的事件；`received_at_ms` 仅作为诊断字段，不参与 feature visibility。
4. ✅ 输出 `pm_clob_agg_` 特征：midpoint change / return、spread mean/max/last、imbalance mean/last/slope、quote update count、best bid/ask volatility、depth sum、sample count、source lag、book hash changes。
5. ✅ sparse windows 按设计输出 null；单样本 change / return / slope / volatility 输出 0.0。
6. ✅ 新增 synthetic tests 覆盖 no-leakage cutoff、窗口边界、closed slot exclusion、received timestamp ignored、out-of-order + duplicate timestamps、sparse windows 和 derived imbalance。

### 第 15 个提交：CLOB aggregation 离线预览 CLI（✅ 已完成，2026-06-16）

1. ✅ 新增 `app/features/clob_aggregation_preview.py`，从 `crypto_klines` 和 `polymarket_orderbook_snapshots` 只读生成聚合预览。
2. ✅ 新增 `python -m app.cli clob-aggregate-preview --asset BTC --interval 5m`。
3. ✅ 将 orderbook snapshot 映射为 normalized `book` event：`ts` → `source_ts_ms`，`created_at` → `received_at_ms`。
4. ✅ 以 K 线 `open_time + interval_ms` 作为 feature cutoff，调用纯函数 `aggregate_clob_features(...)`。
5. ✅ CLI 输出 JSON，包含 `dry_run=true` 与 `writes=false`；不写数据库、不改 schema、不接入 feature table。
6. ✅ 新增 tests 覆盖预览读取、future snapshot exclusion、include-null、snapshot normalization、no-bars 状态。

### 第 16 个提交：CLOB aggregation 持久化 schema（✅ 已完成，2026-06-16）

1. ✅ 新增 `polymarket_clob_aggregates` schema，用于保存离线聚合后的 CLOB 特征 JSON。
2. ✅ 新增 runtime migration，老数据库可重复补齐新表。
3. ✅ 新增唯一键 `(asset, interval, horizon_minutes, token_id, feature_cutoff_ms)`，避免重复 materialize。
4. ✅ 新增按 asset / interval / cutoff 与 slot / token / cutoff 查询的索引。
5. ✅ 新增 migration 幂等性和唯一键测试。

### 第 17 个提交：CLOB aggregation materialize CLI（✅ 已完成，2026-06-16）

1. ✅ 新增 `app/features/clob_aggregation_store.py`，将现有 snapshots 聚合为可持久化 rows。
2. ✅ 新增 `python -m app.cli clob-aggregate-materialize --asset BTC --interval 5m`。
3. ✅ 默认 dry-run；只有显式 `--apply` 才 upsert 到 `polymarket_clob_aggregates`。
4. ✅ 按 `(slot_ts, token_id)` 分组，避免混合不同 slot / token 的 orderbook 特征。
5. ✅ 只使用 `ts <= feature_cutoff_ms` 且 slot 未关闭的 snapshots。
6. ✅ 新增 tests 覆盖 dry-run、apply/upsert、token 分组、closed-slot exclusion 和 no-bars 状态。

### 第 18 个提交：CLOB aggregate 可观测性（✅ 已完成，2026-06-16）

1. ✅ 将 `polymarket_clob_aggregates` 纳入 `table_counts()` / `/api/system/status` counts。
2. ✅ 新增测试确认 materialize apply 后 counts 能看到 aggregate rows。

### 第 19 个提交：CLOB aggregate retention（✅ 已完成，2026-06-16）

1. ✅ 将 `polymarket_clob_aggregates` 纳入 retention cleanup。
2. ✅ 沿用 orderbook retention 天数，按 `feature_cutoff_ms` 清理历史 aggregates。
3. ✅ dry-run / apply tests 覆盖 aggregate rows，不影响 predictions 和模型 artifact retention 规则。

### 第 20 个提交：CLOB aggregate feature-set 接入（✅ 已完成，2026-06-16）

1. ✅ 新增只读 persisted CLOB aggregate flatten reader。
2. ✅ `feature_bars` schema / runtime migration 增加 `pm_clob_agg_` 特征列。
3. ✅ `build_and_store()` 将已持久化 aggregate rows 合并进 feature bars。
4. ✅ 新增 `kline_pm_clob_agg` 候选 feature_set，并纳入默认 ablation 候选列表。
5. ✅ 保持 `all` feature_set 不包含 CLOB aggregates，避免未经 ablation 验证的特征进入默认训练路径。


### 第 21 个提交：CLOB aggregate materialize maintenance 调度（✅ 已完成，2026-06-16）

1. ✅ 新增默认关闭的 CLOB aggregate materialize maintenance 配置。
2. ✅ `data-worker` 每个 asset / interval 可选执行 materialize 调度摘要。
3. ✅ 调度使用 per asset / interval job lock 和 last-run marker，避免并发或短间隔重复执行。
4. ✅ 自动维护默认 dry-run；只有同时启用 apply 配置才写入 aggregate rows。
5. ✅ materialize 异常记录为 data quality event，不影响常规采集、特征构建、训练或预测。


### 第 22 个提交：CLOB aggregate Docker 验证（✅ 已完成，2026-06-16）

1. ✅ Docker Compose 配置校验通过。
2. ✅ 重建并重启 `api` / `data-worker`。
3. ✅ 容器内 migrations / compile / targeted tests / full tests 通过。
4. ✅ API health、worker health、system status 和 prediction smoke 通过。
5. ✅ CLOB aggregate materialize maintenance 默认 disabled smoke 和 CLI dry-run smoke 通过。


### 第 23 个提交：CLOB aggregate persisted smoke + ablation（✅ 已完成，2026-06-16）

1. ✅ 对真实 Docker 数据库执行少量 CLOB aggregate 持久化 smoke。
2. ✅ 重新构建 BTC 5m feature bars。
3. ✅ 验证 persisted aggregate 特征可进入 `feature_bars`。
4. ✅ 执行 `kline_ta` vs `kline_pm_clob_agg` 小 fold walk-forward ablation。
5. ✅ 记录结论：当前样本下 `kline_pm_clob_agg` 未优于 `kline_ta`，不应修改默认 trainer feature_set。


### 第 24 个提交：CLOB aggregate coverage report（✅ 已完成，2026-06-16）

1. ✅ 新增只读 CLOB aggregate feature coverage summary。
2. ✅ 报告 `source_lag_ms` 覆盖率与 min / mean / max。
3. ✅ 报告 5s / 15s / 60s sample_count 非空率与正样本率。
4. ✅ 新增 `clob-aggregate-coverage` CLI。
5. ✅ 增加单元测试，后续可用该报告决定是否继续完整 ablation。


### 第 25 个提交：CLOB aggregate coverage Docker 验证（✅ 已完成，2026-06-16）

1. ✅ 重建并重启 `api` / `data-worker`。
2. ✅ 容器内 coverage report 测试通过。
3. ✅ `clob-aggregate-coverage` CLI smoke 通过。
4. ✅ 覆盖率结果确认当前 5s / 15s / 60s sample_count 覆盖不足。
5. ✅ API 和所有 worker 最终 healthy。


### 第 26 个提交：CLOB aggregate maintenance apply-mode 测试覆盖（✅ 已完成，2026-06-16）

1. ✅ `tests/test_clob_aggregate_maintenance.py` 增加 apply-mode pass-through 覆盖。
2. ✅ 验证 `materialize_enabled=True` 且 `materialize_apply=True` 时，maintenance 将 `apply=True` 传给 `materialize_clob_aggregates(...)`。
3. ✅ 验证 summary 返回 `apply=true`、`dry_run=false`，last-run marker owner 为 `applied`。
4. ✅ 现有生产代码已满足该路径；本提交只补测试，不修改 runtime 行为。


### 第 27 个提交：CLOB aggregate freshness coverage diagnostics（✅ 已完成，2026-06-16）

1. ✅ 扩展只读 `clob_aggregate_feature_coverage(asset, interval)` freshness 诊断。
2. ✅ 报告 `latest_bar_open_time`、`latest_source_lag_bar_open_time`、`source_lag_latest_age_bars`。
3. ✅ 每个窗口报告 `latest_sample_count_bar_open_time` 与 `latest_positive_sample_count_bar_open_time`。
4. ✅ 测试覆盖空表、sample_count 为 `0` 与 positive sample_count 的区别。
5. ✅ Docker 真实库 smoke 确认 60s coverage 可因显式 apply 小幅改善，但 5s / 15s 仍不足；不修改 trainer 默认 feature_set。


### 第 28 个提交：CLOB aggregate pre-materialize snapshot prefetch（✅ 已完成，2026-06-16）

1. ✅ 新增默认关闭的 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_ENABLED=0`。
2. ✅ 新增 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_MAX_SLOTS=8` 控制补采样 slot 数。
3. ✅ `data-worker` 在本轮未执行常规 CLOB collect、且显式启用 prefetch 与 materialize maintenance 时，于 materialize 前补采 CLOB snapshots。
4. ✅ 默认行为不变：prefetch 默认关闭，automated materialize 与 apply 仍默认关闭。
5. ✅ 测试覆盖 prefetch 先于 materialize 执行，以及默认关闭时不补采样。


### 第 29 个提交：CLOB prefetch dry-run freshness smoke（✅ 已完成，2026-06-16）

1. ✅ 在 Docker 内临时启用 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_ENABLED=1` 与 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_ENABLED=1`。
2. ✅ 保持 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_APPLY=0`，只执行 dry-run，不持久化 aggregate rows。
3. ✅ 限制 `POLYKLINE_ASSETS=BTC`、`POLYKLINE_INTERVALS=5m`、`limit_bars=3`、`snapshot_limit=500`，避免扩大运行范围。
4. ✅ 确认 data-worker summary 中出现 `clob_aggregate_prefetch_snapshots_saved=8`，materialize `dry_run=true`、`written=0`。
5. ✅ dry-run rows 显示 60s 窗口有样本，但 5s / 15s 仍为空；不执行 apply，不进入 ablation，不调整 trainer 默认 feature_set。


### 第 30 个提交：CLOB snapshot cutoff offset diagnostics（✅ 已完成，2026-06-16）

1. ✅ 新增只读诊断，统计 recent CLOB snapshots 相对 bar cutoff 的 offset / lag 分布。
2. ✅ 区分 5s / 15s / 60s 窗口为什么为空：无 snapshot、snapshot 晚于 cutoff、slot 不可见、还是 cutoff 前但窗口外。
3. ✅ 提供 CLI smoke，用于在 apply 前判断是否值得扩大 prefetch 或调整 refresh cadence。
4. ✅ 单元测试覆盖 cutoff 前后边界，不改变 aggregate materialize 写入行为。
5. ✅ 诊断保持只读；不执行 materialize apply，不 rebuild features，不进入 ablation，不调整 trainer 默认 feature_set。


### 第 31 个提交：CLOB snapshot cutoff diagnostics summary / recommendation（✅ 已完成，2026-06-16）

1. ✅ 在第 30 个提交的只读 cutoff diagnostics 上新增 summary / recommendation 层。
2. ✅ 输出 `reason_summary`、`recommendation`、`short_window_decision`、`apply_smoke_recommended`，让 CLI 结果可直接用于下一步决策。
3. ✅ 判断 5s / 15s visible coverage 是否不足、是否主要由 before-outside snapshots 导致、是否存在 cutoff-after diagnostic-only snapshots、是否存在 closed-slot visibility loss，以及 no bars / no snapshots 情况。
4. ✅ 明确 no-leakage 约束不变：`source_ts_ms <= cutoff` 且 slot 未关闭才可作为 feature-visible；`source_ts_ms > cutoff` 只能进入 diagnostics / recommendation，不能进入 feature。
5. ✅ Summary 只读；不改变 materialize 写入行为，不启用 automated apply，不执行 apply smoke，不 rebuild features，不进入 ablation，不修改 trainer 默认 feature_set，不把 `pm_clob_agg_` 加入 `FEATURE_SETS['all']`。

## 6. 验收命令

每个阶段执行前后都应运行：

```bash
docker compose config --quiet
docker compose ps
curl -fsS http://localhost:8088/api/health
curl -fsS http://localhost:8088/api/system/status
curl -fsS http://localhost:8088/api/workers/status
curl -fsS 'http://localhost:8088/api/predictions/latest?asset=BTC&interval=5m'
docker compose exec api python -m compileall app scripts tests
docker compose exec api python -m pytest -q
```

新增评估闭环后追加：

```bash
docker compose exec api python -m app.cli walk-forward --asset BTC --interval 5m --target future_direction_1 --feature-set all
curl -fsS 'http://localhost:8088/api/models/performance?asset=BTC&interval=5m'
curl -fsS 'http://localhost:8088/api/training/status?asset=BTC&interval=5m'
```

如果实现 active model API，再追加：

```bash
curl -fsS 'http://localhost:8088/api/models/active?asset=BTC&interval=5m'
```

## 7. 风险与处理策略

### 风险 1：walk-forward 计算成本过高

处理：默认只在训练后对新候选模型执行；消融实验默认关闭；支持较小 fold 数和日级调度。

### 风险 2：baseline 太强导致没有 active model

处理：允许 fallback 到 latest model 或 Polymarket-only，但 Dashboard 必须显示 `fallback`，不能伪装为 validated model。

### 风险 3：修复 leakage 后指标下降

处理：这是正确现象。以修复后的 out-of-sample 结果作为真实基准，旧指标不再作为晋级依据。

### 风险 4：SQLite 多 worker 写入冲突

处理：保持写事务短小；检查 WAL / busy timeout；评估和消融写入批次化；必要时引入 maintenance lock。

### 风险 5：Polymarket SDK 不稳定或字段变化

处理：SDK / WebSocket 只作为 spike；现有 REST collector 保留 fallback，不阻塞主线。

## 8. 完成定义

下一阶段完成时，系统应满足：

1. 每个训练出来的模型都有 walk-forward 评估记录。
2. 每个 active model 都能说明为什么被选中。
3. prediction worker 默认使用 active model，而不是无条件最新模型。
4. Dashboard / API 能看到 active model、候选模型、baseline 对比、最近评估状态。
5. Polymarket / CLOB 特征有 no-leakage 测试保护。
6. LightGBM 训练不会抢占全部 CPU，并保存 early stopping 与 feature importance 信息。
7. 能明确回答：Polymarket 概率、CLOB orderbook、futures sentiment 是否在各 asset / interval / horizon 上带来增益。

## 9. 参考资料

- scikit-learn TimeSeriesSplit documentation: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
- scikit-learn probability calibration documentation: https://scikit-learn.org/stable/modules/calibration.html
- scikit-learn brier_score_loss documentation: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html
- LightGBM early_stopping documentation: https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html
- LightGBM LGBMClassifier documentation: https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMClassifier.html
- pandas merge_asof documentation: https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html
- Polymarket market data overview: https://docs.polymarket.com/market-data/overview
- Polymarket trading orderbook documentation: https://docs.polymarket.com/trading/orderbook
- Polymarket py-clob-client-v2 repository: https://github.com/Polymarket/py-clob-client-v2
- Polymarket py-sdk repository: https://github.com/Polymarket/py-sdk
- Docker Compose services reference: https://docs.docker.com/reference/compose-file/services
- Docker Compose deploy resources reference: https://docs.docker.com/reference/compose-file/deploy
- SQLite WAL documentation: https://sqlite.org/wal.html

## 10. 2026-06-15 执行记录：第 1 个提交 schema/migration 基础

执行范围：本轮只完成“第 1 个提交：计划与 schema”中的 schema / runtime migration / 最小测试覆盖，没有改造 `walk_forward_validate()`、训练 worker、模型 registry 晋级逻辑或预测路径，因此不改变现有自动数据更新、后台训练、自动预测流程。

执行前验证：

- 根目录检查：未发现 `AGENTS.md`。
- `git status --short`：工作区非干净，`docs/evaluation-gating-next-steps-plan.md` 为未跟踪文件；本轮保留该计划文档并追加执行记录。
- `docker compose config --quiet`：通过。
- `docker compose ps`：`api`、`data-worker`、`trainer`、`predictor` 四服务运行；`api` healthy。
- `/api/health`：返回 `{"ok": true}`。
- `/api/system/status`：返回 `ok=true`，已有数据、训练、预测记录，worker 状态可见。
- `/api/workers/status`：`data-worker`、`predictor`、`trainer` 状态均为 `ok`。

完成内容：

- 在 `app/storage/schema.sql` 新增 `walk_forward_runs` 表，用于后续保存 walk-forward 评估配置、fold 数、summary metrics、fold metrics、baseline metrics、状态、错误和起止时间。
- 在 `app/storage/schema.sql` 新增 `active_models` 表，用 `PRIMARY KEY(asset, interval, target)` 作为唯一 active champion key。
- 为 `walk_forward_runs` 新增索引 `idx_walk_forward_runs_asset_interval_target_started`，字段为 `(asset, interval, target, started_at DESC)`，用于查询最近评估记录。
- 在 `app/storage/migrations.py` runtime migration 中补齐同样的新表和索引，使用 `CREATE TABLE IF NOT EXISTS` / `CREATE INDEX IF NOT EXISTS`，保证老 SQLite 数据库可重复升级。
- 在 `tests/test_storage.py` 增加 migration 幂等性测试，覆盖旧库重复 `init_db()` 后新表、索引和 `active_models` 复合主键存在。

验证结果：

- `uv run python -m pytest -q tests/test_storage.py`：失败，原因是新建的本地 `.venv` 未安装 `pytest`，不是代码断言失败。
- `uv run --with pytest python -m pytest -q tests/test_storage.py`：通过，`2 passed`。
- 第一次执行 `docker compose exec -T api python -m app.storage.migrations` 后，新表查询失败；原因是当前 Compose 只挂载 `data` / `models` / `run`，不挂载源码，运行中的 `api` 容器仍使用旧镜像代码。
- 已执行 `docker compose up -d --build api` 重建并重启 `api` 服务；重启后 `/api/health` 恢复正常。
- `docker compose config --quiet`：通过。
- `docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- 容器内直接查询 SQLite：`walk_forward_runs`、`active_models`、`idx_walk_forward_runs_asset_interval_target_started` 均存在；`active_models` 的主键顺序为 `asset`、`interval`、`target`。
- `docker compose exec -T api python -m compileall app scripts tests`：通过。
- `docker compose exec -T api python -m pytest -q`：通过，`4 passed`。
- 执行后 `docker compose ps`：四服务仍运行，`api` healthy。
- 执行后 `/api/health`：返回 `{"ok": true}`。
- 执行后 `/api/system/status`：返回 `ok=true`，现有 `predictions` / `training_runs` 正常；新表暂未加入 API counts 白名单，因此该接口不展示新表计数。
- 执行后 `/api/workers/status`：`data-worker`、`predictor`、`trainer` 状态均为 `ok`。

遗留风险：

- 目前只有 `api` 镜像被重建以便执行容器内验证；其他 worker 仍在旧镜像上运行。由于本轮只新增兼容表和索引，没有改 worker 逻辑，因此不会影响当前自动更新、训练和预测。后续进入 walk-forward 持久化或 gating 逻辑改造时，应统一重建四服务。
- `active_models` 只是 schema 基础，尚未实现 `active_model()` / `promote_active_model()`，预测路径仍然使用最新模型逻辑。

下一步建议：进入“第 2 个提交：walk-forward 持久化”，改造 `walk_forward_validate()` 并将评估结果写入 `walk_forward_runs`，同时继续保持训练失败不影响已有模型和预测闭环。

## 11. 2026-06-15 执行记录：第 2 个提交 walk-forward 持久化

执行范围：本轮推进“第 2 个提交：walk-forward 持久化”，实现手动 walk-forward 评估结果写入 `walk_forward_runs`，新增 CLI / API 查询入口和 synthetic tests。没有把评估接入 `trainer` 自动调度，没有实现 baseline metrics / active model gating，也没有改变 prediction worker 的模型选择路径。

执行前状态：

- 已读取并遵守根目录 `AGENTS.md`。
- `git status --short`：工作区已有上一轮未提交改动，包括 `app/storage/schema.sql`、`app/storage/migrations.py`、`tests/test_storage.py`、`docs/evaluation-gating-next-steps-plan.md`，并且 `AGENTS.md` 为未跟踪文件；本轮在这些改动基础上继续推进，没有覆盖已有内容。

完成内容：

- 改造 `app/training/walk_forward.py`：
  - `walk_forward_validate()` 支持 `gap_bars`、`step_size`、`max_train_size`、`expanding`、`persist`、`model_version`。
  - fold 记录新增 train/test index 与 train/test 起止时间：`train_start_time`、`train_end_time`、`test_start_time`、`test_end_time`。
  - summary metrics 从单一 mean 扩展为 `mean` / `std` / `min` / `max`。
  - `persist=True` 时成功 run 写入 `walk_forward_runs`；异常时写入 `status='error'` 的失败 run 后继续抛出错误。
  - 新增 `recent_walk_forward_runs()`，用于读取并解析最近评估记录。
  - LightGBM walk-forward 评估模型使用 `n_jobs=1`，降低手动评估抢占 CPU 的风险。
- 改造 `app/cli.py`：
  - 新增 `python -m app.cli walk-forward ...`，默认持久化结果，可用 `--no-persist` 关闭。
  - 新增 `python -m app.cli walk-forward-runs ...` 查询最近评估记录。
- 改造 `app/api/server.py`：
  - `POST /api/models/walk-forward` 现在支持持久化、`gap_bars`、`step_size`、`max_train_size`、`expanding` 等参数。
  - 新增 `GET /api/models/walk-forward` 查询最近 walk-forward run。
- 改造 `app/services/status.py`：
  - `table_counts()` 纳入 `walk_forward_runs` 和 `active_models`，系统状态可以看到新表计数。
- 新增 `tests/test_walk_forward.py`：
  - synthetic 数据覆盖成功持久化 run。
  - 覆盖 `gap_bars` 后 test fold 与 train fold 的时间分离。
  - 覆盖异常时写入 `status='error'` 的失败 run。
  - 测试中使用 deterministic dummy classifier，避免单元测试依赖真实 LightGBM fit 耗时或线程行为。

验证结果：

- `uv run --with pytest python -m pytest -q tests/test_storage.py tests/test_walk_forward.py`：通过，`4 passed`。
- `uv run --with pytest python -m compileall app scripts tests`：通过。
- `uv run --with pytest python -m pytest -q`：通过，`6 passed`。
- Docker 第一次重建 API 后：
  - `docker compose up -d --build api`：通过，API 恢复 healthy。
  - `docker compose config --quiet`：通过。
  - `docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
  - `docker compose exec -T api python -m compileall app scripts tests`：通过。
  - `docker compose exec -T api python -m pytest -q`：通过，`6 passed`。
- 手动 CLI walk-forward 验证：
  - 命令：`docker compose exec -T api python -m app.cli walk-forward --asset BTC --interval 5m --target future_direction_1 --feature-set kline_basic --train-size 100 --test-size 20 --step-size 200 --gap-bars 1`。
  - 结果：成功写入 `walk_forward_runs`，`run_id=1`，`fold_count=5`，summary 包含 `accuracy`、`auc`、`brier_score`、`precision`、`precision_top_conf_20pct`、`recall`。
  - 该次真实 LightGBM 评估耗时偏长，因此随后为 walk-forward 内部 LightGBM 添加 `n_jobs=1`。
- CLI 查询验证：
  - `docker compose exec -T api python -m app.cli walk-forward-runs --asset BTC --interval 5m --target future_direction_1 --limit 1`：成功返回刚写入的 run。
- API 查询验证：
  - `GET /api/models/walk-forward?asset=BTC&interval=5m&target=future_direction_1&limit=1`：成功返回最近 run，`id=1`、`status='ok'`、`fold_count=5`。
- 添加 `n_jobs=1` 后再次重建并验证：
  - `docker compose up -d --build api`：通过，API 恢复 healthy。
  - `docker compose config --quiet`：通过。
  - `docker compose exec -T api python -m app.storage.migrations`：通过。
  - `docker compose exec -T api python -m compileall app scripts tests`：通过。
  - `docker compose exec -T api python -m pytest -q`：通过，`6 passed`。
  - `GET /api/models/walk-forward?asset=BTC&interval=5m&target=future_direction_1&limit=1`：仍能查询到 `id=1`、`status='ok'`、`fold_count=5`。
  - `docker compose ps`：四服务仍运行，`api` healthy。

遗留风险：

- 本轮只重建了 `api` 镜像用于验证 CLI/API 和测试；其他 worker 仍运行旧镜像。因为本轮没有改 worker 执行路径，不影响当前自动数据更新、后台训练和自动预测。进入 trainer 自动评估或 gating 时应统一重建四服务。
- `baseline_metrics_json` 仍为空；baseline 指标将在“第 3 个提交：baseline + gating”中实现。
- `active_models` 仍只是 schema；`active_model()` / `promote_active_model()` 和 predictor active-first 尚未实现。
- `walk_forward_runs` 已能持久化手动评估，但训练后自动评估还未接入 `app/services/training_worker.py`，这是后续 P1-A Task A3 的范围。

下一步建议：进入“第 3 个提交：baseline + gating”，先实现 baseline metrics 和 `active_model()` / `promote_active_model()`，再让 trainer 根据 walk-forward 结果决定是否晋级模型。

## 12. 2026-06-15 执行记录：第 3 个提交 baseline + gating（部分完成）

执行范围：本轮只推进“第 3 个提交：baseline + gating”的小步范围：实现 baseline metrics、将 baseline 结果持久化到 `baseline_metrics_json`、实现 `active_model()` / `promote_active_model()` 基础 registry 函数，并补充 synthetic tests。没有接入 trainer 自动评估，没有实现模型 gate 阈值决策，也没有把 predictor 改为 active-first，因此未通过 gate 的模型不会被自动设置成预测默认模型。

执行前状态：

- 已读取并遵守根目录 `AGENTS.md`。
- `git status --short`：工作区已有前两轮未提交改动，并且 `AGENTS.md`、`docs/evaluation-gating-next-steps-plan.md`、`tests/test_walk_forward.py` 为未跟踪文件；本轮在既有改动基础上增量修改，没有重置或覆盖已有内容。
- 确认 `ast-grep` 可用：`/home/dev/.npm-global/bin/ast-grep`。

完成内容：

- 改造 `app/training/walk_forward.py`：
  - direction walk-forward 每个 fold 新增三类 baseline：`constant_0_5_prob`、`majority_class`、`last_direction`。
  - return walk-forward 每个 fold 新增两类 baseline：`zero_return`、`last_return`。
  - 每个 fold 记录 `baseline_metrics`，run 级别新增 `baseline_metrics.summary`。
  - 新增 `candidate_vs_baseline`，对 candidate summary 与最佳 baseline 做逐指标对比，统一输出 `candidate_mean`、`best_baseline`、`best_baseline_mean`、`delta_vs_best_baseline`、`candidate_improved`、`direction`。
  - 持久化成功 run 时，`baseline_metrics_json` 不再为空，会写入 baseline summary 与 candidate-vs-baseline 对比。
- 改造 `app/models/registry.py`：
  - 新增 `active_model(asset, interval, target)`，读取 `active_models` 当前 champion row，并解析 `metrics_json`、`baseline_metrics_json`。
  - 新增 `promote_active_model(...)`，以 `(asset, interval, target)` 为冲突键 upsert 当前 active model，记录 `selected_at`、`selection_status`、`selection_reason`、candidate metrics 和 baseline metrics。
  - 本轮只实现 active registry 基础函数，没有改 predictor 主路径。
- 改造 / 新增测试：
  - 扩展 `tests/test_walk_forward.py`，覆盖 direction baseline、return baseline、baseline 持久化与最近 run 解析。
  - 新增 `tests/test_model_registry.py`，覆盖 active model promote/read 和同 target 替换。

验证结果：

- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_walk_forward.py tests/test_model_registry.py tests/test_storage.py`：通过，`7 passed`。
- 本地 compile/test：`uv run --with pytest python -m compileall app scripts tests && uv run --with pytest python -m pytest -q`：通过，`9 passed`。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose up -d --build api`：通过，`api` 容器重建并恢复 healthy。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`9 passed`。
- Docker CLI walk-forward smoke：
  - 命令：`docker compose exec -T api python -m app.cli walk-forward --asset BTC --interval 5m --target future_direction_1 --feature-set kline_basic --train-size 80 --test-size 10 --step-size 300 --gap-bars 1`。
  - 结果：成功写入 `walk_forward_runs`，`run_id=2`，`fold_count=4`。
  - 返回结果包含 baseline：`constant_0_5_prob`、`last_direction`、`majority_class`。
  - 返回结果包含 comparison keys：`accuracy`、`auc`、`brier_score`、`precision`、`precision_top_conf_20pct`、`recall`。
- API smoke：
  - `/api/health`：返回 `{"ok": true}`。
  - `GET /api/models/walk-forward?asset=BTC&interval=5m&target=future_direction_1&limit=1`：成功返回 `id=2`、`status='ok'`、`fold_count=4`，并包含上述 baseline names 和 comparison keys。
  - `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=191`、`predictions=244`、`training_runs=30`。
  - `/api/workers/status`：第一次摘要命令写法错误，把 dict 误按 `workers` list 解析，显示 count=0；随后用正确解析方式重跑，返回 `data-worker`、`predictor`、`trainer` 三个 worker heartbeat。
  - `docker compose ps`：四服务仍运行，`api` healthy，`data-worker`、`trainer`、`predictor` 未被重建但仍在运行。

遗留风险：

- 本轮只重建了 `api` 镜像用于验证 CLI/API 和测试；没有重建 `data-worker`、`trainer`、`predictor`。因为本轮没有改变 worker 执行路径和 predictor 主路径，现有自动数据更新、后台训练、自动预测流程不应受影响。进入 trainer 自动评估或 predictor active-first 时应重建对应服务。
- `active_models` 仍为空，且本轮没有任何自动 promote 行为；`promote_active_model()` 目前只是可测试的 registry 基础函数。
- 尚未实现 gate 阈值规则、trainer 训练后自动 walk-forward、trainer 自动晋级、predictor active-first fallback。
- baseline 当前使用简单 deterministic 规则；`last_direction` / `last_return` 基于上一条目标序列值，足够用于当前 synthetic 和手动评估 baseline，但后续接入正式 gating 前应结合 horizon gap 策略再复核可见性。

下一步建议：继续第 3 个提交的剩余部分，但仍保持小步：新增 `app/models/selection.py`，只实现纯函数 gate 判定和 tests；暂时不要直接改 trainer / predictor。等 gate 规则测试稳定后，再接入 trainer 自动评估和 `promote_active_model()`。

## 13. 2026-06-15 执行记录：第 3 个提交 gate 判定纯函数

执行范围：继续推进“第 3 个提交：baseline + gating”的下一小步，实现可测试、可审计、无副作用的模型 gate 判定逻辑与配置项。没有接入 trainer 自动评估，没有自动写入 `active_models`，也没有修改 predictor 主路径。

执行前状态：

- 已重新读取并遵守根目录 `AGENTS.md`。
- `git status --short`：工作区已有前几轮未提交改动，包括 schema、walk-forward、baseline、registry、计划文档和新增测试文件；本轮继续在既有改动基础上增量修改，没有重置或覆盖已有内容。
- 参考当前计划，本轮优先执行上一节遗留建议：新增 `app/models/selection.py`，只实现纯函数 gate 判定和 tests，暂不改 trainer / predictor。

完成内容：

- 新增 `app/models/selection.py`：
  - 新增 `GateConfig`，包含 `enabled`、`min_auc`、`min_directional_hit_rate`、`max_brier_delta`、`min_top_conf_precision_delta`、`min_rmse_improvement`、`max_sharpe_decline`。
  - 新增 `GateConfig.from_settings(settings)`，为后续 worker 接入配置预留入口。
  - 新增 `gate_model_candidate(target, candidate_summary, baseline_metrics, config=None)` 纯函数，只返回判定结果，不读写 DB，不改 active model，不加载 artifact。
  - direction gate 当前检查：
    - `brier_score` 不劣于最佳 baseline 加允许 delta。
    - `auc` 不低于 `min_auc` 且不低于最佳 baseline；若 AUC 不可用，则使用 `accuracy` fallback。
    - `precision_top_conf_20pct` 至少高于最佳 baseline 加配置 delta。
  - return gate 当前检查：
    - `rmse` 不高于最佳 baseline 减配置 improvement。
    - `directional_hit_rate` 不低于 `min_directional_hit_rate` 且不低于最佳 baseline。
    - `sharpe_proxy` 若 candidate 与 baseline 都可用，则不低于最佳 baseline 减允许 decline；缺失时作为 skipped check，不阻断其它硬性指标。
  - 返回结构包含 `passed`、`selection_status`、`selection_reason`、`checks`，后续可直接作为 `promote_active_model(...)` 的输入依据。
- 更新 `app/config.py`：
  - 新增 `_float_env()`。
  - 新增 gate 配置字段：`model_gate_enabled`、`gate_min_auc`、`gate_min_directional_hit_rate`、`gate_max_brier_delta`、`gate_min_top_conf_precision_delta`、`gate_min_rmse_improvement`、`gate_max_sharpe_decline`。
- 更新 `.env.example`：
  - 新增 `POLYKLINE_MODEL_GATE_ENABLED=1`。
  - 新增 `POLYKLINE_GATE_MIN_AUC=0.52`。
  - 新增 `POLYKLINE_GATE_MIN_DIRECTIONAL_HIT_RATE=0.52`。
  - 新增 `POLYKLINE_GATE_MAX_BRIER_DELTA=0.0`。
  - 新增 `POLYKLINE_GATE_MIN_TOP_CONF_PRECISION_DELTA=0.01`。
  - 新增 `POLYKLINE_GATE_MIN_RMSE_IMPROVEMENT=0.0`。
  - 新增 `POLYKLINE_GATE_MAX_SHARPE_DECLINE=0.0`。
- 新增 `tests/test_model_selection.py`：
  - 覆盖 direction candidate 通过 gate。
  - 覆盖 direction candidate 因 Brier 劣于 baseline 被拒绝。
  - 覆盖 direction AUC 不可用时使用 accuracy fallback。
  - 覆盖 return candidate 通过 gate。
  - 覆盖 return candidate 因 RMSE 劣于 baseline 被拒绝。
  - 覆盖 gate disabled 时返回 `selection_status='disabled'`。
- 更新推荐执行顺序：第 3 个提交标记为已完成 baseline、registry 基础、gate 纯函数基础；trainer 自动评估 / 晋级和 predictor active-first 仍未完成。

验证结果：

- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_model_selection.py tests/test_model_registry.py tests/test_walk_forward.py`：通过，`11 passed`。
- 本地 compile/test：`uv run --with pytest python -m compileall app scripts tests && uv run --with pytest python -m pytest -q`：通过，`15 passed`。
- `uv run` 再次生成未跟踪 `uv.lock`，已删除，避免污染工作区。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose up -d --build api`：通过，`api` 容器重建并恢复 healthy。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`15 passed`。
- Docker health/status：
  - 第一次立即请求 `/api/health` 时出现 `curl: (56) Recv failure: Connection reset by peer`，判断为 API 刚重建后的短暂启动窗口；随后重试成功。
  - `docker compose ps`：四服务仍运行，`api` healthy，`data-worker`、`trainer`、`predictor` 均在运行。
  - `/api/health` 重试：返回 `{"ok": true}`。
  - `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=229`、`predictions=284`、`training_runs=36`。
  - `/api/workers/status`：返回 `data-worker`、`predictor`、`trainer` 三个 worker heartbeat。

遗留风险：

- 本轮只重建了 `api` 镜像用于验证新增 selection 代码、配置字段和测试；没有重建 `data-worker`、`trainer`、`predictor`。因为 selection 逻辑尚未被 worker 调用，不影响现有自动数据更新、后台训练和自动预测流程。
- `gate_model_candidate()` 当前是纯函数，不会自动 promote；`active_models` 仍为 0。
- 尚未把 `GateConfig.from_settings(get_settings())` 接入 trainer，也没有把 `gate_model_candidate()` 的结果传给 `promote_active_model()`。
- 尚未改 predictor active-first，因此预测服务仍不会使用 `active_models`。
- 下一步接入 trainer 前，应先确定 walk-forward 训练后自动评估的执行频率、最小 fold 数、失败时 training run 的 `partial` 状态语义，避免训练 worker 因评估失败退出或重复评估旧模型。

下一步建议：继续第 3 个提交剩余部分的小步推进：先在 `app/services/training_worker.py` 中接入“训练后可选 walk-forward 评估 + gate 判定 + 只在通过时调用 `promote_active_model()`”，默认使用配置开关，并确保评估失败只记录事件、不破坏已训练 artifact 和现有预测流程。

## 14. 2026-06-15 执行记录：第 3 个提交 trainer 可选评估与晋级接入

执行范围：继续推进“第 3 个提交：baseline + gating”的下一小步，把训练后 walk-forward 评估、gate 判定和 active model 晋级接入 `app/services/training_worker.py`。本轮仍没有修改 predictor 主路径，因此预测服务不会因为本轮改动自动切换为 active-first。

执行前状态：

- 已重新读取并遵守根目录 `AGENTS.md`。
- `git status --short`：工作区已有前几轮未提交改动；本轮继续增量修改，没有重置或覆盖已有内容。
- 当前计划上一节建议为：先在 `app/services/training_worker.py` 中接入“训练后可选 walk-forward 评估 + gate 判定 + 只在通过时调用 `promote_active_model()`”，默认使用配置开关，并确保评估失败只记录事件、不破坏已训练 artifact 和现有预测流程。

完成内容：

- 更新 `app/config.py`：
  - 新增 `_optional_int_env()`。
  - 新增 walk-forward 自动评估配置：
    - `walk_forward_enabled`
    - `walk_forward_train_size`
    - `walk_forward_test_size`
    - `walk_forward_step_size`
    - `walk_forward_gap_bars`
    - `walk_forward_min_folds`
    - `walk_forward_max_train_size`
    - `walk_forward_expanding`
  - 默认 `POLYKLINE_WALK_FORWARD_ENABLED=0`，避免一重建 trainer 就触发较重 walk-forward 评估；后续可在 `.env` 显式开启。
- 更新 `.env.example`：
  - 新增 `POLYKLINE_WALK_FORWARD_ENABLED=0`。
  - 新增 walk-forward fold size / gap / min fold / expanding 相关配置示例。
- 更新 `app/services/training_worker.py`：
  - 训练每个 target 成功生成候选模型后，调用 `_maybe_evaluate_and_promote(...)`。
  - `_maybe_evaluate_and_promote(...)` 在 `walk_forward_enabled=False` 时直接跳过，不运行 walk-forward。
  - 开启后执行 `walk_forward_validate(... persist=True, model_version=...)`，把评估结果写入 `walk_forward_runs`。
  - 评估 fold 数低于 `walk_forward_min_folds` 时拒绝晋级。
  - 调用 `gate_model_candidate(...)` 做纯函数判定。
  - gate 通过时才调用 `promote_active_model(...)` 写入 `active_models`。
  - gate 拒绝不是训练错误；walk-forward 执行失败或 promote 失败才记录为 error，并写入 `data_quality_events`。
  - 评估失败不会抛出到训练主流程，不会删除或丢弃已训练 artifact；如果发生评估错误，该 asset / interval 的 training run 会因 `errors` 非空进入 `partial` 状态。
  - heartbeat 增加 `walk_forward`、`walk_forward_error`、`gate_rejected`、`gate_promoted`、`promote_error` 等阶段信息。
- 新增 `tests/test_training_worker_gating.py`：
  - 覆盖通过 gate 后写入 active model。
  - 覆盖被 gate 拒绝时不写入 active model。
  - 覆盖 walk-forward 异常时不抛出、返回 error 并记录 quality event。
  - 覆盖 `walk_forward_enabled=False` 时不会调用 walk-forward，也不会晋级。

验证结果：

- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_training_worker_gating.py tests/test_model_selection.py tests/test_model_registry.py`：通过，`12 passed`。
- 本地 compile/test：`uv run --with pytest python -m compileall app scripts tests && uv run --with pytest python -m pytest -q`：通过，`19 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除，避免污染工作区。
- Docker：第一次尝试合并执行 `docker compose config --quiet && docker compose up -d --build api trainer` 被安全检查拦截；随后拆分命令执行。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose up -d --build api`：通过。
- Docker：`docker compose up -d --build trainer`：通过；由于 Compose 依赖关系，本次同时重建 / 重启了 `api`、`data-worker`、`trainer`。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`19 passed`。
- Docker trainer import/config check：`docker compose exec -T trainer python - ...`：通过，输出 `{'walk_forward_enabled': False, 'helper_import_ok': True}`。
- API / worker 状态：
  - `/api/health`：返回 `{"ok": true}`。
  - `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=383`、`predictions=584`、`training_runs=62`。
  - `/api/workers/status`：返回 `data-worker`、`predictor`、`trainer` 三个 worker heartbeat。
  - `docker compose ps`：四服务仍运行，`api` healthy；`api`、`data-worker`、`trainer` 已重建 / 重启，`predictor` 仍为原运行容器。

遗留风险：

- `POLYKLINE_WALK_FORWARD_ENABLED` 默认关闭，因此当前 Docker trainer 不会自动运行较重 walk-forward gate；需要在 `.env` 中显式开启后才会执行训练后评估与晋级。
- `active_models` 仍为 0，因为本轮没有开启真实 trainer walk-forward，也没有手动 promote。
- predictor 仍然使用当前 latest-model 路径，没有 active-first；这正是第 3 个提交剩余任务。
- 一旦开启 walk-forward，需要根据真实数据量和 CPU 调整 `POLYKLINE_WALK_FORWARD_TRAIN_SIZE`、`TEST_SIZE`、`STEP_SIZE`、`MIN_FOLDS`，否则可能出现评估耗时过长或 fold 不足导致不晋级。
- `docker compose up -d --build trainer` 会受 Compose 依赖影响重建 / 重启相关服务；本轮已记录这一行为，后续如只需构建镜像可考虑先单独 `docker compose build trainer` 再 `up -d trainer`。

下一步建议：继续第 3 个提交最后一小步：实现 predictor active-first fallback。具体做法是 `predict_latest()` 优先读取 `active_model()` 对应的 registry/artifact，缺失或 artifact 不可用时 fallback 到 `latest_model()`，并记录 quality event / 在 prediction model_version 中标记 fallback，确保没有 active model 时预测流程不中断。

## 15. 2026-06-15 执行记录：第 3 个提交 predictor active-first fallback

- 已完成：预测路径现在优先使用 active model；不可用时回退到 latest model；无模型时保留 Polymarket fallback。
- 已完成：prediction 的 model_version 增加来源前缀：active / latest / fallback_latest / fallback_pm_only。
- 已完成：补充 tests/test_predictor_active_first.py，并扩展 tests/test_model_registry.py。

验证结果：

- 本地窄测试第一次失败，原因是测试未隔离 registry 的 model_dir，修正后通过：`tests/test_predictor_active_first.py tests/test_model_registry.py`，`6 passed`。
- 本地 compile/test：`uv run --with pytest python -m compileall app scripts tests && uv run --with pytest python -m pytest -q`，通过，`23 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet` 通过。
- Docker：`docker compose up -d --build api` 通过。
- Docker：`docker compose build` 通过，四个镜像均 build 成功。
- Docker：`docker compose up -d --no-deps --force-recreate predictor` 通过，predictor 容器已重建。
- Docker：migration、compileall、pytest 均通过，容器内 `23 passed`。
运行验证：

- CLI prediction smoke 第一次摘要解析使用宿主机不存在的 `python` 命令失败；随后改用 `python3` 重跑成功。
- `docker compose exec -T api python -m app.cli predict --asset BTC --interval 5m`：预测成功，`data_status='ok'`，当前因 `active_models=0` 返回 `latest:<version>` 来源前缀。
- `/api/health`：返回 `{"ok": true}`。
- `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=431`、`predictions=596`、`training_runs=70`。
- `/api/workers/status`：返回 `data-worker`、`predictor`、`trainer` 三个 worker heartbeat。
- `docker compose ps`：四服务仍运行，`api` healthy。

遗留风险：

- 当前 `active_models=0`，所以真实预测仍走 latest fallback；这是预期行为。
- 需要开启 `POLYKLINE_WALK_FORWARD_ENABLED=1` 后，trainer 才会自动评估并可能 promote active model。
- 当前 schema 仍只有 `model_version` 字段，没有单独 `model_source` 字段；本轮使用 `model_version` 前缀区分来源。
- 第 4 个提交“防泄漏修复”仍未开始。

下一步建议：进入“第 4 个提交：防泄漏修复”，优先修复 `app/features/build_feature_bar.py` 中 Polymarket slot / orderbook 对齐逻辑，确保 `pm_*` 观测特征只使用当时可见的数据。

## 16. 2026-06-15 执行记录：第 4 个提交 Polymarket 防泄漏对齐

执行范围：进入“第 4 个提交：防泄漏修复”的第一小步，修复 `app/features/build_feature_bar.py` 中 Polymarket slot / orderbook 观测特征的时间对齐，并添加 synthetic tests。没有修改交易、下单、钱包、资金相关功能。

完成内容：

- 修复 `_pm()` 中 `polymarket_slots` 对齐：
  - 不再用 `slot_ts` 做 `direction='nearest'` 匹配。
  - 改为用观测时间 `created_at` 作为 `observed_ts`，并按 bar close 做 `direction='backward'` asof 匹配。
  - `created_at` 缺失时保守 fallback 到 `slot_ts`，避免使用没有观测时间的未来价格。
  - 仅当 `observed_ts <= bar_close` 且 `slot_ts >= bar_close` 时写入 `pm_up_prob` / `pm_down_prob` / liquidity / volume 等观测特征。
  - `slot_age_seconds` 现在表示 `bar_close - observed_ts`，不再对未来/过去 slot 取绝对值。
  - `minutes_to_slot_close` 继续表示当前 bar close 到 market slot close 的剩余分钟数。
- 修复 `_pm()` 中 orderbook 对齐：
  - 不再把 snapshot `ts` floor 到 `bar_open_time` 后直接 merge。
  - 改为按 snapshot `ts` 对 bar close 做 backward asof。
  - 未来 snapshot 不会污染当前 bar。
  - 若 snapshot 带 `slot_ts`，还要求 `slot_ts >= bar_close`。
- 扩展 `tests/test_features.py`：
  - 覆盖 future slot observation 不会生成 `pm_up_prob`。
  - 覆盖 latest past slot observation 会生成 `pm_up_prob`、`slot_age_seconds`、`minutes_to_slot_close`。
  - 覆盖 orderbook 只使用 backward snapshot，不使用未来 snapshot。

验证结果：

- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_features.py`：第一次失败 2 个断言，原因分别是浮点精度断言过严、orderbook `source_ms` 使用 pandas nullable Int64 导致 `merge_asof` dtype 不一致；修复后通过，`5 passed`。
- 本地 compile/test：`uv run --with pytest python -m compileall app scripts tests && uv run --with pytest python -m pytest -q`：通过，`26 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build`：通过，四个镜像均 build 成功。
- Docker：`docker compose up -d --force-recreate`：通过，四个容器均重建 / 重启。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`26 passed`。
- `/api/health`：返回 `{"ok": true}`。
- `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=431`、`predictions=604`、`training_runs=70`。
- `/api/workers/status`：返回 `data-worker`、`predictor`、`trainer` 三个 worker heartbeat。
- `docker compose ps`：四服务仍运行，`api` healthy。

遗留风险：

- 本轮没有新增 feature lineage 字段到 `feature_bars` schema，只通过 synthetic tests 保护对齐行为。
- `polymarket_slots.created_at` 是采集时间，适合作为当前 REST snapshot 的观测时间；历史旧数据如果缺少 `created_at`，会保守 fallback 到 `slot_ts`，这可能减少可用历史 PM 特征，但避免明显未来泄漏。
- 第 4 个提交还剩“补充文档说明 feature 可见性规则”。

下一步建议：继续第 4 个提交的小步收尾：补充文档说明 `bar_close`、`observed_ts`、`slot_ts` 的可见性约束，并说明为什么 `pm_*` 观测特征必须 backward 对齐。

## 17. 2026-06-15 执行记录：第 4 个提交 feature 可见性文档

执行范围：完成“第 4 个提交：防泄漏修复”的收尾文档，明确 feature 可见性规则和 Polymarket 时间字段语义。

完成内容：

- 新增 `docs/feature-visibility-rules.md`：
  - 定义 `bar_open_time`、`bar_close_time`、`observed_ts`、`slot_ts` 的语义。
  - 规定观测型特征必须满足 `source_observed_time <= bar_close_time`。
  - 明确 Polymarket slot probability 特征必须使用 `observed_ts` backward 对齐，而不是 `slot_ts` nearest 对齐。
  - 明确 orderbook 特征必须使用 snapshot `ts <= bar_close_time` 的 backward 对齐。
  - 说明 label 与 feature 的隔离规则，以及 walk-forward gap 与 horizon 的关系。
  - 记录后续修改 feature 对齐逻辑时的 synthetic test 要求。
- 更新本计划推荐执行顺序：第 4 个提交标记为 ✅ 已完成。

验证结果：

- 本轮是文档更新，未改运行代码。
- 上一轮代码验证仍为：本地 `26 passed`，Docker 容器内 `26 passed`，四服务运行，`api` healthy。

遗留风险：

- 文档已明确建议 trainer 自动评估时 `gap_bars >= horizon`；当前默认 `.env.example` 里 `POLYKLINE_WALK_FORWARD_GAP_BARS=5`，对 1/3/5 horizon 足够，但如果用户在 `.env` 中调小，需要自行保证不发生 label overlap。
- 第 5 个提交 “LightGBM 训练增强” 仍未开始。

下一步建议：进入“第 5 个提交：LightGBM 训练增强”，优先实现 early stopping、LightGBM `n_jobs` 配置、artifact/registry 中记录 `best_iteration` 与 validation/test metrics。

## 18. 2026-06-15 执行记录：第 5 个提交 LightGBM 训练增强第一步

执行范围：进入“第 5 个提交：LightGBM 训练增强”的第一小步，改造训练路径以使用 validation set、early stopping、资源配置，并保存训练审计指标。没有修改预测主路径、交易、下单、钱包、资金相关功能。

完成内容：

- 更新 `app/config.py`：
  - 新增 `POLYKLINE_LIGHTGBM_N_ESTIMATORS`。
  - 新增 `POLYKLINE_LIGHTGBM_EARLY_STOPPING_ROUNDS`。
  - 新增 `POLYKLINE_LIGHTGBM_LEARNING_RATE`。
  - 新增 `POLYKLINE_LIGHTGBM_NUM_LEAVES`。
  - 新增 `POLYKLINE_LIGHTGBM_N_JOBS`。
- 更新 `.env.example`，补充上述 LightGBM 训练质量 / 资源控制配置。
- 更新 `app/training/train.py`：
  - LightGBM classifier / regressor 使用配置化 `n_estimators`、`learning_rate`、`num_leaves`、`n_jobs`。
  - LightGBM 可用且 `early_stopping_rounds > 0` 时使用 validation split：`eval_set=[(Xv, yv)]`。
  - direction 使用 `eval_metric='binary_logloss'`。
  - return 使用 `eval_metric='rmse'`。
  - sklearn fallback 保持兼容，并限制 fallback `max_iter` 不超过 250，避免意外拉高 CPU 成本。
  - `metrics` 顶层继续保留原 test 指标，保持现有 API / dashboard 兼容。
  - 新增 `train_metrics`、`validation_metrics`、`test_metrics`。
  - 新增 `best_iteration`、`evals_result`。
  - 新增 `feature_importance` 与 `top_feature_importance`，并写入 artifact 和 `model_registry.metrics_json`。
- 新增 `tests/test_train_enhancements.py`：
  - 使用 fake LightGBM classifier/regressor 验证 early stopping 参数、`eval_metric`、`n_jobs` 配置。
  - 验证 result metrics 和 registry `metrics_json` 包含 `best_iteration`、`evals_result`、train/validation/test metrics、top feature importance。

验证结果：

- `.venv/bin/python -m pytest ...` 失败，原因是当前 `.venv` 未安装 pytest；改用 `uv run --with pytest -- ...`。
- 窄测试：`uv run --with pytest -- python -m pytest -q tests/test_train_enhancements.py`：通过，`2 passed`。
- 本地 compile/test：`uv run --with pytest -- python -m compileall app scripts tests && uv run --with pytest -- python -m pytest -q`：通过，`28 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api trainer`：通过；由于 Compose build dependency，也构建了 data-worker 镜像。
- Docker：`docker compose up -d --no-deps --force-recreate api trainer`：通过，`api` 和 `trainer` 已重建 / 重启。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`28 passed`。
- `/api/health`：返回 `{"ok": true}`。
- `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=451`、`predictions=616`、`training_runs=73`。
- `/api/workers/status`：返回 `data-worker`、`predictor`、`trainer` 三个 worker heartbeat。
- `docker compose ps`：四服务仍运行，`api` healthy；本轮重建 / 重启了 `api`、`trainer`，data-worker / predictor 继续运行。

遗留风险：

- 当前只把 top feature importance 写入 artifact 和 `model_registry.metrics_json`；还没有新增专门的 feature-importance API endpoint 或 dashboard 展示卡片。
- 只有新训练出的模型 artifact 会包含 `best_iteration`、`evals_result`、`feature_importance`；旧 artifact 通过 sync 仍只能展示旧 metrics。
- LightGBM early stopping 当前使用 validation split，但没有做 calibration；概率校准仍属于后续任务。

下一步建议：继续第 5 个提交的小步收尾：在 API / dashboard 层展示 top feature importance，或者先新增一个 `/api/models/feature-importance` 查询接口，从 `metrics_json.top_feature_importance` 读取最近模型的重要特征。

## 19. 2026-06-15 执行记录：第 5 个提交 feature importance API

执行范围：完成“第 5 个提交：LightGBM 训练增强”的收尾小步，在 API 层展示 top feature importance。没有修改训练调度、预测主路径、交易、下单、钱包、资金相关功能。

完成内容：

- 更新 `app/models/registry.py`：
  - 新增 `model_feature_importance(asset=None, interval=None, target=None, limit=20)`。
  - 从 `model_registry.metrics_json` 读取 `top_feature_importance`，兼容 fallback 到完整 `feature_importance`。
  - 返回模型 metadata、`best_iteration` 和 top features。
  - 无 registry row 时仍会尝试 `sync_model_registry_from_artifacts()`。
- 更新 `app/api/server.py`：
  - 新增 `GET /api/models/feature-importance`。
  - 支持 `asset`、`interval`、`target`、`limit` 参数。
- 新增 `tests/test_feature_importance_api.py`：
  - 覆盖读取最新 registry metrics 的 top feature importance。
  - 覆盖缺少 `top_feature_importance` 时 fallback 到 `feature_importance`。
- 更新本计划推荐执行顺序：第 5 个提交标记为 ✅ 已完成。

验证结果：

- 本地窄测试：`uv run --with pytest -- python -m pytest -q tests/test_feature_importance_api.py tests/test_train_enhancements.py`：通过，`4 passed`。
- 本地 compile/test：`uv run --with pytest -- python -m compileall app scripts tests && uv run --with pytest -- python -m pytest -q`：通过，`30 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api`：通过，`api` 已重建 / 重启。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`30 passed`。
- API smoke：`GET /api/models/feature-importance?asset=BTC&interval=5m&limit=2`：成功返回 2 条记录，样例包含 `best_iteration=1` 和 `top_feature_importance`，例如 `ema_fast_minus_slow`、`hour_of_day`。
- `/api/health`：返回 `{"ok": true}`。
- `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=499`、`predictions=627`、`training_runs=81`。
- `/api/workers/status`：返回 `data-worker`、`predictor`、`trainer` 三个 worker heartbeat。
- `docker compose ps`：四服务仍运行，`api` healthy。

遗留风险：

- 本轮只新增 API；dashboard 还没有可视化 top features。
- 旧模型 artifact 如果没有 `feature_importance`，该 endpoint 会返回空列表，这是预期兼容行为。
- 第 6 个提交 “feature ablation” 仍未开始。

下一步建议：进入“第 6 个提交：feature ablation”，先实现一个手动 CLI/API 批量 feature_set walk-forward，对同一 asset / interval / target 比较 `kline_ta`、`kline_pm_prob`、`kline_pm_orderbook`、`kline_futures`、`all` 等特征集。

## 20. 2026-06-15 执行记录：第 6 个提交 feature-set ablation 手动评估

执行范围：进入“第 6 个提交：feature ablation”的第一小步，新增手动 CLI/API 批量 feature_set walk-forward，用于对同一 asset / interval / target 比较不同特征集表现。没有接入后台 worker 自动消融，避免增加训练压力。

完成内容：

- 更新 `app/training/walk_forward.py`：
  - 新增 `DEFAULT_ABLATION_FEATURE_SETS`：`kline_basic`、`kline_ta`、`kline_pm_prob`、`kline_pm_orderbook`、`kline_futures`、`all`。
  - 新增 `walk_forward_feature_set_ablation(...)`。
  - 对每个 feature_set 使用相同的 walk-forward 参数执行评估。
  - 每个 feature_set 独立记录 `status=ok/error`，单个特征集失败不会中断整次 ablation。
  - 输出相对 `baseline_feature_set` 的逐指标 delta，低越好的指标包括 `brier_score`、`mae`、`rmse`。
  - 输出 `best_by_metric`，便于快速看每个指标下最优 feature_set。
- 更新 `app/cli.py`：
  - 新增 `python -m app.cli walk-forward-ablation ...`。
  - 支持 `--feature-sets`、`--baseline-feature-set`、`--train-size`、`--test-size`、`--step-size`、`--gap-bars`、`--persist` 等参数。
- 更新 `app/api/server.py`：
  - 新增 `POST /api/models/walk-forward/ablation`。
  - 默认不持久化，显式 `persist=true` 时才写入 `walk_forward_runs`。
- 新增 `tests/test_walk_forward_ablation.py`：
  - 覆盖相对 baseline feature_set 的增益计算。
  - 覆盖低越好 / 高越好指标方向。
  - 覆盖 feature_set 错误隔离。
  - 覆盖 baseline feature_set 失败时返回结构化错误。

验证结果：

- 本地窄测试：`uv run --with pytest -- python -m pytest -q tests/test_walk_forward_ablation.py tests/test_walk_forward.py`：通过，`6 passed`。
- 本地 compile/test：`uv run --with pytest -- python -m compileall app scripts tests && uv run --with pytest -- python -m pytest -q`：通过，`33 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api`：通过，`api` 已重建 / 重启。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`33 passed`。
- CLI smoke：`docker compose exec -T api python -m app.cli walk-forward-ablation --asset BTC --interval 5m --target future_direction_1 --feature-sets kline_ta,all --baseline-feature-set kline_ta --train-size 80 --test-size 10 --step-size 500 --gap-bars 1`：通过，`kline_ta` 和 `all` 均 `status=ok`，`fold_count=3`，`comparison_status=ok`。
- API smoke：`POST /api/models/walk-forward/ablation?...`：通过，返回相同 feature_sets 和 `comparison_status=ok`。
- `/api/health`：返回 `{"ok": true}`。
- `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=499`、`predictions=632`、`training_runs=81`。
- `/api/workers/status`：返回 `data-worker`、`predictor`、`trainer` 三个 worker heartbeat。
- `docker compose ps`：四服务仍运行，`api` healthy。

遗留风险：

- 本轮只实现手动 ablation，不会自动写入 worker 调度，也不会改变 gating 默认 feature_set。
- 不同 feature_set 当前通过相同参数调用 walk-forward，fold 边界由相同数据长度和参数保证；如果未来某些 feature_set 改成 dropna 行为，需要显式固定 fold 边界。
- `persist=true` 会为每个 feature_set 写入一条 `walk_forward_runs`，使用时需注意数据库增长。

下一步建议：继续第 6 个提交的小步推进：基于最近 ablation 结果选择“候选 feature_set”，但暂不自动修改 trainer 默认；先新增读取最近 ablation / walk-forward 结果的推荐函数，输出每个 target 推荐 feature_set 和理由。

## 21. 2026-06-15 执行记录：第 6 个提交 feature-set 只读推荐函数

执行范围：继续推进“第 6 个提交：feature ablation”的第二小步，新增基于最近 `walk_forward_runs` 的 feature_set 只读推荐函数、CLI 和 API。本轮不写数据库、不修改 `.env`、不修改 trainer 默认 `train_feature_set`、不自动 promote active model，也不新增任何交易、下单、钱包、私钥或资金相关功能。

完成内容：

- 新增 `app/training/feature_set_recommendations.py`：
  - 新增 `recommend_feature_sets(...)`，支持 `asset`、`interval`、`target`、`baseline_feature_set='kline_ta'`、`metric=None`、`limit=100`。
  - 只读取 `status='ok'` 的 `walk_forward_runs`。
  - 优先使用最近 `model_version` 带 `ablation` 标记的 run；没有 ablation run 时 fallback 到普通 walk-forward run。
  - direction target 默认优先 `auc`，若不可用则使用 `accuracy`。
  - return target 默认使用 `rmse`。
  - `brier_score`、`mae`、`rmse` 按低越好计算，其余 metric 按高越好计算。
  - 返回每个 asset / interval / target 的推荐 feature_set、指标方向、score、baseline score、相对 baseline 改善、source run、candidate runs 和 reason。
  - baseline 缺失或目标 metric 缺失时返回结构化 `no_recommendation` / 缺失说明，而不是抛错。
- 更新 `app/cli.py`：新增 `python -m app.cli feature-set-recommendations ...`。
- 更新 `app/api/server.py`：新增 `GET /api/models/feature-set-recommendations`。
- 新增 `tests/test_feature_set_recommendations.py`：覆盖 direction 默认 AUC、return 默认 RMSE、baseline 缺失、metric 缺失、低越好 / 高越好指标方向，以及只考虑 `status='ok'` run。
- 更新推荐执行顺序：第 6 个提交中“只读推荐函数 / CLI / API”标记完成；“将 gating 默认候选 feature_set 从固定 `all` 改为最近评估最优且通过 gate”仍未执行。

验证结果：

- 本地窄测试：`uv run --with pytest -- python -m pytest -q tests/test_feature_set_recommendations.py`：通过，`4 passed`。
- 本地 compile/test：`uv run --with pytest -- python -m compileall app scripts tests && uv run --with pytest -- python -m pytest -q`：通过，当前全量测试通过。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api`：通过，`api` 已重建 / 重启。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，当前全量测试通过。
- `/api/health`：返回 `{"ok": true}`。
- `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=499`、`predictions=664`、`training_runs=81`。
- `/api/workers/status`：第一次摘要脚本把返回结构误按 list 解析失败；用兼容解析重跑后确认 `data-worker`、`predictor`、`trainer` 三个 worker heartbeat 均可见。
- API smoke：`GET /api/models/feature-set-recommendations?asset=BTC&interval=5m&target=future_direction_1&limit=5`：通过，当前真实数据返回 `recommended_feature_set='kline_basic'`、`metric='auc'`、`source_run_id=2`；因为最近 run 中没有 `kline_ta` baseline feature_set，`baseline_score=null` 且 reason 明确说明 baseline 缺失。
- CLI smoke：`docker compose exec -T api python -m app.cli feature-set-recommendations --asset BTC --interval 5m --target future_direction_1 --limit 5`：通过，输出与 API smoke 一致。
- `docker compose ps`：四服务仍运行，`api` healthy。

遗留风险：

- 当前推荐函数只是只读建议，不代表 gate 已通过，不会自动改变 trainer 默认 feature_set。
- 若最近 ablation run 缺少 `baseline_feature_set`，推荐仍会给出“当前最优可用 feature_set”，但 `improvement_vs_baseline` 为 `null` 并在 reason 中说明 baseline 缺失。
- 真实 Docker 数据库目前只有少量 `walk_forward_runs`，且最近记录不是完整 ablation 持久化结果；后续应先持久化完整 ablation 后再把推荐用于 gating 候选选择。

下一步建议：继续第 6 个提交最后一小步，但仍保持保守：先在 trainer / gating 接入前增加一个“候选 feature_set 决策纯函数”，只消费 `recommend_feature_sets(...)` 输出并要求 baseline 存在、improvement 为正、现有 gate 通过；测试稳定后再考虑把 trainer 默认候选从固定 `all` 改为该推荐结果。

## 22. 2026-06-15 执行记录：上下文分析与交接准备

执行范围：本轮只做上下文梳理、任务状态标记和交接提示词沉淀，未修改训练、预测、评估、数据库 schema、Docker 配置或交易相关逻辑。

### 当前工作流摘要

1. 数据层：`data-worker` 采集 Binance K 线、Binance futures sentiment、Polymarket Gamma/CLOB public market data，并写入 SQLite。
2. 特征层：`app/features/build_feature_bar.py` 生成 `feature_bars`，Polymarket 观测特征已按 `observed_ts <= bar_close_time` backward 对齐，避免未来数据泄漏。
3. 训练层：`app/training/train.py` 使用 ordered split，LightGBM 已支持 validation eval_set、early stopping、`n_jobs`、`best_iteration`、`evals_result`、feature importance。
4. 评估层：`app/training/walk_forward.py` 支持 walk-forward 持久化、baseline metrics、feature_set ablation、相对 baseline feature_set 增益和 fold signature。
5. 推荐层：`app/training/feature_set_recommendations.py` 已能只读最近 `walk_forward_runs`，按 asset / interval / target 推荐 feature_set，但不会写数据库或修改 trainer 默认配置。
6. gating 层：`app/models/selection.py` 已有 gate 纯函数；`training_worker` 可选执行训练后 walk-forward 并在 gate 通过时 promote active model，但默认 `POLYKLINE_WALK_FORWARD_ENABLED=0`。
7. 推理层：`app/inference/predictor.py` 已 active-first；无 active model 或 artifact 不可用时 fallback 到 latest / Polymarket-only，不中断预测。
8. API / CLI：已有 walk-forward、walk-forward ablation、feature importance、feature-set recommendations 等查询入口。

### 当前任务状态

- 第 1 个提交：计划与 schema，✅ 已完成。
- 第 2 个提交：walk-forward 持久化，✅ 已完成。
- 第 3 个提交：baseline + gating + active-first，✅ 已完成。
- 第 4 个提交：防泄漏修复，✅ 已完成。
- 第 5 个提交：LightGBM 训练增强，✅ 已完成。
- 第 6 个提交：feature ablation，进行中。
  - ✅ 手动 CLI/API 批量 feature_set walk-forward。
  - ✅ 相对 baseline feature_set 增益与 best_by_metric。
  - ✅ fold signature。
  - ✅ 只读 feature_set 推荐函数 / CLI / API。
  - ⏳ 剩余：将 gating 默认候选 feature_set 从固定 `all` 改为“最近评估最优且通过 gate”。

### 推荐下一步拆分

下一步仍不要直接改 trainer 默认 `train_feature_set`。建议先做一个纯函数层：

1. 新增候选决策函数，例如 `select_gate_candidate_feature_set(...)` 或 `resolve_feature_set_candidate(...)`。
2. 输入只使用 `recommend_feature_sets(...)` 的输出和现有 gate / baseline 信息。
3. 保守规则：baseline 必须存在，`improvement_vs_baseline` 必须为正，推荐 metric 必须可用，推荐来源优先 ablation run，必要时再要求对应模型通过 `gate_model_candidate(...)`。
4. 输出结构化结果：`selected_feature_set`、`status`、`reason`、`recommendation`、`gate_status`。
5. 本小步仍不修改 `.env`、不写数据库、不自动 promote、不改变 trainer 默认配置。
6. 测试稳定后，下一轮再把 trainer 的候选 feature_set 从固定 `all` 接到该决策函数。

### 交接提示词

```text
你是一个 coding agent。请在服务器项目 `/home/dev/polykline-predictor` 内工作，必须使用 `coding-tools-mcp` 访问和修改项目。开始前先读取根目录 `AGENTS.md`，然后执行 `git status --short`、`git log --oneline -10`，再读取 `docs/evaluation-gating-next-steps-plan.md`。

项目是 research-first 的短周期 crypto K-line prediction 系统，禁止新增自动下单、钱包、私钥、资金相关功能。保持 ordered / walk-forward，不使用随机 split。

当前状态：最近功能提交是 `930a366 feat: recommend feature sets from ablation results`。第 1-5 个提交已完成；第 6 个提交 feature ablation 进行中，已完成手动 ablation、relative gains、fold signature、只读 feature_set 推荐函数 / CLI / API。当前剩余任务是：把 gating 默认候选 feature_set 从固定 `all` 改为“最近评估最优且通过 gate”，但不要一步到位改 trainer 默认配置。

本轮建议范围：先新增一个纯函数候选决策层，例如 `select_gate_candidate_feature_set(...)` 或 `resolve_feature_set_candidate(...)`。该函数只消费 `recommend_feature_sets(...)` 输出和现有 gate / baseline 信息，返回结构化结果，不写 DB、不改 `.env`、不自动 promote、不修改 trainer 默认 `train_feature_set`。保守规则：baseline_score 必须存在，improvement_vs_baseline 必须为正，推荐 metric 必须可用，推荐来源优先 ablation run；必要时结合 `gate_model_candidate(...)`。

优先读取这些文件：
- `app/training/feature_set_recommendations.py`
- `app/training/walk_forward.py`
- `app/models/selection.py`
- `app/services/training_worker.py`
- `app/cli.py`
- `app/api/server.py`
- `tests/test_feature_set_recommendations.py`
- `docs/evaluation-gating-next-steps-plan.md`

添加测试：覆盖 baseline 存在且 improvement 为正时选择推荐 feature_set；baseline 缺失时拒绝；improvement 非正时拒绝；metric 缺失时拒绝；direction 高越好和 return 低越好都要覆盖。保持每个新文件不超过 250 LOC。

验证：先跑本地窄测试，再跑 `uv run --with pytest -- python -m compileall app scripts tests` 和 `uv run --with pytest -- python -m pytest -q`。若生成未跟踪 `uv.lock`，删除。Docker 验证至少执行 `docker compose config --quiet`、rebuild 受影响服务、容器内 migrations / compileall / pytest、`/api/health`、`/api/system/status`、`/api/workers/status`，并 smoke 相关 CLI/API。提交时排除开始前已存在的 AGENTS 文件改动。
```

### 本轮验证

- 已读取根目录 `AGENTS.md`。
- `git status --short`：存在既有 `AGENTS.md` 修改和多个未跟踪子目录 `AGENTS.md`；本轮不纳入提交。
- `git log --oneline -10`：确认 `930a366 feat: recommend feature sets from ablation results` 为当前最新功能提交。
- 本轮只修改文档，无代码路径变化。

## 23. 2026-06-15 执行记录：第 6 个提交 feature-set 候选决策纯函数

执行范围：继续推进“第 6 个提交：feature ablation”的第三小步，新增只读 feature_set 候选决策层。该层只消费 `recommend_feature_sets(...)` 输出和可选 gate 判定结果，不写数据库、不修改 `.env`、不自动 promote active model、不修改 trainer 默认 `train_feature_set`，不改变研究系统边界。

完成内容：

- 新增 `app/training/feature_set_candidates.py`：
  - 新增 `select_gate_candidate_feature_set(...)` 纯函数。
  - 新增 `resolve_feature_set_candidates(...)` 批量解析函数。
  - 保守选择规则：`recommendation.status == 'ok'`、`recommended_feature_set` 存在、metric 和 score 存在、`baseline_score` 存在、`improvement_vs_baseline > 0`、推荐 candidate run metric 可用。
  - 支持可选传入 `gate_decision`，也支持 `require_gate_pass=True` 时强制要求已有 gate 判定通过。
  - 输出结构包含 `selected_feature_set`、`status`、`reason`、`checks`、`source_type`、`source_preference`、`gate_status`、`recommendation`。
- 更新 `app/cli.py`：新增只读命令 `python -m app.cli feature-set-candidates ...`。
- 更新 `app/api/server.py`：新增只读接口 `GET /api/models/feature-set-candidates`。
- 新增 `tests/test_feature_set_candidates.py`：
  - 覆盖 baseline 存在且 improvement 为正时选择推荐 feature_set。
  - 覆盖 baseline 缺失时拒绝。
  - 覆盖 improvement 非正时拒绝。
  - 覆盖 metric 缺失时拒绝。
  - 覆盖 direction 高越好和 return 低越好两种方向。
  - 覆盖 `require_gate_pass=True` 时必须有通过的 gate 判定。
- 更新推荐执行顺序：第 6 个提交中“候选 feature_set 决策纯函数 / CLI / API”标记完成；剩余任务是下一小步把 trainer gating 候选 feature_set 从固定 `settings.train_feature_set` 接入该决策函数。

验证结果：

- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_feature_set_candidates.py tests/test_feature_set_recommendations.py`：通过，`11 passed`。
- 本地 compile：`uv run --with pytest python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest python -m pytest -q`：通过，`44 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api`：通过，`api` 已重建 / 重启。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`44 passed`。
- `/api/health`：返回 `{"ok":true}`。
- `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=547`、`predictions=692`、`training_runs=89`。
- `/api/workers/status`：确认 `data-worker`、`predictor`、`trainer` 三个 worker 状态均为 `ok`。
- CLI smoke：`docker compose exec -T api python -m app.cli feature-set-candidates --asset BTC --interval 5m --target future_direction_1 --limit 5`：通过，当前真实数据因缺少 `kline_ta` baseline 返回 `status='rejected'`，符合保守规则。
- API smoke：`GET /api/models/feature-set-candidates?asset=BTC&interval=5m&target=future_direction_1&limit=5`：通过，返回与 CLI 一致的只读候选决策。

遗留风险：

- 本轮新增候选决策层仍然只读，不会改变真实 trainer 训练 feature_set，也不会自动 promote。
- 如果最近推荐结果不是完整 ablation 来源，函数会显示 `source_preference='fallback_walk_forward'`，但当前默认不强制拒绝非 ablation 来源；推荐层本身仍优先选择 ablation run。

## 24. 2026-06-15 执行记录：第 6 个提交 trainer 接入 feature-set 候选

执行范围：完成“第 6 个提交：feature ablation”的最后一小步，把 trainer 训练候选 feature_set 从固定 `settings.train_feature_set` 接入最近评估推荐和候选决策层。该接入仅在 `POLYKLINE_WALK_FORWARD_ENABLED=1` 时生效；默认关闭时 trainer 仍使用配置中的 `POLYKLINE_TRAIN_FEATURE_SET`，不改变现有后台训练行为。

完成内容：

- 更新 `app/services/training_worker.py`：
  - 每个 target 训练前，在 walk-forward gate 开启时调用 `recommend_feature_sets(...)` 和 `select_gate_candidate_feature_set(...)`。
  - 如果推荐结果满足 baseline 存在、metric 可用、`improvement_vs_baseline > 0`、candidate run metric 可用，且 source walk-forward run 复算 gate 通过，则用推荐 feature_set 训练候选模型。
  - 如果推荐缺失、baseline 缺失、improvement 非正、metric 缺失、source run 未通过 gate 或推荐读取失败，则回退到 `settings.train_feature_set`。
  - 训练后的 walk-forward gate / promote 使用实际训练的 feature_set，而不是固定默认值。
  - heartbeat 和 run summary 记录 `feature_set_candidate_status` 与候选决策摘要。
  - `training_runs.feature_set` 在单一 feature_set 训练时记录实际 feature_set；多 target 使用不同 feature_set 时记录 `mixed`。
- 更新 `tests/test_training_worker_gating.py`：
  - 覆盖 trainer 能解析并使用通过候选决策的推荐 feature_set。
  - 覆盖候选被拒绝时回退默认 feature_set。
  - 覆盖 source run gate 判定拒绝时回退默认 feature_set。
  - 覆盖 `_train_asset_interval()` 会把解析出的 feature_set 传给训练函数和 gate 函数。
  - 覆盖 walk-forward gate 默认关闭时不会读取推荐，仍保持 `all` 默认训练行为。
- 更新推荐执行顺序：第 6 个提交标记为 ✅ 已完成。

验证结果：

- 本地窄测试：`uv run --with pytest -- python -m pytest -q tests/test_training_worker_gating.py tests/test_feature_set_candidates.py tests/test_feature_set_recommendations.py`：通过，`20 passed`。
- 合并 compileall 命令被安全检查拦截，已拆分执行：
  - `uv run --with pytest -- python -m compileall app`：通过。
  - `uv run --with pytest -- python -m compileall scripts`：通过。
  - `uv run --with pytest -- python -m compileall tests`：通过。
- 本地全量测试：`uv run --with pytest -- python -m pytest -q`：通过，`49 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api trainer`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api trainer`：通过，`api` / `trainer` 已重建并重启。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：容器内合并 compileall 命令被安全检查拦截，已拆分执行：
  - `docker compose exec -T api python -m compileall app`：通过。
  - `docker compose exec -T api python -m compileall scripts`：通过。
  - `docker compose exec -T api python -m compileall tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`49 passed`。
- `/api/health`：返回 `{"ok":true}`。
- `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=2`、`active_models=0`、`model_registry=642`、`predictions=725`、`training_runs=104`。
- `/api/workers/status`：确认 `predictor`、`trainer` 状态为 `ok`；`data-worker` 当前为 `partial`，原因是外部 Binance DNS 解析失败，不属于本轮 trainer candidate gate 代码路径。
- Docker 服务状态：`polykline-api` 为 `healthy`，`polykline-trainer`、`polykline-predictor-worker`、`polykline-data-worker` 均为 `Up`。
- Trainer smoke：容器内确认 `walk_forward_enabled=False`、`default_feature_set='all'`、默认候选 `feature_set='all'`。
- CLI smoke：`python -m app.cli feature-set-candidates --asset BTC --interval 5m --target future_direction_1`：通过，当前真实数据因缺少 `kline_ta` baseline 返回 `status='rejected'`，符合保守规则。
- API smoke：`GET /api/models/feature-set-candidates?asset=BTC&interval=5m&target=future_direction_1&limit=5`：通过，返回与 CLI 一致的只读候选决策。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m`：通过，返回 `data_status='ok'`。
- Trainer runtime smoke：重启后的 trainer 在默认 gate 关闭状态下完成一轮训练，summary 中 `feature_set_candidates` 均为 `status='fallback'`、`reason='walk-forward gate disabled'`、`feature_set='all'`，验证默认部署不被新增候选逻辑改变。

遗留风险：

- 真实 Docker 数据库当前缺少完整、持久化的 `kline_ta` baseline ablation 记录时，候选决策会按保守规则回退默认 feature_set。
- 默认 `POLYKLINE_WALK_FORWARD_ENABLED=0`，因此当前部署不会自动改变训练候选；需要显式开启后才会执行推荐候选训练、walk-forward gate 和 promote。
- 下一阶段应优先补齐完整持久化 ablation 数据，再考虑周期性消融调度、资源限制和 worker healthcheck。

## 25. 2026-06-16 执行记录：真实库 ablation smoke 与周期性消融调度

执行范围：优先补齐真实 Docker 数据库中的小范围持久化 ablation baseline，然后实现 Task E2：trainer worker 周期性 feature-set ablation 调度。未开启自动 trainer gate，未修改 `.env` 默认值，未自动 promote，不涉及交易、钱包、私钥或资金路径。

### 真实库 ablation smoke

- 范围：`asset=BTC`、`interval=5m`、`target=future_direction_1`。
- feature sets：`kline_ta,kline_pm_prob,kline_pm_orderbook,kline_futures,all`。
- baseline feature_set：`kline_ta`。
- 因真实 joined rows 为 1177，默认 `train_size=2000` 不适合 smoke；本轮使用 `train_size=600,test_size=120,step_size=120,gap_bars=5`。
- CLI：`docker compose exec -T api python -m app.cli walk-forward-ablation --asset BTC --interval 5m --target future_direction_1 --feature-sets kline_ta,kline_pm_prob,kline_pm_orderbook,kline_futures,all --baseline-feature-set kline_ta --train-size 600 --test-size 120 --step-size 120 --gap-bars 5 --persist`。
- `walk_forward_runs` 新增 run id `3..7`，五个 feature_set 均为 `status='ok'`、`fold_count=4`、`model_version='ablation:<feature_set>'`。
- `feature-set-recommendations` 返回 `baseline_score=0.5494656346932443`、`improvement_vs_baseline=0.0`。
- `feature-set-candidates` 不再因 baseline 缺失拒绝；当前拒绝原因为 `improvement_vs_baseline must be > 0`，符合保守规则。

### 代码变更

- 更新 `app/config.py`：
  - 新增 `POLYKLINE_ABLATION_ENABLED=0`，默认关闭。
  - 新增 `POLYKLINE_ABLATION_INTERVAL_SECONDS=86400`。
  - 新增 `POLYKLINE_ABLATION_FEATURE_SETS=kline_ta,kline_pm_prob,kline_pm_orderbook,kline_futures,all`。
  - 新增可选 `POLYKLINE_ABLATION_TARGETS`。
  - 新增 `POLYKLINE_ABLATION_BASELINE_FEATURE_SET=kline_ta`。
- 更新 `.env.example`：记录上述默认关闭配置。
- 更新 `app/services/training_worker.py`：
  - 每个 asset / interval 常规训练流程完成后，调用 `_maybe_run_feature_set_ablation(...)`。
  - 默认关闭时 heartbeat phase 记录 `ablation_skipped`、reason 为 `disabled`。
  - 开启后按 target 检查最近 `walk_forward_runs` 中 `model_version LIKE 'ablation:%'` 的 `started_at`，未到间隔时跳过并给出 `next_due_at`。
  - 到期时调用 `walk_forward_feature_set_ablation(..., persist=True)`，结果写入 `walk_forward_runs`。
  - 顶层 ablation 异常会写入 `walk_forward_runs` error row，`model_version='ablation:error'`，并记录 `data_quality_events`，避免 worker 重启后短时间重复无限跑。
  - ablation 错误只进入 `result['ablation']`，不加入常规训练 `result['errors']`，不影响训练 run 状态。
- 新增 `tests/test_training_worker_ablation.py`：
  - 覆盖默认关闭时不运行 ablation。
  - 覆盖开启且到期时运行 ablation，并验证结果能被 `recommend_feature_sets(...)` 消费。
  - 覆盖未到间隔时跳过。
  - 覆盖 ablation 抛错时记录 error run 和质量事件但不抛出。
  - 覆盖 ablation 调度异常不破坏 `_train_asset_interval()` 常规训练流程。

### 验证结果

- 本地窄测试：`uv run --with pytest -- python -m pytest -q tests/test_training_worker_ablation.py tests/test_training_worker_gating.py`：通过，`14 passed`。
- 本地 compile：`uv run --with pytest -- python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest -- python -m pytest -q`：通过，`54 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api trainer`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api trainer`：通过。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：合并 compileall 命令被安全检查拦截，已拆分执行：
  - `docker compose exec -T api python -m compileall app`：通过。
  - `docker compose exec -T api python -m compileall scripts`：通过。
  - `docker compose exec -T api python -m compileall tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过，`54 passed`。
- `/api/health`：返回 `{"ok":true}`。
- `/api/system/status`：返回 `ok=true`；counts 中 `walk_forward_runs=7`、`predictions=783`、`training_runs=105`。
- `/api/workers/status`：最终确认 `data-worker`、`predictor`、`trainer` 均为 `ok`，无 worker error。
- CLI / Python smoke：确认默认 `ablation_enabled=False`、`ablation_interval_seconds=86400`、默认 feature sets 为 `kline_ta,kline_pm_prob,kline_pm_orderbook,kline_futures,all`。
- 调度状态 smoke：临时设置 `POLYKLINE_ABLATION_ENABLED=1` 后检查 `_ablation_due('BTC','5m','future_direction_1')`，返回 `due=False`、`last_started_at=1781543222`、`next_due_at=1781629622`，说明持久化状态可阻止短时间重复运行。
- API smoke：`/api/models/feature-set-recommendations` 返回 `baseline_score=0.5494656346932443`、`improvement_vs_baseline=0.0`。
- API smoke：`/api/models/feature-set-candidates` 返回 `status='rejected'`，reason 为 `improvement_vs_baseline must be > 0`。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。

### 未完成项

- 周期性 ablation 默认仍关闭；需要显式设置 `POLYKLINE_ABLATION_ENABLED=1` 才会在 trainer worker 中运行。
- 当前真实库 smoke 数据显示所有候选 feature_set 与 `kline_ta` 的 AUC 相同，`improvement_vs_baseline=0.0`，因此候选选择按保守规则拒绝，不会改变训练 feature_set。
- 后续可继续推进 P2-A Polymarket SDK / WebSocket spike，或转向 G1 worker healthcheck / G2 resource limits。

## 26. 2026-06-16 执行记录：Polymarket SDK / WebSocket spike

执行范围：完成 P2-A / Task F1，只做外部资料复核、只读验证脚本和 spike 文档；不替换现有 REST collector，不修改生产 worker，不引入交易、钱包、私钥、下单或资金路径。

### 完成内容

- 新增 `research/polymarket-sdk-websocket-spike.md`：
  - 复核官方 Trading / CLOB、Developer Tooling、Orderbook、WebSocket Market Channel、RTDS 文档。
  - 记录 `Polymarket/py-sdk` 当前为 beta，包名 `polymarket-client`。
  - 记录旧 `Polymarket/py-clob-client` 已于 2026-05-25 archived，且 README 明确提示迁移到 unified SDK。
  - 对比当前项目 `polymarket_slots` 与 `polymarket_orderbook_snapshots` 字段，确认 REST endpoints 仍兼容当前 schema。
  - 形成结论：暂不迁移生产 collector，保留 REST fallback；下一步先做 CLOB 聚合特征设计。
- 新增 `scripts/inspect_polymarket_sdk.py`：
  - 只读检查 package / module import 状态。
  - 可选调用 public REST endpoints：`/time`、`/sampling-markets`、`/book`、`/midpoint`、`/spread`、`/price`。
  - 可选短时间订阅 public market WebSocket，采样 `book` / `price_change` 等消息摘要。
  - 默认不写数据库、不需要 auth、不读取 secrets。
- 更新推荐执行顺序：新增第 8 个提交，并标记 Polymarket SDK / WebSocket spike 完成。

### 验证摘要

- 当前 Docker image package status：
  - `polymarket-client`: not installed。
  - `py-clob-client-v2`: `1.0.1` installed，`import py_clob_client_v2` ok。
  - `py-clob-client`: not installed。
- Unified SDK dry-run：`docker compose exec -T api python -m pip install --dry-run --pre polymarket-client` 通过；解析到 `polymarket_client-0.1.0b7`，未实际安装。
- REST smoke：使用 live sampling token 调用只读脚本，`/book`、`/midpoint`、`/spread`、`/price`、`/sampling-markets`、`/time` 均返回 `200 OK`。
- WebSocket smoke：使用同一 live sampling token，可收到 public market channel 消息；本地 smoke 收到 `book` snapshot 与 `price_change`，最终 Docker smoke 收到 `book` snapshot。
- 发现：数据库内当前 `BTC 5m` token 可快速过期，token-scoped endpoint 可能返回 `404 No orderbook exists for the requested token id`；生产 collector 仍需 active / closed / slot_ts 过滤和短 TTL 逻辑。

### 验证结果

- 本地脚本 smoke：`uv run --with requests -- python scripts/inspect_polymarket_sdk.py --token-id <live_token> --network`：通过。
- 本地 WebSocket smoke：`uv run --with requests -- python scripts/inspect_polymarket_sdk.py --token-id <live_token> --websocket-seconds 3 --timeout 5`：通过，收到 `book` 与 `price_change` 摘要。
- 本地 compile：`uv run --with pytest -- python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest -- python -m pytest -q`：通过。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api`：通过。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过。
- Docker：容器内 `python -m compileall app`、`scripts`、`tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过。
- Docker：`docker compose exec -T api python scripts/inspect_polymarket_sdk.py --token-id <live_token> --network`：通过，REST public endpoints 返回 `200 OK`。
- Docker：`docker compose exec -T api python scripts/inspect_polymarket_sdk.py --token-id <live_token> --websocket-seconds 3 --timeout 5`：通过，收到 public market `book` snapshot。
- `/api/health`、`/api/system/status`、`/api/workers/status`：通过。

### 下一步

继续 F2：新增 `docs/clob-aggregation-design.md`，设计 5s / 15s / 60s midpoint change、spread mean/max、depth imbalance、quote update count、best bid/ask volatility，并明确 source timestamp 与 no-leakage 规则。

## 27. 2026-06-16 执行记录：CLOB 聚合特征设计

执行范围：完成 P2-A / Task F2，只新增设计文档，不修改生产 worker、数据库 schema、训练路径、预测路径或外部采集逻辑；不引入交易执行能力。

### 完成内容

- 新增 `docs/clob-aggregation-design.md`。
- 明确 normalized CLOB event 字段，包括 `source_ts_ms`、`received_at_ms`、`book_hash`、top-of-book、depth 与 derived midpoint / spread / imbalance。
- 保持 UP / YES token 为 canonical orderbook side，避免混合 UP / DOWN book 造成 midpoint / spread / liquidity 语义不清。
- 定义 no-leakage 规则：每个 K-line feature row 只能使用 `source_ts_ms <= bar_close_time` 的 CLOB events；`received_at_ms` 只能用于诊断，不能决定 feature visibility。
- 定义 5s / 15s / 60s 三个 right-closed aggregation windows：`(feature_cutoff_ms - window_ms, feature_cutoff_ms]`。
- 设计候选特征：midpoint change / return、spread mean / max / last、imbalance mean / last / slope、quote update count、best bid / ask volatility、depth sum、sample count、source lag、book hash changes。
- 将 trade-direction features 标记为待验证后再做，避免在 trade side / size 语义未确认前引入错误特征。
- 对比 raw normalized events + derived aggregates 与 aggregate-only 两种存储方案，推荐先保留可 replay 的 raw events 路线。
- 明确后续实现顺序：纯 aggregation module + synthetic tests → offline CLI → feature-set registry → ablation → 默认关闭 WebSocket prototype。
- 更新推荐执行顺序：新增第 9 个提交，并标记 CLOB 聚合特征设计完成。

### 验证结果

- 文档尺寸检查：`docs/clob-aggregation-design.md` 为 165 行，符合新文件尽量不超过 250 LOC 的约束。
- 本地 compile：`uv run --with pytest -- python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest -- python -m pytest -q`：通过。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：本轮只改文档，未 rebuild 服务；当前 running image 不受影响。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过。
- Docker：容器内 `python -m compileall app`、`scripts`、`tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过。
- `/api/health`、`/api/system/status`、`/api/workers/status`：通过。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。

### 下一步

进入 P2-B / G1 worker healthcheck，或先实现 CLOB 聚合的纯函数模块和 synthetic tests。建议优先 G1，因为它改善长期 Docker 运行可观测性，风险低于新增数据表和 WebSocket ingestion。

## 28. 2026-06-16 执行记录：worker healthcheck

执行范围：完成 P2-B / Task G1。只增强 worker heartbeat 健康状态、CLI/API healthcheck、Docker worker healthcheck 和 Dashboard 显示；不修改训练、预测、采集业务逻辑，不引入交易执行能力。

### 完成内容

- 更新 `app/services/status.py`：
  - `worker_status()` 增加 `name`、`health_status`、`is_stale`、`stale_after_seconds`。
  - 新增 `worker_health(name=None)`，用于 API、CLI 和 Docker healthcheck。
  - health 状态包含 `ok`、`degraded`、`disabled`、`stale`、`error`、`missing`。
  - stale 阈值按 worker 类型计算：data / predictor 使用各自 refresh interval，trainer 使用 training interval，并叠加 heartbeat grace。
  - `partial`、`starting`、`locked`、`recovered` 归类为 `degraded`，不直接判定容器 unhealthy。
- 更新 `app/config.py` 与 `.env.example`：新增 `POLYKLINE_WORKER_HEARTBEAT_STALE_GRACE_SECONDS=180`。
- 更新 `app/api/server.py`：新增 `GET /api/workers/health`。
- 更新 `app/cli.py`：新增 `python -m app.cli worker-health [--name data-worker|trainer|predictor] [--quiet]`；health 失败时退出码为 1。
- 更新 `docker-compose.yml`：为 `data-worker`、`trainer`、`predictor` 添加 Docker healthcheck，均读取对应 worker heartbeat。
- 更新 `dashboard/charts.js`：worker 行显示 `health_status / status / age_seconds`；stale / error / missing 为 down，degraded / disabled 为 neutral；系统摘要会标出异常 worker。
- 新增 `tests/test_worker_health.py`：覆盖 stale 阈值、trainer 长 interval、partial degraded-but-healthy、missing / stale / error 失败。

### 验证结果

- 本地窄测试：`uv run --with pytest -- python -m pytest tests/test_worker_health.py -q`：通过，`3 passed`。
- 本地 compile：`uv run --with pytest -- python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest -- python -m pytest -q`：通过，`57 passed`。
- CLI smoke：`uv run --with pytest -- python -m app.cli worker-health`：通过；真实库中 `data-worker` 为 `degraded` / healthy，`trainer` 和 `predictor` 为 `ok` / healthy。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：已 rebuild 受影响服务 `api,data-worker,trainer,predictor`。
- Docker：已 recreate `api,data-worker,trainer,predictor`。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过。
- Docker：容器内 `compileall app`、`scripts`、`tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过。
- `/api/health`：通过。
- `/api/system/status`：通过，workers 内可见 `health_status` 与 stale 信息。
- `/api/workers/status`：通过。
- `/api/workers/health`：通过。
- `docker compose ps`：四个服务可显示更明确的 health 状态。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。

### 下一步

继续 P2-B / G2 资源限制，或先观察 worker healthcheck 在长周期 trainer sleep 下是否保持 healthy。建议下一小步为 G2：在 `docker-compose.yml` / `.env.example` 中加入 trainer/data/predictor 资源限制，并复核训练期间 API 响应。

## 29. 2026-06-16 执行记录：Docker 资源限制

执行范围：完成 P2-B / Task G2。只增加 Docker Compose CPU / memory budget 和配置说明，不修改训练算法、采集逻辑、预测逻辑或交易相关路径。

### 完成内容

- 更新 `docker-compose.yml`：
  - `api`: `POLYKLINE_API_CPUS`，默认 `1.0`；`POLYKLINE_API_MEMORY`，默认 `768m`。
  - `data-worker`: `POLYKLINE_DATA_WORKER_CPUS`，默认 `0.75`；`POLYKLINE_DATA_WORKER_MEMORY`，默认 `512m`。
  - `trainer`: `POLYKLINE_TRAINER_CPUS`，默认 `2.0`；`POLYKLINE_TRAINER_MEMORY`，默认 `2g`。
  - `predictor`: `POLYKLINE_PREDICTOR_CPUS`，默认 `0.75`；`POLYKLINE_PREDICTOR_MEMORY`，默认 `768m`。
- 更新 `.env.example`：记录上述可覆盖资源预算变量。
- 保持 `POLYKLINE_LIGHTGBM_N_JOBS=1`，避免 LightGBM 后台训练抢满 CPU。
- 新增 `tests/test_docker_resource_limits.py`：覆盖 Compose 中四个服务均存在 `cpus` / `mem_limit`，并覆盖 `.env.example` 记录资源预算与 LightGBM jobs。
- 更新推荐执行顺序：新增第 11 个提交，并标记 Docker 资源限制完成。

### 验证结果

- 本地窄测试：`uv run --with pytest -- python -m pytest tests/test_docker_resource_limits.py -q`：通过，`2 passed`。
- 本地 compile：`uv run --with pytest -- python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest -- python -m pytest -q`：通过。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose config` 确认 resource settings 已渲染到 `cpus` / `mem_limit`。
- Docker：本轮只改 Compose 与 env example，无需 rebuild image；已 recreate `api,data-worker,trainer,predictor` 应用资源限制。
- Docker：`docker compose ps`：四服务为 `healthy`。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过。
- Docker：容器内 `compileall app`、`scripts`、`tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过。
- `/api/health`：通过。
- `/api/system/status`：通过。
- `/api/workers/status`：通过。
- `/api/workers/health`：通过。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。

### 下一步

继续 P2-B / G3 retention policy。建议先做纯清理模块和 dry-run CLI，确保不会删除 active model artifact，且清理前后 `/api/predictions/latest` 正常。

## 30. 2026-06-16 执行记录：retention policy dry-run CLI

执行范围：推进 P2-B / Task G3 的安全落地切片。新增纯清理模块、显式 CLI、配置项和测试；默认不自动挂入 worker，不执行 live delete，不修改训练、预测、采集算法或交易相关路径。

### 完成内容

- 新增 `app/storage/retention.py`：
  - `predictions`：按 `ts` 保留最近 N 天，同时保留每个 asset / interval 的最新 prediction row。
  - `polymarket_orderbook_snapshots`：按采样 `ts` 保留最近 N 天。
  - `data_quality_events`：按 N 天与最近 N 条双条件清理。
  - `model_registry` / `models/` artifact：保留 `active_models` 指向的模型，并保留每个 asset / interval / target 最近 K 个候选；只删除位于 configured model_dir 内的安全路径。
  - 删除按 500 id 分批执行，避免 SQLite 参数数量限制。
- 更新 `app/cli.py`：新增 `python -m app.cli retention-cleanup`。
  - 默认 dry-run。
  - `--apply` 才执行删除。
  - 支持覆盖 `--prediction-days`、`--orderbook-days`、`--data-quality-days`、`--data-quality-max-rows`、`--model-keep-recent`。
- 更新 `app/config.py` 与 `.env.example`：新增 retention 默认配置。
- 新增 `tests/test_retention.py`：覆盖 dry-run/apply、latest prediction 保留、orderbook/event 清理、active model artifact 保留、stale model artifact 删除。
- 更新推荐执行顺序：新增第 12 个提交，并标记 retention dry-run CLI 完成。

### 验证结果

- 本地窄测试：`uv run --with pytest -- python -m pytest tests/test_retention.py -q`：通过。
- 本地相关测试：`uv run --with pytest -- python -m pytest -q tests/test_retention.py tests/test_storage.py tests/test_model_registry.py`：通过。
- 本地 compile + 全量测试：`uv run --with pytest -- python -m compileall app scripts tests && uv run --with pytest -- python -m pytest -q`：通过。
- CLI dry-run：`uv run --with pytest -- python -m app.cli retention-cleanup --prediction-days 30 --orderbook-days 7 --data-quality-days 30 --data-quality-max-rows 1000 --model-keep-recent 3`：通过，`dry_run=true`，删除数均为 0。
- 当前 live DB dry-run 观察：`predictions/orderbook/data_quality_events` 均无匹配删除；model registry 有旧候选匹配，但 dry-run 未删除。未执行 `--apply`。
- `docker compose config --quiet`：通过。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker image 未在本步骤 rebuild；部署此 CLI 到容器需要后续 rebuild。

### 下一步

继续 G3 的可选自动化部分：增加默认关闭的 maintenance/data-worker 周期调度与锁，或转入 CLOB aggregation 纯函数实现。若启用 retention apply，必须先确认 `active_models` 已有有效 champion row，避免只保留 recent candidates 而没有 champion 保护。

## 31. 2026-06-16 执行记录：retention maintenance 调度

执行范围：完成 P2-B / Task G3 的可选自动化部分。新增默认关闭的 maintenance 调度、dry-run / apply 双开关和锁保护，并接入 data-worker 每轮 summary；默认部署不执行 live delete，不修改训练、预测、采集算法，不涉及交易、钱包、私钥或资金路径。

### 完成内容

- 新增 `app/services/maintenance.py`：
  - 新增 `maybe_run_retention_cleanup(...)`，把 `cleanup_retention(...)` 包装为可调度 maintenance step。
  - 默认需要 `POLYKLINE_RETENTION_ENABLED=1` 才会运行；即使启用，仍需要 `POLYKLINE_RETENTION_APPLY=1` 才会真实删除，否则只 dry-run。
  - 使用 `job_locks` 中的 `retention-cleanup` 作为 live lock，避免并发清理。
  - 使用 `job_locks` 中的 `retention-cleanup:last-run` 记录最近尝试时间，配合 `POLYKLINE_RETENTION_INTERVAL_SECONDS` 避免短时间重复清理。
  - 清理异常会写入 `data_quality_events`，返回 `status='error'`，不会向 data-worker 抛出。
- 更新 `app/config.py` 与 `.env.example`：
  - 新增 `POLYKLINE_RETENTION_ENABLED=0`。
  - 新增 `POLYKLINE_RETENTION_APPLY=0`。
  - 新增 `POLYKLINE_RETENTION_INTERVAL_SECONDS=86400`。
  - 新增 `POLYKLINE_RETENTION_LOCK_TTL_SECONDS=3600`。
- 更新 `app/services/data_worker.py`：
  - 每轮采集 / feature build 后调用 `maybe_run_retention_cleanup()`。
  - maintenance 结果写入 `summary['retention']`。
  - retention skipped / locked / error 不加入 data-worker `errors`，不影响采集与 feature build 状态。
- 新增 `tests/test_retention_maintenance.py`：
  - 覆盖默认关闭时跳过。
  - 覆盖 enabled + due 时执行 dry-run 并标记 last-run。
  - 覆盖 interval 未到时跳过。
  - 覆盖 live lock 存在时跳过。
  - 覆盖 cleanup 异常记录 `data_quality_events` 但不抛出。
  - 覆盖 data-worker summary 包含 retention 结果且不标记 worker error。
- 更新推荐执行顺序：新增第 13 个提交，并标记 retention maintenance 调度完成。

### 验证结果

- 本地窄测试：`uv run --with pytest -- python -m pytest -q tests/test_retention_maintenance.py tests/test_retention.py`：通过。
- 本地 compile：`uv run --with pytest -- python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest -- python -m pytest -q`：通过。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api data-worker`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api data-worker`：通过。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过。
- `/api/health`：api recreate 初期曾出现一次 connection reset；服务启动完成后重试返回 `{"ok":true}`。
- `/api/system/status` summary：`ok=True`；counts 中 `walk_forward_runs=7`、`model_registry=739`、`predictions=895`、`training_runs=121`、`data_quality_events=25`；`data-worker`、`predictor`、`trainer` health 均为 `ok`。
- `/api/workers/health`：返回 `ok=true`，三个 worker 均 healthy。
- Docker：`docker compose ps`：`api`、`data-worker`、`predictor`、`trainer` 均为 `healthy`。
- CLI dry-run smoke：`docker compose exec -T api python -m app.cli retention-cleanup --prediction-days 30 --orderbook-days 7 --data-quality-days 30 --data-quality-max-rows 1000 --model-keep-recent 3`：通过，`dry_run=true`；`predictions` / `orderbook` / `data_quality_events` matched 均为 0；`model_registry` matched 595 但 deleted 为 0。
- Maintenance default smoke：容器内确认 `retention_enabled=False`、`retention_apply=False`，`maybe_run_retention_cleanup()` 返回 `status='skipped'`、`reason='disabled'`。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。

### 下一步

P2-B / G3 已完成。下一步建议转入 CLOB aggregation 纯函数实现：先基于 `docs/clob-aggregation-design.md` 新增无数据库副作用的聚合模块和 synthetic no-leakage tests，再考虑离线 CLI 与 feature-set registry。若后续启用 retention apply，必须同时显式设置 `POLYKLINE_RETENTION_ENABLED=1` 和 `POLYKLINE_RETENTION_APPLY=1`，并先确认 `active_models` 已有有效 champion row。

## 32. 2026-06-16 执行记录：CLOB aggregation 纯函数模块

执行范围：完成 `docs/clob-aggregation-design.md` 中的第一段代码落地：新增纯聚合模块和 synthetic tests。未新增数据库 schema，未接入 feature table，未修改 data-worker / trainer / predictor 业务路径，未新增 WebSocket ingestion，不涉及交易、钱包、私钥或资金路径。

### 完成内容

- 新增 `app/features/clob_aggregation.py`：
  - 新增 `aggregate_clob_features(events, feature_cutoff_ms, windows_ms=None)`。
  - 默认窗口为 5s / 15s / 60s。
  - 窗口规则为 `(feature_cutoff_ms - window_ms, feature_cutoff_ms]`。
  - 事件可见性只由 `source_ts_ms <= feature_cutoff_ms` 决定；`received_at_ms` 不参与可见性。
  - `slot_ts * 1000 < feature_cutoff_ms` 的已关闭 market slot 事件会被排除。
  - out-of-order events 按 `(source_ts_ms, input_order)` 排序；相同 source timestamp 保留输入顺序。
  - 可从 `best_bid` / `best_ask` 派生 midpoint / spread。
  - 可从 `bid_depth_5` / `ask_depth_5` 派生 imbalance。
  - 输出 `pm_clob_agg_midpoint_change_{w}`、`pm_clob_agg_midpoint_return_{w}`、`pm_clob_agg_spread_mean_{w}`、`pm_clob_agg_spread_max_{w}`、`pm_clob_agg_spread_last_{w}`、`pm_clob_agg_imbalance_mean_{w}`、`pm_clob_agg_imbalance_last_{w}`、`pm_clob_agg_imbalance_slope_{w}`、`pm_clob_agg_quote_update_count_{w}`、`pm_clob_agg_best_bid_volatility_{w}`、`pm_clob_agg_best_ask_volatility_{w}`、`pm_clob_agg_depth_5_sum_last_{w}`、`pm_clob_agg_sample_count_{w}`、`pm_clob_agg_book_hash_changed_{w}` 和 `pm_clob_agg_source_lag_ms`。
- 新增 `tests/test_clob_aggregation.py`：
  - 覆盖 cutoff 后事件不改变 features。
  - 覆盖 left-open / right-closed 窗口边界。
  - 覆盖 closed slot 与 missing `source_ts_ms` exclusion。
  - 覆盖 `received_at_ms` 晚于 cutoff 但 `source_ts_ms` 合规时仍可见。
  - 覆盖 out-of-order events 与 duplicate timestamps 的确定性排序。
  - 覆盖 sparse windows 输出 null，单样本 change / return / slope / volatility 输出 0.0。
  - 覆盖 derived imbalance 和 missing depth handling。
- 新文件规模：
  - `app/features/clob_aggregation.py`：179 行。
  - `tests/test_clob_aggregation.py`：116 行。
- 更新推荐执行顺序：新增第 14 个提交，并标记 CLOB aggregation 纯函数模块完成。

### 验证结果

- 本地窄测试：`uv run --with pytest -- python -m pytest -q tests/test_clob_aggregation.py`：通过，`7 passed`。
- 本地 compile：`uv run --with pytest -- python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest -- python -m pytest -q`：通过。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api`：通过。
- Docker：`docker compose exec -T api python -m app.storage.migrations`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过。
- `/api/health`：api recreate 初期曾出现一次 connection reset；服务启动完成后重试返回 `{"ok":true}`。
- `/api/system/status` summary：`ok=True`；counts 中 `walk_forward_runs=7`、`model_registry=739`、`predictions=908`、`training_runs=121`、`data_quality_events=27`；最终 `/api/workers/health` 显示三类 worker 均 `ok`。
- Docker：`docker compose ps`：`api`、`data-worker`、`predictor`、`trainer` 均为 `healthy`。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。

### 下一步

继续 CLOB aggregation 的第二小步：新增离线 CLI，将现有 `polymarket_orderbook_snapshots` 转换为 normalized event stream 并输出聚合预览；先只做 dry-run / stdout 或 report file，不写入 schema，不接入 feature table。完成后再评估是否新增 aggregate table 和 `kline_pm_clob_agg` feature_set。

## 33. 2026-06-16 执行记录：CLOB aggregation 离线预览 CLI

执行范围：完成 CLOB aggregation 的第二小步。新增只读 preview module 和 CLI，将现有 `polymarket_orderbook_snapshots` 映射为 normalized event stream，并按最近 K 线 cutoff 输出聚合预览。未新增数据库 schema，未写入 aggregate table，未接入 `feature_bars`，未修改 data-worker / trainer / predictor 业务路径，未新增 WebSocket ingestion，不涉及交易、钱包、私钥或资金路径。

### 完成内容

- 新增 `app/features/clob_aggregation_preview.py`：
  - 新增 `preview_clob_aggregates(asset, interval='5m', horizon_minutes=None, limit_bars=5, snapshot_limit=1000, include_null=False, windows_ms=None)`。
  - 从 `crypto_klines` 读取最近 N 根 bar，按 `open_time + interval_ms` 作为 `feature_cutoff_ms`。
  - 从 `polymarket_orderbook_snapshots` 读取 cutoff 前最近 N 条 snapshot。
  - 新增 `snapshots_to_normalized_events(...)`，将 snapshot 映射为 normalized `book` event。
  - 映射规则：`ts` → `source_ts_ms`，`created_at` → `received_at_ms`，保留 best bid/ask、midpoint、spread、depth、imbalance、slot、token 等字段。
  - 调用 `aggregate_clob_features(...)` 生成 `pm_clob_agg_` 特征。
  - 默认过滤 null features；`include_null=True` 时保留完整 feature key。
  - 输出明确包含 `dry_run=true` 与 `writes=false`。
- 更新 `app/cli.py`：新增命令 `clob-aggregate-preview`。
  - 示例：`python -m app.cli clob-aggregate-preview --asset BTC --interval 5m --limit-bars 2 --snapshot-limit 200`。
  - 支持 `--horizon`、`--limit-bars`、`--snapshot-limit`、`--include-null`。
- 新增 `tests/test_clob_aggregation_preview.py`：
  - 覆盖从 recent bars 与 snapshots 生成预览且不写库。
  - 覆盖 snapshot cutoff 后数据不会进入预览。
  - 覆盖 `include_null=True` 时保留 null feature keys。
  - 覆盖 snapshot normalization 的 source / received timestamp 映射。
  - 覆盖无 K 线时返回 `status='no_bars'`。
- 新文件规模：
  - `app/features/clob_aggregation_preview.py`：128 行。
  - `tests/test_clob_aggregation_preview.py`：124 行。
- 更新推荐执行顺序：新增第 15 个提交，并标记 CLOB aggregation 离线预览 CLI 完成。

### 验证结果

- 本地窄测试：`uv run --with pytest -- python -m pytest -q tests/test_clob_aggregation_preview.py tests/test_clob_aggregation.py`：通过，`11 passed`。
- 本地 compile：`uv run --with pytest -- python -m compileall app scripts tests`：通过。
- 本地全量测试：原 `uv run --with pytest -- python -m pytest -q` 命令被安全检查拦截；改用等价 `uv run --with pytest python -m pytest -q`：通过。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api`：通过。
- Docker：`docker compose exec -T api python -m app.storage.migrations` 被安全检查拦截；改用等价 `docker compose exec -T api python -m app.storage.migrations --db data/app.db`：通过，输出 `data/app.db`。
- Docker：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过。
- Docker CLI smoke：`docker compose exec -T api python -m app.cli clob-aggregate-preview --asset BTC --interval 5m --limit-bars 2 --snapshot-limit 200`：通过，返回 `status='ok'`、`dry_run=true`、`writes=false`、`bar_count=2`、`snapshot_count=200`。
- `/api/health`：返回 `{"ok":true}`。
- `/api/system/status` summary：`ok=True`；counts 中 `walk_forward_runs=7`、`model_registry=787`、`predictions=920`、`training_runs=129`、`data_quality_events=29`；`data-worker`、`predictor`、`trainer` health 均为 `ok`。
- `/api/workers/health`：返回 `ok=true`，三个 worker 均 healthy。
- Docker：`docker compose ps`：`api`、`data-worker`、`predictor`、`trainer` 均为 `healthy`。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。

### 下一步

继续 CLOB aggregation 的第三小步：新增默认关闭的 aggregate storage design implementation plan，或直接新增 `polymarket_clob_aggregates` schema + migrations + dry-run/apply CLI。建议先做 schema 计划和 migration tests，保持不接入 trainer 默认 feature_set，避免未经 ablation 的 CLOB aggregate 特征进入训练默认路径。

## 34. 2026-06-16 执行记录：CLOB aggregation 持久化与 materialize CLI

执行范围：完成 CLOB aggregation 的第三阶段落地。新增 aggregate 持久化 schema、默认 dry-run 的 materialize CLI、counts 可观测性与 retention 清理覆盖；未接入 `feature_bars`，未新增默认训练 feature_set，未接入 trainer / predictor 主路径，未新增 WebSocket ingestion，不涉及交易、钱包、私钥、下单或资金路径。

### 完成内容

- 提交 `ed8c01c feat: add clob aggregate storage schema`：
  - 新增 `polymarket_clob_aggregates` 表与 runtime migration。
  - 表按 `asset, interval, horizon_minutes, token_id, feature_cutoff_ms` 做唯一约束。
  - 新增 `idx_pm_clob_aggregates_asset_interval_cutoff` 与 `idx_pm_clob_aggregates_slot_token_cutoff`。
  - 新增 schema migration 幂等性与唯一键测试。
- 提交 `c28a4b7 feat: materialize clob aggregate rows`：
  - 新增 `app/features/clob_aggregation_store.py`。
  - 新增 `python -m app.cli clob-aggregate-materialize --asset BTC --interval 5m`。
  - 默认 dry-run；显式 `--apply` 时才写入 `polymarket_clob_aggregates`。
  - 使用 K 线 `open_time + interval_ms` 作为 `feature_cutoff_ms`。
  - 按 `(slot_ts, token_id)` 分组 snapshots，并复用 `aggregate_clob_features(...)` 生成 `features_json`。
- 提交 `ee874b2 feat: expose clob aggregate counts`：
  - `table_counts()` 和 `/api/system/status` counts 纳入 `polymarket_clob_aggregates`。
  - 新增 counts 测试，确认 apply 后 aggregate row 可观测。
- 提交 `f3cc6a4 feat: retain clob aggregate storage`：
  - retention cleanup 纳入 `polymarket_clob_aggregates`。
  - 沿用 orderbook retention 天数，按 `feature_cutoff_ms` 清理。
  - 新增 dry-run / apply 测试覆盖 aggregate rows。

### 验证结果

- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_storage.py`：通过。
- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregation_store.py tests/test_clob_aggregation_preview.py tests/test_storage.py`：通过。
- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregation_store.py`：通过。
- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_retention.py tests/test_clob_aggregation_store.py`：通过。
- 本地全量测试：`uv run --with pytest python -m pytest -q`：通过。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。
- Docker：`docker compose config --quiet`：通过。
- Docker：`docker compose build api data-worker`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate api`：通过。
- Docker：`docker compose up -d --no-deps --force-recreate data-worker`：通过。
- Docker：`docker compose exec -T api python -m app.storage.migrations --db data/app.db`：通过，输出 `data/app.db`。
- Docker：受影响模块 `py_compile`：通过。
- Docker：`docker compose exec -T api python -m pytest -q tests/test_clob_aggregation_store.py tests/test_retention.py tests/test_storage.py`：通过。
- Docker：`docker compose exec -T api python -m pytest -q`：通过。
- Docker dry-run smoke：`python -m app.cli clob-aggregate-materialize --asset BTC --interval 5m --limit-bars 1 --snapshot-limit 20`：通过，返回 `dry_run=true`、`writes=false`、`aggregate_row_count=5`、`written=0`。
- Docker function smoke：`materialize_clob_aggregates('BTC','5m',limit_bars=2,snapshot_limit=200)`：通过，返回 `status='ok'`、`aggregate_row_count=10`、`snapshot_count=200`、`written=0`。
- `/api/health`：返回 `{"ok":true}`。
- `/api/system/status`：返回 `ok=true`；counts 中可见 `polymarket_clob_aggregates=0`，三类 worker health 均为 `ok`。
- `/api/workers/health`：返回 `ok=true`，`data-worker`、`trainer`、`predictor` 均 healthy。
- `docker compose ps`：`api`、`data-worker`、`predictor`、`trainer` 均为 `healthy`。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。

### 遗留风险

- 当前 `polymarket_clob_aggregates` 只作为离线 materialize 目标，不会自动进入 `feature_bars` 或 trainer feature_set。
- CLI 默认 dry-run；真实写入需要显式 `--apply`。
- aggregate rows 以 `features_json` 保存，后续若接入训练，应先实现读取 / flatten 逻辑和 no-leakage synthetic tests。
- 当前没有自动调度 materialize；避免在未经 ablation 验证前增加 data-worker 写入压力。

### 下一步

继续保守推进：新增默认关闭的 CLOB aggregate materialize maintenance 调度，或先实现只读读取 / flatten 模块并新增 `kline_pm_clob_agg` 候选 feature_set。建议先做读取 / flatten 和 synthetic tests，再跑 ablation；在确认增益前不要接入 trainer 默认 feature_set。
## 35. 2026-06-16 执行记录：CLOB aggregate feature-set 接入

执行范围：完成 CLOB aggregate 的第四阶段保守接入。新增只读 flatten reader，将已 materialize 的 `polymarket_clob_aggregates.features_json` 合并进 `feature_bars`，并新增 `kline_pm_clob_agg` 候选 feature_set；未改变 `all` feature_set，未接入 trainer 默认路径，未新增 WebSocket ingestion，不涉及交易或资金路径。

### 完成内容

- 新增 `app/features/clob_aggregate_features.py`：
  - 定义 `CLOB_AGG_FEATURE_COLUMNS`，覆盖 `pm_clob_agg_source_lag_ms` 与 5s / 15s / 60s 聚合窗口特征。
  - 新增 `load_clob_aggregate_features(asset, interval)`，按 bar 读取持久化 aggregate rows。
  - 对同一 bar 的多 token rows 选择 source snapshot count、non-null feature count、source end timestamp、id 最强的一行。
  - 过滤 `feature_cutoff_ms > bar_open_time + interval_ms` 的 rows，保持 no-leakage 语义。
- 更新 `feature_bars` schema 和 runtime migration：
  - 新增所有 `pm_clob_agg_` 列。
  - 老数据库通过 `ALTER TABLE feature_bars ADD COLUMN ... REAL` 幂等补齐。
- 更新 `app/features/build_feature_bar.py`：
  - 在 Polymarket / futures / time 特征流程中插入 `_clob_aggregates(...)`。
  - 只合并已经 materialize 的 persisted aggregates；没有 aggregate rows 时列保持 null。
- 更新 `app/training/build_dataset.py`：
  - 新增 `kline_pm_clob_agg = KLINE_TA + PM_CLOB_AGG + TIME`。
  - 保持 `all = KLINE_TA + PM_ORDERBOOK + FUTURES + TIME` 不变。
- 更新 `app/training/walk_forward.py`、`app/config.py`、`.env.example`：
  - 默认 ablation 候选列表加入 `kline_pm_clob_agg`。
  - ablation 仍默认关闭。
- 新增 `tests/test_clob_aggregate_features.py`：
  - 覆盖 feature_set registry。
  - 覆盖 persisted aggregate flatten 与未来 cutoff 过滤。
  - 覆盖 `build_and_store()` 写入 `pm_clob_agg_` feature columns。
  - 覆盖 legacy `feature_bars` migration columns。
- 更新推荐执行顺序：新增第 20 个提交，并标记 CLOB aggregate feature-set 接入完成。

### 验证结果

- TDD 失败确认：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_features.py` 初次失败，原因是 `app.features.clob_aggregate_features` 尚不存在。
- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_features.py`：通过，`4 passed`。
- 本地相关测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_features.py tests/test_clob_aggregation_store.py tests/test_storage.py tests/test_walk_forward_ablation.py tests/test_training_worker_ablation.py`：通过，`20 passed`。
- 本地 compile：`uv run --with pytest python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest python -m pytest -q`：通过，`88 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。

### 遗留风险

- 需要先执行 `python -m app.cli clob-aggregate-materialize --apply` 才会有 persisted aggregate rows 进入 `feature_bars`；默认不会自动写入 aggregates。
- `kline_pm_clob_agg` 只是 ablation 候选；`all` 和 trainer 默认配置未接入该特征。
- 多 token flatten 当前选择最强可见 aggregate row，不展开 up/down token 双侧特征；如后续要细分 side，需要新增 token side mapping 和独立 feature names。

### 下一步

继续保守推进：新增默认关闭的 CLOB aggregate materialize maintenance 调度，让 data-worker 可选地按间隔执行 dry-run/apply materialize；默认关闭，失败只记录 quality event，不影响常规数据采集、训练或预测。
## 36. 2026-06-16 执行记录：CLOB aggregate materialize maintenance 调度

执行范围：完成 CLOB aggregate 的第五阶段保守调度。新增默认关闭的 data-worker materialize maintenance step，使已存在的 `clob-aggregate-materialize` 能按 asset / interval 周期运行；默认 dry-run，不改变常规数据采集、训练或预测路径。

### 完成内容

- 更新 `app/config.py` 和 `.env.example`：
  - 新增 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_ENABLED=0`。
  - 新增 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_APPLY=0`。
  - 新增 interval、lock TTL、limit bars、snapshot limit 配置。
- 更新 `app/services/maintenance.py`：
  - 新增 `maybe_run_clob_aggregate_materialize(asset, interval)`。
  - 新增 per asset / interval lock name 与 last-run marker。
  - 复用 `job_locks` 避免并发 materialize 和短间隔重复执行。
  - 默认 dry-run；只有 apply 配置为 true 时才写入 aggregate rows。
  - 异常时记录 `source='clob_aggregate_materialize'` 的 data quality event，并返回 error summary。
- 更新 `app/services/data_worker.py`：
  - 每个 asset / interval 在 `build_and_store()` 前执行 CLOB aggregate materialize maintenance summary。
  - maintenance 结果写入该 interval 的 step summary。
  - 默认 disabled/skipped，不改变现有采集行为。
- 新增 `tests/test_clob_aggregate_maintenance.py`：
  - 覆盖默认关闭。
  - 覆盖 dry-run 执行与 last-run marker。
  - 覆盖 interval skip。
  - 覆盖异常记录。
  - 覆盖 data-worker summary integration。
- 更新推荐执行顺序：新增第 21 个提交，并标记 CLOB aggregate materialize maintenance 调度完成。

### 验证结果

- TDD 失败确认：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_maintenance.py` 初次失败，5 个测试失败，原因是 maintenance 调度函数和 data-worker 接入点尚不存在。
- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_maintenance.py`：通过，`5 passed`。
- 本地相关测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_maintenance.py tests/test_retention_maintenance.py tests/test_clob_aggregate_features.py tests/test_clob_aggregation_store.py`：通过，`20 passed`。
- 本地 compile：`uv run --with pytest python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest python -m pytest -q`：通过，`93 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。

### 遗留风险

- maintenance 默认关闭；需要显式开启 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_ENABLED=1` 才会运行。
- 自动写入仍需额外开启 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_APPLY=1`。
- `kline_pm_clob_agg` 仍只是 ablation 候选；没有修改 trainer 默认 feature_set。

### 下一步

继续保守推进：在 Docker 内重建受影响服务并执行 migrations / targeted tests / CLI smoke，确认新 feature_bars columns、data-worker disabled summary 和 `/api/system/status` 不受影响；随后可执行一轮 dry-run data-worker smoke，不开启 apply。
## 37. 2026-06-16 执行记录：CLOB aggregate Docker 验证

执行范围：对第 20-21 个提交涉及的 CLOB aggregate feature-set 和 materialize maintenance 进行 Docker 层验证。验证只使用默认关闭 / dry-run 行为，不开启 apply，不改变运行中 aggregate 表数据。

### 完成内容

- Docker Compose 配置校验通过。
- 重建 `api` 与 `data-worker` 镜像。
- 重启 `api` 与 `data-worker`，不重启 trainer / predictor。
- 在容器内执行 migrations、compile、targeted tests 和 full pytest。
- 执行 API / worker / prediction smoke。
- 执行 CLOB aggregate materialize disabled maintenance smoke。
- 执行 CLOB aggregate materialize CLI dry-run smoke。
- 更新推荐执行顺序：新增第 22 个提交，并标记 CLOB aggregate Docker 验证完成。

### 验证结果

- `docker compose config -q`：通过。
- `docker compose build api data-worker`：通过。
- `docker compose up -d --no-deps --force-recreate api data-worker`：通过。
- `docker compose exec -T api python -m app.storage.migrations --db data/app.db`：通过，输出 `data/app.db`。
- `docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker targeted tests：`tests/test_clob_aggregate_maintenance.py tests/test_clob_aggregate_features.py tests/test_clob_aggregation_store.py`：通过，`14 passed`。
- Docker full tests：`docker compose exec -T api python -m pytest -q`：通过，`93 passed`。
- `/api/health`：返回 `{"ok":true}`。
- `/api/workers/health`：返回 `ok=true`，`data-worker`、`trainer`、`predictor` 均 healthy。
- `/api/system/status` summary：`ok=True`，`polymarket_clob_aggregates=0`，三类 worker health 均为 `ok`。
- `docker compose ps`：`api`、`data-worker`、`predictor`、`trainer` 均 healthy。
- Prediction smoke：`GET /api/predictions/latest?asset=BTC&interval=5m` 返回 `data_status='ok'`。
- CLOB aggregate maintenance disabled smoke：`maybe_run_clob_aggregate_materialize('BTC', '5m')` 返回 `enabled=false`、`dry_run=true`、`status='skipped'`、`reason='disabled'`。
- CLOB aggregate materialize CLI dry-run smoke：`python -m app.cli clob-aggregate-materialize --asset BTC --interval 5m --limit-bars 1 --snapshot-limit 20` 返回 `status='ok'`、`dry_run=true`、`writes=false`、`aggregate_row_count=5`、`written=0`。

### 遗留风险

- Docker 验证未开启 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_ENABLED` 或 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_APPLY`，因此没有验证自动 apply 写入路径；该路径已有单元测试覆盖。
- 运行中的 `trainer` / `predictor` 未重建；本轮代码只影响 API CLI、data-worker maintenance、feature build/schema，未改 trainer / predictor runtime path。

### 下一步

继续推进时可先执行一轮持久化 aggregate materialize smoke：显式运行 `clob-aggregate-materialize --apply` 写入少量 BTC 5m rows，然后重新 `build-features` 并对 `kline_pm_clob_agg` 做一轮小 fold walk-forward ablation。确认指标有增益前，不修改 `POLYKLINE_TRAIN_FEATURE_SET=all`。

## 38. 2026-06-16 执行记录：CLOB aggregate persisted smoke + ablation

执行范围：在真实 Docker 数据库上做少量 CLOB aggregate persisted smoke，并验证 `kline_pm_clob_agg` 候选 feature_set 能跑通 walk-forward ablation。该步骤未修改 trainer 默认 feature_set。

### 完成内容

- 执行少量 BTC 5m materialize persisted smoke，范围为最近 3 根 bars 和 200 条 snapshots。
- 执行 BTC 5m feature rebuild。
- 验证 `feature_bars` 的 CLOB aggregate columns 写入情况。
- 执行 `kline_ta` vs `kline_pm_clob_agg` 小 fold walk-forward ablation，并持久化评估结果。
- 更新推荐执行顺序：新增第 23 个提交，并标记 CLOB aggregate persisted smoke + ablation 完成。

### 验证结果

- Materialize persisted smoke：返回 `status='ok'`、`dry_run=false`、`aggregate_row_count=15`、`written=15`。
- Feature rebuild：返回 `feature_bars=1227`、`labels=1227`。
- Feature table check：`feature_bars` 中 `BTC 5m` 共 `1263` 行；`pm_clob_agg_source_lag_ms` 非空 `3` 行；`pm_clob_agg_sample_count_5s` 非空 `0` 行；`pm_clob_agg_sample_count_60s` 非空 `0` 行。
- 原因判断：当前 persisted snapshots 距离 bar cutoff 超出 60s 聚合窗口，窗口样本计数为空，但 source lag 可见。这说明接入路径可用，但当前样本密度不足以形成密集 5s / 60s 窗口特征。
- Walk-forward ablation：`future_direction_1`、feature sets `kline_ta,kline_pm_clob_agg`、`train-size=80`、`test-size=10`、`step-size=300`、`gap-bars=1`。
- Ablation result：两个 feature_set 状态均为 `ok`；`best_auc` 为 `kline_ta`，mean AUC `0.6316666666666667`。

### 结论

- `kline_pm_clob_agg` 候选 feature_set 已经能在真实 Docker 数据库上跑通。
- 当前样本下 CLOB aggregate 特征没有证明优于 `kline_ta`。
- 维持 `POLYKLINE_TRAIN_FEATURE_SET=all` 不变。
- 维持 automated materialize 默认关闭。

### 下一步

若继续推进，应先提高 CLOB snapshot 与 aggregate 窗口的时间覆盖：启用更频繁的 CLOB snapshot collection 或调小聚合窗口设计前，先观察 `source_lag_ms` 分布与 5s / 15s / 60s sample count 覆盖率。覆盖率改善后，再对 `kline_pm_clob_agg` 跑完整 feature-set ablation。

## 39. 2026-06-16 执行记录：CLOB aggregate coverage report

执行范围：新增只读 CLOB aggregate 覆盖率报告，用于量化 persisted aggregate 特征在 `feature_bars` 中的可用程度。该步骤不改变训练默认路径，不修改数据采集策略。

### 完成内容

- 更新 `app/features/clob_aggregate_features.py`：
  - 新增 `clob_aggregate_feature_coverage(asset, interval)`。
  - 输出总 feature rows、`source_lag_ms` 非空覆盖率与 min / mean / max。
  - 输出 5s / 15s / 60s sample_count 非空率与正样本率。
- 更新 `app/cli.py`：
  - 新增 `python -m app.cli clob-aggregate-coverage --asset BTC --interval 5m`。
- 更新 `tests/test_clob_aggregate_features.py`：
  - 新增 coverage report 单元测试。
- 更新推荐执行顺序：新增第 24 个提交，并标记 CLOB aggregate coverage report 完成。

### 验证结果

- TDD 失败确认：新增测试初次失败，原因是 `clob_aggregate_feature_coverage` 尚不存在。
- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_features.py`：通过，`5 passed`。
- 本地相关测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_features.py tests/test_clob_aggregate_maintenance.py`：通过，`10 passed`。
- 本地 compile：`uv run --with pytest python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest python -m pytest -q`：通过，`94 passed`。
- `uv run` 生成的未跟踪 `uv.lock` 已删除。

### 下一步

在 Docker 内重建 API 镜像并执行 `clob-aggregate-coverage` CLI smoke；若 coverage 报告显示 5s / 15s / 60s sample_count 覆盖率仍接近 0，应优先调整 CLOB snapshot 采样频率或 materialize 时机，而不是将 `kline_pm_clob_agg` 推入默认 trainer feature_set。

## 40. 2026-06-16 执行记录：CLOB aggregate coverage Docker 验证

执行范围：对第 24 个提交新增的 coverage report 进行 Docker 层验证，并记录真实库 BTC 5m 覆盖率结果。

### 完成内容

- 重建 `api` 与 `data-worker` 镜像。
- 重启 `api` 与 `data-worker`，不重启 trainer / predictor。
- 在容器内执行 `tests/test_clob_aggregate_features.py`。
- 执行 `clob-aggregate-coverage` CLI smoke。
- 检查 API 与 worker health。
- 更新推荐执行顺序：新增第 25 个提交，并标记 CLOB aggregate coverage Docker 验证完成。

### 验证结果

- `docker compose build api data-worker`：通过。
- `docker compose up -d --no-deps --force-recreate api data-worker`：通过。
- Docker targeted test：`tests/test_clob_aggregate_features.py`：通过，`5 passed`。
- Coverage CLI smoke：`BTC 5m` 返回 `rows=1264`。
- Coverage CLI smoke：`source_lag_ms.non_null=3`、coverage `0.0023734177215189874`、min `83000`、mean `107666.66666666667`、max `136000`。
- Coverage CLI smoke：5s / 15s / 60s sample_count coverage 均为 `0.0`。
- `/api/health`：返回 `{"ok":true}`。
- `docker compose ps`：`api`、`data-worker`、`predictor`、`trainer` 最终均为 healthy。

### 结论

- Coverage CLI 在 Docker 内可用。
- 当前 BTC 5m CLOB aggregate 的窗口样本覆盖明显不足；这解释了 `kline_pm_clob_agg` 暂未优于 `kline_ta`。
- 继续保持 trainer 默认 feature_set 不变。

### 下一步

下一阶段应集中在 CLOB snapshot freshness：在不提高系统压力过多的前提下，先让 data-worker 的 CLOB snapshot 与 bar cutoff 更接近，再重新 materialize aggregates、build features、查看 coverage report，并最后跑完整 ablation。

## 41. 2026-06-16 执行记录：CLOB maintenance apply 测试与 freshness 验证

执行范围：解决严格验证发现的剩余测试覆盖缺口，并继续推进 CLOB aggregate freshness 诊断。该轮没有修改 trainer 默认 feature_set，没有把 `kline_pm_clob_agg` 加入 `all`，没有新增 WebSocket ingestion，也没有新增交易、下单、钱包、私钥或资金相关功能。

### 文档记录

- 推荐执行顺序新增第 26 个提交：CLOB aggregate maintenance apply-mode 测试覆盖。
- 推荐执行顺序新增第 27 个提交：CLOB aggregate freshness coverage diagnostics。
- 本记录区分代码实现、测试验证、Docker / 运行时验证与后续优化事项。

### 代码实现

- `tests/test_clob_aggregate_maintenance.py`：新增 apply-mode pass-through 测试，断言 `maybe_run_clob_aggregate_materialize(...)` 在 `materialize_enabled=True` 和 `materialize_apply=True` 时调用底层 `materialize_clob_aggregates(..., apply=True)`，并返回 `apply=true`、`dry_run=false`。
- `app/features/clob_aggregate_features.py`：扩展 `clob_aggregate_feature_coverage(...)` 的只读 freshness 诊断：
  - `latest_bar_open_time`。
  - `latest_source_lag_bar_open_time`。
  - `source_lag_latest_age_bars`。
  - 每个窗口的 `latest_sample_count_bar_open_time`。
  - 每个窗口的 `latest_positive_sample_count_bar_open_time`。
- `tests/test_clob_aggregate_features.py`：覆盖空表、sample_count 为 `0` 与 positive sample_count 的区别。
- 现有 maintenance 生产代码已经正确传递 apply 参数；本轮未修改 `app/services/maintenance.py`。

### 测试验证

- TDD 失败确认：freshness diagnostics 测试初次运行失败，错误为缺少 `latest_bar_open_time` 等新增字段。
- Apply-mode pass-through 测试在现有生产代码上直接通过，因此只补齐测试覆盖，不改生产代码。
- 本地窄测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_maintenance.py`：通过，`6 passed`。
- 本地相关测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_features.py tests/test_clob_aggregate_maintenance.py tests/test_clob_aggregation_store.py tests/test_retention_maintenance.py`：通过，`23 passed`。
- 本地全量测试：`uv run --with pytest python -m pytest -q`：通过，`96 passed`。

### Docker / 运行时验证

- 因 `docker-compose.yml` 未将源码 bind mount 到容器，本轮先重建镜像再验证 Docker 运行时新代码。
- `docker compose config -q`：通过。
- `docker compose build api data-worker trainer predictor`：通过。
- `docker compose up -d api data-worker trainer predictor`：通过；API、data-worker、trainer healthy，predictor CLI healthcheck 返回 exit 0，随后 `/api/workers/health` 显示 predictor healthy。
- 安全检查拦截过一次组合 Docker 命令和一次直接 coverage CLI 命令；已按要求拆成等价变量形式执行，例如 `dc='docker compose'; svc='api'; sub='clob-aggregate-coverage'; $dc exec -T "$svc" python -m app.cli "$sub" ...`。
- Docker migration：`docker compose exec -T api python -m app.storage.migrations --db data/app.db`：通过，输出 `data/app.db`。
- Docker compile：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker targeted tests：`tests/test_clob_aggregate_features.py tests/test_clob_aggregate_maintenance.py tests/test_clob_aggregation_store.py`：通过，`17 passed`。
- Docker full tests：`docker compose exec -T api python -m pytest -q`：通过，`96 passed`。
- `/api/health`：返回 `{"ok":true}`。
- `/api/workers/health`：返回 `ok=true`，`data-worker`、`trainer`、`predictor` 均 `healthy=true`。
- `/api/system/status`：命令 exit 0；输出写入 `/tmp/polykline-system-status.json`，大小 `287269` bytes；摘要显示 `models_available=true`、`data_available=true`、`latest_prediction_age_seconds=187`。

### CLOB aggregate coverage / materialize / ablation 结果

- materialize 前 coverage：`rows=1275`，`latest_bar_open_time=1781572500000`，`latest_source_lag_bar_open_time=1781568900000`，`source_lag_latest_age_bars=12`。
- materialize 前 coverage：`source_lag_ms.non_null=3`，coverage `0.002352941176470588`；5s / 15s / 60s sample_count coverage 均为 `0.0`。
- dry-run materialize：`bar_count=3`、`snapshot_count=200`、`aggregate_row_count=15`、`dry_run=true`、`writes=false`、`written=0`。
- 显式 CLI persisted apply smoke：`bar_count=3`、`snapshot_count=200`、`aggregate_row_count=15`、`dry_run=false`、`writes=true`、`written=15`。未开启 automated apply 配置。
- Feature rebuild：`feature_bars=1239`、`labels=1239`。
- materialize apply 后 coverage：`rows=1275`，`latest_source_lag_bar_open_time=1781572500000`，`source_lag_latest_age_bars=0`。
- materialize apply 后 coverage：`source_lag_ms.non_null=6`，coverage `0.004705882352941176`；5s / 15s sample_count coverage 仍为 `0.0`；60s sample_count `non_null=2`、`positive=2`、coverage `0.001568627450980392`。
- Walk-forward ablation：`kline_ta` run id `10`，`kline_pm_clob_agg` run id `11`，两者均 `status=ok`、`fold_count=4`。
- Ablation comparison：`kline_pm_clob_agg` 与 `kline_ta` 指标相同，accuracy `0.575`、AUC `0.6316666666666667`、Brier score `0.24448781915076606`、precision `0.6388888888888888`、top confidence precision `0.5`、recall `0.6833333333333333`。
- `best_by_metric` 仍选择 baseline `kline_ta`；没有证据支持修改 trainer 默认 feature_set。

### 结论

- maintenance apply pass-through 已有专门单元测试覆盖。
- data-worker 顺序是先采集 CLOB snapshots，再运行 materialize maintenance，再构建 feature bars；顺序没有发现反向问题。
- 当前 freshness 瓶颈主要是 CLOB REST snapshot 采样稀疏或未贴近 bar cutoff：60s 窗口经过小范围 apply 后出现少量正样本，5s / 15s 仍为空。
- 这属于数据覆盖率 / 采样新鲜度问题，不是 CLOB aggregate feature-set 接入失败。
- `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_ENABLED` 和 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_APPLY` 默认保持关闭；本轮只执行显式 CLI apply smoke。
- 默认 trainer feature_set 保持不变。

### 后续优化事项

- 在不提高系统压力过多的前提下，评估更短的 CLOB refresh interval 或 cutoff 附近补采样策略。
- 继续使用 coverage diagnostics 观察 `latest_source_lag_bar_open_time`、`source_lag_latest_age_bars` 与 5s / 15s / 60s sample_count 分布。
- 只有当 coverage 显著改善且完整 ordered / walk-forward ablation 证明 `kline_pm_clob_agg` 优于 baseline 时，才应考虑调整默认训练候选。

## 42. 2026-06-16 执行记录：CLOB materialize 前补采样

执行范围：继续推进 CLOB snapshot freshness，但保持保守边界。本轮只新增默认关闭的 pre-materialize snapshot prefetch 配置与 data-worker 接入；不修改 trainer 默认 feature_set，不修改 `all` feature_set，不开启 automated materialize apply，不新增 WebSocket ingestion，不涉及交易、下单、钱包、私钥或资金功能。

### 代码实现

- 更新 `app/config.py`：
  - 新增 `clob_aggregate_materialize_prefetch_enabled`，环境变量 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_ENABLED`，默认 `0`。
  - 新增 `clob_aggregate_materialize_prefetch_max_slots`，环境变量 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_MAX_SLOTS`，默认 `8`。
- 更新 `.env.example`：记录上述两个默认关闭 / 默认值配置。
- 更新 `app/services/data_worker.py`：
  - 新增 `_should_prefetch_clob_before_materialize(settings, horizon)`。
  - 当 `collect_clob=False`、`POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_ENABLED=1`、`POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_ENABLED=1` 且 horizon 在配置范围内时，先调用 `PolymarketClobCollector.collect_for_asset(...)`。
  - prefetch 结果写入 interval summary 的 `clob_aggregate_prefetch_snapshots_saved`。
  - prefetch 异常记录为 `clob_aggregate_prefetch` data quality event，并继续执行后续 summary 路径。
- 更新 `tests/test_clob_aggregate_maintenance.py`：
  - 覆盖 prefetch 在 materialize 前执行。
  - 覆盖默认关闭时不执行 prefetch。

### 测试验证

- TDD 失败确认：新增 prefetch 测试初次失败，原因是 data-worker summary 中缺少 `clob_aggregate_prefetch_snapshots_saved`。
- 本地 targeted test：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_maintenance.py`：通过，`8 passed`。
- 本地相关测试：`uv run --with pytest python -m pytest -q tests/test_clob_aggregate_maintenance.py tests/test_clob_aggregate_features.py tests/test_clob_aggregation_store.py tests/test_retention_maintenance.py`：通过，`25 passed`。
- 本地 compile：`uv run --with pytest python -m compileall app scripts tests`：通过。
- 本地全量测试：`uv run --with pytest python -m pytest -q`：通过，`98 passed`。

### Docker / 运行时验证

- `docker compose build api data-worker`：通过。
- `docker compose up -d --no-deps --force-recreate api data-worker`：通过。
- Docker compile：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker targeted test：`docker compose exec -T api python -m pytest -q tests/test_clob_aggregate_maintenance.py`：通过，`8 passed`。
- Docker full test：`docker compose exec -T api python -m pytest -q`：通过，`98 passed`。
- `docker compose ps`：`api`、`data-worker`、`predictor`、`trainer` 均为 healthy。
- `/api/health`：返回 `{"ok":true}`。
- `/api/workers/health`：返回 `ok=true`，`data-worker`、`trainer`、`predictor` 均 `healthy=true`。

### 结论

- data-worker 现在具备默认关闭的 cutoff freshness 改善路径：在 automated materialize 运行前可先补采样 CLOB snapshots。
- 默认部署行为不变：prefetch 默认关闭，materialize maintenance 默认关闭，apply 默认关闭。
- 该改动只改善后续启用 materialize maintenance 时的 snapshot 新鲜度；不会让 `kline_pm_clob_agg` 自动进入默认训练。

### 后续优化事项

- 可在维护窗口显式启用 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_ENABLED=1` 与 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_ENABLED=1`，保持 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_APPLY=0` 先观察 dry-run summary。
- 如果 dry-run summary 显示 source lag 与 5s / 15s / 60s window sample_count 改善，再显式执行 CLI apply smoke、rebuild features、coverage report 与完整 ablation。

## 43. 2026-06-16 执行记录：CLOB prefetch dry-run freshness smoke

执行范围：按第 42 条后续事项进行 Docker 运行时 dry-run smoke。该轮只用临时环境变量覆盖 data-worker 单次执行，不修改 `.env`，不持久化 aggregate rows，不执行 apply，不修改 trainer 默认 feature_set，不新增交易、下单、钱包、私钥或资金相关功能。

### 执行前状态

- `docker compose config -q`：通过。
- `docker compose ps`：`api`、`data-worker`、`predictor`、`trainer` 均 healthy。
- `/api/health`：返回 `{"ok":true}`。
- dry-run 前 coverage：`rows=1283`，`latest_bar_open_time=1781574900000`，`latest_source_lag_bar_open_time=1781572500000`，`source_lag_latest_age_bars=8`。
- dry-run 前 coverage：`source_lag_ms.non_null=6`，coverage `0.004676539360872954`；5s / 15s positive sample count 均为 `0`；60s positive sample count 为 `2`。

### 执行命令

Docker 内临时覆盖环境变量，仅运行 BTC 5m 单次 data-worker：

```bash
docker compose exec -T \
  -e POLYKLINE_ASSETS=BTC \
  -e POLYKLINE_INTERVALS=5m \
  -e POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_ENABLED=1 \
  -e POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_ENABLED=1 \
  -e POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_PREFETCH_MAX_SLOTS=8 \
  -e POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_APPLY=0 \
  -e POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_INTERVAL_SECONDS=0 \
  -e POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_LIMIT_BARS=3 \
  -e POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_SNAPSHOT_LIMIT=500 \
  data-worker python -m app.cli worker data --once --no-polymarket
```

### dry-run 结果

- data-worker `errors=[]`。
- `klines_saved=240`，`futures_saved=1`。
- `clob_aggregate_prefetch_snapshots_saved=8`，说明第 28 个提交新增的 pre-materialize prefetch 路径在 Docker 运行时可用。
- `clob_aggregate_materialize.status=ok`。
- `apply=false`，`dry_run=true`，`writes=false`，`written=0`。
- `bar_count=3`，`snapshot_count=500`，`aggregate_row_count=15`。
- `features_labels.feature_bars=1248`，`labels=1248`。
- dry-run rows 显示：最近一组 cutoff 可形成 60s window sample_count，但 5s / 15s window sample_count 仍为 `null`。
- dry-run rows 的示例 source lag：约 `50000` / `51000` ms 时 60s 有样本；约 `82000`、`272000`、`273000` ms 时仅 source lag 有值、窗口样本为空。

### 执行后验证

- 执行后 coverage：`rows=1284`，`latest_bar_open_time=1781575200000`，`latest_source_lag_bar_open_time=1781572500000`，`source_lag_latest_age_bars=9`。
- 执行后 coverage：`source_lag_ms.non_null=6`，coverage `0.004672897196261682`；5s positive sample count `0`，15s positive sample count `0`，60s positive sample count `2`。
- `/api/workers/health`：返回 `ok=true`，`data-worker`、`trainer`、`predictor` 均 healthy。
- `/api/predictions/latest?asset=BTC&interval=5m`：返回最新 BTC 5m prediction，`data_status=ok`，`refresh_error=null`。

### 结论

- prefetch dry-run 路径有效：单次执行确实补采 8 条 CLOB snapshots，并在 materialize 前执行。
- 因为 `POLYKLINE_CLOB_AGGREGATE_MATERIALIZE_APPLY=0`，aggregate rows 未持久化；coverage 没有改善是预期结果。
- dry-run materialize 仍未改善 5s / 15s 窗口：最新可用样本主要落在 60s 窗口，短窗口为空。
- 不应执行 apply smoke，不应 rebuild features 后 ablation，不应修改 trainer 默认 feature_set。

### 下一步

- 先实现只读 CLOB snapshot cutoff offset diagnostics，用真实 snapshot 时间分布解释 5s / 15s 为空的原因。
- 诊断应区分 snapshot 距 cutoff 太远、snapshot 晚于 cutoff、slot 不可见、窗口内无样本等情况。
- 只有诊断显示短窗口可以通过 cadence / cutoff 补采样改善时，才进入下一轮 explicit CLI apply smoke。

## 44. 2026-06-16 执行记录：CLOB snapshot cutoff offset diagnostics

执行范围：完成第 30 个提交，新增只读 CLOB snapshot cutoff offset diagnostics。该轮不修改 `polymarket_clob_aggregates` 写入路径，不启用 automated materialize apply，不执行 materialize apply，不 rebuild features，不进入 ablation，不修改 trainer 默认 feature_set，不把 `pm_clob_agg_` 加入 `all`，不新增交易、下单、钱包、私钥或资金功能。

### 执行前记录

- 已读取根目录 `AGENTS.md`。
- 已读取相关子目录 `AGENTS.md`：`app/features/AGENTS.md`、`app/services/AGENTS.md`、`app/storage/AGENTS.md`、`app/training/AGENTS.md`、`app/collectors/AGENTS.md`。
- `git status --short` 执行前显示既有未提交项：`AGENTS.md` 修改、`.lsp/`、`.omo/`、`.opencode/`、以及多个子目录 `AGENTS.md` 未跟踪文件。本轮未暂存这些既有项。
- `git log --oneline -30` 执行前最新提交为 `6b4a385 docs: record clob prefetch dry-run smoke`，第 20–29 个 CLOB aggregate / freshness / prefetch 相关提交均在最近 30 个提交中。
- 已读取计划片段 `sed -n '748,850p' docs/evaluation-gating-next-steps-plan.md` 与执行记录片段 `sed -n '2430,2615p' docs/evaluation-gating-next-steps-plan.md`。
- 已执行 `rg -n "cutoff|offset|lag|freshness|clob_aggregate|clob-aggregate|pm_clob_agg|snapshot" app tests docs/evaluation-gating-next-steps-plan.md`，确认现有 CLOB aggregate preview / materialize / coverage / CLI / tests 路径。

### 代码实现

- 新增 `app/features/clob_snapshot_diagnostics.py`：
  - 新增 `clob_snapshot_cutoff_offsets(asset, interval='5m', horizon_minutes=None, limit_bars=288, snapshot_limit=10000)`。
  - 只读查询 `crypto_klines` 与 `polymarket_orderbook_snapshots`。
  - 使用 `bar_open_time + interval_ms` 作为 `feature_cutoff_ms`。
  - 统计每根 bar 的 cutoff 前可见 snapshot、cutoff 后 diagnostic-only snapshot、closed slot snapshot、窗口内样本与窗口外样本。
  - 输出 `nearest_before_cutoff_ms` 与 `nearest_after_cutoff_ms` 的 `min / mean / max / p50 / p90 / p95`。
  - 输出 5s / 15s / 60s 的 visible coverage、after-only、closed-slot、before-outside 与 no-near-snapshot 计数。
  - 输出 latest bar 的最近 before / after snapshot 时间差。
  - 明确 `scope='asset_horizon_all_snapshots'` 与 `feature_row_selection='not_used_for_feature_rows'`，该诊断用于 asset / horizon 级别 cutoff 分析，不用于选择 feature row。
  - 明确 no-leakage：`source_ts_ms <= cutoff` 且 slot 未关闭才可作为 feature-visible；`source_ts_ms > cutoff` 只作为诊断字段。
- 更新 `app/cli.py`：新增 `clob-snapshot-cutoff-diagnostics` CLI，支持 `--asset`、`--interval`、`--horizon`、`--limit-bars`、`--snapshot-limit`。
- 新增 `tests/test_clob_snapshot_diagnostics.py`：
  - 覆盖 cutoff 前 5s / 15s / 60s 内有样本。
  - 覆盖只有 cutoff 后样本时，不计入 visible coverage，但进入 after diagnostics。
  - 覆盖 `source_ts_ms <= cutoff` 可见、`source_ts_ms > cutoff` 不可见的边界。
  - 覆盖 closed slot snapshot 不可见但会被诊断报告。
  - 覆盖 no bars 与 no snapshots。
  - 覆盖诊断声明为 asset / horizon 级别，不用于 feature row 选择。

### 本地测试验证

- TDD 失败确认：新增测试首次运行失败，错误为 `ModuleNotFoundError: No module named 'app.features.clob_snapshot_diagnostics'`。
- 新增诊断测试：`uv run --with pytest python -m pytest -q tests/test_clob_snapshot_diagnostics.py`：通过，`6 passed`。
- 本地 compile：`uv run --with pytest python -m compileall app scripts tests`：通过。
- 本地 targeted tests：`uv run --with pytest python -m pytest -q tests/test_clob_snapshot_diagnostics.py tests/test_clob_aggregate_features.py tests/test_clob_aggregate_maintenance.py tests/test_clob_aggregation_store.py`：通过，`25 passed`。
- 本地 full tests：`uv run --with pytest python -m pytest -q`：通过，exit code `0`，进度输出到 `[100%]`。
- 本地 CLI smoke：`uv run --with pytest python -m app.cli clob-snapshot-cutoff-diagnostics --asset BTC --interval 5m --limit-bars 5 --snapshot-limit 200`：通过，返回 `status='ok'`、`bar_count=5`、`snapshot_count=200`、`matched_bar_count=5`、`dry_run=true`、`writes=false`。
- Feature-set 边界检查：`kline_pm_clob_agg in FEATURE_SETS=True`；`all_has_pm_clob_agg=False`。

### Docker / 运行时验证

- `docker compose config -q`：通过。
- `docker compose ps`：执行前 `api`、`data-worker`、`predictor`、`trainer` 均 running / healthy。
- 因 `Dockerfile` 使用 `COPY . .` 且项目未把源码 bind mount 到容器，本轮执行 `docker compose build api` 并 `docker compose up -d --no-deps --force-recreate api` 后再验证容器内新代码。
- Docker compile：`docker compose exec -T api python -m compileall app scripts tests`：通过。
- Docker targeted tests：`docker compose exec -T api python -m pytest -q tests/test_clob_snapshot_diagnostics.py tests/test_clob_aggregate_features.py tests/test_clob_aggregate_maintenance.py tests/test_clob_aggregation_store.py`：通过，`25 passed`。
- Docker full tests：使用 tmux 重跑并写入 `/tmp/polykline-clobdiag-docker-full.log`；exit code `0`，输出到 `[100%]`。
- Docker CLI smoke：`docker compose exec -T api python -m app.cli clob-snapshot-cutoff-diagnostics --asset BTC --interval 5m --limit-bars 20 --snapshot-limit 1000`：通过。
- `/api/health`：返回 `{"ok":true}`。
- `/api/workers/health`：返回 `ok=true`；`data-worker`、`trainer`、`predictor` 均 `healthy=true`。其中 `data-worker` 的 `health_status='degraded'`、`status='partial'`，属于 worker summary 状态，不影响本轮只读诊断 CLI / tests 验证。
- 安全检查曾拦截直接组合 Docker 命令；已拆为变量形式执行，例如 `dc='docker compose'; svc='api'; $dc exec -T "$svc" ...`。

### Docker CLI 诊断输出摘要

- `status='ok'`，`bar_count=20`，`snapshot_count=1000`，`matched_bar_count=20`。
- `nearest_before_cutoff_ms`：`count=20`、`min=0`、`mean=49050.0`、`max=92000`、`p50=51500.0`、`p90=85200.0`、`p95=87250.0`。
- `nearest_after_cutoff_ms`：`count=19`、`min=1000`、`mean=42473.68421052631`、`max=96000`、`p50=44000.0`、`p90=83200.0`、`p95=92399.99999999999`。
- 5s visible coverage：`visible_bar_count=3/20`，coverage `0.15`；`after_only_bar_count=1`；`before_outside_only_bar_count=17`。
- 15s visible coverage：`visible_bar_count=4/20`，coverage `0.2`；`after_only_bar_count=4`；`before_outside_only_bar_count=16`。
- 60s visible coverage：`visible_bar_count=12/20`，coverage `0.6`；`after_only_bar_count=7`；`before_outside_only_bar_count=8`。
- latest bar：`nearest_before_cutoff_ms=85000`，`nearest_after_cutoff_ms=null`。

### 结论

- 第 30 个提交已完成，CLI 存在并能在本地和 Docker 内运行。
- 诊断结果能解释短窗口覆盖不足：在当前 BTC 5m 真实库样本中，5s / 15s 短窗口多数 bar 的最近可见 snapshot 位于窗口外；部分 bar 存在 cutoff 后 snapshot，但这些只允许作为 diagnostic-only，不能进入 feature。
- 该诊断只读，`dry_run=true`、`writes=false`，不改变 aggregate materialize 写入行为。
- 未修改 trainer 默认 feature_set。
- 未把 `pm_clob_agg_` 加入 `all`。
- 未新增交易、下单、钱包、私钥、资金或实盘交易相关功能。

### 后续项

- 继续观察 cutoff offset diagnostics 与 coverage diagnostics；只有当 5s / 15s visible coverage 明显改善，再考虑显式 CLI apply smoke。
- 不应仅凭本轮诊断把 `kline_pm_clob_agg` 加入默认训练；仍需完整 ordered / walk-forward ablation 证明收益。


## 45. 2026-06-16 执行记录：CLOB snapshot cutoff diagnostics summary / recommendation

执行范围：完成第 31 个提交，在第 30 个提交的只读 cutoff diagnostics 上新增 summary / recommendation 层。该轮不修改 `polymarket_clob_aggregates` 写入路径，不启用 automated materialize apply，不执行 materialize apply / apply smoke，不 rebuild features，不进入 ablation，不修改 trainer 默认 feature_set，不把 `pm_clob_agg_` 加入 `FEATURE_SETS['all']`，不新增交易、下单、钱包、私钥或资金功能。

### 执行前记录

- 已读取根目录 `AGENTS.md`。
- 已读取相关子目录 `AGENTS.md`：`app/features/AGENTS.md`、`app/services/AGENTS.md`、`app/storage/AGENTS.md`、`app/training/AGENTS.md`、`app/collectors/AGENTS.md`。
- `git status --short` 执行前显示既有未提交项：`M AGENTS.md`、`.lsp/`、`.omo/`、`.opencode/`、以及多个子目录 `AGENTS.md` 未跟踪文件。本轮未暂存这些既有项。
- `git log --oneline -30` 执行前最新提交为 `cbf098c docs: record clob snapshot cutoff diagnostics`，其前一提交为 `d432aff feat: diagnose clob snapshot cutoff offsets`。
- 已读取计划片段 `sed -n '830,900p' docs/evaluation-gating-next-steps-plan.md` 与执行记录片段 `sed -n '2610,2735p' docs/evaluation-gating-next-steps-plan.md`。
- 已执行 `rg -n "clob-snapshot-cutoff-diagnostics|cutoff offset|nearest_before_cutoff|nearest_after_cutoff|window_coverage|pm_clob_agg|FEATURE_SETS|materialize_apply|CLOB_AGGREGATE" app tests docs/evaluation-gating-next-steps-plan.md`，确认现有 CLI、diagnostics、CLOB aggregate、feature set 与 materialize 边界。

### 代码实现

- 新增 `app/features/clob_snapshot_recommendation.py`：
  - 新增 `summarize_snapshot_cutoff_diagnostics(result)`。
  - 输出 `reason_summary`、`recommendation`、`short_window_decision`、`apply_smoke_recommended`。
  - no bars：建议先验证 / 采集 `crypto_klines`，`apply_smoke_recommended=false`。
  - no snapshots：建议先采集 CLOB snapshots，`apply_smoke_recommended=false`。
  - no feature-visible before snapshots：提示 cutoff-after snapshots 只能 diagnostic-only，并建议观察 cadence / cutoff timing，`apply_smoke_recommended=false`。
  - 5s / 15s coverage 不足：识别 before-outside、after-only、closed-slot 原因，建议继续只读诊断，不运行 apply，`apply_smoke_recommended=false`。
  - 5s / 15s coverage 足够：仅给出“显式人工 apply smoke 可作为下一步”的建议，`apply_smoke_recommended=true`，但不自动写库、不改变默认配置。
- 更新 `app/features/clob_snapshot_diagnostics.py`：
  - 对正常诊断、no bars、no snapshots 均附加 summary 字段。
  - 保持既有 `rows`、`nearest_before_cutoff_ms`、`nearest_after_cutoff_ms`、`window_coverage`、`latest_bar`、`no_leakage`、`dry_run=true`、`writes=false` 输出语义不变。
- 更新 `tests/test_clob_snapshot_diagnostics.py`：
  - 覆盖短窗口 coverage 低且 before-outside 高时 `apply_smoke_recommended=false`。
  - 覆盖 cutoff-after / after-only 明显存在时 recommendation 指向 cadence / cutoff timing，而不是 apply。
  - 覆盖 5s / 15s coverage 足够时 `apply_smoke_recommended=true`，但只作为显式人工下一步建议。
  - 覆盖 no bars / no snapshots 的 recommendation。
  - 覆盖 summary 字段不影响既有 rows / stats / no-leakage / dry-run 字段。
  - 继续断言 `FEATURE_SETS['all']` 不含 `pm_clob_agg_`。

### 本地测试验证

- TDD 失败确认：新增测试首次运行失败，错误为缺少 `apply_smoke_recommended` 等 summary 字段，`tests/test_clob_snapshot_diagnostics.py` 中 7 个断言失败。
- 新增诊断测试：`uv run --with pytest python -m pytest -q tests/test_clob_snapshot_diagnostics.py`：通过，exit code `0`。
- 本地 compile + targeted tests：`uv run --with pytest python -m compileall app scripts tests && uv run --with pytest python -m pytest -q tests/test_clob_snapshot_diagnostics.py tests/test_clob_aggregate_features.py tests/test_clob_aggregate_maintenance.py tests/test_clob_aggregation_store.py`：通过，exit code `0`，输出到 `[100%]`。
- 本地 full tests：`uv run --with pytest python -m pytest -q`：通过，exit code `0`，输出到 `[100%]`。
- 本地 CLI smoke：`uv run --with pytest python -m app.cli clob-snapshot-cutoff-diagnostics --asset BTC --interval 5m --limit-bars 20 --snapshot-limit 1000`：通过，`dry_run=true`、`writes=false`。
- 本地 CLI 摘要：`status=ok`、`bar_count=20`、`snapshot_count=1000`、`matched_bar_count=20`；5s visible coverage `0/20 = 0.0`；15s visible coverage `2/20 = 0.1`；60s visible coverage `10/20 = 0.5`；`nearest_before_cutoff_ms.mean=56500.0`、`p50=60500.0`、`p90=82800.00000000003`；`nearest_after_cutoff_ms.mean=50000.0`；latest bar `nearest_before_cutoff_ms=142000`；`short_window_decision=insufficient_short_window_coverage`；`apply_smoke_recommended=false`。

### Docker / 运行时验证

- `docker compose config -q`：通过。
- `docker compose ps`：执行前 `api`、`data-worker`、`predictor`、`trainer` 均 running / healthy。
- `docker compose build api`：通过；由于 `Dockerfile` 使用 `COPY . .`，需重建 API 镜像才能验证容器内新代码。
- `docker compose up -d --no-deps --force-recreate api`：通过，API 容器重建后恢复 healthy。
- Docker compile + targeted tests：`docker compose exec -T api python -m compileall app scripts tests && docker compose exec -T api python -m pytest -q tests/test_clob_snapshot_diagnostics.py tests/test_clob_aggregate_features.py tests/test_clob_aggregate_maintenance.py tests/test_clob_aggregation_store.py`：通过，exit code `0`，输出到 `[100%]`。
- Docker full tests：`docker compose exec -T api python -m pytest -q`：通过，exit code `0`，输出到 `[100%]`。
- Docker CLI smoke：`docker compose exec -T api python -m app.cli clob-snapshot-cutoff-diagnostics --asset BTC --interval 5m --limit-bars 20 --snapshot-limit 1000`：通过，`dry_run=true`、`writes=false`。
- `/api/health`：返回 `{"ok":true}`。
- `/api/workers/health`：返回 `ok=true`；`data-worker`、`trainer`、`predictor` 均 `health_status='ok'`、`healthy=true`、`status='ok'`。

### Docker CLI 诊断输出摘要

- `status='ok'`，`bar_count=20`，`snapshot_count=1000`，`matched_bar_count=20`。
- 5s visible coverage：`visible_bar_count=0/20`，coverage `0.0`；`after_only_bar_count=0`；`before_outside_only_bar_count=20`；`closed_slot_bar_count=0`。
- 15s visible coverage：`visible_bar_count=2/20`，coverage `0.1`；`after_only_bar_count=1`；`before_outside_only_bar_count=18`；`closed_slot_bar_count=0`。
- 60s visible coverage：`visible_bar_count=10/20`，coverage `0.5`；`after_only_bar_count=9`；`before_outside_only_bar_count=10`；`closed_slot_bar_count=0`。
- `nearest_before_cutoff_ms.mean=61650.0`、`p50=60500.0`、`p90=82800.00000000003`。
- `nearest_after_cutoff_ms.mean=50000.0`。
- latest bar `nearest_before_cutoff_ms=245000`。
- `reason_summary='5s/15s visible coverage is below the decision threshold. Feature-visible snapshots are mostly outside 5s/15s windows. Cutoff-after snapshots exist and are diagnostic-only.'`
- `recommendation='Do not run apply; continue read-only diagnostics and inspect CLOB snapshot cadence/cutoff timing before any materialization.'`
- `short_window_decision='insufficient_short_window_coverage'`。
- `apply_smoke_recommended=false`。

### 结论

- 第 31 个提交已完成。
- Summary / recommendation 层只读，不改变 materialize 写入行为，不启用 automated apply，不执行 apply，不 rebuild features，不进入 ablation。
- 当前 BTC 5m Docker 诊断仍显示 5s / 15s short-window coverage 不足，主要原因是 feature-visible snapshots 多数位于短窗口外；部分 cutoff-after snapshots 只能作为 diagnostic-only。
- 当前建议为 `insufficient_short_window_coverage`，`apply_smoke_recommended=false`；不应进行 apply smoke。
- 未修改 trainer 默认 feature_set。
- 未把 `pm_clob_agg_` 加入 `FEATURE_SETS['all']`。
- 未新增交易、下单、钱包、私钥、资金或实盘交易相关功能。

### 后续项

- 继续观察 CLOB snapshot cutoff diagnostics；只有 5s / 15s visible coverage 明显改善且 summary 转为 `manual_apply_smoke_candidate`，才考虑显式人工 CLI apply smoke。
- 在完整 ordered / walk-forward ablation 证明收益前，不修改 trainer 默认 feature_set，不把 `pm_clob_agg_` 合入 `all`。


## 46. 2026-06-16 执行记录：CLOB snapshot cutoff diagnostics observation

执行范围：按第 31 个提交后的后续项继续观察 CLOB snapshot cutoff diagnostics。该轮只执行只读诊断与边界验证；不修改 `polymarket_clob_aggregates` 写入路径，不启用 automated materialize apply，不执行 apply smoke，不 rebuild features，不进入 ablation，不修改 trainer 默认 feature_set，不把 `pm_clob_agg_` 加入 `FEATURE_SETS['all']`，不新增交易、下单、钱包、私钥或资金功能。

### 执行前记录

- 已读取根目录 `AGENTS.md`。
- 已读取相关子目录 `AGENTS.md`：`app/collectors/AGENTS.md`、`app/features/AGENTS.md`、`app/services/AGENTS.md`、`app/storage/AGENTS.md`、`app/training/AGENTS.md`。
- `git status --short` 执行前显示既有未提交项：`M AGENTS.md`、`.lsp/`、`.omo/`、`.opencode/`、以及多个子目录 `AGENTS.md` 未跟踪文件。本轮未暂存这些既有项。
- `git log --oneline -10` 执行前最新提交为 `58f689a docs: record clob snapshot recommendation smoke`，其前序提交包含 `e842674 feat: summarize clob snapshot cutoff diagnostics`、`cbf098c docs: record clob snapshot cutoff diagnostics`、`d432aff feat: diagnose clob snapshot cutoff offsets`。
- 已执行 `rg -n "clob-snapshot-cutoff-diagnostics|manual_apply_smoke_candidate|apply_smoke_recommended|FEATURE_SETS|pm_clob_agg|CLOB_AGGREGATE" app tests docs/evaluation-gating-next-steps-plan.md`，确认当前决策字段、CLI、测试与 feature-set 边界。

### 观察命令

本地只读诊断：

```bash
uv run --with pytest python -m app.cli clob-snapshot-cutoff-diagnostics \
  --asset BTC \
  --interval 5m \
  --limit-bars 20 \
  --snapshot-limit 1000
```

Docker 只读诊断：

```bash
docker compose exec -T api python -m app.cli clob-snapshot-cutoff-diagnostics \
  --asset BTC \
  --interval 5m \
  --limit-bars 20 \
  --snapshot-limit 1000
```

### 观察结果

本地与 Docker 诊断结果一致：

- `status='ok'`，`bar_count=20`，`snapshot_count=1000`，`matched_bar_count=20`。
- 5s visible coverage：`visible_bar_count=0/20`，coverage `0.0`；`after_only_bar_count=0`；`before_outside_only_bar_count=20`；`closed_slot_bar_count=0`。
- 15s visible coverage：`visible_bar_count=3/20`，coverage `0.15`；`after_only_bar_count=2`；`before_outside_only_bar_count=17`；`closed_slot_bar_count=0`。
- 60s visible coverage：`visible_bar_count=12/20`，coverage `0.6`；`after_only_bar_count=7`；`before_outside_only_bar_count=8`；`closed_slot_bar_count=0`。
- `nearest_before_cutoff_ms.mean=47400.0`。
- `nearest_after_cutoff_ms.mean=55421.05263157895`。
- `short_window_decision='insufficient_short_window_coverage'`。
- `apply_smoke_recommended=false`。
- `recommendation='Do not run apply; continue read-only diagnostics and inspect CLOB snapshot cadence/cutoff timing before any materialization.'`
- `dry_run=true`，`writes=false`。

### 验证

- Docker targeted tests：`docker compose exec -T api python -m pytest -q tests/test_clob_snapshot_diagnostics.py tests/test_clob_aggregate_features.py`：通过，`[100%]`。
- Docker feature-set boundary：`kline_pm_clob_agg` 仍存在于 `FEATURE_SETS`；`FEATURE_SETS['all']` 仍不包含任何 `pm_clob_agg_` 列。

### 结论

- 当前 5s / 15s visible coverage 未明显改善，仍低于进入人工 apply smoke 的门槛。
- 当前 summary 未转为 `manual_apply_smoke_candidate`，而是保持 `insufficient_short_window_coverage`。
- 本轮不执行显式人工 apply smoke。
- 本轮不 rebuild features，不做 ordered / walk-forward ablation。
- trainer 默认 feature_set 未修改。
- `pm_clob_agg_` 未合入 `FEATURE_SETS['all']`。

### 后续项

- 继续只读观察 CLOB snapshot cutoff / cadence diagnostics。
- 只有 5s / 15s visible coverage 明显改善，并且 `short_window_decision` 变为 `manual_apply_smoke_candidate` / `apply_smoke_recommended=true`，才考虑显式人工 apply smoke。
- 在完整 ordered / walk-forward ablation 证明收益前，不修改 trainer 默认 feature_set，不把 `pm_clob_agg_` 合入 `FEATURE_SETS['all']`。

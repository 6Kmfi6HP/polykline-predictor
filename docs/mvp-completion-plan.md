# PolyKlinePredictor MVP completion plan

目标：把项目推进到可以通过 Docker 长期运行的 MVP：自动更新数据、后台训练模型、自动生成预测，并通过 API / Dashboard 展示当前状态。


## 任务完成进度看板（2026-06-15 验证）

### P0：可运行 MVP

| 任务 | 状态 | 验证方式 | 当前结果 |
|---|---|---|---|
| Docker 多服务部署：api / data-worker / trainer / predictor | ✅ 已完成 | `docker compose ps` | 四个服务均运行，api healthy |
| API 健康检查 | ✅ 已完成 | `curl /api/health` | 返回 `{"ok": true}` |
| 自动数据更新 | ✅ 已完成 | `/api/counts`、`/api/workers/status` | `crypto_klines`、`feature_bars`、`labels` 持续增长，data-worker ok |
| 后台自动训练 | ✅ 已完成 | `/api/workers/status`、`/api/training/status`、`training_runs` | trainer 可自动训练并写入 `training_runs` / `model_registry` |
| 自动预测刷新 | ✅ 已完成 | `/api/predictions/latest`、`predictions` | predictor ok，`predictions` 持续增长 |
| 状态 API | ✅ 已完成 | `/api/system/status`、`/api/data/status`、`/api/training/status` | 可查询数据、训练、预测和 worker 状态 |
| Docker 内验证 | ✅ 已完成 | `python -m compileall app scripts tests`、`pytest -q` | 编译通过，测试 3 passed |
| 计划文档保存 | ✅ 已完成 | `docs/mvp-completion-plan.md` | 已记录计划、推进记录和进度看板 |

### P1：稳定性与可观测性

| 任务 | 状态 | 当前说明 |
|---|---|---|
| Dashboard worker 状态展示 | ✅ 已完成 | 页面新增“系统运行状态”和“数据 / 模型健康度”面板 |
| trainer 训练过程 heartbeat | ✅ 已完成 | 可显示 phase / asset / interval / target |
| trainer 重启锁恢复 | ✅ 已完成 | 启动时清理自身旧 `job_locks`，避免卡在 `lock_held` |
| model_registry 旧记录清理 | ✅ 已完成 | 增加数字版旧 `model_version` 清理逻辑 |
| data quality events 前端展示 | ✅ 已完成 | 已新增 API / CLI / Dashboard 最近事件列表；事件作为可观测历史保留，不阻塞 worker |
| 自动 walk-forward 评估 | ⏳ 待做 | 训练逻辑已有手动接口，尚未自动调度 |
| 特征消融实验 | 🔄 进行中 | 已完成手动 CLI/API 批量 walk-forward 与相对增益输出；自动调度和 gating 接入仍待做 |
| 模型优选策略 | ⏳ 待做 | 当前仍默认使用最新模型，尚未按 baseline 自动筛选 active 模型 |

### P2：研究质量与长期运维

| 任务 | 状态 | 当前说明 |
|---|---|---|
| Polymarket CLOB 秒级聚合 | ⏳ 待做 | 当前已有定时 CLOB snapshot，但未做秒级聚合特征 |
| 训练资源控制 | ✅ 已完成 | 已限制 LightGBM `n_jobs=1`，并增加 `n_estimators`、early stopping、best iteration 与 feature importance 记录 |
| 数据清理 / 模型保留策略 | ⏳ 待做 | 尚未做 predictions / snapshots / artifact retention |
| CI 覆盖 Docker smoke | ⏳ 待做 | 本机 Docker 验证通过，CI 还未扩展 |
| 文档扩展 | ⏳ 待做 | 可补 `docs/docker-deployment.md`、`docs/workers.md`、`docs/troubleshooting.md` |

### 最近一次执行前验证

- `docker compose ps`：四服务运行，API healthy。
- `/api/health`：正常。
- `/api/counts`：数据、模型、预测、训练记录均存在并增长。
- `/api/workers/status`：data-worker / predictor / trainer 均无错误。
- `/api/predictions/latest?asset=BTC&interval=5m`：返回有效预测。
- 容器内 `compileall`：通过。
- 容器内 `pytest -q`：3 passed。
- `docker compose config --quiet`：通过。


## 硬性要求

1. 项目使用 Docker 部署，不依赖宿主机 Python 环境。
2. 模型训练可以在后台自动完成。
3. 市场数据可以自动更新，并持续生成最新预测。

## P0 交付范围

- Docker 多服务部署：`api`、`data-worker`、`trainer`、`predictor`。
- 数据 worker：自动 backfill、定时更新 Binance K 线 / Futures sentiment / Polymarket 5m/15m 市场与 CLOB snapshot。
- 训练 worker：满足最小样本数后自动训练 1/3/5 根 K 线方向和收益率模型。
- 预测 worker：定时构建最新特征并写入 `predictions`。
- API 状态接口：能看到数据、训练、worker、预测状态。
- Docker smoke 命令：能在容器内验证系统是否可用。

## P0 验收标准

```bash
docker compose up -d --build
docker compose ps
curl http://localhost:8088/api/health
curl http://localhost:8088/api/system/status
curl http://localhost:8088/api/counts
curl "http://localhost:8088/api/predictions/latest?asset=BTC&interval=5m"
```

预期：

- `api` 容器 healthy。
- `data-worker`、`trainer`、`predictor` 容器运行中。
- `crypto_klines`、`feature_bars`、`labels` 自动增长。
- `model_registry` 在数据量满足后出现模型记录。
- `predictions` 自动出现最新预测。
- Polymarket 暂无 5m/15m 市场时，系统显示 partial，但不能阻塞 Binance 数据和模型预测。

## 运行架构

```text
Docker Compose
  ├─ api              FastAPI + Dashboard，只负责展示和手动接口
  ├─ data-worker      自动采集数据并构建 feature/label
  ├─ trainer          后台自动训练模型并写 model_registry
  └─ predictor        后台自动生成 latest predictions

Persistent volumes
  ├─ ./data:/app/data
  └─ ./models:/app/models
```

## 环境变量

核心变量：

```env
POLYKLINE_ASSETS=BTC,ETH,SOL,XRP
POLYKLINE_INTERVALS=5m,15m
POLYKLINE_DATA_REFRESH_SECONDS=60
POLYKLINE_BACKFILL_ON_START=1
POLYKLINE_BACKFILL_LIMIT=1000
POLYKLINE_POLYMARKET_ENABLED=1
POLYKLINE_POLYMARKET_REFRESH_SECONDS=180
POLYKLINE_CLOB_REFRESH_SECONDS=60
POLYKLINE_TRAINING_ENABLED=1
POLYKLINE_TRAINING_INTERVAL_SECONDS=3600
POLYKLINE_MIN_TRAIN_ROWS=500
POLYKLINE_RETRAIN_MIN_NEW_ROWS=100
POLYKLINE_PREDICTOR_ENABLED=1
POLYKLINE_PREDICT_REFRESH_SECONDS=60
```

## 后续 P1

- Dashboard 增强 worker 状态展示。
- 自动 walk-forward 评估与消融实验。
- 更细粒度的 Polymarket CLOB 秒级快照。
- 训练模型优选策略：只启用优于 baseline 的模型。
- 数据质量告警。

## 维护原则

- API 进程不承担长期后台任务。
- worker 失败应写入 `data_quality_events`，不能让容器静默退出。
- 训练必须防止并发。
- 模型 artifact 和数据库 registry 要可恢复同步。
- 所有运行状态必须能通过 API 查询。

## 2026-06-15 推进记录

### P0 状态

P0 已推进到可运行状态：

- Docker Compose 已拆为 `api`、`data-worker`、`trainer`、`predictor` 四个服务。
- `data-worker` 已能自动采集 Binance / Futures / Polymarket 数据并生成 `feature_bars`、`labels`。
- `trainer` 已能后台自动训练并写入 `training_runs`、`model_registry`。
- `predictor` 已能自动生成 `predictions`。
- API 已提供 `/api/system/status`、`/api/workers/status`、`/api/data/status`、`/api/training/status`、`/api/predictions/status`。
- Docker 容器内 `compileall` 与 `pytest` 已通过。

### P1 已继续推进

- Dashboard 增加“系统运行状态”和“数据 / 模型健康度”面板。
- 训练 worker 增加训练过程 heartbeat：显示当前 phase、asset、interval、target，避免长时间停留在 `starting`。
- 模型 registry 增加旧数字版 `model_version` 清理逻辑，减少历史同步噪音。
- `/api/system/status` 增加 `latest_training_run` 与 `latest_quality_event`，便于前端判断后台闭环。

### 后续仍可继续

- 自动 walk-forward 评估与消融实验。
- 模型优选策略：只启用优于 baseline 的模型。
- Polymarket CLOB 秒级快照聚合。
- Dashboard 展示 data quality events 列表。

### 2026-06-15 续推进补充

- 修复 trainer 容器重启后旧 `job_locks` 残留导致新 trainer 显示 `lock_held` 的问题：trainer 启动时会清理自身服务锁并写入 `recovered` heartbeat。
- 训练 worker 在训练过程中持续写 heartbeat，Dashboard 可以看到当前训练 phase / asset / interval / target。
- `model_registry` 同步逻辑优先使用带 `trained_until` 的新模型，并清理旧数字版 `model_version` 噪音。

### 2026-06-15 下一步执行记录：Dashboard 数据质量事件

执行前验证：

- `git status --short`：工作区干净，上一阶段提交为 `be65b92 feat: add dockerized background workers`。
- `docker compose ps`：`api` healthy，`data-worker` / `trainer` / `predictor` 均运行。
- `/api/health`：正常。
- `/api/counts`：数据、模型、预测、训练记录均存在并增长。
- `/api/workers/status`：worker 无错误。
- `/api/data/status`：已有 `recent_events` 可用于展示。

执行内容：

- 新增 `GET /api/data-quality/events`，支持 `limit` 与 `severity` 参数。
- 新增 CLI：`python -m app.cli data-quality-events --limit 20 [--severity error]`。
- Dashboard 新增“最近数据质量事件”卡片，展示 source / severity / asset / interval / time / message。
- 前端增加 `updateQualityEvents()`，每次页面刷新时同步更新最近异常列表。

验证结果：

- `/api/data-quality/events?limit=3`：正常返回最近 3 条事件。
- Dashboard HTML 已包含 `qualityEvents` 与“最近数据质量事件”。
- `/static/charts.js` 已包含 `updateQualityEvents()` 与 `/api/data-quality/events?limit=8`。
- 容器内 `python -m compileall app scripts tests`：通过。
- 容器内 `python -m pytest -q`：3 passed。
- `docker compose config --quiet`：通过。
- CLI `data-quality-events --limit 2`：正常输出事件。

进度更新：

| 任务 | 状态 | 说明 |
|---|---|---|
| Dashboard 展示 data quality events 列表 | ✅ 已完成 | 已显示最近数据质量事件，便于发现 Binance / Polymarket / CLOB 采集异常 |

### 2026-06-15 运行态复核与任务标记

复核结论：

- `docker compose ps`：四服务运行，`api` 为 healthy。
- `docker compose logs --since 15m` 过滤 `traceback` / `exception` / `error` / `failed` / `ConnectionError` / `NameResolutionError`：无匹配输出。
- `/api/counts` 对应表仍有数据：`crypto_klines=8620`、`feature_bars=8656`、`labels=8656`、`polymarket_orderbook_snapshots=20355`、`futures_sentiment=2819`、`predictions=644`、`training_runs=81`。
- `worker_heartbeats`：`data-worker`、`predictor`、`trainer` 均为 `ok`，`error` 为空。
- `data_quality_events` 仍保留采集异常历史记录；这些记录不再作为 Dashboard 展示任务未完成的依据，继续作为运行可观测性数据保留。
- 最新预测已覆盖 BTC / ETH / SOL / XRP 的 `5m` 与 `15m`。

进度更新：

| 任务 | 状态 | 说明 |
|---|---|---|
| data quality events 前端展示 | ✅ 已完成 | API / CLI / Dashboard 均已完成，历史错误记录可见且不阻塞后台 worker |
| 训练资源控制 | ✅ 已完成 | LightGBM 已使用 `n_jobs=1`、可配置 `n_estimators` 与 early stopping，并记录 best iteration / feature importance |
| 特征消融实验 | 🔄 进行中 | 已完成手动 CLI/API 批量 walk-forward 与增益比较；周期性自动消融和 gating 接入仍待做 |

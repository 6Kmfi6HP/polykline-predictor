# Polymarket SDK / WebSocket spike

日期：2026-06-16  
范围：P2-A / Task F1，只做研究和只读验证；不替换现有 REST collector，不引入交易、钱包、私钥、下单或资金路径。

## 1. 结论

暂不迁移生产 collector 到统一 `polymarket-client` SDK。

理由：

1. 统一 Python SDK 已可被 Python 3.11 Docker image 解析安装，但当前仍是 beta，适合继续跟踪和做离线 adapter spike，不适合直接进入生产数据路径。
2. 旧 `py-clob-client` 仓库已归档并明确提示迁移；项目当前依赖的是 `py-clob-client-v2==1.0.1`，应视为过渡依赖，而不是长期目标。
3. 当前 REST CLOB public endpoints 已覆盖项目需要的 orderbook、midpoint、spread、BUY/SELL price、sampling markets，并且无认证、无私钥需求。
4. Public market WebSocket 可提供 `book` 与 `price_change` 等 near real-time orderbook 事件，值得作为后续独立 prototype，但需要先设计状态恢复、reconnect、heartbeat、去重、source timestamp、aggregation 与 no-leakage 规则。
5. RTDS crypto price socket 可补充 Binance 实时价格通道，但本项目已经有 Binance K 线 collector；是否引入 RTDS 应作为单独行情冗余设计，而不是本轮迁移目标。

下一步建议：进入 F2 `docs/clob-aggregation-design.md`，先定义 WebSocket CLOB 聚合特征与无泄漏时间规则，再实现任何生产 worker。

## 2. 外部资料复核

官方 Trading / CLOB 文档显示，Polymarket CLOB 是 offchain matching + onchain settlement 的系统，并推荐使用 SDK；public methods 覆盖 market data、orderbooks、prices、spreads 且不需要认证。文档中 Python current client 安装命令仍包含 `py-clob-client-v2`。

官方 Dev Tooling 文档显示，统一 TypeScript / Python SDK 是 beta，后续 stable 后会 supersede 现有 SDK，并提供迁移路径。

`Polymarket/py-sdk` GitHub README 标注为 official Python SDK，包名为 `polymarket-client`，当前 beta 安装命令为 `pip install --pre polymarket-client` 或 `uv add --prerelease allow polymarket-client`。

`Polymarket/py-clob-client` GitHub 仓库已在 2026-05-25 archived，README 明确说明 client 不再维护、不应在新旧集成中使用，并提示迁移到 `Polymarket/py-sdk`。

官方 orderbook 文档显示，orderbook 是 public endpoint，可读取 book、prices、midpoints、spreads、price history、batch requests 与 last trade price；WebSocket API 用于 live orderbook data。

官方 WebSocket market channel 文档显示，`wss://ws-subscriptions-clob.polymarket.com/ws/market` 不需要 auth，订阅字段使用 `assets_ids`，消息类型包括 `book`、`price_change`、`tick_size_change`、`last_trade_price`、`best_bid_ask`、`new_market`、`market_resolved`；`best_bid_ask` 等 custom event 需要 `custom_feature_enabled: true`。

官方 RTDS 文档显示，`wss://ws-live-data.polymarket.com` 可 stream comments、crypto prices、equity prices；crypto price updates 可按 `btcusdt,ethusdt,solusdt` 这类 lowercase symbol filter 订阅。

## 3. 本项目当前实现

当前生产路径：

- `app/collectors/polymarket_gamma.py`：短周期 crypto Up/Down market discovery。主路径是 Gamma slug schedule，fallback 是 CLOB sampling markets。文件内已有可选 `py_clob_client_v2` 代码，但默认仍走 REST。
- `app/collectors/polymarket_clob.py`：CLOB REST polling，只使用 UP/YES token 作为 canonical orderbook，写入 `polymarket_orderbook_snapshots`。
- `polymarket_slots` 字段：`asset,horizon_minutes,source,slot_ts,slug,question,condition_id,up_token_id,down_token_id,up_price,down_price,volume,liquidity,active,closed,created_at`。
- `polymarket_orderbook_snapshots` 字段：`asset,horizon_minutes,slot_ts,token_id,ts,best_bid,best_ask,midpoint,spread,bid_depth_1,ask_depth_1,bid_depth_5,ask_depth_5,imbalance,created_at`。

兼容性判断：

- REST `/sampling-markets` 可继续支持 `polymarket_slots` discovery fallback。
- REST `/book` response 提供 `bids[]`、`asks[]`、`timestamp`、`hash`、`tick_size`，足够映射当前 orderbook snapshot 字段。
- REST `/midpoint`、`/spread`、`/price` 可作为 book 缺失或低流动性时的 fallback。
- WebSocket `book` 可映射当前 snapshot 字段；`price_change` 可用于增量维护 book；`best_bid_ask` 可直接提供 top-of-book + spread，但需要 custom subscription。
- WebSocket payload timestamp 是源事件时间，后续特征必须使用 `event_timestamp <= bar_close_time` 或更严格的 source timestamp 规则，不能使用 arrival time 近似替代。

## 4. Docker / local validation

### 4.1 当前 Docker image package status

命令：

```bash
docker compose exec -T api python - <<'PY'
from importlib import metadata
for name in ['polymarket-client','py-clob-client-v2','py-clob-client']:
    try:
        print(name, metadata.version(name))
    except metadata.PackageNotFoundError:
        print(name, 'not-installed')
for module in ['polymarket','py_clob_client_v2','py_clob_client']:
    try:
        __import__(module)
        print('import', module, 'ok')
    except Exception as exc:
        print('import', module, type(exc).__name__, exc)
PY
```

结果：

- `polymarket-client`: not installed。
- `py-clob-client-v2`: `1.0.1` installed，`import py_clob_client_v2` ok。
- `py-clob-client`: not installed。

### 4.2 Unified SDK dry-run install

命令：

```bash
docker compose exec -T api python -m pip install --dry-run --pre polymarket-client
```

结果：

- dry-run 成功解析 `polymarket_client-0.1.0b7-py3-none-any.whl`。
- 额外将安装 / 调整：`eth-utils==5.3.1`、`websockets==15.0.1`。
- 未实际修改 Docker image。

风险：`py-clob-client-v2` 当前依赖链已安装 `eth-utils` 等包；统一 SDK dry-run 会升级 `eth-utils`，需要在单独分支中跑完整测试后才能写入 `requirements.txt`。

### 4.3 Read-only REST inspection

新增脚本：

```bash
uv run --with requests -- python scripts/inspect_polymarket_sdk.py \
  --token-id 28340358178431871363210562118980589174378751473778056391324752187634135006587 \
  --network
```

结果摘要：

- `/time`: `200 OK`。
- `/sampling-markets?limit=1`: `200 OK`，response keys 包含 `count,data,limit,next_cursor`。
- `/book`: `200 OK`，response keys 包含 `asks,asset_id,bids,hash,last_trade_price,market,min_order_size,neg_risk,tick_size,timestamp`。
- `/midpoint`: `200 OK`，返回 key `mid`。
- `/spread`: `200 OK`，返回 key `spread`。
- `/price?side=BUY/SELL`: `200 OK`，返回 key `price`。

备注：使用数据库内当前 `BTC 5m` token 时，token-scoped REST endpoint 返回 `404 No orderbook exists for the requested token id`，说明短周期 slot token 会快速过期。生产 collector 继续需要 active / closed / slot_ts 过滤和短 TTL 逻辑。

### 4.4 Read-only public WebSocket inspection

命令：

```bash
uv run --with requests -- python scripts/inspect_polymarket_sdk.py \
  --token-id 28340358178431871363210562118980589174378751473778056391324752187634135006587 \
  --websocket-seconds 3 \
  --timeout 5
```

结果摘要：

- WebSocket connect ok。
- 3 秒内收到 5 条消息。
- 首条消息包含 `book` snapshot，字段包括 `event_type,asset_id,market,bids,asks,timestamp,hash,tick_size,last_trade_price`。
- 后续消息包含 `price_change`，字段包括 `event_type,market,price_changes,timestamp`，其中 `price_changes[]` 包含 `asset_id,best_ask,best_bid,hash,price,side,size`。

## 5. Migration decision

当前结论：暂不迁移生产 collector。

推荐路线：

1. 保留现有 REST collector 作为稳定主路径。
2. 不把 `polymarket-client` 加入 `requirements.txt`，直到 beta API 稳定或我们完成 adapter 测试。
3. 不再扩展旧 `py-clob-client`；当前 `py-clob-client-v2` 只作为过渡兼容层保留。
4. 下一步先设计 WebSocket CLOB 聚合特征，再做独立 prototype。
5. 若后续实现 WebSocket ingestion，必须具备：
   - snapshot bootstrap + incremental price_change apply。
   - reconnect 后重新订阅和重新 bootstrap。
   - heartbeat / stale detection。
   - event timestamp persisted as source timestamp。
   - bounded in-memory state，SQLite write batching。
   - REST fallback when socket is stale or disconnected。

## 6. No-leakage constraints for later implementation

- WebSocket event `timestamp` is the only acceptable source timestamp for CLOB features.
- Feature aggregation window must close at or before the K-line `bar_close_time` used by feature construction.
- Arrival time may be stored for diagnostics but must not determine feature visibility.
- Replayed or delayed messages must be ignored for bars whose feature cutoff has already passed.
- If book state is reconstructed from incremental events, every derived snapshot needs the latest applied source timestamp and orderbook `hash` when available.

## 7. Follow-up task

Proceed to F2: create `docs/clob-aggregation-design.md` with explicit 5s / 15s / 60s aggregation windows, midpoint change, spread mean/max, depth imbalance, quote update count, best bid/ask volatility, source timestamp semantics, retention, and ordered / walk-forward compatibility.

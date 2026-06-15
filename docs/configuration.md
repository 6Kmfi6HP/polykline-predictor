# Configuration

Configuration is read from environment variables. For local development, copy `.env.example` to `.env`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `POLYKLINE_DB_PATH` | `data/app.db` | SQLite database path. |
| `POLYKLINE_MODEL_DIR` | `models` | Directory for trained model artifacts. |
| `POLYKLINE_ASSETS` | `BTC,ETH,SOL,XRP` | Supported assets for collection and modeling. |
| `POLYKLINE_INTERVAL` | `5m` | Default K-line interval. |
| `BINANCE_SPOT_BASE_URL` | `https://api.binance.com` | Binance spot API base URL. |
| `BINANCE_FUTURES_BASE_URL` | `https://fapi.binance.com` | Binance futures API base URL. |
| `POLYMARKET_GAMMA_BASE_URL` | `https://gamma-api.polymarket.com` | Polymarket Gamma API base URL. |
| `POLYMARKET_CLOB_BASE_URL` | `https://clob.polymarket.com` | Polymarket CLOB API base URL. |
| `POLYKLINE_REALTIME_ENABLED` | `1` | Enables the API startup refresh loop. Use `0` to disable. |
| `POLYKLINE_REFRESH_SECONDS` | `60` | Refresh interval for the realtime loop. |
| `POLYKLINE_REALTIME_ASSETS` | `BTC,ETH,SOL,XRP` | Assets refreshed by the realtime loop. |
| `LOG_LEVEL` | `INFO` | Logging verbosity. |

Do not commit `.env` or production databases.

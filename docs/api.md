# API Reference

Start the server:

```bash
make api
```

Base URL:

```text
http://localhost:8088
```

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Static dashboard. |
| `GET` | `/api/health` | Health check. |
| `GET` | `/api/counts` | Row counts for storage tables. |
| `GET` | `/api/predictions/latest?asset=BTC&interval=5m&refresh=false` | Latest prediction. |
| `POST` | `/api/predictions/refresh?asset=BTC&interval=5m&collect_polymarket=true` | Collect/build/predict refresh. |
| `GET` | `/api/predictions/history?asset=BTC&interval=5m&limit=100` | Recent predictions. |
| `GET` | `/api/features/latest?asset=BTC&interval=5m` | Latest feature row. |
| `POST` | `/api/training/run` | Build features and train models. |
| `GET` | `/api/models/performance` | Model registry metrics. |
| `POST` | `/api/models/walk-forward` | Walk-forward validation run. |

FastAPI also exposes interactive docs at `/docs` and OpenAPI JSON at `/openapi.json`.

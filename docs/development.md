# Development

## Local loop

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
make smoke
```

## Testing strategy

- Unit tests should prefer synthetic data.
- Collector tests should mock external API responses.
- Model tests should validate schema, feature column ordering, and no-label leakage rather than chase a specific profitable metric.

## Adding a new feature family

1. Add raw storage fields or a new table if needed.
2. Update the collector or feature builder.
3. Keep timestamp alignment explicit.
4. Update feature-set selection in training.
5. Add tests for null handling and time alignment.
6. Document the feature in `docs/modeling.md`.

## Adding a new asset

1. Add the asset mapping in `app/config.py`.
2. Confirm Binance symbol availability.
3. Confirm relevant Polymarket market discovery behavior.
4. Run a real-data collection smoke test.

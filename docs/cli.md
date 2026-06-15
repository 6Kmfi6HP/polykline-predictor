# CLI Usage

All commands can be run through Python module execution:

```bash
python -m app.cli <command> [options]
```

After editable installation, the console script is also available:

```bash
polykline <command> [options]
```

## Commands

### Initialize storage

```bash
python -m app.cli init-db
```

### Collect K-lines

```bash
python -m app.cli collect-klines --asset BTC --interval 5m --limit 1000
```

### Collect Polymarket Gamma markets

```bash
python -m app.cli collect-polymarket --asset BTC --limit 100 --horizons 5,15
```

### Collect Polymarket CLOB snapshots

```bash
python -m app.cli collect-clob --asset BTC --max-slots 5 --horizon 5
```

### Collect futures sentiment

```bash
python -m app.cli collect-futures --asset BTC --interval 5m
```

### Build features

```bash
python -m app.cli build-features --asset BTC --interval 5m
```

### Train models

```bash
python -m app.cli train --asset BTC --interval 5m --kind all --feature-set all
```

`--kind` can be `direction`, `return`, or `all`.

### Predict

```bash
python -m app.cli predict --asset BTC --interval 5m
```

### Refresh and predict

```bash
python -m app.cli refresh --asset BTC --interval 5m --polymarket
```

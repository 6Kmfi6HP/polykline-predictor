from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from app.collectors.binance_klines import BinanceKlinesCollector
from app.collectors.futures_sentiment import BinanceFuturesSentimentCollector
from app.collectors.polymarket_clob import PolymarketClobCollector
from app.collectors.polymarket_gamma import PolymarketGammaCollector
from app.features.build_feature_bar import build_and_store
from app.features.clob_aggregate_features import clob_aggregate_feature_coverage
from app.features.clob_aggregation_preview import preview_clob_aggregates
from app.features.clob_aggregation_store import materialize_clob_aggregates
from app.features.clob_snapshot_diagnostics import clob_snapshot_cutoff_offsets
from app.inference.predictor import predict_latest
from app.models.registry import clean_legacy_model_registry_versions, sync_model_registry_from_artifacts
from app.services.realtime import refresh_and_predict
from app.services.status import data_quality_events, data_status, system_status, table_counts, training_status, worker_health, worker_status
from app.storage.migrations import init_db
from app.storage.retention import RetentionConfig, cleanup_retention
from app.training.feature_set_candidates import resolve_feature_set_candidates
from app.training.feature_set_recommendations import recommend_feature_sets
from app.training.train import train_direction_model, train_return_model
from app.training.walk_forward import DEFAULT_ABLATION_FEATURE_SETS, recent_walk_forward_runs, walk_forward_feature_set_ablation, walk_forward_validate


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def main() -> None:
    p = argparse.ArgumentParser(prog='polykline')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('init-db')
    sub.add_parser('counts')
    sub.add_parser('status')
    sub.add_parser('workers')
    sub.add_parser('sync-models')
    sub.add_parser('clean-model-registry')

    x = sub.add_parser('worker-health')
    x.add_argument('--name', choices=['data-worker', 'trainer', 'predictor'])
    x.add_argument('--quiet', action='store_true')

    x = sub.add_parser('collect-klines')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')
    x.add_argument('--limit', type=int, default=1000)

    x = sub.add_parser('backfill')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')
    x.add_argument('--limit', type=int, default=1000)

    x = sub.add_parser('collect-polymarket')
    x.add_argument('--asset', required=True)
    x.add_argument('--limit', type=int, default=100)
    x.add_argument('--horizons', default='5,15')

    x = sub.add_parser('collect-clob')
    x.add_argument('--asset', required=True)
    x.add_argument('--max-slots', type=int, default=5)
    x.add_argument('--horizon', type=int)

    x = sub.add_parser('collect-futures')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')

    x = sub.add_parser('build-features')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')

    x = sub.add_parser('train')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')
    x.add_argument('--kind', choices=['direction', 'return', 'all'], default='all')
    x.add_argument('--feature-set', default='all')
    x.add_argument('--horizons', default='1,3,5')

    x = sub.add_parser('predict')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')

    x = sub.add_parser('refresh')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')
    x.add_argument('--polymarket', action='store_true')

    x = sub.add_parser('train-all')
    x.add_argument('--force', action='store_true')

    x = sub.add_parser('refresh-all')
    x.add_argument('--backfill', action='store_true')
    x.add_argument('--no-polymarket', action='store_true')

    x = sub.add_parser('worker')
    x.add_argument('name', choices=['data', 'trainer', 'predictor'])
    x.add_argument('--once', action='store_true')
    x.add_argument('--force', action='store_true')
    x.add_argument('--backfill', action='store_true')
    x.add_argument('--no-polymarket', action='store_true')

    x = sub.add_parser('data-status')
    x.add_argument('--asset')
    x.add_argument('--interval')

    x = sub.add_parser('data-quality-events')
    x.add_argument('--limit', type=int, default=20)
    x.add_argument('--severity')

    x = sub.add_parser('training-status')
    x.add_argument('--asset')
    x.add_argument('--interval')

    x = sub.add_parser('walk-forward')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')
    x.add_argument('--target', required=True)
    x.add_argument('--feature-set', default='all')
    x.add_argument('--train-size', type=int, default=2000)
    x.add_argument('--test-size', type=int, default=288)
    x.add_argument('--step-size', type=int, default=288)
    x.add_argument('--gap-bars', type=int, default=0)
    x.add_argument('--max-train-size', type=int)
    x.add_argument('--expanding', action='store_true')
    x.add_argument('--model-version')
    x.add_argument('--no-persist', action='store_true')

    x = sub.add_parser('walk-forward-runs')
    x.add_argument('--asset')
    x.add_argument('--interval')
    x.add_argument('--target')
    x.add_argument('--limit', type=int, default=20)

    x = sub.add_parser('walk-forward-ablation')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')
    x.add_argument('--target', required=True)
    x.add_argument('--feature-sets', default=','.join(DEFAULT_ABLATION_FEATURE_SETS))
    x.add_argument('--baseline-feature-set', default='kline_ta')
    x.add_argument('--train-size', type=int, default=2000)
    x.add_argument('--test-size', type=int, default=288)
    x.add_argument('--step-size', type=int, default=288)
    x.add_argument('--gap-bars', type=int, default=0)
    x.add_argument('--max-train-size', type=int)
    x.add_argument('--expanding', action='store_true')
    x.add_argument('--persist', action='store_true')

    x = sub.add_parser('feature-set-recommendations')
    x.add_argument('--asset')
    x.add_argument('--interval')
    x.add_argument('--target')
    x.add_argument('--baseline-feature-set', default='kline_ta')
    x.add_argument('--metric')
    x.add_argument('--limit', type=int, default=100)

    x = sub.add_parser('retention-cleanup')
    x.add_argument('--apply', action='store_true', help='delete matched rows/files; default is dry-run')
    x.add_argument('--prediction-days', type=int)
    x.add_argument('--orderbook-days', type=int)
    x.add_argument('--data-quality-days', type=int)
    x.add_argument('--data-quality-max-rows', type=int)
    x.add_argument('--model-keep-recent', type=int)

    x = sub.add_parser('feature-set-candidates')
    x.add_argument('--asset')
    x.add_argument('--interval')
    x.add_argument('--target')
    x.add_argument('--baseline-feature-set', default='kline_ta')
    x.add_argument('--metric')
    x.add_argument('--limit', type=int, default=100)
    x.add_argument('--require-gate-pass', action='store_true')

    x = sub.add_parser('clob-aggregate-preview')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')
    x.add_argument('--horizon', type=int)
    x.add_argument('--limit-bars', type=int, default=5)
    x.add_argument('--snapshot-limit', type=int, default=1000)
    x.add_argument('--include-null', action='store_true')

    x = sub.add_parser('clob-aggregate-materialize')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')
    x.add_argument('--horizon', type=int)
    x.add_argument('--limit-bars', type=int, default=288)
    x.add_argument('--snapshot-limit', type=int, default=10000)
    x.add_argument('--apply', action='store_true', help='write aggregate rows; default is dry-run')

    x = sub.add_parser('clob-aggregate-coverage')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')

    x = sub.add_parser('clob-snapshot-cutoff-diagnostics')
    x.add_argument('--asset', required=True)
    x.add_argument('--interval', default='5m')
    x.add_argument('--horizon', type=int)
    x.add_argument('--limit-bars', type=int, default=288)
    x.add_argument('--snapshot-limit', type=int, default=10000)

    a = p.parse_args()
    if a.cmd == 'init-db':
        print(init_db())
    elif a.cmd == 'counts':
        _print(table_counts())
    elif a.cmd == 'status':
        _print(system_status())
    elif a.cmd == 'workers':
        _print(worker_status())
    elif a.cmd == 'worker-health':
        result = worker_health(a.name)
        if not a.quiet:
            _print(result)
        if not result.get('ok'):
            sys.exit(1)
    elif a.cmd == 'sync-models':
        _print({'synced': sync_model_registry_from_artifacts(), 'legacy_deleted': clean_legacy_model_registry_versions()})
    elif a.cmd == 'clean-model-registry':
        _print({'legacy_deleted': clean_legacy_model_registry_versions()})
    elif a.cmd in ('collect-klines', 'backfill'):
        print(BinanceKlinesCollector().collect_recent(a.asset, a.interval, a.limit))
    elif a.cmd == 'collect-polymarket':
        horizons = [int(x) for x in a.horizons.split(',') if x.strip()]
        print(PolymarketGammaCollector().collect(a.asset, a.limit, horizons=horizons))
    elif a.cmd == 'collect-clob':
        print(PolymarketClobCollector().collect_for_asset(a.asset, a.max_slots, horizon_minutes=a.horizon))
    elif a.cmd == 'collect-futures':
        print(BinanceFuturesSentimentCollector().collect(a.asset, a.interval))
    elif a.cmd == 'build-features':
        _print(build_and_store(a.asset, a.interval))
    elif a.cmd == 'train':
        res = []
        horizons = [int(x) for x in a.horizons.split(',') if x.strip()]
        for h in horizons:
            if a.kind in ('direction', 'all'):
                res.append(train_direction_model(a.asset, a.interval, h, a.feature_set))
            if a.kind in ('return', 'all'):
                res.append(train_return_model(a.asset, a.interval, h, a.feature_set))
        _print(res)
    elif a.cmd == 'predict':
        _print(predict_latest(a.asset, a.interval))
    elif a.cmd == 'refresh':
        _print(refresh_and_predict(a.asset, a.interval, collect_polymarket=a.polymarket))
    elif a.cmd == 'train-all':
        from app.services.training_worker import run_once
        _print(run_once(force=a.force))
    elif a.cmd == 'refresh-all':
        from app.services.data_worker import run_once as data_once
        from app.services.prediction_worker import run_once as predict_once
        _print({
            'data': data_once(backfill=a.backfill, collect_polymarket=not a.no_polymarket, collect_clob=not a.no_polymarket),
            'predictions': predict_once(),
        })
    elif a.cmd == 'worker':
        if a.name == 'data':
            from app.services.data_worker import loop, run_once
            _print(run_once(backfill=a.backfill, collect_polymarket=not a.no_polymarket, collect_clob=not a.no_polymarket)) if a.once else loop()
        elif a.name == 'trainer':
            from app.services.training_worker import loop, run_once
            _print(run_once(force=a.force)) if a.once else loop()
        elif a.name == 'predictor':
            from app.services.prediction_worker import loop, run_once
            _print(run_once()) if a.once else loop()
    elif a.cmd == 'data-status':
        _print(data_status(a.asset, a.interval))
    elif a.cmd == 'data-quality-events':
        _print(data_quality_events(limit=a.limit, severity=a.severity))
    elif a.cmd == 'training-status':
        _print(training_status(a.asset, a.interval))
    elif a.cmd == 'walk-forward':
        _print(walk_forward_validate(
            a.asset,
            a.interval,
            a.target,
            feature_set=a.feature_set,
            train_size=a.train_size,
            test_size=a.test_size,
            step_size=a.step_size,
            gap_bars=a.gap_bars,
            max_train_size=a.max_train_size,
            expanding=a.expanding,
            persist=not a.no_persist,
            model_version=a.model_version,
        ))
    elif a.cmd == 'walk-forward-runs':
        _print(recent_walk_forward_runs(a.asset, a.interval, a.target, a.limit))
    elif a.cmd == 'walk-forward-ablation':
        feature_sets = [x.strip() for x in a.feature_sets.split(',') if x.strip()]
        _print(walk_forward_feature_set_ablation(
            a.asset,
            a.interval,
            a.target,
            feature_sets=feature_sets,
            baseline_feature_set=a.baseline_feature_set,
            train_size=a.train_size,
            test_size=a.test_size,
            step_size=a.step_size,
            gap_bars=a.gap_bars,
            max_train_size=a.max_train_size,
            expanding=a.expanding,
            persist=a.persist,
        ))
    elif a.cmd == 'retention-cleanup':
        defaults = RetentionConfig.from_settings()
        cfg = RetentionConfig(
            prediction_days=a.prediction_days if a.prediction_days is not None else defaults.prediction_days,
            orderbook_days=a.orderbook_days if a.orderbook_days is not None else defaults.orderbook_days,
            data_quality_days=a.data_quality_days if a.data_quality_days is not None else defaults.data_quality_days,
            data_quality_max_rows=a.data_quality_max_rows if a.data_quality_max_rows is not None else defaults.data_quality_max_rows,
            model_keep_recent=a.model_keep_recent if a.model_keep_recent is not None else defaults.model_keep_recent,
        )
        _print(cleanup_retention(config=cfg, dry_run=not a.apply))
    elif a.cmd == 'feature-set-recommendations':
        _print(recommend_feature_sets(
            asset=a.asset,
            interval=a.interval,
            target=a.target,
            baseline_feature_set=a.baseline_feature_set,
            metric=a.metric,
            limit=a.limit,
        ))
    elif a.cmd == 'feature-set-candidates':
        recommendations = recommend_feature_sets(
            asset=a.asset,
            interval=a.interval,
            target=a.target,
            baseline_feature_set=a.baseline_feature_set,
            metric=a.metric,
            limit=a.limit,
        )
        _print(resolve_feature_set_candidates(recommendations, require_gate_pass=a.require_gate_pass))
    elif a.cmd == 'clob-aggregate-preview':
        _print(preview_clob_aggregates(
            a.asset,
            a.interval,
            horizon_minutes=a.horizon,
            limit_bars=a.limit_bars,
            snapshot_limit=a.snapshot_limit,
            include_null=a.include_null,
        ))
    elif a.cmd == 'clob-aggregate-materialize':
        _print(materialize_clob_aggregates(
            a.asset,
            a.interval,
            horizon_minutes=a.horizon,
            limit_bars=a.limit_bars,
            snapshot_limit=a.snapshot_limit,
            apply=a.apply,
        ))
    elif a.cmd == 'clob-aggregate-coverage':
        _print(clob_aggregate_feature_coverage(a.asset, a.interval))
    elif a.cmd == 'clob-snapshot-cutoff-diagnostics':
        _print(clob_snapshot_cutoff_offsets(
            a.asset,
            a.interval,
            horizon_minutes=a.horizon,
            limit_bars=a.limit_bars,
            snapshot_limit=a.snapshot_limit,
        ))


if __name__ == '__main__':
    main()

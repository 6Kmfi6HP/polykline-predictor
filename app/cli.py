from __future__ import annotations

import argparse, json
from app.collectors.binance_klines import BinanceKlinesCollector
from app.collectors.futures_sentiment import BinanceFuturesSentimentCollector
from app.collectors.polymarket_clob import PolymarketClobCollector
from app.collectors.polymarket_gamma import PolymarketGammaCollector
from app.features.build_feature_bar import build_and_store
from app.inference.predictor import predict_latest
from app.services.realtime import refresh_and_predict
from app.storage.migrations import init_db
from app.training.train import train_direction_model, train_return_model


def main():
    p = argparse.ArgumentParser(prog='polykline'); sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('init-db')
    x=sub.add_parser('collect-klines'); x.add_argument('--asset', required=True); x.add_argument('--interval', default='5m'); x.add_argument('--limit', type=int, default=1000)
    x=sub.add_parser('collect-polymarket'); x.add_argument('--asset', required=True); x.add_argument('--limit', type=int, default=100); x.add_argument('--horizons', default='5,15')
    x=sub.add_parser('collect-clob'); x.add_argument('--asset', required=True); x.add_argument('--max-slots', type=int, default=5); x.add_argument('--horizon', type=int)
    x=sub.add_parser('collect-futures'); x.add_argument('--asset', required=True); x.add_argument('--interval', default='5m')
    x=sub.add_parser('build-features'); x.add_argument('--asset', required=True); x.add_argument('--interval', default='5m')
    x=sub.add_parser('train'); x.add_argument('--asset', required=True); x.add_argument('--interval', default='5m'); x.add_argument('--kind', choices=['direction','return','all'], default='all'); x.add_argument('--feature-set', default='all')
    x=sub.add_parser('predict'); x.add_argument('--asset', required=True); x.add_argument('--interval', default='5m')
    x=sub.add_parser('refresh'); x.add_argument('--asset', required=True); x.add_argument('--interval', default='5m'); x.add_argument('--polymarket', action='store_true')
    a = p.parse_args()
    if a.cmd == 'init-db': print(init_db())
    elif a.cmd == 'collect-klines': print(BinanceKlinesCollector().collect_recent(a.asset, a.interval, a.limit))
    elif a.cmd == 'collect-polymarket': print(PolymarketGammaCollector().collect(a.asset, a.limit, horizons=[int(x) for x in a.horizons.split(',') if x.strip()]))
    elif a.cmd == 'collect-clob': print(PolymarketClobCollector().collect_for_asset(a.asset, a.max_slots, horizon_minutes=a.horizon))
    elif a.cmd == 'collect-futures': print(BinanceFuturesSentimentCollector().collect(a.asset, a.interval))
    elif a.cmd == 'build-features': print(json.dumps(build_and_store(a.asset, a.interval), indent=2))
    elif a.cmd == 'train':
        res=[]
        for h in (1,3,5):
            if a.kind in ('direction','all'): res.append(train_direction_model(a.asset, a.interval, h, a.feature_set))
            if a.kind in ('return','all'): res.append(train_return_model(a.asset, a.interval, h, a.feature_set))
        print(json.dumps(res, indent=2))
    elif a.cmd == 'predict': print(json.dumps(predict_latest(a.asset, a.interval), indent=2))
    elif a.cmd == 'refresh': print(json.dumps(refresh_and_predict(a.asset, a.interval, collect_polymarket=a.polymarket), indent=2))

if __name__ == '__main__': main()

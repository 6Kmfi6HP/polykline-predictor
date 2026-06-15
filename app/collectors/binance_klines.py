from __future__ import annotations

import argparse
import time
from typing import Any

import requests

from app.config import get_settings, symbol_for_asset
from app.storage.db import upsert_many


class BinanceKlinesCollector:
    def __init__(self, base_url: str | None = None, timeout: int = 20):
        self.base_url = (base_url or get_settings().binance_spot_base_url).rstrip('/')
        self.timeout = timeout

    def fetch_klines(self, asset: str, interval: str = '5m', limit: int = 1000, start_time_ms: int | None = None, end_time_ms: int | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {'symbol': symbol_for_asset(asset), 'interval': interval, 'limit': min(limit, 1000)}
        if start_time_ms is not None:
            params['startTime'] = start_time_ms
        if end_time_ms is not None:
            params['endTime'] = end_time_ms
        r = requests.get(f'{self.base_url}/api/v3/klines', params=params, timeout=self.timeout)
        r.raise_for_status()
        return [self._normalize(asset.upper(), interval, row) for row in r.json()]

    def collect_recent(self, asset: str, interval: str = '5m', limit: int = 1000) -> int:
        return self.save(self.fetch_klines(asset, interval, limit))

    def save(self, rows: list[dict[str, Any]]) -> int:
        return upsert_many('crypto_klines', rows, ['exchange', 'asset', 'interval', 'open_time'])

    @staticmethod
    def _normalize(asset: str, interval: str, row: list[Any]) -> dict[str, Any]:
        return {
            'exchange': 'binance_spot', 'asset': asset, 'interval': interval,
            'open_time': int(row[0]), 'close_time': int(row[6]),
            'open': float(row[1]), 'high': float(row[2]), 'low': float(row[3]), 'close': float(row[4]),
            'volume': float(row[5]), 'quote_volume': float(row[7]), 'trades': int(row[8]),
            'taker_buy_volume': float(row[9]), 'taker_buy_quote_volume': float(row[10]), 'created_at': int(time.time()),
        }


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument('--asset', required=True); p.add_argument('--interval', default='5m'); p.add_argument('--limit', type=int, default=1000)
    a = p.parse_args(); print(BinanceKlinesCollector().collect_recent(a.asset, a.interval, a.limit))

if __name__ == '__main__':
    main()

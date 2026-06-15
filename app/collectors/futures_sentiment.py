from __future__ import annotations

import argparse
import time
from typing import Any

import requests

from app.config import get_settings, symbol_for_asset
from app.storage.db import fetch_one, upsert_many

class BinanceFuturesSentimentCollector:
    def __init__(self, base_url: str | None = None, timeout: int = 20):
        self.base_url = (base_url or get_settings().binance_futures_base_url).rstrip('/')
        self.timeout = timeout

    def collect(self, asset: str, interval: str = '5m') -> int:
        return upsert_many('futures_sentiment', [self.fetch_snapshot(asset, interval)], ['exchange', 'asset', 'interval', 'ts'])

    def fetch_snapshot(self, asset: str, interval: str = '5m') -> dict[str, Any]:
        asset = asset.upper(); symbol = symbol_for_asset(asset); now = int(time.time())
        oi = self._get('/fapi/v1/openInterest', {'symbol': symbol})
        funding = self._get('/fapi/v1/fundingRate', {'symbol': symbol, 'limit': 1})
        ls = self._get('/futures/data/globalLongShortAccountRatio', {'symbol': symbol, 'period': interval, 'limit': 1})
        taker = self._get('/futures/data/takerlongshortRatio', {'symbol': symbol, 'period': interval, 'limit': 1})
        oi_val = _float(oi.get('openInterest')) if isinstance(oi, dict) else None
        prev = fetch_one('SELECT open_interest FROM futures_sentiment WHERE exchange=? AND asset=? AND interval=? ORDER BY ts DESC LIMIT 1', ('binance_futures', asset, interval))
        prev_oi = prev.get('open_interest') if prev else None
        oi_chg = (oi_val - prev_oi) / prev_oi if oi_val is not None and prev_oi not in (None, 0) else None
        frow = funding[-1] if isinstance(funding, list) and funding else {}
        lrow = ls[-1] if isinstance(ls, list) and ls else {}
        trow = taker[-1] if isinstance(taker, list) and taker else {}
        return {'exchange': 'binance_futures', 'asset': asset, 'interval': interval, 'ts': now, 'open_interest': oi_val, 'open_interest_change': oi_chg, 'funding_rate': _float(frow.get('fundingRate')), 'top_trader_long_ratio': _float(lrow.get('longAccount')), 'top_trader_short_ratio': _float(lrow.get('shortAccount')), 'long_short_account_ratio': _float(lrow.get('longShortRatio')), 'taker_buy_sell_ratio': _float(trow.get('buySellRatio')), 'created_at': now}

    def _get(self, path: str, params: dict[str, Any]) -> Any:
        r = requests.get(f'{self.base_url}{path}', params=params, timeout=self.timeout)
        return r.json() if r.status_code < 400 else {}

def _float(v: Any) -> float | None:
    try: return float(v)
    except Exception: return None

def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument('--asset', required=True); p.add_argument('--interval', default='5m')
    a = p.parse_args(); print(BinanceFuturesSentimentCollector().collect(a.asset, a.interval))

if __name__ == '__main__':
    main()

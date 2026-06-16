from __future__ import annotations

import argparse
import hashlib
import json
import time
from typing import Any

import requests

from app.config import get_settings
from app.storage.db import fetch_all, insert_many

class PolymarketClobCollector:
    def __init__(self, base_url: str | None = None, timeout: int = 20):
        self.base_url = (base_url or get_settings().polymarket_clob_base_url).rstrip('/')
        self.timeout = timeout

    def collect_for_asset(self, asset: str, max_slots: int = 5, horizon_minutes: int | None = None) -> int:
        
        if horizon_minutes is not None:
            slots = fetch_all('SELECT asset, horizon_minutes, slot_ts, up_token_id, down_token_id FROM polymarket_slots WHERE asset=? AND horizon_minutes=? AND active=1 AND closed=0 AND slot_ts >= ? ORDER BY slot_ts ASC LIMIT ?', (asset.upper(), int(horizon_minutes), int(time.time()) - 900, max_slots))
        else:
            slots = fetch_all('SELECT asset, horizon_minutes, slot_ts, up_token_id, down_token_id FROM polymarket_slots WHERE asset=? AND active=1 AND closed=0 AND slot_ts >= ? ORDER BY slot_ts ASC LIMIT ?', (asset.upper(), int(time.time()) - 900, max_slots))
        rows = []
        for s in slots:
            # Use the UP/YES token as the canonical market-side order book.
            # Mixing UP and DOWN books makes midpoint/spread/depth features ambiguous.
            token = s.get('up_token_id')
            if token:
                snap = self.snapshot(asset, s.get('slot_ts'), str(token), int(s.get('horizon_minutes') or 5))
                if snap: rows.append(snap)
        return insert_many('polymarket_orderbook_snapshots', rows)

    def snapshot(self, asset: str, slot_ts: int | None, token_id: str, horizon_minutes: int = 5) -> dict[str, Any] | None:
        book = self._book(token_id); now = int(time.time())
        bids = _levels((book or {}).get('bids') or []); asks = _levels((book or {}).get('asks') or [])
        bids = sorted(bids, key=lambda x: x[0], reverse=True); asks = sorted(asks, key=lambda x: x[0])
        best_bid = bids[0][0] if bids else None; best_ask = asks[0][0] if asks else None
        spread = (best_ask - best_bid) if best_bid is not None and best_ask is not None else self._number('/spread', token_id, ['spread'])
        midpoint = ((best_bid + best_ask) / 2) if best_bid is not None and best_ask is not None else self._number('/midpoint', token_id, ['mid', 'midpoint'])
        bd1 = sum(x[1] for x in bids[:1]) if bids else None; ad1 = sum(x[1] for x in asks[:1]) if asks else None
        bd5 = sum(x[1] for x in bids[:5]) if bids else None; ad5 = sum(x[1] for x in asks[:5]) if asks else None
        denom = (bd5 or 0) + (ad5 or 0); imb = ((bd5 or 0) - (ad5 or 0)) / denom if denom else None
        return {'asset': asset.upper(), 'horizon_minutes': int(horizon_minutes), 'slot_ts': slot_ts, 'token_id': token_id, 'ts': now, 'best_bid': best_bid, 'best_ask': best_ask, 'midpoint': midpoint, 'spread': spread, 'bid_depth_1': bd1, 'ask_depth_1': ad1, 'bid_depth_5': bd5, 'ask_depth_5': ad5, 'imbalance': imb, 'book_hash': _book_hash(bids, asks)}

    def _book(self, token_id: str) -> dict[str, Any] | None:
        r = requests.get(f'{self.base_url}/book', params={'token_id': token_id}, timeout=self.timeout)
        return r.json() if r.status_code < 400 and isinstance(r.json(), dict) else None

    def _number(self, path: str, token_id: str, keys: list[str]) -> float | None:
        r = requests.get(f'{self.base_url}{path}', params={'token_id': token_id}, timeout=self.timeout)
        if r.status_code >= 400: return None
        d = r.json()
        if isinstance(d, dict):
            for k in keys:
                if k in d: return _float(d[k])
        return _float(d)

def _levels(values: list[Any]) -> list[tuple[float, float]]:
    out = []
    for v in values:
        if isinstance(v, dict): p, s = _float(v.get('price') or v.get('p')), _float(v.get('size') or v.get('s'))
        elif isinstance(v, (list, tuple)) and len(v) >= 2: p, s = _float(v[0]), _float(v[1])
        else: continue
        if p is not None and s is not None: out.append((p, s))
    return out

def _book_hash(bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> str | None:
    if not bids and not asks:
        return None
    payload = {
        'bids': [[round(price, 10), round(size, 10)] for price, size in bids],
        'asks': [[round(price, 10), round(size, 10)] for price, size in asks],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()

def _float(v: Any) -> float | None:
    try: return float(v)
    except Exception: return None

def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument('--asset', required=True); p.add_argument('--max-slots', type=int, default=5)
    a = p.parse_args(); print(PolymarketClobCollector().collect_for_asset(a.asset, a.max_slots))

if __name__ == '__main__':
    main()

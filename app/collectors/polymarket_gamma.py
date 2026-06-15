from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Iterable

import requests

from app.config import get_settings
from app.storage.db import upsert_many

ASSET_SEARCH_TERMS = {
    'BTC': ['bitcoin', 'btc'],
    'ETH': ['ethereum', 'eth'],
    'SOL': ['solana', 'sol'],
    'XRP': ['xrp'],
}
SHORT_HORIZONS = (5, 15)
ASSET_SLUG_PREFIX = {'BTC': 'btc', 'ETH': 'eth', 'SOL': 'sol', 'XRP': 'xrp'}


class PolymarketShortMarketCollector:
    """Discover active short-horizon crypto Up/Down markets.

    Primary source: CLOB sampling-markets. The official CLOB v2 SDK is
    supported via use_sdk=True, but REST is the default because it exposes
    request timeouts and is safer for long-running collectors. Gamma search is
    not used for primary discovery because it returns unrelated long-horizon
    Yes/No markets.
    """

    def __init__(self, clob_base_url: str | None = None, gamma_base_url: str | None = None, timeout: int = 20, use_sdk: bool = False):
        s = get_settings()
        self.clob_base_url = (clob_base_url or s.polymarket_clob_base_url).rstrip('/')
        self.gamma_base_url = (gamma_base_url or s.polymarket_gamma_base_url).rstrip('/')
        self.timeout = timeout
        self.use_sdk = use_sdk
        self._sdk_client = None
        if use_sdk:
            try:
                from py_clob_client_v2 import ClobClient
                self._sdk_client = ClobClient(host=self.clob_base_url, chain_id=137)
            except Exception:
                self._sdk_client = None

    def discover_short_markets(self, asset: str, horizons: Iterable[int] = SHORT_HORIZONS, max_pages: int = 8) -> list[dict[str, Any]]:
        asset = asset.upper()
        wanted = set(int(h) for h in horizons)
        out: list[dict[str, Any]] = []
        seen: set[str] = set()

        # Primary path for crypto short markets: deterministic recurring slugs.
        # Examples observed from Gamma:
        #   btc-updown-5m-1781496900
        #   eth-updown-15m-1781497800
        # The numeric suffix is the market end timestamp in seconds.
        for row in self._discover_by_slug_schedule(asset, wanted):
            key = f"{row['asset']}:{row['horizon_minutes']}:{row['slot_ts']}:{row.get('condition_id') or row.get('slug')}"
            if key not in seen:
                seen.add(key)
                out.append(row)

        # Fallback path: scan events/CLOB pages for structure changes. This is
        # intentionally secondary because generic text/tag search returns many
        # irrelevant long-term markets.
        if not out:
            for market in self._iter_sampling_markets(max_pages=max_pages):
                horizon = self._detect_horizon_minutes(market)
                if horizon not in wanted:
                    continue
                if not self._looks_like_short_asset_updown(asset, market):
                    continue
                row = self._normalize_clob_market(asset, horizon, market)
                if not row:
                    continue
                key = f"{row['asset']}:{row['horizon_minutes']}:{row['slot_ts']}:{row.get('condition_id') or row.get('slug')}"
                if key in seen:
                    continue
                seen.add(key)
                out.append(row)
        return sorted(out, key=lambda r: (r['asset'], r['horizon_minutes'], r['slot_ts']))

    def _discover_by_slug_schedule(self, asset: str, horizons: Iterable[int]) -> list[dict[str, Any]]:
        prefix = ASSET_SLUG_PREFIX.get(asset.upper())
        if not prefix:
            return []
        now = int(time.time())
        rows: list[dict[str, Any]] = []
        for horizon in horizons:
            step = int(horizon) * 60
            current_end = ((now // step) + 1) * step
            # Include recent/current and near-future slots. Polymarket often
            # publishes a batch of future short markets, and using a small window
            # makes dashboard refresh fast and reliable.
            for offset in range(-1, 5):
                slot_ts = current_end + offset * step
                if slot_ts <= 0:
                    continue
                slug = f'{prefix}-updown-{int(horizon)}m-{slot_ts}'
                for market in self._fetch_gamma_markets_by_event_slug(slug):
                    row = self._normalize_gamma_market(asset, int(horizon), market, source='gamma_slug_schedule')
                    if row:
                        rows.append(row)
        return rows

    def _fetch_gamma_markets_by_event_slug(self, slug: str) -> list[dict[str, Any]]:
        try:
            r = requests.get(f'{self.gamma_base_url}/events', params={'slug': slug}, timeout=self.timeout)
            r.raise_for_status()
            payload = r.json()
        except Exception:
            return []
        events = payload.get('events') if isinstance(payload, dict) else payload
        out: list[dict[str, Any]] = []
        for event in events or []:
            for market in event.get('markets') or []:
                merged = dict(market)
                merged.setdefault('event_slug', event.get('slug'))
                merged.setdefault('event_title', event.get('title'))
                merged.setdefault('event_endDate', event.get('endDate'))
                out.append(merged)
        return out

    def _normalize_gamma_market(self, asset: str, horizon: int, m: dict[str, Any], source: str) -> dict[str, Any] | None:
        outcomes = _listish(m.get('outcomes'))
        prices = _listish(m.get('outcomePrices'))
        token_ids = _listish(m.get('clobTokenIds') or m.get('tokenIds') or m.get('tokens'))
        if not outcomes or not token_ids:
            return None
        up_i = _find_idx(outcomes, ['up', 'yes', 'higher', 'above'])
        down_i = _find_idx(outcomes, ['down', 'no', 'lower', 'below'])
        if up_i is None:
            up_i = 0
        if down_i is None:
            down_i = 1 if up_i == 0 else 0
        end_ts = _end_ts(m) or _end_ts({'endDate': m.get('event_endDate')})
        if end_ts is None:
            return None
        return {
            'asset': asset.upper(),
            'horizon_minutes': int(horizon),
            'source': source,
            'slot_ts': int(end_ts),
            'slug': m.get('slug') or m.get('event_slug'),
            'question': m.get('question') or m.get('event_title'),
            'condition_id': m.get('conditionId') or m.get('condition_id'),
            'up_token_id': _token_id_at(token_ids, up_i),
            'down_token_id': _token_id_at(token_ids, down_i),
            'up_price': _float(_at(prices, up_i)),
            'down_price': _float(_at(prices, down_i)),
            'volume': _float(m.get('volume') or m.get('volumeNum')),
            'liquidity': _float(m.get('liquidity') or m.get('liquidityNum')),
            'active': int(bool(m.get('active', True))),
            'closed': int(bool(m.get('closed', False))),
            'created_at': int(time.time()),
        }

    # Backward-compatible names used by CLI/tests.
    def search_markets(self, asset: str, limit: int = 100) -> list[dict[str, Any]]:
        pages = max(1, min(20, (limit + 999) // 1000 or 1))
        return self.discover_short_markets(asset, SHORT_HORIZONS, max_pages=pages)

    def collect(self, asset: str, limit: int = 100, horizons: Iterable[int] = SHORT_HORIZONS) -> int:
        pages = max(1, min(20, (limit + 999) // 1000 or 1))
        rows = self.discover_short_markets(asset, horizons, max_pages=pages)
        return upsert_many('polymarket_slots', rows, ['asset', 'horizon_minutes', 'slot_ts'])

    def _iter_sampling_markets(self, max_pages: int = 8):
        cursor = 'MA=='
        for _ in range(max_pages):
            payload = None
            if self._sdk_client is not None:
                try:
                    payload = self._sdk_client.get_sampling_markets(next_cursor=cursor)
                except Exception:
                    payload = None
            if payload is None:
                params = {'limit': 1000}
                if cursor:
                    params['next_cursor'] = cursor
                r = requests.get(f'{self.clob_base_url}/sampling-markets', params=params, timeout=self.timeout)
                r.raise_for_status()
                payload = r.json()
            markets = payload.get('data') if isinstance(payload, dict) else None
            for m in markets or []:
                yield m
            next_cursor = payload.get('next_cursor') or payload.get('nextCursor') if isinstance(payload, dict) else None
            if not next_cursor or next_cursor == cursor or next_cursor == 'LTE=':
                break
            cursor = next_cursor

    def _looks_like_short_asset_updown(self, asset: str, m: dict[str, Any]) -> bool:
        text = _market_text(m)
        asset_terms = ASSET_SEARCH_TERMS.get(asset, [asset.lower()])
        has_asset = any(re.search(rf'\b{re.escape(t)}\b', text) for t in asset_terms)
        if not has_asset:
            return False
        if not _has_updown_semantics(m):
            return False
        # Reject long-horizon hit-price / milestone / launch markets even if they
        # mention BTC/ETH/SOL/XRP.
        reject = ['reach $', 'hit $', 'dip to $', 'market cap', 'fdv', 'launch a token', 'before gta', 'by december', 'by 2027']
        return not any(x in text for x in reject)

    def _detect_horizon_minutes(self, m: dict[str, Any]) -> int | None:
        text = _market_text(m)
        patterns = [
            (5, [r'\b5\s?m\b(?!\s?(eth|btc|sol|xrp|usd|usdt|dollars?|tokens?|shares?))', r'\b5\s?min(?:ute)?s?\b', r'\bfive\s?min(?:ute)?s?\b']),
            (15, [r'\b15\s?m\b(?!\s?(eth|btc|sol|xrp|usd|usdt|dollars?|tokens?|shares?))', r'\b15\s?min(?:ute)?s?\b', r'\bfifteen\s?min(?:ute)?s?\b']),
        ]
        for minutes, pats in patterns:
            if any(re.search(p, text) for p in pats):
                return minutes
        # Fallback for timestamped slugs like btc-up-or-down-15m-...
        slug = str(m.get('market_slug') or m.get('slug') or '').lower()
        if '15m' in slug:
            return 15
        if '5m' in slug:
            return 5
        return None

    def _normalize_clob_market(self, asset: str, horizon: int, m: dict[str, Any]) -> dict[str, Any] | None:
        tokens = _listish(m.get('tokens'))
        if len(tokens) < 2:
            return None
        up_i = _find_outcome_idx(tokens, ['up', 'yes', 'higher', 'above'])
        down_i = _find_outcome_idx(tokens, ['down', 'no', 'lower', 'below'])
        if up_i is None:
            up_i = 0
        if down_i is None:
            down_i = 1 if up_i == 0 else 0
        up_tok = _token_at(tokens, up_i)
        down_tok = _token_at(tokens, down_i)
        end_ts = _end_ts(m)
        if end_ts is None:
            return None
        return {
            'asset': asset,
            'horizon_minutes': int(horizon),
            'source': 'clob_sampling_markets_sdk' if self._sdk_client is not None else 'clob_sampling_markets_rest',
            'slot_ts': int(end_ts),
            'slug': m.get('market_slug') or m.get('slug'),
            'question': m.get('question') or m.get('title'),
            'condition_id': m.get('condition_id') or m.get('conditionId'),
            'up_token_id': up_tok.get('token_id') if isinstance(up_tok, dict) else str(up_tok) if up_tok is not None else None,
            'down_token_id': down_tok.get('token_id') if isinstance(down_tok, dict) else str(down_tok) if down_tok is not None else None,
            'up_price': _float(up_tok.get('price')) if isinstance(up_tok, dict) else None,
            'down_price': _float(down_tok.get('price')) if isinstance(down_tok, dict) else None,
            'volume': _float(m.get('volume') or m.get('volume_num') or m.get('volumeNum')),
            'liquidity': _float(m.get('liquidity') or m.get('liquidity_num') or m.get('liquidityNum')),
            'active': int(bool(m.get('active', True))),
            'closed': int(bool(m.get('closed', False))),
            'created_at': int(time.time()),
        }


# Preserve old import/class name for compatibility.
PolymarketGammaCollector = PolymarketShortMarketCollector


def _market_text(m: dict[str, Any]) -> str:
    parts = [m.get('question'), m.get('market_slug'), m.get('slug'), m.get('description'), m.get('title'), m.get('tags')]
    return ' '.join(str(x or '') for x in parts).lower()


def _has_updown_semantics(m: dict[str, Any]) -> bool:
    text = _market_text(m)
    if any(p in text for p in ['up or down', 'higher or lower', 'above or below']):
        return True
    outcomes = [str((t or {}).get('outcome', t)).lower() for t in _listish(m.get('tokens') or m.get('outcomes'))]
    return any(o in ('up', 'higher', 'above', 'yes') for o in outcomes) and any(o in ('down', 'lower', 'below', 'no') for o in outcomes) and any(p in text for p in ['5m', '15m', '5 min', '15 min', '5-minute', '15-minute'])


def _listish(v: Any) -> list[Any]:
    if v is None:
        return []
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            x = json.loads(v)
            return x if isinstance(x, list) else []
        except Exception:
            return [p.strip() for p in v.split(',') if p.strip()]
    return []



def _find_idx(values: list[Any], terms: list[str]) -> int | None:
    for i, v in enumerate(values):
        if any(str(v).lower() == t for t in terms):
            return i
    for i, v in enumerate(values):
        if any(t in str(v).lower() for t in terms):
            return i
    return None


def _at(values: list[Any], i: int | None) -> Any:
    return values[i] if i is not None and 0 <= i < len(values) else None


def _token_id_at(values: list[Any], i: int | None) -> str | None:
    v = _at(values, i)
    if isinstance(v, dict):
        v = v.get('token_id') or v.get('tokenId') or v.get('id')
    return str(v) if v is not None else None

def _find_outcome_idx(tokens: list[Any], terms: list[str]) -> int | None:
    for i, token in enumerate(tokens):
        outcome = token.get('outcome') if isinstance(token, dict) else token
        if any(str(outcome).lower() == t for t in terms):
            return i
    for i, token in enumerate(tokens):
        outcome = token.get('outcome') if isinstance(token, dict) else token
        if any(t in str(outcome).lower() for t in terms):
            return i
    return None


def _token_at(values: list[Any], i: int | None) -> Any:
    return values[i] if i is not None and 0 <= i < len(values) else None


def _float(v: Any) -> float | None:
    try:
        return float(v)
    except Exception:
        return None


def _end_ts(m: dict[str, Any]) -> int | None:
    for k in ('end_date_iso', 'endDate', 'end_date', 'endDateIso', 'endDateISO'):
        v = m.get(k)
        if v:
            try:
                return int(datetime.fromisoformat(str(v).replace('Z', '+00:00')).timestamp())
            except Exception:
                pass
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--asset', required=True)
    p.add_argument('--limit', type=int, default=2000)
    p.add_argument('--horizons', default='5,15')
    args = p.parse_args()
    horizons = [int(x) for x in args.horizons.split(',') if x.strip()]
    print(PolymarketShortMarketCollector().collect(args.asset, args.limit, horizons))


if __name__ == '__main__':
    main()

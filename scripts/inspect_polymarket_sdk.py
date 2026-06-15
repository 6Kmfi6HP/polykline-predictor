from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import time
from importlib import metadata
from pathlib import Path
from typing import Any
import sys

import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings
from app.storage.db import fetch_one
from app.storage.migrations import init_db


PACKAGE_NAMES = ('polymarket-client', 'py-clob-client-v2', 'py-clob-client')
MODULE_NAMES = ('polymarket', 'py_clob_client_v2', 'py_clob_client', 'websockets')
WS_MARKET_URL = 'wss://ws-subscriptions-clob.polymarket.com/ws/market'


def main() -> None:
    parser = argparse.ArgumentParser(description='Inspect read-only Polymarket SDK/WebSocket readiness.')
    parser.add_argument('--asset', default='BTC')
    parser.add_argument('--horizon-minutes', type=int, default=5)
    parser.add_argument('--token-id')
    parser.add_argument('--network', action='store_true', help='Call public read-only REST endpoints.')
    parser.add_argument('--websocket-seconds', type=float, default=0.0, help='Optionally sample public market WebSocket messages.')
    parser.add_argument('--timeout', type=float, default=10.0)
    args = parser.parse_args()

    init_db()
    result = inspect(
        asset=args.asset,
        horizon_minutes=args.horizon_minutes,
        token_id=args.token_id,
        network=args.network,
        websocket_seconds=args.websocket_seconds,
        timeout=args.timeout,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


def inspect(
    *,
    asset: str,
    horizon_minutes: int,
    token_id: str | None,
    network: bool,
    websocket_seconds: float,
    timeout: float,
) -> dict[str, Any]:
    settings = get_settings()
    resolved_token = token_id or _token_from_db(asset, horizon_minutes)
    out: dict[str, Any] = {
        'checked_at': int(time.time()),
        'packages': {name: _package_version(name) for name in PACKAGE_NAMES},
        'modules': {name: _module_status(name) for name in MODULE_NAMES},
        'target': {'asset': asset.upper(), 'horizon_minutes': int(horizon_minutes), 'token_id': resolved_token},
        'network_enabled': bool(network),
        'websocket_seconds': float(websocket_seconds),
    }
    if network:
        out['rest'] = _rest_checks(settings.polymarket_clob_base_url.rstrip('/'), resolved_token, timeout)
    if websocket_seconds > 0:
        out['websocket'] = asyncio.run(_websocket_check(resolved_token, websocket_seconds, timeout))
    return out


def _package_version(name: str) -> dict[str, Any]:
    try:
        return {'installed': True, 'version': metadata.version(name)}
    except metadata.PackageNotFoundError:
        return {'installed': False, 'version': None}


def _module_status(name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return {'importable': False, 'error': f'{type(exc).__name__}: {exc}'}
    return {'importable': True, 'file': getattr(module, '__file__', None)}


def _token_from_db(asset: str, horizon_minutes: int) -> str | None:
    row = fetch_one(
        '''SELECT up_token_id FROM polymarket_slots
           WHERE asset=? AND horizon_minutes=? AND active=1 AND closed=0 AND up_token_id IS NOT NULL
           ORDER BY slot_ts ASC LIMIT 1''',
        (asset.upper(), int(horizon_minutes)),
    )
    return str(row['up_token_id']) if row and row.get('up_token_id') else None


def _rest_checks(base_url: str, token_id: str | None, timeout: float) -> dict[str, Any]:
    checks = {
        'time': _get_json(f'{base_url}/time', None, timeout),
        'sampling_markets': _get_json(f'{base_url}/sampling-markets', {'limit': 1}, timeout),
    }
    if token_id:
        checks.update({
            'book': _summarize_book(_get_json(f'{base_url}/book', {'token_id': token_id}, timeout)),
            'midpoint': _get_json(f'{base_url}/midpoint', {'token_id': token_id}, timeout),
            'spread': _get_json(f'{base_url}/spread', {'token_id': token_id}, timeout),
            'buy_price': _get_json(f'{base_url}/price', {'token_id': token_id, 'side': 'BUY'}, timeout),
            'sell_price': _get_json(f'{base_url}/price', {'token_id': token_id, 'side': 'SELL'}, timeout),
        })
    else:
        checks['token_scoped'] = {'skipped': True, 'reason': 'no token_id from argument or database'}
    return checks


def _get_json(url: str, params: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    try:
        response = requests.get(url, params=params, timeout=timeout)
        payload = response.json() if response.content else None
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
    return {
        'ok': response.status_code < 400,
        'status_code': response.status_code,
        'summary': _summarize_payload(payload),
    }


def _summarize_book(row: dict[str, Any]) -> dict[str, Any]:
    summary = row.get('summary')
    if not isinstance(summary, dict) or not isinstance(summary.get('keys'), list):
        return row
    payload = summary.get('sample') if isinstance(summary.get('sample'), dict) else {}
    if payload:
        row['summary'] = {
            'keys': sorted(payload.keys()),
            'bids_count': len(payload.get('bids') or []),
            'asks_count': len(payload.get('asks') or []),
            'has_timestamp': payload.get('timestamp') is not None,
            'has_hash': payload.get('hash') is not None,
        }
    return row


def _summarize_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        return {'type': 'dict', 'keys': sorted(payload.keys()), 'sample': _small(payload)}
    if isinstance(payload, list):
        return {'type': 'list', 'len': len(payload), 'first': _small(payload[0]) if payload else None}
    return {'type': type(payload).__name__, 'value': payload}


def _small(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _tiny(value[k]) for k in list(value)[:12]}
    return _tiny(value)


def _tiny(value: Any) -> Any:
    if isinstance(value, dict):
        return {'type': 'dict', 'keys': sorted(value.keys())[:20]}
    if isinstance(value, list):
        return {
            'type': 'list',
            'len': len(value),
            'first': _tiny(value[0]) if value else None,
        }
    if isinstance(value, str) and len(value) > 120:
        return f'{value[:117]}...'
    return value


async def _websocket_check(token_id: str | None, seconds: float, timeout: float) -> dict[str, Any]:
    if not token_id:
        return {'ok': False, 'skipped': True, 'reason': 'no token_id from argument or database'}
    try:
        import websockets
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
    messages: list[Any] = []
    started = time.monotonic()
    try:
        async with websockets.connect(WS_MARKET_URL, open_timeout=timeout) as ws:
            await ws.send(json.dumps({'type': 'market', 'assets_ids': [token_id], 'custom_feature_enabled': True}))
            while time.monotonic() - started < seconds and len(messages) < 5:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, min(timeout, seconds)))
                except asyncio.TimeoutError:
                    break
                messages.append(_summarize_payload(json.loads(raw)))
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}', 'messages': messages}
    return {'ok': True, 'message_count': len(messages), 'messages': messages}


if __name__ == '__main__':
    main()

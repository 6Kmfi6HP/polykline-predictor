from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

from app.config import get_settings


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else get_settings().db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA journal_mode=WAL;')
    conn.execute('PRAGMA busy_timeout=5000;')
    return conn


def execute_script(sql: str, db_path: str | Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(sql)
        conn.commit()


def fetch_all(sql: str, params: Sequence[Any] | Mapping[str, Any] = (), db_path: str | Path | None = None) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def fetch_one(sql: str, params: Sequence[Any] | Mapping[str, Any] = (), db_path: str | Path | None = None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row else None


def upsert_many(table: str, rows: list[Mapping[str, Any]], conflict_cols: Sequence[str], db_path: str | Path | None = None) -> int:
    if not rows:
        return 0
    keys = list(rows[0].keys())
    placeholders = ', '.join(['?'] * len(keys))
    columns = ', '.join(keys)
    conflict = ', '.join(conflict_cols)
    update_cols = [k for k in keys if k not in conflict_cols and k != 'id']
    values = [tuple(_norm(row.get(k)) for k in keys) for row in rows]
    if update_cols:
        update_expr = ', '.join([f'{c}=excluded.{c}' for c in update_cols])
        sql = f'INSERT INTO {table} ({columns}) VALUES ({placeholders}) ON CONFLICT({conflict}) DO UPDATE SET {update_expr}'
    else:
        sql = f'INSERT OR IGNORE INTO {table} ({columns}) VALUES ({placeholders})'
    with connect(db_path) as conn:
        conn.executemany(sql, values)
        conn.commit()
    return len(rows)


def insert_many(table: str, rows: list[Mapping[str, Any]], db_path: str | Path | None = None) -> int:
    if not rows:
        return 0
    keys = list(rows[0].keys())
    values = [tuple(_norm(row.get(k)) for k in keys) for row in rows]
    sql = f"INSERT INTO {table} ({', '.join(keys)}) VALUES ({', '.join(['?'] * len(keys))})"
    with connect(db_path) as conn:
        conn.executemany(sql, values)
        conn.commit()
    return len(rows)


def _norm(v: Any) -> Any:
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return v



def update_one(table: str, values: Mapping[str, Any], where: str, params: Sequence[Any] = (), db_path: str | Path | None = None) -> int:
    if not values:
        return 0
    keys = list(values.keys())
    sql = f"UPDATE {table} SET {', '.join([f'{k}=?' for k in keys])} WHERE {where}"
    with connect(db_path) as conn:
        cur = conn.execute(sql, tuple(_norm(values.get(k)) for k in keys) + tuple(params))
        conn.commit()
        return cur.rowcount

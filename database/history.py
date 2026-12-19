"""SQLite prediction history.

Stores ONLY: reference id, result, probability, risk, timestamp, source and
model name. No transaction features, card numbers or credentials are stored.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from src import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reference_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    prediction INTEGER NOT NULL,
    status TEXT NOT NULL,
    fraud_probability REAL NOT NULL,
    risk_category TEXT NOT NULL,
    model_name TEXT NOT NULL
)"""


def _connect() -> sqlite3.Connection:
    path = config.HISTORY_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA)
    return conn


def add_predictions(results: list[dict], source: str = "api") -> int:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    rows = [(r["reference_id"], now, source, int(r["prediction"]), r["status"],
             float(r["fraud_probability"]), r["risk_category"], r["model_name"]) for r in results]
    with closing(_connect()) as conn, conn:
        conn.executemany(
            "INSERT OR IGNORE INTO predictions (reference_id, created_at, source, prediction, status,"
            " fraud_probability, risk_category, model_name) VALUES (?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def list_history(limit: int = 50) -> list[dict]:
    with closing(_connect()) as conn:
        cur = conn.execute("SELECT reference_id, created_at, source, prediction, status,"
                           " fraud_probability, risk_category, model_name FROM predictions"
                           " ORDER BY id DESC LIMIT ?", (int(limit),))
        return [dict(r) for r in cur.fetchall()]


def count() -> int:
    with closing(_connect()) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])


def clear_history() -> int:
    with closing(_connect()) as conn, conn:
        n = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        conn.execute("DELETE FROM predictions")
    return int(n)

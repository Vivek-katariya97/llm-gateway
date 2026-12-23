"""Record every request in SQLite. Prompts and answers are never stored."""

import sqlite3
import threading
import time
from typing import Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY,
    created REAL NOT NULL,
    client TEXT NOT NULL,
    route TEXT NOT NULL,
    target TEXT,
    status TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    saved_usd REAL NOT NULL DEFAULT 0,
    fallbacks INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS requests_client ON requests (client, created);
"""


class UsageLog:
    def __init__(self, path: str):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")  # faster writes, and reads do not block them
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)

    def record(self, *, client: str, route: str, status: str, latency_ms: float, target: Optional[str] = None,
               input_tokens: int = 0, output_tokens: int = 0, cost_usd: float = 0, saved_usd: float = 0,
               fallbacks: int = 0):
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO requests (created, client, route, target, status, input_tokens, output_tokens,"
                " cost_usd, saved_usd, fallbacks, latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), client, route, target, status, input_tokens, output_tokens, cost_usd, saved_usd,
                 fallbacks, latency_ms),
            )

    def summary(self, client: str, since: float) -> dict:
        totals = """COUNT(*) AS requests,
            COALESCE(SUM(status = 'cached'), 0) AS cache_hits,
            COALESCE(SUM(status = 'error'), 0) AS errors,
            COALESCE(SUM(fallbacks > 0 AND status = 'ok'), 0) AS rescued_by_fallback,
            COALESCE(SUM(input_tokens), 0) AS input_tokens,
            COALESCE(SUM(output_tokens), 0) AS output_tokens,
            ROUND(COALESCE(SUM(cost_usd), 0), 6) AS cost_usd,
            ROUND(COALESCE(SUM(saved_usd), 0), 6) AS saved_usd,
            ROUND(COALESCE(AVG(latency_ms), 0), 1) AS avg_latency_ms"""
        where = "FROM requests WHERE client = ? AND created >= ?"
        with self._lock:
            total = self._db.execute(f"SELECT {totals} {where}", (client, since)).fetchone()
            by_target = self._db.execute(
                f"SELECT target, {totals} {where} AND target IS NOT NULL GROUP BY target ORDER BY requests DESC",
                (client, since),
            ).fetchall()
        return {"client": client, "total": dict(total), "by_target": [dict(r) for r in by_target]}

    def close(self):
        self._db.close()

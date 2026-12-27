"""Optional relational persistence backend (PostgreSQL via DATABASE_URL or SQLite).

Keeps alert drafts, approvals, per-station cooldown state, and the hash-chained
audit log durable across stateless container restarts (e.g. Neon Postgres free
tier) while remaining zero-dependency via stdlib ``sqlite3``.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Optional

ROOT = Path(os.getenv("AABHAS_ROOT", Path(__file__).resolve().parents[2])).resolve()
DEFAULT_SQLITE = ROOT / "system" / "data" / "processed" / "aabhas_alerts.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS alert_records (
    draft_id TEXT PRIMARY KEY,
    station_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    horizon TEXT NOT NULL,
    risk_band TEXT NOT NULL,
    alert_level TEXT NOT NULL,
    status TEXT NOT NULL,
    triggered_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_state (
    state_key TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at TEXT NOT NULL,
    action TEXT NOT NULL,
    hash TEXT NOT NULL,
    prev_hash TEXT,
    payload_json TEXT NOT NULL
);
"""


def database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def _is_postgres(dsn: str) -> bool:
    return dsn.startswith(("postgres://", "postgresql://"))


class AlertDBStore:
    """Thin dual-backend (PostgreSQL or SQLite) store for alert records and audit."""

    def __init__(self, dsn: Optional[str] = None, sqlite_path: Optional[Path] = None) -> None:
        self.dsn = (dsn if dsn is not None else database_url()).strip()
        self.sqlite_path = Path(sqlite_path or os.getenv("AABHAS_ALERT_DB", DEFAULT_SQLITE))
        self._use_pg = _is_postgres(self.dsn)
        self._init_schema()

    @property
    def is_postgres(self) -> bool:
        return self._use_pg

    def _connect(self):
        if self._use_pg:
            try:
                import psycopg  # type: ignore
                return psycopg.connect(self.dsn)
            except ImportError:
                import psycopg2  # type: ignore
                return psycopg2.connect(self.dsn)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.sqlite_path)

    def _ph(self) -> str:
        return "%s" if self._use_pg else "?"

    def _init_schema(self) -> None:
        if self._use_pg:
            pg_schema = _SCHEMA_SQL.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
            with self._connect() as conn:
                with conn.cursor() as cur:
                    for stmt in pg_schema.strip().split(";"):
                        if stmt.strip():
                            cur.execute(stmt)
                conn.commit()
        else:
            with self._connect() as conn:
                conn.executescript(_SCHEMA_SQL)
                conn.commit()

    def upsert_record(self, alert: dict) -> None:
        draft_id = str(alert["draft_id"])
        p = self._ph()
        sql = (
            f"INSERT INTO alert_records (draft_id, station_id, date, horizon, risk_band, "
            f"alert_level, status, triggered_at, payload_json) "
            f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}) "
            f"ON CONFLICT (draft_id) DO UPDATE SET "
            f"status = EXCLUDED.status, payload_json = EXCLUDED.payload_json"
        )
        params = (
            draft_id,
            int(alert["station_id"]),
            str(alert["date"]),
            str(alert["horizon"]),
            str(alert["risk_band"]),
            str(alert["alert_level"]),
            str(alert["status"]),
            str(alert.get("triggered_at", "")),
            json.dumps(alert),
        )
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            conn.commit()

    def get_record(self, draft_id: str) -> Optional[dict]:
        p = self._ph()
        sql = f"SELECT payload_json FROM alert_records WHERE draft_id = {p}"
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, (draft_id,))
            row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def list_records(self) -> list[dict]:
        sql = "SELECT payload_json FROM alert_records ORDER BY triggered_at DESC"
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
        return [json.loads(r[0]) for r in rows]

    def append_audit(self, entry: dict) -> None:
        p = self._ph()
        sql = (
            f"INSERT INTO alert_audit (logged_at, action, hash, prev_hash, payload_json) "
            f"VALUES ({p}, {p}, {p}, {p}, {p})"
        )
        params = (
            str(entry.get("logged_at", "")),
            str(entry.get("action", "")),
            str(entry.get("hash", "")),
            entry.get("prev_hash"),
            json.dumps(entry),
        )
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            conn.commit()

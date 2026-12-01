"""SQLite persistence layer for InsightFlow AI.

Stores sessions, dataset metadata, cleaning transformation logs, custom business
metric definitions, and query audit trails. Structured as a repository class so
hosted multi-user deployments can swap SQLite for PostgreSQL cleanly.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class SQLiteRepository:
    """Thread-safe local SQLite repository scoped by session_id."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _now_utc(self) -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    privacy_tier TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS datasets (
                    dataset_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    sheet_name TEXT,
                    row_count INTEGER NOT NULL,
                    column_count INTEGER NOT NULL,
                    quality_score REAL NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS transformation_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    destructive INTEGER NOT NULL,
                    rows_before INTEGER NOT NULL,
                    rows_after INTEGER NOT NULL,
                    detail TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS metric_definitions (
                    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    expression TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, name)
                );

                CREATE TABLE IF NOT EXISTS query_audit_log (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    generated_plan_or_sql TEXT NOT NULL,
                    status TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    privacy_tier TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def ensure_session(self, session_id: Optional[str] = None, privacy_tier: str = "schema_only") -> str:
        sid = session_id or str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, created_at, privacy_tier) VALUES (?, ?, ?)",
                (sid, self._now_utc(), privacy_tier),
            )
        return sid

    def log_dataset(
        self,
        session_id: str,
        filename: str,
        sheet_name: Optional[str],
        row_count: int,
        column_count: int,
        quality_score: float,
    ) -> str:
        self.ensure_session(session_id)
        did = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets
                (dataset_id, session_id, filename, sheet_name, row_count, column_count, quality_score, uploaded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (did, session_id, filename, sheet_name, row_count, column_count, quality_score, self._now_utc()),
            )
        return did

    def log_transformation(
        self,
        session_id: str,
        dataset_name: str,
        operation: str,
        destructive: bool,
        rows_before: int,
        rows_after: int,
        detail: str,
    ) -> None:
        self.ensure_session(session_id)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO transformation_logs
                (session_id, dataset_name, operation, destructive, rows_before, rows_after, detail, applied_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, dataset_name, operation, int(destructive), rows_before, rows_after, detail, self._now_utc()),
            )

    def save_custom_metric(self, session_id: str, name: str, expression: str, description: str) -> None:
        self.ensure_session(session_id)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metric_definitions (session_id, name, expression, description, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id, name) DO UPDATE SET
                    expression = excluded.expression,
                    description = excluded.description,
                    created_at = excluded.created_at
                """,
                (session_id, name.strip().lower(), expression.strip(), description.strip(), self._now_utc()),
            )

    def list_custom_metrics(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name, expression, description, created_at FROM metric_definitions WHERE session_id = ? ORDER BY name",
                (session_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def log_query(
        self,
        session_id: str,
        question: str,
        execution_mode: str,
        generated_plan_or_sql: Any,
        status: str,
        row_count: int,
        privacy_tier: str,
    ) -> int:
        self.ensure_session(session_id, privacy_tier=privacy_tier)
        serialized = (
            generated_plan_or_sql
            if isinstance(generated_plan_or_sql, str)
            else json.dumps(generated_plan_or_sql, default=str)
        )
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO query_audit_log
                (session_id, question, execution_mode, generated_plan_or_sql, status, row_count, privacy_tier, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, question, execution_mode, serialized, status, row_count, privacy_tier, self._now_utc()),
            )
            return int(cur.lastrowid)

    def get_query_history(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT audit_id, question, execution_mode, generated_plan_or_sql, status, row_count, privacy_tier, created_at
                FROM query_audit_log
                WHERE session_id = ?
                ORDER BY audit_id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

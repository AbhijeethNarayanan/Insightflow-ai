"""Sandboxed in-memory DuckDB analytical engine with watchdog timeout.

Configures DuckDB with:
- enable_external_access = false
- autoinstall_known_extensions = false
- autoload_known_extensions = false
- allow_unsigned_extensions = false
- memory_limit and threads caps
- threading.Timer calling con.interrupt() to enforce query timeouts
"""

from __future__ import annotations

import threading
from typing import Dict, Optional

import pandas as pd

from core.sql_guard import SQLSecurityError, validate_sql_query


class DuckDBExecutionError(RuntimeError):
    """Raised when a sandboxed DuckDB query fails or times out."""


class SandboxedDuckDBEngine:
    """Per-session isolated in-memory DuckDB execution engine."""

    def __init__(
        self,
        memory_limit: str = "512MB",
        threads: int = 2,
        timeout_sec: int = 8,
        max_rows: int = 1000,
    ) -> None:
        self.memory_limit = memory_limit
        self.threads = threads
        self.timeout_sec = timeout_sec
        self.max_rows = max_rows
        self._registered: Dict[str, pd.DataFrame] = {}

    def register_dataset(self, name: str, df: pd.DataFrame) -> None:
        if name not in {"dataset_clean", "dataset_raw"}:
            raise SQLSecurityError(f"Invalid dataset view name '{name}'.")
        self._registered[name] = df.copy(deep=True)

    def execute_guarded_sql(self, sql: str) -> pd.DataFrame:
        """Validate SQL via SQLGlot guard and execute inside a locked-down DuckDB instance."""
        safe_sql = validate_sql_query(
            sql,
            allowed_tables=self._registered.keys() or {"dataset_clean", "dataset_raw"},
            max_rows=self.max_rows,
        )

        try:
            import duckdb
        except ImportError as exc:
            raise DuckDBExecutionError(
                "DuckDB is not installed in this environment. Install with: pip install duckdb"
            ) from exc

        con = duckdb.connect(
            database=":memory:",
            config={
                "allow_unsigned_extensions": False,
                "memory_limit": self.memory_limit,
                "threads": self.threads,
            },
        )
        try:
            for name, frame in self._registered.items():
                con.register(name, frame)

            # Lock down external access and dynamic extension loading AFTER registering views
            con.execute("SET autoinstall_known_extensions = false;")
            con.execute("SET autoload_known_extensions = false;")
            con.execute("SET enable_external_access = false;")

            timed_out = {"flag": False}

            def _abort() -> None:
                timed_out["flag"] = True
                try:
                    con.interrupt()
                except Exception:
                    pass

            timer = threading.Timer(self.timeout_sec, _abort)
            timer.start()
            try:
                result_df = con.execute(safe_sql).fetchdf()
            finally:
                timer.cancel()

            if timed_out["flag"]:
                raise DuckDBExecutionError(
                    f"Query exceeded the {self.timeout_sec}-second execution timeout and was aborted."
                )
            return result_df.head(self.max_rows)
        except DuckDBExecutionError:
            raise
        except Exception as exc:
            raise DuckDBExecutionError(f"DuckDB execution error: {exc}") from exc
        finally:
            try:
                con.close()
            except Exception:
                pass

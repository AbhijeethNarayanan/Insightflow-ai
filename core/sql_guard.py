"""Hardened SQL AST & keyword safety guard for InsightFlow AI.

Validates fallback DuckDB SQL using SQLGlot (when installed) plus strict
defense-in-depth token and identifier checks:
- Single SELECT / WITH ... SELECT statement only
- Blocks all DDL/DML/admin statements (DROP, DELETE, INSERT, UPDATE, COPY, ATTACH, PRAGMA, SET, LOAD, INSTALL)
- Blocks file-access & system catalog functions (read_csv, read_parquet, glob, duckdb_secrets, getenv, etc.)
- Restricts table references strictly to registered dataset views
- Enforces automatic LIMIT row cap
"""

from __future__ import annotations

import re
from typing import Iterable, Set

ALLOWED_DEFAULT_TABLES: Set[str] = {"dataset_clean", "dataset_raw"}

FORBIDDEN_KEYWORDS = {
    "drop", "delete", "insert", "update", "alter", "create", "replace", "truncate",
    "copy", "attach", "detach", "pragma", "set", "load", "install", "export",
    "import", "call", "execute", "grant", "revoke", "checkpoint", "vacuum",
}

FORBIDDEN_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_text", "read_blob", "glob", "parquet_scan", "csv_scan", "sqlite_scan",
    "postgres_scan", "http_get", "getenv", "current_setting", "duckdb_secrets",
    "duckdb_settings", "duckdb_extensions", "duckdb_databases", "duckdb_tables",
    "duckdb_functions", "pragma_database_list",
}

ALLOWED_FUNCTIONS = {
    "sum", "avg", "mean", "count", "min", "max", "median", "stddev", "variance",
    "corr", "round", "abs", "ceil", "floor", "coalesce", "nullif", "cast",
    "lower", "upper", "trim", "length", "substring", "date_trunc", "date_part",
    "extract", "strftime", "year", "month", "day", "quarter", "row_number",
    "rank", "dense_rank", "lag", "lead", "first_value", "last_value", "over",
}


class SQLSecurityError(ValueError):
    """Raised when a SQL query violates InsightFlow AI's read-only security policy."""


def _strip_comments_and_check_obfuscation(sql: str) -> str:
    if "/*" in sql or "*/" in sql or "--" in sql:
        raise SQLSecurityError("SQL comments (-- or /* */) are forbidden in AI-generated queries.")
    return sql.strip()


def validate_sql_query(
    sql: str,
    allowed_tables: Iterable[str] = ALLOWED_DEFAULT_TABLES,
    max_rows: int = 1000,
) -> str:
    """Validate SQL strictly and return the query with an enforced row LIMIT."""
    if not sql or not sql.strip():
        raise SQLSecurityError("Empty SQL query is not permitted.")

    cleaned = _strip_comments_and_check_obfuscation(sql)
    # Strip a single trailing semicolon, then block any remaining semicolons (stacked queries)
    cleaned_no_semi = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    if ";" in cleaned_no_semi:
        raise SQLSecurityError("Multi-statement (stacked) SQL queries are forbidden.")

    lowered = cleaned_no_semi.lower()
    if not (lowered.startswith("select ") or lowered.startswith("with ")):
        raise SQLSecurityError("Only single read-only SELECT or WITH...SELECT queries are permitted.")

    # Token-level keyword & forbidden function checks (runs even before/without sqlglot)
    tokens = set(re.findall(r"\b[a-z_][a-z0-9_]*\b", lowered))
    bad_kw = tokens.intersection(FORBIDDEN_KEYWORDS)
    if bad_kw:
        raise SQLSecurityError(f"Forbidden SQL operation(s) detected: {', '.join(sorted(bad_kw))}.")

    bad_fn = tokens.intersection(FORBIDDEN_FUNCTIONS)
    if bad_fn:
        raise SQLSecurityError(f"Forbidden file or system function(s) detected: {', '.join(sorted(bad_fn))}.")

    allowed_table_set = {t.lower() for t in allowed_tables}

    # Deep AST validation via SQLGlot when available
    try:
        import sqlglot
        from sqlglot import exp

        parsed_list = sqlglot.parse(cleaned_no_semi, read="duckdb")
        if len(parsed_list) != 1 or parsed_list[0] is None:
            raise SQLSecurityError("Query must parse to exactly one SQL statement.")

        tree = parsed_list[0]
        if not isinstance(tree, (exp.Select, exp.Union)):
            raise SQLSecurityError(f"Root AST node '{type(tree).__name__}' is not a read-only SELECT.")

        cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if cte.alias_or_name}

        for tbl in tree.find_all(exp.Table):
            tname = (tbl.name or "").lower()
            if tname and tname not in allowed_table_set and tname not in cte_names:
                raise SQLSecurityError(
                    f"Access to unregistered table '{tbl.name}' is blocked. Allowed: {sorted(allowed_table_set)}."
                )

        for fn in tree.find_all(exp.Anonymous):
            fname = (fn.name or "").lower()
            if fname in FORBIDDEN_FUNCTIONS or (fname and fname not in ALLOWED_FUNCTIONS):
                raise SQLSecurityError(f"Function '{fn.name}' is not on the approved analytical allowlist.")
    except ImportError:
        # Strict regex fallback for table names in FROM/JOIN when running without sqlglot installed
        cte_names = set(re.findall(r"\bwith\s+([a-z_][a-z0-9_]*)\s+as\s*\(", lowered))
        referenced = re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", lowered)
        for tname in referenced:
            if tname not in allowed_table_set and tname not in cte_names:
                raise SQLSecurityError(
                    f"Access to unregistered table '{tname}' is blocked. Allowed: {sorted(allowed_table_set)}."
                )

    # Enforce maximum row cap if LIMIT is absent
    if not re.search(r"\blimit\s+\d+\b", lowered):
        return f"SELECT * FROM ({cleaned_no_semi}) AS _guarded_subq LIMIT {max_rows}"

    return cleaned_no_semi

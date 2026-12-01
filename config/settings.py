"""Centralized application configuration for InsightFlow AI.

Loads settings from environment variables (via .env in local development)
with an optional fallback to Streamlit's st.secrets for hosted deployments.
Never hardcodes or logs raw API keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


class PrivacyTier(str, Enum):
    """Explicit data-egress privacy tiers approved in Phase 1."""

    STRICT = "strict"
    SCHEMA_ONLY = "schema_only"
    APPROVED_SAMPLE = "approved_sample"


def _read_secret_or_env(key: str, default: str = "") -> str:
    """Read a value from environment variables, falling back to st.secrets if available."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()

    try:
        import streamlit as st  # Local import keeps config usable outside Streamlit

        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        # Running outside Streamlit or secrets.toml not configured
        pass

    return default


def _parse_int(key: str, default: int, minimum: int = 1) -> int:
    raw = _read_secret_or_env(key, str(default))
    try:
        value = int(raw)
        return max(value, minimum)
    except ValueError:
        return default


def _parse_privacy_tier(raw: str) -> PrivacyTier:
    normalized = raw.strip().lower()
    for tier in PrivacyTier:
        if tier.value == normalized:
            return tier
    return PrivacyTier.SCHEMA_ONLY


@dataclass(frozen=True)
class AppSettings:
    """Immutable runtime settings for InsightFlow AI."""

    app_name: str
    environment: str
    project_root: Path
    storage_dir: Path
    temp_dir: Path
    sqlite_db_path: Path

    # Gemini API configuration
    gemini_api_key: str
    gemini_model: str

    # Privacy & safety guardrails
    privacy_tier: PrivacyTier
    max_upload_mb: int
    query_timeout_sec: int
    max_result_rows: int
    duckdb_memory_limit: str
    duckdb_threads: int
    log_level: str

    @property
    def has_api_key(self) -> bool:
        """Return True if a non-placeholder Gemini API key is configured."""
        placeholder_values = {"", "your_gemini_api_key_here", "changeme"}
        return self.gemini_api_key.lower() not in placeholder_values

    @property
    def masked_api_key(self) -> str:
        """Return a safely masked representation of the API key for UI display."""
        if not self.has_api_key:
            return "Not configured"
        if len(self.gemini_api_key) <= 8:
            return "****"
        return f"{self.gemini_api_key[:4]}...{self.gemini_api_key[-4:]}"


def load_settings(env_file: Optional[Path] = None) -> AppSettings:
    """Load and validate application settings from .env and environment variables."""
    project_root = Path(__file__).resolve().parent.parent
    dotenv_path = env_file if env_file is not None else project_root / ".env"

    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=False)

    storage_dir = project_root / "storage"
    temp_dir = project_root / "tmp"

    return AppSettings(
        app_name="InsightFlow AI",
        environment=_read_secret_or_env("INSIGHTFLOW_ENV", "local"),
        project_root=project_root,
        storage_dir=storage_dir,
        temp_dir=temp_dir,
        sqlite_db_path=storage_dir / "insightflow.db",
        gemini_api_key=_read_secret_or_env("GEMINI_API_KEY", ""),
        gemini_model=_read_secret_or_env("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        privacy_tier=_parse_privacy_tier(
            _read_secret_or_env("INSIGHTFLOW_PRIVACY_TIER", PrivacyTier.SCHEMA_ONLY.value)
        ),
        max_upload_mb=_parse_int("INSIGHTFLOW_MAX_UPLOAD_MB", 50, minimum=1),
        query_timeout_sec=_parse_int("INSIGHTFLOW_QUERY_TIMEOUT_SEC", 8, minimum=1),
        max_result_rows=_parse_int("INSIGHTFLOW_MAX_ROWS", 1000, minimum=10),
        duckdb_memory_limit=_read_secret_or_env("INSIGHTFLOW_DUCKDB_MEMORY_LIMIT", "512MB"),
        duckdb_threads=_parse_int("INSIGHTFLOW_DUCKDB_THREADS", 2, minimum=1),
        log_level=_read_secret_or_env("INSIGHTFLOW_LOG_LEVEL", "INFO").upper(),
    )

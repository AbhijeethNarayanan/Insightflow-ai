"""Application environment and dependency health checks for InsightFlow AI."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from typing import List

from config.settings import AppSettings

REQUIRED_PACKAGES = [
    ("google.genai", "google-genai"),
    ("streamlit", "streamlit"),
    ("duckdb", "duckdb"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("openpyxl", "openpyxl"),
    ("plotly", "plotly"),
    ("sklearn", "scikit-learn"),
    ("sqlglot", "sqlglot"),
    ("pydantic", "pydantic"),
    ("dotenv", "python-dotenv"),
    ("yaml", "PyYAML"),
]


@dataclass(frozen=True)
class CheckItem:
    """Single health check status row."""

    component: str
    ok: bool
    detail: str


def run_environment_checks(settings: AppSettings) -> List[CheckItem]:
    """Run local runtime, directory, configuration, and dependency checks."""
    checks: List[CheckItem] = []

    # 1. Python version check (3.11+ recommended)
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 11)
    checks.append(
        CheckItem(
            component="Python Runtime",
            ok=py_ok,
            detail=f"Python {py_ver}" + ("" if py_ok else " (Python 3.11+ recommended)"),
        )
    )

    # 2. API key presence check (never exposes raw key)
    checks.append(
        CheckItem(
            component="Gemini API Key",
            ok=settings.has_api_key,
            detail=(
                f"Configured ({settings.masked_api_key})"
                if settings.has_api_key
                else "Missing — copy .env.example to .env and set GEMINI_API_KEY"
            ),
        )
    )

    # 3. Privacy & safety configuration check
    checks.append(
        CheckItem(
            component="Privacy & Query Guardrails",
            ok=True,
            detail=(
                f"Tier={settings.privacy_tier.value}, "
                f"MaxUpload={settings.max_upload_mb}MB, "
                f"Timeout={settings.query_timeout_sec}s, "
                f"RowCap={settings.max_result_rows}"
            ),
        )
    )

    # 4. Storage directory check
    storage_ok = settings.storage_dir.exists() and settings.storage_dir.is_dir()
    checks.append(
        CheckItem(
            component="Storage Directory",
            ok=storage_ok,
            detail=str(settings.storage_dir) if storage_ok else "storage/ directory not found",
        )
    )

    # 5. Core package imports
    missing: List[str] = []
    for import_name, pip_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing.append(pip_name)

    checks.append(
        CheckItem(
            component="Core Python Dependencies",
            ok=len(missing) == 0,
            detail=(
                f"All {len(REQUIRED_PACKAGES)} required packages installed"
                if not missing
                else f"Missing: {', '.join(missing)}"
            ),
        )
    )

    return checks

"""Non-destructive, transparent data cleaning module for InsightFlow AI.

Proposes cleaning operations from a DatasetProfile, clearly separates safe
normalizations from potentially destructive operations, requires explicit user
selection before execution, never mutates raw_df, and returns a complete audit log.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Set, Tuple

import pandas as pd

from core.data_profiler import DatasetProfile


@dataclass(frozen=True)
class CleaningProposal:
    """Single proposed transformation presented to the user before execution."""

    proposal_id: str
    operation: str
    description: str
    target_columns: Tuple[str, ...]
    destructive: bool
    recommended_default: bool
    estimated_impact: str


@dataclass(frozen=True)
class TransformationRecord:
    """Audit record for an executed cleaning operation."""

    proposal_id: str
    operation: str
    target_columns: Tuple[str, ...]
    destructive: bool
    rows_before: int
    rows_after: int
    detail: str
    applied_at_utc: str


def _sanitize_column_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    if not cleaned:
        cleaned = "column"
    if cleaned[0].isdigit():
        cleaned = f"col_{cleaned}"
    return cleaned


def propose_cleaning_operations(df: pd.DataFrame, profile: DatasetProfile) -> List[CleaningProposal]:
    """Inspect a dataset and its profile to generate transparent cleaning proposals."""
    proposals: List[CleaningProposal] = []

    # 1. Safe: Normalize column headers to SQL-safe snake_case if any need cleanup
    messy_headers = [c for c in df.columns if c != _sanitize_column_name(c)]
    if messy_headers:
        proposals.append(
            CleaningProposal(
                proposal_id="normalize_headers",
                operation="Normalize Column Headers",
                description="Trim whitespace and convert column names to SQL-safe snake_case.",
                target_columns=tuple(messy_headers),
                destructive=False,
                recommended_default=True,
                estimated_impact=f"{len(messy_headers)} column name(s) standardized",
            )
        )

    # 2. Safe: Trim surrounding whitespace in text/categorical columns
    str_cols_with_ws = []
    for col in df.select_dtypes(include=["object", "string"]).columns:
        non_null = df[col].dropna().astype(str)
        if not non_null.empty and (non_null != non_null.str.strip()).any():
            str_cols_with_ws.append(col)
    if str_cols_with_ws:
        proposals.append(
            CleaningProposal(
                proposal_id="trim_whitespace",
                operation="Trim Text Whitespace",
                description="Remove leading and trailing spaces from string values.",
                target_columns=tuple(str_cols_with_ws),
                destructive=False,
                recommended_default=True,
                estimated_impact=f"{len(str_cols_with_ws)} text column(s) cleaned",
            )
        )

    # 3. Safe: Parse currency/formatted numeric strings to float
    if profile.currency_string_columns:
        proposals.append(
            CleaningProposal(
                proposal_id="parse_currency_numeric",
                operation="Convert Formatted Numeric Strings",
                description="Strip currency symbols ($, €, £, ₹), commas, and % signs to convert text into numbers.",
                target_columns=tuple(profile.currency_string_columns),
                destructive=False,
                recommended_default=True,
                estimated_impact=f"{len(profile.currency_string_columns)} column(s) converted to numeric",
            )
        )

    # 4. Safe: Parse detected date strings into datetime64
    unparsed_dates = [
        c.name
        for c in profile.columns
        if c.inferred_type == "datetime" and not c.pandas_dtype.startswith("datetime")
    ]
    if unparsed_dates:
        proposals.append(
            CleaningProposal(
                proposal_id="parse_dates",
                operation="Parse Date Columns",
                description="Convert detected date text columns into native datetime values.",
                target_columns=tuple(unparsed_dates),
                destructive=False,
                recommended_default=True,
                estimated_impact=f"{len(unparsed_dates)} column(s) parsed as datetime",
            )
        )

    # 5. Potentially Destructive: Drop exact duplicate rows (requires explicit approval)
    if profile.duplicate_row_count > 0:
        proposals.append(
            CleaningProposal(
                proposal_id="drop_duplicates",
                operation="Remove Exact Duplicate Rows",
                description="Drop identical duplicate rows, keeping the first occurrence.",
                target_columns=tuple(df.columns),
                destructive=True,
                recommended_default=False,
                estimated_impact=f"Removes {profile.duplicate_row_count} row(s)",
            )
        )

    # 6. Potentially Destructive: Drop completely empty columns
    empty_cols = [c.name for c in profile.columns if c.non_null_count == 0]
    if empty_cols:
        proposals.append(
            CleaningProposal(
                proposal_id="drop_empty_columns",
                operation="Drop Completely Empty Columns",
                description="Remove columns that contain 100% missing values.",
                target_columns=tuple(empty_cols),
                destructive=True,
                recommended_default=False,
                estimated_impact=f"Removes {len(empty_cols)} empty column(s)",
            )
        )

    return proposals


def apply_approved_cleaning(
    raw_df: pd.DataFrame,
    proposals: List[CleaningProposal],
    approved_ids: Set[str],
) -> Tuple[pd.DataFrame, List[TransformationRecord], Dict[str, str]]:
    """Apply ONLY user-approved proposals to a deep copy of raw_df.

    Returns:
        (cleaned_df, audit_log, column_rename_map)
    """
    df = raw_df.copy(deep=True)
    audit_log: List[TransformationRecord] = []
    rename_map: Dict[str, str] = {}

    proposal_by_id = {p.proposal_id: p for p in proposals}

    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Apply non-header operations first so original column names match proposals
    if "trim_whitespace" in approved_ids and "trim_whitespace" in proposal_by_id:
        prop = proposal_by_id["trim_whitespace"]
        rows_before = len(df)
        for col in prop.target_columns:
            if col in df.columns:
                df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
        audit_log.append(
            TransformationRecord(
                proposal_id=prop.proposal_id,
                operation=prop.operation,
                target_columns=prop.target_columns,
                destructive=prop.destructive,
                rows_before=rows_before,
                rows_after=len(df),
                detail=f"Trimmed whitespace in {len(prop.target_columns)} column(s).",
                applied_at_utc=_timestamp(),
            )
        )

    if "parse_currency_numeric" in approved_ids and "parse_currency_numeric" in proposal_by_id:
        prop = proposal_by_id["parse_currency_numeric"]
        rows_before = len(df)
        for col in prop.target_columns:
            if col in df.columns:
                cleaned_str = (
                    df[col]
                    .astype(str)
                    .str.replace(r"[$€£₹,%\s]", "", regex=True)
                )
                df[col] = pd.to_numeric(cleaned_str, errors="coerce")
        audit_log.append(
            TransformationRecord(
                proposal_id=prop.proposal_id,
                operation=prop.operation,
                target_columns=prop.target_columns,
                destructive=prop.destructive,
                rows_before=rows_before,
                rows_after=len(df),
                detail=f"Converted {len(prop.target_columns)} formatted text column(s) to numeric.",
                applied_at_utc=_timestamp(),
            )
        )

    if "parse_dates" in approved_ids and "parse_dates" in proposal_by_id:
        prop = proposal_by_id["parse_dates"]
        rows_before = len(df)
        for col in prop.target_columns:
            if col in df.columns:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    df[col] = pd.to_datetime(df[col], errors="coerce")
        audit_log.append(
            TransformationRecord(
                proposal_id=prop.proposal_id,
                operation=prop.operation,
                target_columns=prop.target_columns,
                destructive=prop.destructive,
                rows_before=rows_before,
                rows_after=len(df),
                detail=f"Parsed {len(prop.target_columns)} column(s) to datetime.",
                applied_at_utc=_timestamp(),
            )
        )

    if "drop_duplicates" in approved_ids and "drop_duplicates" in proposal_by_id:
        prop = proposal_by_id["drop_duplicates"]
        rows_before = len(df)
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        removed = rows_before - len(df)
        audit_log.append(
            TransformationRecord(
                proposal_id=prop.proposal_id,
                operation=prop.operation,
                target_columns=prop.target_columns,
                destructive=prop.destructive,
                rows_before=rows_before,
                rows_after=len(df),
                detail=f"Removed {removed} exact duplicate row(s).",
                applied_at_utc=_timestamp(),
            )
        )

    if "drop_empty_columns" in approved_ids and "drop_empty_columns" in proposal_by_id:
        prop = proposal_by_id["drop_empty_columns"]
        rows_before = len(df)
        to_drop = [c for c in prop.target_columns if c in df.columns]
        df = df.drop(columns=to_drop)
        audit_log.append(
            TransformationRecord(
                proposal_id=prop.proposal_id,
                operation=prop.operation,
                target_columns=tuple(to_drop),
                destructive=prop.destructive,
                rows_before=rows_before,
                rows_after=len(df),
                detail=f"Dropped {len(to_drop)} completely empty column(s).",
                applied_at_utc=_timestamp(),
            )
        )

    if "normalize_headers" in approved_ids and "normalize_headers" in proposal_by_id:
        prop = proposal_by_id["normalize_headers"]
        rows_before = len(df)
        seen: Dict[str, int] = {}
        new_cols: List[str] = []
        for col in df.columns:
            base = _sanitize_column_name(str(col))
            if base in seen:
                seen[base] += 1
                unique_name = f"{base}_{seen[base]}"
            else:
                seen[base] = 0
                unique_name = base
            rename_map[str(col)] = unique_name
            new_cols.append(unique_name)
        df.columns = new_cols
        audit_log.append(
            TransformationRecord(
                proposal_id=prop.proposal_id,
                operation=prop.operation,
                target_columns=prop.target_columns,
                destructive=prop.destructive,
                rows_before=rows_before,
                rows_after=len(df),
                detail=f"Normalized {len(rename_map)} column header(s) to snake_case.",
                applied_at_utc=_timestamp(),
            )
        )

    return df, audit_log, rename_map

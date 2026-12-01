"""Intelligent dataset profiler and transparent data-quality scorer for InsightFlow AI.

Computes column types, missingness, duplicates, descriptive statistics, IQR/Z-score
outlier flags, a transparent weighted 0-100 quality score, and a privacy-tier-aware
Schema Card for downstream AI orchestration.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import PrivacyTier

CURRENCY_NUMERIC_RE = re.compile(r"^\s*[$€£₹]?\s*-?\d[\d,]*(\.\d+)?\s*%?\s*$")


@dataclass(frozen=True)
class ColumnProfile:
    """Detailed profile of a single dataset column."""

    name: str
    pandas_dtype: str
    inferred_type: str  # numeric | datetime | boolean | categorical | text_id | currency_string
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    sample_values: List[str]
    # Numeric stats (None for non-numeric)
    mean: Optional[float] = None
    std: Optional[float] = None
    min_val: Optional[float] = None
    q25: Optional[float] = None
    median: Optional[float] = None
    q75: Optional[float] = None
    max_val: Optional[float] = None
    outlier_count_iqr: int = 0
    outlier_count_zscore: int = 0
    # Categorical stats
    top_value: Optional[str] = None
    top_freq: Optional[int] = None


@dataclass(frozen=True)
class QualityScoreBreakdown:
    """Transparent weighted 0-100 data quality score."""

    total_score: float
    grade: str
    completeness_score: float       # max 35
    uniqueness_score: float         # max 20
    type_consistency_score: float   # max 20
    outlier_health_score: float     # max 15
    structural_score: float         # max 10
    penalties: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetProfile:
    """Complete read-only analytical profile of a dataset."""

    row_count: int
    column_count: int
    memory_mb: float
    total_missing_cells: int
    missing_cell_pct: float
    duplicate_row_count: int
    duplicate_row_pct: float
    numeric_columns: List[str]
    categorical_columns: List[str]
    datetime_columns: List[str]
    boolean_columns: List[str]
    text_id_columns: List[str]
    currency_string_columns: List[str]
    columns: List[ColumnProfile]
    quality: QualityScoreBreakdown

    def to_schema_card(
        self,
        privacy_tier: PrivacyTier = PrivacyTier.SCHEMA_ONLY,
        approved_sample_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Build a privacy-tier-scoped Schema Card for Gemini planning."""
        cols_payload: List[Dict[str, Any]] = []
        for col in self.columns:
            entry: Dict[str, Any] = {
                "name": col.name,
                "type": col.inferred_type,
            }
            if privacy_tier != PrivacyTier.STRICT:
                entry["missing_pct"] = round(col.missing_pct, 2)
                entry["unique_count"] = col.unique_count
                if col.inferred_type == "numeric" and col.min_val is not None:
                    entry["min"] = col.min_val
                    entry["max"] = col.max_val
            cols_payload.append(entry)

        card: Dict[str, Any] = {
            "privacy_tier": privacy_tier.value,
            "row_count": self.row_count if privacy_tier != PrivacyTier.STRICT else None,
            "column_count": self.column_count,
            "columns": cols_payload,
        }

        if privacy_tier == PrivacyTier.APPROVED_SAMPLE and approved_sample_rows:
            card["approved_sample_rows"] = approved_sample_rows[:5]

        return card


def _looks_like_currency_numeric(series: pd.Series) -> bool:
    """Detect object/string columns that hold formatted numbers (e.g. '$1,250.00' or '12.5%')."""
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return False
    sample = non_null.head(200)
    matches = sample.apply(lambda v: bool(CURRENCY_NUMERIC_RE.match(v))).mean()
    return float(matches) >= 0.80


def _looks_like_datetime(series: pd.Series) -> bool:
    """Detect string columns representing dates without throwing noisy warnings."""
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return False
    sample = non_null.head(200)
    # Guard against pure numbers being parsed as epoch timestamps
    if sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.5:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(sample, errors="coerce")
    return float(parsed.notna().mean()) >= 0.80


def _infer_column_type(series: pd.Series, row_count: int) -> str:
    """Classify a Series into a clear analytical column type."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    if _looks_like_currency_numeric(series):
        return "currency_string"
    if _looks_like_datetime(series):
        return "datetime"

    non_null_count = int(series.notna().sum())
    unique_count = int(series.nunique(dropna=True))
    if non_null_count == 0:
        return "categorical"

    # High-cardinality free text or ID column vs categorical dimension
    unique_ratio = unique_count / max(non_null_count, 1)
    if unique_count > 50 and unique_ratio > 0.70 and row_count >= 20:
        return "text_id"
    return "categorical"


def _compute_outliers(series: pd.Series) -> tuple[int, int]:
    """Return (iqr_outlier_count, zscore_outlier_count) for a numeric Series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 4:
        return 0, 0

    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    if iqr > 0:
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_count = int(((clean < lower) | (clean > upper)).sum())
    else:
        iqr_count = 0

    std = float(clean.std(ddof=0))
    if std > 0:
        z_scores = (clean - float(clean.mean())).abs() / std
        z_count = int((z_scores > 3.0).sum())
    else:
        z_count = 0

    return iqr_count, z_count


def _score_to_grade(score: float) -> str:
    if score >= 90:
        return "A (Excellent)"
    if score >= 80:
        return "B (Good)"
    if score >= 70:
        return "C (Fair)"
    if score >= 60:
        return "D (Needs Cleaning)"
    return "F (Poor)"


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """Compute a complete, read-only profile and transparent quality score for df."""
    row_count, col_count = df.shape
    total_cells = max(row_count * col_count, 1)
    total_missing = int(df.isna().sum().sum())
    missing_cell_pct = (total_missing / total_cells) * 100.0

    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = (duplicate_rows / max(row_count, 1)) * 100.0
    memory_mb = float(df.memory_usage(deep=True).sum()) / (1024 * 1024)

    col_profiles: List[ColumnProfile] = []
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    datetime_cols: List[str] = []
    boolean_cols: List[str] = []
    text_id_cols: List[str] = []
    currency_cols: List[str] = []

    total_numeric_values = 0
    total_iqr_outliers = 0
    unnamed_or_messy_headers = 0

    for col_name in df.columns:
        series = df[col_name]
        if col_name.lower().startswith("unnamed:") or col_name != col_name.strip():
            unnamed_or_messy_headers += 1

        inferred = _infer_column_type(series, row_count)
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        missing_pct = (missing / max(row_count, 1)) * 100.0
        unique_count = int(series.nunique(dropna=True))
        samples = [str(v) for v in series.dropna().head(3).tolist()]

        mean = std = min_val = q25 = median = q75 = max_val = None
        iqr_out = z_out = 0
        top_value = None
        top_freq = None

        if inferred == "numeric":
            numeric_cols.append(col_name)
            num_s = pd.to_numeric(series, errors="coerce").dropna()
            if not num_s.empty:
                mean = round(float(num_s.mean()), 4)
                std = round(float(num_s.std(ddof=1)), 4) if len(num_s) > 1 else 0.0
                min_val = round(float(num_s.min()), 4)
                q25 = round(float(num_s.quantile(0.25)), 4)
                median = round(float(num_s.median()), 4)
                q75 = round(float(num_s.quantile(0.75)), 4)
                max_val = round(float(num_s.max()), 4)
                iqr_out, z_out = _compute_outliers(num_s)
                total_numeric_values += len(num_s)
                total_iqr_outliers += iqr_out
        else:
            if inferred == "categorical":
                categorical_cols.append(col_name)
            elif inferred == "datetime":
                datetime_cols.append(col_name)
            elif inferred == "boolean":
                boolean_cols.append(col_name)
            elif inferred == "text_id":
                text_id_cols.append(col_name)
            elif inferred == "currency_string":
                currency_cols.append(col_name)

            vc = series.dropna().astype(str).value_counts()
            if not vc.empty:
                top_value = str(vc.index[0])
                top_freq = int(vc.iloc[0])

        col_profiles.append(
            ColumnProfile(
                name=col_name,
                pandas_dtype=str(series.dtype),
                inferred_type=inferred,
                non_null_count=non_null,
                missing_count=missing,
                missing_pct=round(missing_pct, 2),
                unique_count=unique_count,
                sample_values=samples,
                mean=mean,
                std=std,
                min_val=min_val,
                q25=q25,
                median=median,
                q75=q75,
                max_val=max_val,
                outlier_count_iqr=iqr_out,
                outlier_count_zscore=z_out,
                top_value=top_value,
                top_freq=top_freq,
            )
        )

    # Transparent weighted quality score (sums cleanly to 100.0 max)
    penalties: List[str] = []

    # 1. Completeness (35 pts): linear deduction by overall missing cell %
    completeness = round(max(0.0, 35.0 * (1.0 - (missing_cell_pct / 100.0))), 2)
    if missing_cell_pct > 0:
        penalties.append(f"Completeness: {missing_cell_pct:.2f}% missing cells across dataset.")

    # 2. Uniqueness (20 pts): penalizes duplicate rows (2x multiplier, floored at 0)
    uniqueness = round(max(0.0, 20.0 * (1.0 - min(1.0, (duplicate_pct / 100.0) * 2.0))), 2)
    if duplicate_rows > 0:
        penalties.append(f"Uniqueness: {duplicate_rows} duplicate row(s) ({duplicate_pct:.2f}%).")

    # 3. Type consistency (20 pts): penalizes currency/numeric strings or unparsed date strings
    string_dates = sum(
        1 for c in col_profiles if c.inferred_type == "datetime" and not c.pandas_dtype.startswith("datetime")
    )
    inconsistent_cols = len(currency_cols) + string_dates
    inconsistent_ratio = inconsistent_cols / max(col_count, 1)
    type_consistency = round(max(0.0, 20.0 * (1.0 - inconsistent_ratio)), 2)
    if inconsistent_cols > 0:
        penalties.append(
            f"Type Consistency: {len(currency_cols)} currency/numeric text column(s) and "
            f"{string_dates} unparsed date text column(s)."
        )

    # 4. Outlier health (15 pts): penalizes high IQR outlier rate (>0% up to 15% cap)
    outlier_rate = (total_iqr_outliers / max(total_numeric_values, 1)) if total_numeric_values > 0 else 0.0
    outlier_penalty_ratio = min(1.0, outlier_rate / 0.15)
    outlier_health = round(max(0.0, 15.0 * (1.0 - outlier_penalty_ratio)), 2)
    if total_iqr_outliers > 0:
        penalties.append(
            f"Outlier Health: {total_iqr_outliers} IQR outlier value(s) ({outlier_rate * 100:.2f}% of numeric cells)."
        )

    # 5. Structural integrity (10 pts): penalizes messy/unnamed headers or all-null columns
    all_null_cols = sum(1 for c in col_profiles if c.non_null_count == 0)
    structural_issues = unnamed_or_messy_headers + all_null_cols
    structural = round(max(0.0, 10.0 * (1.0 - min(1.0, structural_issues / max(col_count, 1)))), 2)
    if structural_issues > 0:
        penalties.append(
            f"Structure: {unnamed_or_messy_headers} messy/unnamed header(s), {all_null_cols} empty column(s)."
        )

    total_score = round(completeness + uniqueness + type_consistency + outlier_health + structural, 1)

    quality = QualityScoreBreakdown(
        total_score=total_score,
        grade=_score_to_grade(total_score),
        completeness_score=completeness,
        uniqueness_score=uniqueness,
        type_consistency_score=type_consistency,
        outlier_health_score=outlier_health,
        structural_score=structural,
        penalties=penalties,
    )

    return DatasetProfile(
        row_count=row_count,
        column_count=col_count,
        memory_mb=round(memory_mb, 3),
        total_missing_cells=total_missing,
        missing_cell_pct=round(missing_cell_pct, 2),
        duplicate_row_count=duplicate_rows,
        duplicate_row_pct=round(duplicate_pct, 2),
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        datetime_columns=datetime_cols,
        boolean_columns=boolean_cols,
        text_id_columns=text_id_cols,
        currency_string_columns=currency_cols,
        columns=col_profiles,
        quality=quality,
    )

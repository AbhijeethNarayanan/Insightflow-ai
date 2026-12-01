"""Structured Analytical Query Plan DSL and deterministic Pandas/SQL executor.

Eliminates unrestricted AI-generated Python or SQL for standard BI queries by
validating every column, filter operator, aggregation, and sort rule against an
explicit allowlist before execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ALLOWED_OPERATIONS = {
    "aggregate",
    "group_by",
    "top_n",
    "time_trend",
    "compare_periods",
    "correlation",
    "metric_ratio",
}
ALLOWED_AGGS = {"sum", "mean", "avg", "count", "nunique", "min", "max", "median"}
ALLOWED_FILTER_OPS = {"==", "!=", ">", ">=", "<", "<=", "in", "contains"}
ALLOWED_TIME_GRAINS = {"day", "week", "month", "quarter", "year"}


class QueryPlanValidationError(ValueError):
    """Raised when a structured query plan fails column or operation validation."""


@dataclass(frozen=True)
class FilterClause:
    column: str
    op: str
    value: Any


@dataclass(frozen=True)
class AnalyticalQueryPlan:
    """Validated JSON-serializable query plan produced by Gemini or local planner."""

    operation: str
    metric_column: Optional[str] = None
    secondary_column: Optional[str] = None
    aggregation: str = "sum"
    group_by: Optional[str] = None
    date_column: Optional[str] = None
    time_grain: Optional[str] = None
    filters: Tuple[FilterClause, ...] = ()
    sort_desc: bool = True
    limit: int = 20
    chart_type: str = "bar"  # bar | line | scatter | kpi | table
    rationale: str = ""

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "AnalyticalQueryPlan":
        raw_filters = payload.get("filters") or []
        filters = tuple(
            FilterClause(
                column=str(f["column"]),
                op=str(f["op"]),
                value=f["value"],
            )
            for f in raw_filters
            if isinstance(f, dict) and {"column", "op", "value"}.issubset(f.keys())
        )
        return cls(
            operation=str(payload.get("operation", "")).strip().lower(),
            metric_column=payload.get("metric_column"),
            secondary_column=payload.get("secondary_column"),
            aggregation=str(payload.get("aggregation", "sum")).strip().lower(),
            group_by=payload.get("group_by"),
            date_column=payload.get("date_column"),
            time_grain=payload.get("time_grain"),
            filters=filters,
            sort_desc=bool(payload.get("sort_desc", True)),
            limit=max(1, min(int(payload.get("limit", 20)), 1000)),
            chart_type=str(payload.get("chart_type", "bar")).strip().lower(),
            rationale=str(payload.get("rationale", "")),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation": self.operation,
            "metric_column": self.metric_column,
            "secondary_column": self.secondary_column,
            "aggregation": self.aggregation,
            "group_by": self.group_by,
            "date_column": self.date_column,
            "time_grain": self.time_grain,
            "filters": [{"column": f.column, "op": f.op, "value": f.value} for f in self.filters],
            "sort_desc": self.sort_desc,
            "limit": self.limit,
            "chart_type": self.chart_type,
        }


def validate_query_plan(plan: AnalyticalQueryPlan, df: pd.DataFrame) -> None:
    """Strictly validate every operation, aggregation, filter, and column against df."""
    if plan.operation not in ALLOWED_OPERATIONS:
        raise QueryPlanValidationError(
            f"Unsupported operation '{plan.operation}'. Allowed: {sorted(ALLOWED_OPERATIONS)}"
        )

    if plan.aggregation not in ALLOWED_AGGS:
        raise QueryPlanValidationError(
            f"Unsupported aggregation '{plan.aggregation}'. Allowed: {sorted(ALLOWED_AGGS)}"
        )

    valid_cols = set(df.columns)
    for field_name, col in [
        ("metric_column", plan.metric_column),
        ("secondary_column", plan.secondary_column),
        ("group_by", plan.group_by),
        ("date_column", plan.date_column),
    ]:
        if col is not None and col not in valid_cols:
            raise QueryPlanValidationError(
                f"Requested {field_name} '{col}' does not exist in the uploaded dataset."
            )

    if plan.time_grain is not None and plan.time_grain not in ALLOWED_TIME_GRAINS:
        raise QueryPlanValidationError(
            f"Unsupported time_grain '{plan.time_grain}'. Allowed: {sorted(ALLOWED_TIME_GRAINS)}"
        )

    for flt in plan.filters:
        if flt.column not in valid_cols:
            raise QueryPlanValidationError(f"Filter column '{flt.column}' does not exist in dataset.")
        if flt.op not in ALLOWED_FILTER_OPS:
            raise QueryPlanValidationError(f"Filter operator '{flt.op}' is not permitted.")

    # Operation-specific requirements
    if plan.operation in {"aggregate", "group_by", "top_n", "time_trend", "compare_periods"}:
        if not plan.metric_column:
            raise QueryPlanValidationError(f"Operation '{plan.operation}' requires metric_column.")
    if plan.operation in {"group_by", "top_n"} and not plan.group_by:
        raise QueryPlanValidationError(f"Operation '{plan.operation}' requires group_by.")
    if plan.operation in {"time_trend", "compare_periods"} and not plan.date_column:
        raise QueryPlanValidationError(f"Operation '{plan.operation}' requires date_column.")
    if plan.operation in {"correlation", "metric_ratio"}:
        if not plan.metric_column or not plan.secondary_column:
            raise QueryPlanValidationError(
                f"Operation '{plan.operation}' requires both metric_column and secondary_column."
            )


def _apply_filters(df: pd.DataFrame, filters: Tuple[FilterClause, ...]) -> pd.DataFrame:
    out = df.copy()
    for flt in filters:
        s = out[flt.column]
        if flt.op == "==":
            out = out[s == flt.value]
        elif flt.op == "!=":
            out = out[s != flt.value]
        elif flt.op == ">":
            out = out[pd.to_numeric(s, errors="coerce") > float(flt.value)]
        elif flt.op == ">=":
            out = out[pd.to_numeric(s, errors="coerce") >= float(flt.value)]
        elif flt.op == "<":
            out = out[pd.to_numeric(s, errors="coerce") < float(flt.value)]
        elif flt.op == "<=":
            out = out[pd.to_numeric(s, errors="coerce") <= float(flt.value)]
        elif flt.op == "in":
            vals = flt.value if isinstance(flt.value, (list, tuple, set)) else [flt.value]
            out = out[s.isin(vals)]
        elif flt.op == "contains":
            out = out[s.astype(str).str.contains(str(flt.value), case=False, na=False, regex=False)]
    return out


def _agg_series(series: pd.Series, agg: str) -> float:
    if agg == "count":
        return float(series.count())
    if agg == "nunique":
        return float(series.nunique(dropna=True))
    num = pd.to_numeric(series, errors="coerce").dropna()
    if num.empty:
        return 0.0
    if agg == "sum":
        return float(num.sum())
    if agg in {"mean", "avg"}:
        return float(num.mean())
    if agg == "min":
        return float(num.min())
    if agg == "max":
        return float(num.max())
    if agg == "median":
        return float(num.median())
    raise QueryPlanValidationError(f"Unsupported aggregation '{agg}'.")


def execute_query_plan(plan: AnalyticalQueryPlan, df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """Validate and deterministically execute an AnalyticalQueryPlan on df.

    Returns:
        (result_df, transparent_sql_equivalent)
    """
    validate_query_plan(plan, df)
    filtered = _apply_filters(df, plan.filters)
    agg_fn = "mean" if plan.aggregation == "avg" else plan.aggregation

    if plan.operation == "aggregate":
        val = _agg_series(filtered[plan.metric_column], agg_fn)
        res = pd.DataFrame([{"metric": plan.metric_column, "aggregation": agg_fn, "value": round(val, 4)}])
        sql_equiv = f"SELECT {agg_fn.upper()}({plan.metric_column}) AS value FROM dataset_clean;"
        return res, sql_equiv

    if plan.operation in {"group_by", "top_n"}:
        work = filtered.copy()
        if agg_fn not in {"count", "nunique"}:
            work[plan.metric_column] = pd.to_numeric(work[plan.metric_column], errors="coerce")
        grouped = (
            work.groupby(plan.group_by, dropna=False)[plan.metric_column]
            .agg(agg_fn)
            .reset_index(name="value")
            .sort_values("value", ascending=not plan.sort_desc)
            .head(plan.limit)
            .reset_index(drop=True)
        )
        grouped["value"] = grouped["value"].round(4)
        order_dir = "DESC" if plan.sort_desc else "ASC"
        sql_equiv = (
            f"SELECT {plan.group_by}, {agg_fn.upper()}({plan.metric_column}) AS value "
            f"FROM dataset_clean GROUP BY {plan.group_by} ORDER BY value {order_dir} LIMIT {plan.limit};"
        )
        return grouped, sql_equiv

    if plan.operation in {"time_trend", "compare_periods"}:
        work = filtered.copy()
        work["_dt"] = pd.to_datetime(work[plan.date_column], errors="coerce")
        work = work.dropna(subset=["_dt"])
        grain = plan.time_grain or "month"
        period_code = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}[grain]
        work["period"] = work["_dt"].dt.to_period(period_code).astype(str)
        work[plan.metric_column] = pd.to_numeric(work[plan.metric_column], errors="coerce")
        grouped = (
            work.groupby("period")[plan.metric_column]
            .agg(agg_fn)
            .reset_index(name="value")
            .sort_values("period")
            .head(plan.limit)
            .reset_index(drop=True)
        )
        grouped["value"] = grouped["value"].round(4)
        grouped["pct_change"] = (grouped["value"].pct_change() * 100.0).round(2)
        sql_equiv = (
            f"SELECT DATE_TRUNC('{grain}', {plan.date_column}) AS period, "
            f"{agg_fn.upper()}({plan.metric_column}) AS value FROM dataset_clean "
            f"GROUP BY 1 ORDER BY 1 LIMIT {plan.limit};"
        )
        return grouped, sql_equiv

    if plan.operation == "correlation":
        x = pd.to_numeric(filtered[plan.metric_column], errors="coerce")
        y = pd.to_numeric(filtered[plan.secondary_column], errors="coerce")
        valid = pd.DataFrame({plan.metric_column: x, plan.secondary_column: y}).dropna()
        corr_val = float(valid[plan.metric_column].corr(valid[plan.secondary_column])) if len(valid) >= 2 else 0.0
        if pd.isna(corr_val):
            corr_val = 0.0
        res = pd.DataFrame(
            [
                {
                    "column_x": plan.metric_column,
                    "column_y": plan.secondary_column,
                    "pearson_r": round(corr_val, 4),
                    "valid_pairs": len(valid),
                }
            ]
        )
        sql_equiv = (
            f"SELECT CORR({plan.metric_column}, {plan.secondary_column}) AS pearson_r, "
            f"COUNT(*) AS valid_pairs FROM dataset_clean;"
        )
        return res, sql_equiv

    if plan.operation == "metric_ratio":
        num = _agg_series(filtered[plan.metric_column], "sum")
        den = _agg_series(filtered[plan.secondary_column], "sum")
        ratio_pct = round((num / den) * 100.0, 4) if den != 0 else 0.0
        res = pd.DataFrame(
            [
                {
                    "numerator": plan.metric_column,
                    "denominator": plan.secondary_column,
                    "numerator_sum": round(num, 4),
                    "denominator_sum": round(den, 4),
                    "ratio_pct": ratio_pct,
                }
            ]
        )
        sql_equiv = (
            f"SELECT SUM({plan.metric_column}) / NULLIF(SUM({plan.secondary_column}), 0) * 100 "
            f"AS ratio_pct FROM dataset_clean;"
        )
        return res, sql_equiv

    raise QueryPlanValidationError(f"Unhandled operation: {plan.operation}")

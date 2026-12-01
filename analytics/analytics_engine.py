"""Automated Business Intelligence analytics engine for InsightFlow AI.

Computes only metrics genuinely supported by the uploaded dataset's columns,
handling non-sales datasets gracefully and returning exact deterministic numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd

from core.semantic_layer import SemanticModel, infer_semantic_model


@dataclass
class DashboardAnalytics:
    """Verified quantitative outputs powering the automated BI dashboard & reports."""

    row_count: int
    column_count: int
    time_period: str
    semantic_model: SemanticModel
    kpis: Dict[str, float] = field(default_factory=dict)
    kpi_definitions: Dict[str, str] = field(default_factory=dict)
    monthly_trend: Optional[pd.DataFrame] = None
    yearly_trend: Optional[pd.DataFrame] = None
    category_breakdown: Optional[pd.DataFrame] = None
    region_breakdown: Optional[pd.DataFrame] = None
    customer_breakdown: Optional[pd.DataFrame] = None
    product_breakdown: Optional[pd.DataFrame] = None
    primary_metric_col: Optional[str] = None

    def to_insight_summary(self) -> Dict[str, Any]:
        """Convert calculated metrics into a compact dictionary for AI insights & PDF reports."""
        summary: Dict[str, Any] = {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "time_period": self.time_period,
            "kpis": self.kpis,
            "kpi_definitions": self.kpi_definitions,
            "primary_metric": self.primary_metric_col,
        }
        if self.category_breakdown is not None and not self.category_breakdown.empty:
            total = float(self.category_breakdown["value"].sum()) or 1.0
            top = self.category_breakdown.iloc[0]
            summary["top_category"] = {
                "name": str(top.iloc[0]),
                "value": float(top["value"]),
                "share_pct": (float(top["value"]) / total) * 100.0,
            }
        if self.region_breakdown is not None and len(self.region_breakdown) >= 2:
            hi = self.region_breakdown.iloc[0]
            lo = self.region_breakdown.iloc[-1]
            summary["region_bounds"] = {
                "highest_name": str(hi.iloc[0]),
                "highest_val": float(hi["value"]),
                "lowest_name": str(lo.iloc[0]),
                "lowest_val": float(lo["value"]),
            }
        if self.customer_breakdown is not None and not self.customer_breakdown.empty:
            total = float(self.customer_breakdown["value"].sum()) or 1.0
            top = self.customer_breakdown.iloc[0]
            summary["top_customer"] = {
                "name": str(top.iloc[0]),
                "value": float(top["value"]),
                "share_pct": (float(top["value"]) / total) * 100.0,
            }
        return summary


def compute_dashboard_analytics(
    df: pd.DataFrame,
    semantic: Optional[SemanticModel] = None,
) -> DashboardAnalytics:
    """Compute all supported KPIs, trends, and breakdowns from df."""
    sem = semantic or infer_semantic_model(df)
    roles = sem.role_map
    work = df.copy()

    rev_col = roles.get("revenue")
    prof_col = roles.get("profit")
    date_col = roles.get("date")
    cat_col = roles.get("category")
    reg_col = roles.get("region")
    cust_col = roles.get("customer")
    prod_col = roles.get("product")
    order_col = roles.get("order_id")

    kpis: Dict[str, float] = {}
    kpi_defs: Dict[str, str] = {}

    # Fallback numeric metric for non-sales datasets
    num_cols = list(work.select_dtypes(include="number").columns)
    primary_metric = rev_col or prof_col or (num_cols[0] if num_cols else None)

    if rev_col and rev_col in work.columns:
        rev_series = pd.to_numeric(work[rev_col], errors="coerce").dropna()
        total_rev = round(float(rev_series.sum()), 2)
        kpis["total_revenue"] = total_rev
        kpi_defs["total_revenue"] = f"SUM({rev_col})"

        if order_col and order_col in work.columns:
            tx_count = int(work[order_col].nunique(dropna=True))
            kpis["transaction_count"] = float(tx_count)
            kpi_defs["transaction_count"] = f"COUNT(DISTINCT {order_col})"
            kpis["average_order_value"] = round(total_rev / max(tx_count, 1), 2)
            kpi_defs["average_order_value"] = f"SUM({rev_col}) / COUNT(DISTINCT {order_col})"
        else:
            tx_count = int(len(rev_series))
            kpis["transaction_count"] = float(tx_count)
            kpi_defs["transaction_count"] = "COUNT(non-null revenue rows)"
            kpis["average_order_value"] = round(float(rev_series.mean()), 2) if tx_count else 0.0
            kpi_defs["average_order_value"] = f"AVG({rev_col})"

    if prof_col and prof_col in work.columns:
        prof_series = pd.to_numeric(work[prof_col], errors="coerce").dropna()
        total_prof = round(float(prof_series.sum()), 2)
        kpis["total_profit"] = total_prof
        kpi_defs["total_profit"] = f"SUM({prof_col})"

        if "total_revenue" in kpis and kpis["total_revenue"] != 0:
            margin = round((total_prof / kpis["total_revenue"]) * 100.0, 2)
            kpis["profit_margin_pct"] = margin
            kpi_defs["profit_margin_pct"] = f"SUM({prof_col}) / SUM({rev_col}) * 100"

    # Generic fallback KPIs when dataset has no sales/profit columns
    if not kpis and primary_metric:
        s = pd.to_numeric(work[primary_metric], errors="coerce").dropna()
        kpis["primary_sum"] = round(float(s.sum()), 2)
        kpi_defs["primary_sum"] = f"SUM({primary_metric})"
        kpis["primary_mean"] = round(float(s.mean()), 2) if len(s) else 0.0
        kpi_defs["primary_mean"] = f"AVG({primary_metric})"
        kpis["record_count"] = float(len(work))
        kpi_defs["record_count"] = "COUNT(*)"

    # Time period & trends
    time_period = "Full uploaded dataset"
    monthly_trend = None
    yearly_trend = None
    if date_col and date_col in work.columns and primary_metric:
        work["_dt"] = pd.to_datetime(work[date_col], errors="coerce")
        valid_dt = work.dropna(subset=["_dt"]).copy()
        if not valid_dt.empty:
            min_d = valid_dt["_dt"].min().strftime("%Y-%m-%d")
            max_d = valid_dt["_dt"].max().strftime("%Y-%m-%d")
            time_period = f"{min_d} to {max_d}"
            valid_dt["_val"] = pd.to_numeric(valid_dt[primary_metric], errors="coerce")

            valid_dt["month"] = valid_dt["_dt"].dt.to_period("M").astype(str)
            monthly_trend = (
                valid_dt.groupby("month")["_val"]
                .sum()
                .reset_index(name="value")
                .sort_values("month")
                .reset_index(drop=True)
            )
            monthly_trend["value"] = monthly_trend["value"].round(2)

            valid_dt["year"] = valid_dt["_dt"].dt.year.astype(str)
            yearly_trend = (
                valid_dt.groupby("year")["_val"]
                .sum()
                .reset_index(name="value")
                .sort_values("year")
                .reset_index(drop=True)
            )
            yearly_trend["value"] = yearly_trend["value"].round(2)

    def _group_breakdown(dim_col: Optional[str], top_k: int = 15) -> Optional[pd.DataFrame]:
        if not dim_col or dim_col not in work.columns or not primary_metric:
            return None
        tmp = work[[dim_col, primary_metric]].copy()
        tmp["_val"] = pd.to_numeric(tmp[primary_metric], errors="coerce")
        out = (
            tmp.groupby(dim_col, dropna=False)["_val"]
            .sum()
            .reset_index(name="value")
            .sort_values("value", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )
        out["value"] = out["value"].round(2)
        return out

    return DashboardAnalytics(
        row_count=len(df),
        column_count=len(df.columns),
        time_period=time_period,
        semantic_model=sem,
        kpis=kpis,
        kpi_definitions=kpi_defs,
        monthly_trend=monthly_trend,
        yearly_trend=yearly_trend,
        category_breakdown=_group_breakdown(cat_col),
        region_breakdown=_group_breakdown(reg_col),
        customer_breakdown=_group_breakdown(cust_col, top_k=10),
        product_breakdown=_group_breakdown(prod_col, top_k=10),
        primary_metric_col=primary_metric,
    )

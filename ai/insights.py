"""Automated Business Insights generator grounded strictly in calculated metrics.

Every generated insight enforces the 5-part structure:
1. Finding
2. Supporting Numerical Evidence
3. Relevant Time Period
4. Possible Business Interpretation (never correlation as causation)
5. Limitations
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class BusinessInsight:
    """Structured, auditable business insight."""

    category: str
    finding: str
    evidence: str
    time_period: str
    interpretation: str
    limitations: str


def generate_grounded_insights(
    summary: Dict[str, Any],
    anomaly_summary: Optional[Dict[str, Any]] = None,
    forecast_summary: Optional[Dict[str, Any]] = None,
) -> List[BusinessInsight]:
    """Build verified 5-part business insights directly from analytics outputs."""
    insights: List[BusinessInsight] = []
    period = summary.get("time_period", "Full uploaded dataset")
    kpis = summary.get("kpis", {})

    if "total_revenue" in kpis:
        rev = kpis["total_revenue"]
        tx = kpis.get("transaction_count", summary.get("row_count", 0))
        aov = kpis.get("average_order_value")
        aov_str = f" and an average transaction value of {aov:,.2f}" if aov is not None else ""
        insights.append(
            BusinessInsight(
                category="Revenue",
                finding=f"Total recorded revenue reached {rev:,.2f} across {tx:,} records.",
                evidence=f"Total Revenue = {rev:,.2f}; Record Count = {tx:,}{aov_str}.",
                time_period=period,
                interpretation="Revenue concentration should be reviewed alongside order volume and pricing changes before setting targets.",
                limitations="Reflects uploaded records only; unrecorded returns, taxes, or external channels are excluded.",
            )
        )

    if "total_profit" in kpis and "profit_margin_pct" in kpis:
        prof = kpis["total_profit"]
        margin = kpis["profit_margin_pct"]
        insights.append(
            BusinessInsight(
                category="Profitability",
                finding=f"Weighted aggregate profit margin is {margin:.2f}% on total profit of {prof:,.2f}.",
                evidence=f"Total Profit = {prof:,.2f}; Weighted Profit Margin = SUM(Profit)/SUM(Revenue) = {margin:.2f}%.",
                time_period=period,
                interpretation="High-revenue segments with compressed margins may indicate heavy discounting or elevated unit costs.",
                limitations="Does not include fixed corporate overhead unless present in the uploaded columns.",
            )
        )

    top_cat = summary.get("top_category")
    if top_cat:
        insights.append(
            BusinessInsight(
                category="Product / Category Performance",
                finding=f"'{top_cat['name']}' leads all categories with {top_cat['value']:,.2f} ({top_cat['share_pct']:.1f}% share).",
                evidence=f"Top Category = {top_cat['name']}; Value = {top_cat['value']:,.2f}; Share = {top_cat['share_pct']:.1f}%.",
                time_period=period,
                interpretation="Strong category share may reflect core demand or concentrated marketing spend; verify margin before scaling.",
                limitations="Category labels are taken verbatim from the dataset without external market benchmarks.",
            )
        )

    reg_bounds = summary.get("region_bounds")
    if reg_bounds:
        insights.append(
            BusinessInsight(
                category="Regional Performance",
                finding=f"Regional output spans from {reg_bounds['lowest_name']} ({reg_bounds['lowest_val']:,.2f}) to {reg_bounds['highest_name']} ({reg_bounds['highest_val']:,.2f}).",
                evidence=f"Leader: {reg_bounds['highest_name']} ({reg_bounds['highest_val']:,.2f}); Lagging: {reg_bounds['lowest_name']} ({reg_bounds['lowest_val']:,.2f}).",
                time_period=period,
                interpretation="Lower regional totals may reflect smaller addressable territory size or distribution gaps rather than poor sales execution.",
                limitations="Unadjusted for regional population, store count, or headcount.",
            )
        )

    top_cust = summary.get("top_customer")
    if top_cust:
        insights.append(
            BusinessInsight(
                category="Customer Behavior",
                finding=f"Top customer '{top_cust['name']}' accounts for {top_cust['share_pct']:.1f}% of total value.",
                evidence=f"Customer = {top_cust['name']}; Value = {top_cust['value']:,.2f}; Share = {top_cust['share_pct']:.1f}%.",
                time_period=period,
                interpretation="High single-customer concentration can signal key-account retention risk if not balanced by broader acquisition.",
                limitations="Based on available customer identifiers; duplicate account spellings can split true share.",
            )
        )

    if anomaly_summary and anomaly_summary.get("anomaly_count", 0) > 0:
        insights.append(
            BusinessInsight(
                category="Anomaly Summary",
                finding=f"Detected {anomaly_summary['anomaly_count']} anomalous record(s) in '{anomaly_summary['metric']}'.",
                evidence=f"Method = {anomaly_summary['method']}; Flagged = {anomaly_summary['anomaly_count']} / {anomaly_summary['total_rows']} rows.",
                time_period=period,
                interpretation="Flagged records may represent legitimate enterprise bulk orders, seasonal spikes, or data-entry errors.",
                limitations="Statistical outlier flags require human domain verification and do not prove fraud or error.",
            )
        )

    if forecast_summary and forecast_summary.get("eligible"):
        best_model = forecast_summary["selected_model"]
        mae = forecast_summary["best_mae"]
        horizon = forecast_summary["horizon"]
        insights.append(
            BusinessInsight(
                category="Forecasting Interpretation",
                finding=f"Chronological validation selected '{best_model}' for the next {horizon} period(s) with validation MAE of {mae:,.2f}.",
                evidence=f"Selected Model = {best_model}; Validation MAE = {mae:,.2f}; Baseline MAE = {forecast_summary['baseline_mae']:,.2f}.",
                time_period=f"Next {horizon} period(s) following {period}",
                interpretation="Projections assume historical patterns continue and should be treated as directional bands rather than guarantees.",
                limitations="Short series, structural market shifts, or unmodeled promotions can cause actuals to fall outside 80%/95% intervals.",
            )
        )

    return insights

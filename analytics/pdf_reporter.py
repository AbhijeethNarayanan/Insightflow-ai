"""Professional Executive PDF Report Generator using ReportLab and Matplotlib.

Generates downloadable multi-section PDF reports grounded strictly in verified
dataset calculations: title page, executive summary, dataset overview, KPI table,
embedded trend/breakdown chart, findings, anomalies, forecasting, what-if
scenario, recommendations, and limitations.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ai.insights import BusinessInsight
from analytics.analytics_engine import DashboardAnalytics
from core.data_profiler import DatasetProfile


def _render_matplotlib_png(df: pd.DataFrame, x_col: str, y_col: str, title: str, kind: str = "line") -> bytes:
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150)
    if kind == "line":
        ax.plot(df[x_col].astype(str), df[y_col], marker="o", color="#1D4ED8", linewidth=2)
    else:
        ax.bar(df[x_col].astype(str), df[y_col], color="#0F766E")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.xticks(rotation=30, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def generate_executive_pdf(
    dataset_name: str,
    profile: DatasetProfile,
    analytics: DashboardAnalytics,
    insights: List[BusinessInsight],
    anomaly_summary: Optional[Dict[str, Any]] = None,
    forecast_summary: Optional[Dict[str, Any]] = None,
    what_if_summary: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Compile a grounded executive PDF report and return raw PDF bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=f"InsightFlow AI Executive Report — {dataset_name}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "IFTitle", parent=styles["Title"], fontSize=24, leading=30, textColor=colors.HexColor("#0F172A"), spaceAfter=12
    )
    subtitle_style = ParagraphStyle(
        "IFSub", parent=styles["Normal"], fontSize=12, leading=17, textColor=colors.HexColor("#475569"), spaceAfter=20
    )
    h2_style = ParagraphStyle(
        "IFH2", parent=styles["Heading2"], fontSize=14, leading=18, textColor=colors.HexColor("#1E3A8A"), spaceBefore=14, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "IFBody", parent=styles["Normal"], fontSize=10, leading=14.5, textColor=colors.HexColor("#1E293B"), spaceAfter=6
    )

    story: List[Any] = []
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Title Page
    story.append(Spacer(1, 1.4 * inch))
    story.append(Paragraph("InsightFlow AI", subtitle_style))
    story.append(Paragraph("Executive Business Intelligence Report", title_style))
    story.append(Paragraph(f"Dataset: <b>{dataset_name}</b>", subtitle_style))
    story.append(Paragraph(f"Coverage Period: {analytics.time_period}", body_style))
    story.append(Paragraph(f"Generated: {generated_at}", body_style))
    story.append(Paragraph(f"Data Quality Score: {profile.quality.total_score:.1f} / 100 ({profile.quality.grade})", body_style))
    story.append(Spacer(1, 0.5 * inch))
    story.append(
        Paragraph(
            "<i>All figures in this report are computed deterministically from the uploaded dataset. "
            "Correlations and interpretations are explicitly separated from verified measurements.</i>",
            body_style,
        )
    )
    story.append(PageBreak())

    # Executive Summary & Dataset Overview
    story.append(Paragraph("1. Executive Summary & Dataset Overview", h2_style))
    story.append(
        Paragraph(
            f"This report analyzes <b>{profile.row_count:,} rows</b> across <b>{profile.column_count} columns</b> "
            f"covering <b>{analytics.time_period}</b>. Overall data quality scored "
            f"<b>{profile.quality.total_score:.1f}/100 ({profile.quality.grade})</b>, with "
            f"{profile.missing_cell_pct:.2f}% missing cells and {profile.duplicate_row_count} duplicate row(s).",
            body_style,
        )
    )

    # KPI Summary Table
    story.append(Paragraph("2. Verified KPI Summary", h2_style))
    kpi_table_data = [["Metric", "Calculated Value", "Formula / Definition"]]
    for key, val in analytics.kpis.items():
        label = key.replace("_", " ").title()
        formatted = f"{val:.2f}%" if "pct" in key else f"{val:,.2f}"
        kpi_table_data.append([label, formatted, analytics.kpi_definitions.get(key, "-")])

    tbl = Table(kpi_table_data, colWidths=[2.0 * inch, 1.5 * inch, 3.3 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 10))

    # Visual Charts
    story.append(Paragraph("3. Key Visual Trends & Breakdowns", h2_style))
    chart_added = False
    if analytics.monthly_trend is not None and len(analytics.monthly_trend) >= 2:
        png = _render_matplotlib_png(
            analytics.monthly_trend,
            "month",
            "value",
            f"Monthly Trend ({analytics.primary_metric_col})",
            kind="line",
        )
        story.append(RLImage(io.BytesIO(png), width=6.4 * inch, height=2.8 * inch))
        story.append(Spacer(1, 8))
        chart_added = True

    if analytics.category_breakdown is not None and len(analytics.category_breakdown) >= 2:
        cat_col = analytics.category_breakdown.columns[0]
        png = _render_matplotlib_png(
            analytics.category_breakdown.head(8),
            cat_col,
            "value",
            f"Top Categories ({analytics.primary_metric_col})",
            kind="bar",
        )
        story.append(RLImage(io.BytesIO(png), width=6.4 * inch, height=2.8 * inch))
        chart_added = True

    if not chart_added:
        story.append(Paragraph("No multi-period trend or multi-category breakdown available to chart.", body_style))

    # Important Findings
    story.append(Paragraph("4. Important Grounded Findings", h2_style))
    if insights:
        for ins in insights:
            story.append(
                Paragraph(
                    f"<b>{ins.category}:</b> {ins.finding}<br/>"
                    f"<i>Evidence:</i> {ins.evidence} ({ins.time_period})<br/>"
                    f"<i>Interpretation:</i> {ins.interpretation}<br/>"
                    f"<i>Limitations:</i> {ins.limitations}",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("No domain-specific business insights were generated for this schema.", body_style))

    # Anomalies, Forecasting, What-If
    story.append(Paragraph("5. Anomaly Analysis, Forecasting & What-If Scenarios", h2_style))
    if anomaly_summary:
        story.append(
            Paragraph(
                f"<b>Anomaly Detection ({anomaly_summary.get('method', '-')}):</b> Flagged "
                f"{anomaly_summary.get('anomaly_count', 0)} anomalous record(s) out of "
                f"{anomaly_summary.get('total_rows', 0)} in '{anomaly_summary.get('metric', '-')}'.",
                body_style,
            )
        )
    else:
        story.append(Paragraph("<b>Anomaly Detection:</b> Not executed for this report.", body_style))

    if forecast_summary:
        if forecast_summary.get("eligible"):
            story.append(
                Paragraph(
                    f"<b>Forecasting:</b> Chronological validation selected <b>{forecast_summary['selected_model']}</b> "
                    f"(Validation MAE: {forecast_summary['best_mae']:,.2f} vs. Baseline MAE: "
                    f"{forecast_summary['baseline_mae']:,.2f}) for a {forecast_summary['horizon']}-period horizon.",
                    body_style,
                )
            )
        else:
            story.append(Paragraph(f"<b>Forecasting:</b> Skipped — {forecast_summary.get('reason', '')}", body_style))
    else:
        story.append(Paragraph("<b>Forecasting:</b> Not executed for this report.", body_style))

    if what_if_summary:
        story.append(
            Paragraph(
                f"<b>What-If Scenario:</b> Simulated Revenue = {what_if_summary['simulated_revenue']:,.2f} "
                f"({what_if_summary['revenue_delta_pct']:+.2f}% vs. baseline); Simulated Profit = "
                f"{what_if_summary['simulated_profit']:,.2f} (Margin: {what_if_summary['simulated_margin_pct']:.2f}%). "
                f"<i>{what_if_summary['assumptions']}</i>",
                body_style,
            )
        )
    else:
        story.append(Paragraph("<b>What-If Scenario:</b> No scenario simulated.", body_style))

    # Recommendations & Limitations
    story.append(Paragraph("6. Recommendations & Limitations", h2_style))
    story.append(
        Paragraph(
            "<b>Recommended Next Steps:</b> (1) Resolve any remaining data-quality penalties before board reporting; "
            "(2) Investigate flagged anomalous transactions manually to distinguish bulk enterprise deals from entry errors; "
            "(3) Re-run chronological forecast validation as additional monthly periods accumulate.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Limitations:</b> Results reflect only the uploaded dataset and approved cleaning rules. "
            "Observational trends and correlations do not prove causation, and forecasts assume historical patterns persist.",
            body_style,
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer.read()

"""Phase 4 Automated BI Dashboard view with interactive filters and Plotly charts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.analytics_engine import compute_dashboard_analytics
from analytics.charts import build_bar_chart, build_trend_chart
from core.semantic_layer import infer_semantic_model


def render_overview_dashboard() -> None:
    st.title("Executive Overview Dashboard")
    if "active_df" not in st.session_state:
        st.info("Upload a dataset in **Upload Dataset** to populate automated KPIs and interactive charts.")
        return

    df: pd.DataFrame = st.session_state["active_df"].copy()
    sem = st.session_state.get("semantic_model") or infer_semantic_model(df)
    st.session_state["semantic_model"] = sem

    roles = sem.role_map
    date_col = roles.get("date")
    cat_col = roles.get("category")
    reg_col = roles.get("region")

    # Interactive Filter Bar
    with st.expander("Dashboard Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        if date_col and date_col in df.columns:
            dt_series = pd.to_datetime(df[date_col], errors="coerce")
            if dt_series.notna().any():
                min_d, max_d = dt_series.min().date(), dt_series.max().date()
                picked = f1.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
                if isinstance(picked, tuple) and len(picked) == 2:
                    mask = (dt_series.dt.date >= picked[0]) & (dt_series.dt.date <= picked[1])
                    df = df[mask]

        if cat_col and cat_col in df.columns:
            cats = sorted(df[cat_col].dropna().astype(str).unique().tolist())
            chosen_cats = f2.multiselect(f"Filter {cat_col}", cats, default=cats)
            if chosen_cats:
                df = df[df[cat_col].astype(str).isin(chosen_cats)]

        if reg_col and reg_col in df.columns:
            regs = sorted(df[reg_col].dropna().astype(str).unique().tolist())
            chosen_regs = f3.multiselect(f"Filter {reg_col}", regs, default=regs)
            if chosen_regs:
                df = df[df[reg_col].astype(str).isin(chosen_regs)]

    if df.empty:
        st.warning("No rows match the selected filters.")
        return

    analytics = compute_dashboard_analytics(df, sem)
    st.session_state["latest_analytics"] = analytics

    # KPI Row
    kpi_items = list(analytics.kpis.items())
    if kpi_items:
        cols = st.columns(min(len(kpi_items), 5))
        for idx, (k, v) in enumerate(kpi_items[:5]):
            label = k.replace("_", " ").title()
            val_str = f"{v:.2f}%" if "pct" in k else f"{v:,.2f}"
            cols[idx].metric(label, val_str, help=analytics.kpi_definitions.get(k, ""))

    st.caption(f"Coverage: **{analytics.time_period}** · Rows in view: **{analytics.row_count:,}**")

    # Charts Grid
    c_left, c_right = st.columns(2)
    if analytics.monthly_trend is not None and len(analytics.monthly_trend) >= 2:
        c_left.plotly_chart(
            build_trend_chart(analytics.monthly_trend, "month", "value", f"Monthly {analytics.primary_metric_col}"),
            use_container_width=True,
        )
    if analytics.yearly_trend is not None and len(analytics.yearly_trend) >= 2:
        c_right.plotly_chart(
            build_bar_chart(analytics.yearly_trend, "year", "value", f"Yearly {analytics.primary_metric_col}"),
            use_container_width=True,
        )
    elif analytics.category_breakdown is not None and not analytics.category_breakdown.empty:
        c_right.plotly_chart(
            build_bar_chart(
                analytics.category_breakdown,
                analytics.category_breakdown.columns[0],
                "value",
                f"By {analytics.category_breakdown.columns[0]}",
            ),
            use_container_width=True,
        )

    b_left, b_right = st.columns(2)
    if analytics.region_breakdown is not None and not analytics.region_breakdown.empty:
        b_left.plotly_chart(
            build_bar_chart(
                analytics.region_breakdown,
                analytics.region_breakdown.columns[0],
                "value",
                f"Regional Performance ({analytics.primary_metric_col})",
            ),
            use_container_width=True,
        )
    if analytics.customer_breakdown is not None and not analytics.customer_breakdown.empty:
        b_right.plotly_chart(
            build_bar_chart(
                analytics.customer_breakdown,
                analytics.customer_breakdown.columns[0],
                "value",
                f"Top Customers ({analytics.primary_metric_col})",
                horizontal=True,
            ),
            use_container_width=True,
        )

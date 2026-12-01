"""Views for Data Explorer, Business Insights, Anomalies, Forecasting, What-If, Reports & Settings."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ai.gemini_client import GeminiClient
from ai.insights import generate_grounded_insights
from analytics.analytics_engine import compute_dashboard_analytics
from analytics.anomalies import detect_anomalies
from analytics.charts import build_anomaly_chart, build_forecast_chart
from analytics.forecasting import run_validated_forecast
from analytics.pdf_reporter import generate_executive_pdf
from analytics.simulator import run_accounting_what_if
from config.settings import AppSettings, PrivacyTier
from core.data_profiler import profile_dataset
from core.health import run_environment_checks
from core.semantic_layer import infer_semantic_model


def render_data_explorer() -> None:
    st.title("Data Explorer")
    if "active_df" not in st.session_state:
        st.info("Upload a dataset first to explore rows, columns, and distributions.")
        return
    df: pd.DataFrame = st.session_state["active_df"]
    search = st.text_input("Filter rows containing text (any column)")
    view = df
    if search.strip():
        mask = df.astype(str).apply(lambda col: col.str.contains(search.strip(), case=False, na=False)).any(axis=1)
        view = df[mask]
    st.caption(f"Showing {len(view):,} of {len(df):,} rows")
    st.dataframe(view, use_container_width=True)


def render_business_insights() -> None:
    st.title("Automated Business Insights")
    if "active_df" not in st.session_state:
        st.info("Upload a dataset first to generate grounded business insights.")
        return

    df = st.session_state["active_df"]
    sem = st.session_state.get("semantic_model") or infer_semantic_model(df)
    analytics = compute_dashboard_analytics(df, sem)
    insights = generate_grounded_insights(
        summary=analytics.to_insight_summary(),
        anomaly_summary=st.session_state.get("latest_anomaly_summary"),
        forecast_summary=st.session_state.get("latest_forecast_summary"),
    )
    st.session_state["latest_insights"] = insights

    for ins in insights:
        with st.container(border=True):
            st.subheader(ins.category)
            st.markdown(f"**Finding:** {ins.finding}")
            st.markdown(f"**Numerical Evidence:** {ins.evidence}")
            st.markdown(f"**Time Period:** {ins.time_period}")
            st.markdown(f"**Possible Business Interpretation:** {ins.interpretation}")
            st.caption(f"Limitations: {ins.limitations}")


def render_anomaly_view() -> None:
    st.title("Anomaly Detection")
    if "active_df" not in st.session_state:
        st.info("Upload a dataset first to run anomaly detection.")
        return
    df = st.session_state["active_df"]
    num_cols = list(df.select_dtypes(include="number").columns)
    if not num_cols:
        st.warning("No numeric columns available. Apply cleaning if currency columns are stored as text.")
        return
    metric = st.selectbox("Select numeric metric", num_cols)
    contamination = st.slider("Sensitivity (expected outlier fraction)", 0.02, 0.20, 0.08, 0.01)
    res = detect_anomalies(df, metric_col=metric, contamination=contamination)
    st.session_state["latest_anomaly_summary"] = res.to_summary()

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows Analyzed", f"{res.total_rows:,}")
    c2.metric("Anomalies Flagged", f"{res.anomaly_count:,}")
    c3.metric("Method", res.method)

    plot_df = res.annotated_df.copy()
    plot_df["_row_idx"] = range(len(plot_df))
    st.plotly_chart(build_anomaly_chart(plot_df, "_row_idx", metric, f"Anomalies in {metric}"), use_container_width=True)
    if not res.flagged_df.empty:
        st.subheader("Flagged Records")
        st.dataframe(res.flagged_df, use_container_width=True, hide_index=True)


def render_forecast_view() -> None:
    st.title("Predictive Analytics (Chronologically Validated)")
    if "active_df" not in st.session_state:
        st.info("Upload a dataset first to run forecasting.")
        return
    df = st.session_state["active_df"]
    sem = st.session_state.get("semantic_model") or infer_semantic_model(df)
    date_cols = sem.date_candidates or list(df.columns)
    num_cols = list(df.select_dtypes(include="number").columns)
    if not num_cols:
        st.warning("No numeric columns available for forecasting.")
        return

    c1, c2, c3 = st.columns(3)
    date_col = c1.selectbox("Date Column", date_cols)
    metric_col = c2.selectbox("Metric Column", num_cols)
    horizon = c3.slider("Forecast Horizon (months)", 1, 12, 3)

    res = run_validated_forecast(df, date_col=date_col, metric_col=metric_col, horizon=horizon)
    st.session_state["latest_forecast_summary"] = res.to_summary()

    if not res.eligible:
        st.warning(f"Forecasting skipped: {res.reason}")
        return

    st.success(
        f"Selected Model: **{res.selected_model}** · Validation MAE: **{res.best_mae:,.2f}** "
        f"(Best Baseline MAE: **{res.baseline_mae:,.2f}**)"
    )
    st.plotly_chart(
        build_forecast_chart(res.history_df, res.forecast_df, metric_col, res.selected_model),
        use_container_width=True,
    )
    st.subheader("Chronological Backtest Comparison (Lower Error Is Better)")
    eval_df = pd.DataFrame(
        [
            {"Model": r.model_name, "Type": "Baseline" if r.is_baseline else "Candidate", "MAE": r.mae, "RMSE": r.rmse, "MAPE %": r.mape_pct}
            for r in res.model_comparison
        ]
    )
    st.dataframe(eval_df, use_container_width=True, hide_index=True)
    st.subheader("Forecast Table (with 80% & 95% Empirical Intervals)")
    st.dataframe(res.forecast_df, use_container_width=True, hide_index=True)


def render_what_if_view() -> None:
    st.title("What-If Scenario Simulator")
    if "active_df" not in st.session_state:
        st.info("Upload a dataset first to simulate business scenarios.")
        return
    df = st.session_state["active_df"]
    sem = st.session_state.get("semantic_model") or infer_semantic_model(df)
    analytics = compute_dashboard_analytics(df, sem)

    base_rev = analytics.kpis.get("total_revenue", 100000.0)
    base_prof = analytics.kpis.get("total_profit", base_rev * 0.25)

    c1, c2, c3 = st.columns(3)
    price_pct = c1.slider("Price Change (%)", -30.0, 30.0, 5.0, 1.0)
    vol_pct = c2.slider("Volume Change (%)", -30.0, 30.0, 0.0, 1.0)
    cost_pct = c3.slider("Unit Cost Change (%)", -30.0, 30.0, 0.0, 1.0)

    sim = run_accounting_what_if(base_rev, base_prof, price_pct, vol_pct, cost_pct)
    st.session_state["latest_what_if_summary"] = sim.to_dict()

    m1, m2, m3 = st.columns(3)
    m1.metric("Simulated Revenue", f"{sim.simulated_revenue:,.2f}", f"{sim.revenue_delta_pct:+.2f}%")
    m2.metric("Simulated Profit", f"{sim.simulated_profit:,.2f}", f"{sim.profit_delta:+,.2f}")
    m3.metric("Simulated Margin", f"{sim.simulated_margin_pct:.2f}%", f"{sim.simulated_margin_pct - sim.baseline_margin_pct:+.2f} pts")
    st.caption(sim.assumptions)


def render_executive_reports_view() -> None:
    st.title("Executive PDF Reports")
    if "active_df" not in st.session_state:
        st.info("Upload a dataset first to generate an executive PDF report.")
        return

    raw_ds = st.session_state["raw_dataset"]
    df = st.session_state["active_df"]
    profile = profile_dataset(df)
    sem = st.session_state.get("semantic_model") or infer_semantic_model(df)
    analytics = compute_dashboard_analytics(df, sem)
    insights = generate_grounded_insights(
        summary=analytics.to_insight_summary(),
        anomaly_summary=st.session_state.get("latest_anomaly_summary"),
        forecast_summary=st.session_state.get("latest_forecast_summary"),
    )

    st.write("Generate a multi-page executive PDF report grounded strictly in verified dataset calculations.")
    if st.button("Generate Executive PDF Report", type="primary"):
        with st.spinner("Compiling PDF report with charts and tables..."):
            pdf_bytes = generate_executive_pdf(
                dataset_name=raw_ds.filename,
                profile=profile,
                analytics=analytics,
                insights=insights,
                anomaly_summary=st.session_state.get("latest_anomaly_summary"),
                forecast_summary=st.session_state.get("latest_forecast_summary"),
                what_if_summary=st.session_state.get("latest_what_if_summary"),
            )
        st.session_state["latest_pdf_bytes"] = pdf_bytes
        st.success(f"Executive PDF generated ({len(pdf_bytes):,} bytes).")

    if "latest_pdf_bytes" in st.session_state:
        st.download_button(
            label="Download Executive Report (.pdf)",
            data=st.session_state["latest_pdf_bytes"],
            file_name=f"InsightFlow_Executive_Report_{raw_ds.filename.rsplit('.', 1)[0]}.pdf",
            mime="application/pdf",
        )


def render_settings_view(settings: AppSettings, repo) -> None:
    st.title("Settings, Privacy & System Health")

    st.subheader("1. Privacy Tier")
    current_tier: PrivacyTier = st.session_state.get("privacy_tier", settings.privacy_tier)
    chosen = st.radio(
        "Select active data egress tier",
        options=[PrivacyTier.STRICT, PrivacyTier.SCHEMA_ONLY, PrivacyTier.APPROVED_SAMPLE],
        index=[PrivacyTier.STRICT, PrivacyTier.SCHEMA_ONLY, PrivacyTier.APPROVED_SAMPLE].index(current_tier),
        format_func=lambda t: {
            PrivacyTier.STRICT: "Strict Privacy Mode (Zero data values sent to Gemini; local summaries only)",
            PrivacyTier.SCHEMA_ONLY: "Schema-Only Default (Zero raw rows sent; compact aggregates <=50 rows narrated)",
            PrivacyTier.APPROVED_SAMPLE: "Approved Sample Mode (Opt-in 3-5 masked sample rows for filter matching)",
        }[t],
    )
    st.session_state["privacy_tier"] = chosen

    st.divider()
    st.subheader("2. Local Environment Health")
    for item in run_environment_checks(settings):
        c1, c2, c3 = st.columns([1, 3, 6])
        c1.markdown("✅ OK" if item.ok else "❌ FAIL")
        c2.markdown(f"**{item.component}**")
        c3.markdown(item.detail)

    st.divider()
    st.subheader("3. Google Gemini API Connection")
    client = GeminiClient(settings)
    if st.button("Test Gemini API Connection", type="primary"):
        with st.spinner("Pinging Gemini API..."):
            status = client.check_connection(run_live_ping=True)
        (st.success if status.ok else st.error)(status.message)

    st.divider()
    st.subheader("4. Session Query Audit Log (SQLite)")
    history = repo.get_query_history(st.session_state["session_id"], limit=20)
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
    else:
        st.info("No queries logged in this session yet.")

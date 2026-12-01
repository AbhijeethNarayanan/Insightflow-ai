"""InsightFlow AI — Complete 10-View Enterprise Business Intelligence Copilot."""

from __future__ import annotations

import uuid
import streamlit as st

from config.settings import load_settings
from storage.sqlite_db import SQLiteRepository
from ui.analyst_view import render_ai_analyst_view
from ui.dashboard_view import render_overview_dashboard
from ui.ml_and_reports_views import (
    render_anomaly_view,
    render_business_insights,
    render_data_explorer,
    render_executive_reports_view,
    render_forecast_view,
    render_settings_view,
    render_what_if_view,
)
from ui.upload_view import render_upload_and_profile_view

NAV_PAGES = [
    "Overview",
    "Upload Dataset",
    "Data Explorer",
    "AI Data Analyst",
    "Business Insights",
    "Anomaly Detection",
    "Predictive Analytics",
    "What-If Simulator",
    "Executive Reports",
    "Settings",
]


def main() -> None:
    settings = load_settings()
    repo = SQLiteRepository(settings.sqlite_db_path)

    st.set_page_config(
        page_title=f"{settings.app_name} — Business Intelligence Copilot",
        page_icon="📊",
        layout="wide",
    )

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = repo.ensure_session(
            str(uuid.uuid4()), privacy_tier=settings.privacy_tier.value
        )
    if "privacy_tier" not in st.session_state:
        st.session_state["privacy_tier"] = settings.privacy_tier

    with st.sidebar:
        st.title(settings.app_name)
        st.caption("AI Business Intelligence Copilot")
        page = st.radio("Workspace", options=NAV_PAGES, index=0)
        st.divider()
        active_file = (
            st.session_state["raw_dataset"].filename
            if "raw_dataset" in st.session_state
            else "No dataset loaded"
        )
        st.markdown(f"**Dataset:** `{active_file}`")
        st.markdown(f"**Privacy:** `{st.session_state['privacy_tier'].value}`")
        st.markdown(f"**Model:** `{settings.gemini_model}`")
        st.markdown(f"**API Key:** `{settings.masked_api_key}`")

    if page == "Overview":
        render_overview_dashboard()
    elif page == "Upload Dataset":
        render_upload_and_profile_view(settings)
    elif page == "Data Explorer":
        render_data_explorer()
    elif page == "AI Data Analyst":
        render_ai_analyst_view(settings, repo)
    elif page == "Business Insights":
        render_business_insights()
    elif page == "Anomaly Detection":
        render_anomaly_view()
    elif page == "Predictive Analytics":
        render_forecast_view()
    elif page == "What-If Simulator":
        render_what_if_view()
    elif page == "Executive Reports":
        render_executive_reports_view()
    elif page == "Settings":
        render_settings_view(settings, repo)


if __name__ == "__main__":
    main()

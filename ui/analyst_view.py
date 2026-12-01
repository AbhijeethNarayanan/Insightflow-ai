"""Phase 5 AI Data Analyst conversational interface."""

from __future__ import annotations

import streamlit as st

from ai.analyst import AIDataAnalyst
from ai.gemini_client import GeminiClient
from analytics.charts import build_chart_for_query_result
from config.settings import AppSettings, PrivacyTier
from core.data_profiler import profile_dataset
from core.semantic_layer import infer_semantic_model


def render_ai_analyst_view(settings: AppSettings, repo) -> None:
    st.title("AI Data Analyst")
    if "active_df" not in st.session_state:
        st.info("Upload a dataset first to ask natural-language analytical questions.")
        return

    df = st.session_state["active_df"]
    profile = profile_dataset(df)
    sem = st.session_state.get("semantic_model") or infer_semantic_model(df)
    privacy_tier: PrivacyTier = st.session_state.get("privacy_tier", settings.privacy_tier)

    st.caption(
        f"Active Privacy Tier: **{privacy_tier.value}** · "
        "All numbers are computed deterministically via validated query plans."
    )

    if "analyst_history" not in st.session_state:
        st.session_state["analyst_history"] = []

    for turn in st.session_state["analyst_history"]:
        with st.chat_message("user"):
            st.write(turn.question)
        with st.chat_message("assistant"):
            st.markdown(turn.answer)
            if turn.clarification_options:
                st.info("Clarification options: " + " | ".join(turn.clarification_options))
            if turn.result_df is not None and not turn.result_df.empty:
                fig = build_chart_for_query_result(
                    turn.plan.operation if turn.plan else "",
                    turn.result_df,
                    turn.question,
                )
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True)
                with st.expander("Supporting Calculations & Inspectable SQL"):
                    if turn.sql_equivalent:
                        st.code(turn.sql_equivalent, language="sql")
                    st.dataframe(turn.result_df, use_container_width=True, hide_index=True)

    prompt = st.chat_input("Ask a question (e.g., 'Which category has the highest profit?')")
    if prompt:
        client = GeminiClient(settings)
        analyst = AIDataAnalyst(gemini_client=client, privacy_tier=privacy_tier)
        with st.spinner("Planning, validating, and computing..."):
            turn = analyst.ask(
                question=prompt,
                df=df,
                profile=profile,
                semantic=sem,
                history=st.session_state["analyst_history"],
            )
        st.session_state["analyst_history"].append(turn)
        repo.log_query(
            session_id=st.session_state["session_id"],
            question=prompt,
            execution_mode="query_plan",
            generated_plan_or_sql=turn.plan.to_dict() if turn.plan else turn.status,
            status=turn.status,
            row_count=len(turn.result_df) if turn.result_df is not None else 0,
            privacy_tier=privacy_tier.value,
        )
        st.rerun()

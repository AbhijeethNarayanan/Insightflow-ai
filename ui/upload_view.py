"""Phase 3 Streamlit UI for CSV/Excel upload, profiling, and transparent cleaning."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import AppSettings
from core.data_cleaner import apply_approved_cleaning, propose_cleaning_operations
from core.data_loader import DataLoadError, list_excel_sheets, load_dataset
from core.data_profiler import profile_dataset


def render_upload_and_profile_view(settings: AppSettings) -> None:
    """Render file upload, multi-sheet selector, profiling tables, and cleaning approval."""
    st.title("Upload & Profile Dataset")
    st.write(
        "Upload a CSV or Excel workbook (`.csv`, `.xlsx`, `.xlsm`). "
        "Your original dataset is always preserved untouched; any cleaning requires your approval."
    )

    uploaded = st.file_uploader(
        f"Choose a CSV or Excel file (max {settings.max_upload_mb} MB)",
        type=["csv", "xlsx", "xlsm"],
    )

    if uploaded is None:
        if "raw_dataset" not in st.session_state:
            st.info("Upload a dataset above to inspect its schema, quality score, and statistics.")
            return
    else:
        file_bytes = uploaded.getvalue()
        filename = uploaded.name
        selected_sheet = None

        try:
            if filename.lower().endswith((".xlsx", ".xlsm")):
                sheets = list_excel_sheets(
                    file_bytes,
                    filename_override=filename,
                    max_upload_mb=settings.max_upload_mb,
                )
                if len(sheets) > 1:
                    selected_sheet = st.selectbox("Select Excel worksheet", sheets)
                elif len(sheets) == 1:
                    selected_sheet = sheets[0]

            dataset_key = f"{filename}:{len(file_bytes)}:{selected_sheet}"
            if st.session_state.get("dataset_key") != dataset_key:
                raw_dataset = load_dataset(
                    file_bytes,
                    sheet_name=selected_sheet,
                    filename_override=filename,
                    max_upload_mb=settings.max_upload_mb,
                )
                st.session_state["dataset_key"] = dataset_key
                st.session_state["raw_dataset"] = raw_dataset
                st.session_state["active_df"] = raw_dataset.get_raw_copy()
                st.session_state["cleaning_log"] = []
                st.session_state["is_cleaned"] = False
        except DataLoadError as exc:
            st.error(f"Upload failed: {exc}")
            return

    raw_dataset = st.session_state["raw_dataset"]
    active_df: pd.DataFrame = st.session_state["active_df"]
    profile = profile_dataset(active_df)

    # 1. Dataset Dimensions & High-Level Overview
    st.subheader("1. Dataset Overview & Quality Score")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{profile.row_count:,}")
    c2.metric("Columns", f"{profile.column_count:,}")
    c3.metric("Missing Cells", f"{profile.missing_cell_pct:.1f}%")
    c4.metric("Duplicate Rows", f"{profile.duplicate_row_count:,}")
    c5.metric("Quality Score", f"{profile.quality.total_score:.1f} / 100")

    status_badge = "Cleaned copy (raw preserved)" if st.session_state.get("is_cleaned") else "Original raw dataset"
    sheet_note = f" · Sheet: `{raw_dataset.sheet_name}`" if raw_dataset.sheet_name else ""
    st.caption(
        f"Active view: **{status_badge}** · File: `{raw_dataset.filename}`{sheet_note} · "
        f"Memory: `{profile.memory_mb:.2f} MB` · Grade: **{profile.quality.grade}**"
    )

    # Transparent quality breakdown
    with st.expander("Transparent Data Quality Score Breakdown", expanded=True):
        q = profile.quality
        q_df = pd.DataFrame(
            [
                {"Dimension": "Completeness", "Score": q.completeness_score, "Max": 35.0, "Method": "Linear deduction by overall missing cell %"},
                {"Dimension": "Uniqueness", "Score": q.uniqueness_score, "Max": 20.0, "Method": "Penalizes exact duplicate rows (2x rate)"},
                {"Dimension": "Type Consistency", "Score": q.type_consistency_score, "Max": 20.0, "Method": "Penalizes unparsed currency & date strings"},
                {"Dimension": "Outlier Health", "Score": q.outlier_health_score, "Max": 15.0, "Method": "Penalizes IQR outlier ratio across numeric cells"},
                {"Dimension": "Structural Integrity", "Score": q.structural_score, "Max": 10.0, "Method": "Penalizes unnamed/messy headers & empty columns"},
            ]
        )
        st.dataframe(q_df, use_container_width=True, hide_index=True)
        if q.penalties:
            for p in q.penalties:
                st.markdown(f"- {p}")
        else:
            st.success("No quality penalties detected.")

    # 2. Dataset Preview
    st.subheader("2. Dataset Preview")
    preview_rows = st.slider("Preview rows", min_value=5, max_value=50, value=10, step=5)
    st.dataframe(active_df.head(preview_rows), use_container_width=True)

    # 3. Column Information & Missing-Value Summary
    st.subheader("3. Column Information & Missing-Value Summary")
    col_rows = [
        {
            "Column": c.name,
            "Inferred Type": c.inferred_type,
            "Pandas Dtype": c.pandas_dtype,
            "Non-Null": c.non_null_count,
            "Missing": c.missing_count,
            "Missing %": c.missing_pct,
            "Unique": c.unique_count,
            "IQR Outliers": c.outlier_count_iqr,
            "Z-Score Outliers": c.outlier_count_zscore,
            "Top Value": c.top_value or "-",
        }
        for c in profile.columns
    ]
    st.dataframe(pd.DataFrame(col_rows), use_container_width=True, hide_index=True)

    # 4. Descriptive Statistics (Numerical Columns)
    st.subheader("4. Statistical Summary (Numerical Columns)")
    num_rows = [
        {
            "Column": c.name,
            "Mean": c.mean,
            "Std Dev": c.std,
            "Min": c.min_val,
            "25%": c.q25,
            "Median": c.median,
            "75%": c.q75,
            "Max": c.max_val,
            "IQR Outliers": c.outlier_count_iqr,
        }
        for c in profile.columns
        if c.inferred_type == "numeric"
    ]
    if num_rows:
        st.dataframe(pd.DataFrame(num_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No numeric columns detected yet. If currency/number columns are stored as text, apply cleaning below.")

    # 5. Transparent Non-Destructive Cleaning
    st.subheader("5. Transparent Data Cleaning (Original Preserved)")
    raw_df = raw_dataset.get_raw_copy()
    raw_profile = profile_dataset(raw_df)
    proposals = propose_cleaning_operations(raw_df, raw_profile)

    if not proposals:
        st.success("No cleaning operations recommended for this dataset.")
    else:
        approved_ids = set()
        for prop in proposals:
            badge = "⚠️ Potentially Destructive" if prop.destructive else "Safe Normalization"
            checked = st.checkbox(
                f"{prop.operation} ({badge}) — {prop.estimated_impact}",
                value=prop.recommended_default,
                help=prop.description,
                key=f"clean_{st.session_state['dataset_key']}_{prop.proposal_id}",
            )
            if checked:
                approved_ids.add(prop.proposal_id)

        col_apply, col_reset = st.columns([2, 2])
        if col_apply.button("Apply Approved Cleaning", type="primary"):
            cleaned_df, audit_log, _ = apply_approved_cleaning(raw_df, proposals, approved_ids)
            st.session_state["active_df"] = cleaned_df
            st.session_state["cleaning_log"] = audit_log
            st.session_state["is_cleaned"] = len(audit_log) > 0
            st.rerun()

        if col_reset.button("Reset to Original Raw Dataset"):
            st.session_state["active_df"] = raw_dataset.get_raw_copy()
            st.session_state["cleaning_log"] = []
            st.session_state["is_cleaned"] = False
            st.rerun()

    if st.session_state.get("cleaning_log"):
        st.markdown("**Applied Transformation Log:**")
        log_df = pd.DataFrame(
            [
                {
                    "Operation": r.operation,
                    "Destructive": "Yes" if r.destructive else "No",
                    "Rows Before": r.rows_before,
                    "Rows After": r.rows_after,
                    "Detail": r.detail,
                    "Applied (UTC)": r.applied_at_utc,
                }
                for r in st.session_state["cleaning_log"]
            ]
        )
        st.dataframe(log_df, use_container_width=True, hide_index=True)

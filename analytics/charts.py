"""Interactive Plotly chart builders with consistent enterprise styling."""

from __future__ import annotations

from typing import Optional

import pandas as pd

PRIMARY_COLOR = "#1D4ED8"
ACCENT_TEAL = "#0F766E"
ALERT_RED = "#DC2626"
BAND_FILL = "rgba(29, 78, 216, 0.14)"


def _layout_defaults(fig, title: str, x_title: str = "", y_title: str = ""):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title=x_title,
        yaxis_title=y_title,
        margin=dict(l=40, r=24, t=52, b=40),
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def build_trend_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str):
    import plotly.express as px

    fig = px.line(df, x=x_col, y=y_col, markers=True, color_discrete_sequence=[PRIMARY_COLOR])
    return _layout_defaults(fig, title, x_title=x_col.title(), y_title=y_col.title())


def build_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str, horizontal: bool = False):
    import plotly.express as px

    if horizontal:
        fig = px.bar(df, y=x_col, x=y_col, orientation="h", color_discrete_sequence=[ACCENT_TEAL])
        fig.update_layout(yaxis=dict(autorange="reversed"))
        return _layout_defaults(fig, title, x_title=y_col.title(), y_title=x_col.title())
    fig = px.bar(df, x=x_col, y=y_col, color_discrete_sequence=[PRIMARY_COLOR])
    return _layout_defaults(fig, title, x_title=x_col.title(), y_title=y_col.title())


def build_scatter_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str):
    import plotly.express as px

    fig = px.scatter(df, x=x_col, y=y_col, opacity=0.75, color_discrete_sequence=[PRIMARY_COLOR])
    return _layout_defaults(fig, title, x_title=x_col, y_title=y_col)


def build_anomaly_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str):
    import plotly.graph_objects as go

    normal = df[~df["is_anomaly"]]
    flagged = df[df["is_anomaly"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=normal[x_col],
            y=normal[y_col],
            mode="lines+markers",
            name="Normal",
            line=dict(color=PRIMARY_COLOR),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=flagged[x_col],
            y=flagged[y_col],
            mode="markers",
            name="Detected Anomaly",
            marker=dict(color=ALERT_RED, size=11, symbol="diamond"),
        )
    )
    return _layout_defaults(fig, title, x_title=x_col, y_title=y_col)


def build_forecast_chart(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    metric_label: str,
    model_name: str,
):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history_df["period"],
            y=history_df["actual"],
            mode="lines+markers",
            name="Historical Actual",
            line=dict(color=PRIMARY_COLOR, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["period"],
            y=forecast_df["upper_95"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["period"],
            y=forecast_df["lower_95"],
            mode="lines",
            fill="tonexty",
            fillcolor=BAND_FILL,
            line=dict(width=0),
            name="95% Empirical Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["period"],
            y=forecast_df["forecast"],
            mode="lines+markers",
            name=f"Forecast ({model_name})",
            line=dict(color=ACCENT_TEAL, width=2.5, dash="dash"),
        )
    )
    return _layout_defaults(fig, f"{metric_label} — Validated Forecast ({model_name})", "Period", metric_label)


def build_chart_for_query_result(plan_operation: str, result_df: pd.DataFrame, title: str) -> Optional[object]:
    """Automatically choose an appropriate Plotly chart for AI Data Analyst outputs."""
    if result_df is None or result_df.empty or len(result_df) < 2:
        return None
    if plan_operation in {"time_trend", "compare_periods"} and {"period", "value"}.issubset(result_df.columns):
        return build_trend_chart(result_df, "period", "value", title)
    if plan_operation in {"group_by", "top_n"} and len(result_df.columns) >= 2:
        return build_bar_chart(result_df, result_df.columns[0], "value", title, horizontal=len(result_df) > 6)
    return None

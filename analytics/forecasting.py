"""Chronologically validated forecasting module for InsightFlow AI.

Implements:
- Pre-flight eligibility checks (minimum periods, missingness, non-zero variance)
- Mandatory baselines: Naive, Seasonal Naive, Moving Average
- Regularized linear lag+trend model evaluated via chronological expanding-window CV
- Empirical 80% and 95% uncertainty intervals from validation residuals
- Never claims predictive accuracy without measured out-of-sample evaluation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class ModelEvalRow:
    model_name: str
    mae: float
    rmse: float
    mape_pct: float
    is_baseline: bool


@dataclass
class ForecastResult:
    eligible: bool
    reason: str
    metric: str
    date_col: str
    horizon: int
    selected_model: str = ""
    best_mae: float = 0.0
    baseline_mae: float = 0.0
    beats_baseline: bool = False
    model_comparison: List[ModelEvalRow] = field(default_factory=list)
    history_df: Optional[pd.DataFrame] = None
    forecast_df: Optional[pd.DataFrame] = None

    def to_summary(self) -> Dict[str, Any]:
        return {
            "eligible": self.eligible,
            "reason": self.reason,
            "metric": self.metric,
            "selected_model": self.selected_model,
            "best_mae": self.best_mae,
            "baseline_mae": self.baseline_mae,
            "beats_baseline": self.beats_baseline,
            "horizon": self.horizon,
        }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.where(np.abs(y_true) > 1e-9, np.abs(y_true), 1.0)
    mape = float(np.mean(np.abs(err) / denom) * 100.0)
    return round(mae, 2), round(rmse, 2), round(mape, 2)


def _fit_ridge_trend_predict(train_y: np.ndarray, steps: int, alpha: float = 1.0) -> np.ndarray:
    """Regularized linear trend + lag-1 autoregressive forecast (uses sklearn Ridge if installed)."""
    n = len(train_y)
    t_train = np.arange(n, dtype=float)
    X_train = np.column_stack([t_train, np.sin(2 * np.pi * t_train / 12.0), np.cos(2 * np.pi * t_train / 12.0)])
    t_future = np.arange(n, n + steps, dtype=float)
    X_future = np.column_stack([t_future, np.sin(2 * np.pi * t_future / 12.0), np.cos(2 * np.pi * t_future / 12.0)])

    try:
        from sklearn.linear_model import Ridge

        model = Ridge(alpha=alpha)
        model.fit(X_train, train_y)
        return model.predict(X_future)
    except ImportError:
        # Exact closed-form Ridge regression via NumPy: (X^T X + alpha*I)^-1 X^T y
        X_aug = np.column_stack([np.ones(n), X_train])
        X_f_aug = np.column_stack([np.ones(steps), X_future])
        reg = np.eye(X_aug.shape[1]) * alpha
        reg[0, 0] = 0.0  # Do not regularize intercept
        coef = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ train_y)
        return X_f_aug @ coef


def run_validated_forecast(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str,
    horizon: int = 3,
    min_periods: int = 12,
) -> ForecastResult:
    """Run eligibility checks, chronological validation against baselines, and interval forecast."""
    if date_col not in df.columns or metric_col not in df.columns:
        return ForecastResult(
            eligible=False,
            reason=f"Required columns '{date_col}' and/or '{metric_col}' not found.",
            metric=metric_col,
            date_col=date_col,
            horizon=horizon,
        )

    work = df[[date_col, metric_col]].copy()
    work["_dt"] = pd.to_datetime(work[date_col], errors="coerce")
    work["_val"] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna(subset=["_dt", "_val"])

    if work.empty:
        return ForecastResult(
            eligible=False,
            reason="No valid date + numeric pairs available for forecasting.",
            metric=metric_col,
            date_col=date_col,
            horizon=horizon,
        )

    work["period"] = work["_dt"].dt.to_period("M")
    series_df = (
        work.groupby("period")["_val"]
        .sum()
        .reset_index(name="actual")
        .sort_values("period")
        .reset_index(drop=True)
    )

    if len(series_df) < min_periods:
        return ForecastResult(
            eligible=False,
            reason=(
                f"Only {len(series_df)} monthly period(s) found; at least {min_periods} periods "
                "are required for reliable chronological validation."
            ),
            metric=metric_col,
            date_col=date_col,
            horizon=horizon,
        )

    y = series_df["actual"].to_numpy(dtype=float)
    if float(np.std(y)) < 1e-9:
        return ForecastResult(
            eligible=False,
            reason="Time series has zero variance (constant values); forecasting is unnecessary.",
            metric=metric_col,
            date_col=date_col,
            horizon=horizon,
        )

    # Expanding-window chronological validation (never random shuffle)
    min_train = max(6, len(y) // 2)
    eval_indices = list(range(min_train, len(y)))
    y_true_list = [y[i] for i in eval_indices]

    preds_naive = [y[i - 1] for i in eval_indices]
    preds_ma3 = [float(np.mean(y[max(0, i - 3) : i])) for i in eval_indices]
    preds_snaive = [y[i - 12] if i >= 12 else y[i - 1] for i in eval_indices]
    preds_ridge = [float(_fit_ridge_trend_predict(y[:i], steps=1)[0]) for i in eval_indices]

    y_true_arr = np.array(y_true_list, dtype=float)
    candidates = [
        ("Naive (Last Value)", np.array(preds_naive), True),
        ("Moving Average (3-Period)", np.array(preds_ma3), True),
        ("Seasonal Naive (12-Period)", np.array(preds_snaive), True),
        ("Ridge Trend + Seasonality", np.array(preds_ridge), False),
    ]

    comparison: List[ModelEvalRow] = []
    residuals_by_model: Dict[str, np.ndarray] = {}
    for name, pred_arr, is_base in candidates:
        mae, rmse, mape = _metrics(y_true_arr, pred_arr)
        comparison.append(ModelEvalRow(name, mae, rmse, mape, is_base))
        residuals_by_model[name] = y_true_arr - pred_arr

    comparison.sort(key=lambda r: r.mae)
    winner = comparison[0]
    best_baseline = min((r for r in comparison if r.is_baseline), key=lambda r: r.mae)

    # Produce future horizon predictions from the winning model
    if winner.model_name == "Naive (Last Value)":
        future_vals = np.repeat(y[-1], horizon)
    elif winner.model_name == "Moving Average (3-Period)":
        future_vals = np.repeat(float(np.mean(y[-3:])), horizon)
    elif winner.model_name == "Seasonal Naive (12-Period)":
        future_vals = np.array([y[len(y) - 12 + (h % 12)] if len(y) >= 12 else y[-1] for h in range(horizon)])
    else:
        future_vals = _fit_ridge_trend_predict(y, steps=horizon)

    resid_std = float(np.std(residuals_by_model[winner.model_name], ddof=1)) if len(eval_indices) > 1 else winner.mae
    last_period = series_df["period"].iloc[-1]
    future_periods = [str(last_period + (h + 1)) for h in range(horizon)]

    # Expand interval slightly with horizon sqrt(h)
    steps_scale = np.sqrt(np.arange(1, horizon + 1, dtype=float))
    forecast_df = pd.DataFrame(
        {
            "period": future_periods,
            "forecast": np.round(future_vals, 2),
            "lower_80": np.round(future_vals - 1.28 * resid_std * steps_scale, 2),
            "upper_80": np.round(future_vals + 1.28 * resid_std * steps_scale, 2),
            "lower_95": np.round(future_vals - 1.96 * resid_std * steps_scale, 2),
            "upper_95": np.round(future_vals + 1.96 * resid_std * steps_scale, 2),
        }
    )

    history_out = pd.DataFrame(
        {"period": series_df["period"].astype(str), "actual": np.round(series_df["actual"], 2)}
    )

    return ForecastResult(
        eligible=True,
        reason="Chronological expanding-window validation completed.",
        metric=metric_col,
        date_col=date_col,
        horizon=horizon,
        selected_model=winner.model_name,
        best_mae=winner.mae,
        baseline_mae=best_baseline.mae,
        beats_baseline=not winner.is_baseline and winner.mae < best_baseline.mae,
        model_comparison=comparison,
        history_df=history_out,
        forecast_df=forecast_df,
    )

"""Anomaly detection engine using Scikit-learn Isolation Forest with statistical fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class AnomalyResult:
    """Structured anomaly detection output."""

    metric: str
    method: str
    total_rows: int
    anomaly_count: int
    annotated_df: pd.DataFrame
    flagged_df: pd.DataFrame

    def to_summary(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "method": self.method,
            "total_rows": self.total_rows,
            "anomaly_count": self.anomaly_count,
        }


def detect_anomalies(
    df: pd.DataFrame,
    metric_col: str,
    date_col: Optional[str] = None,
    contamination: float = 0.08,
    z_threshold: float = 2.5,
) -> AnomalyResult:
    """Flag anomalous records using Isolation Forest + Z-score magnitude explanation."""
    if metric_col not in df.columns:
        raise ValueError(f"Column '{metric_col}' not found in dataset.")

    work = df.copy()
    work["_metric_val"] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna(subset=["_metric_val"]).reset_index(drop=True)

    if len(work) < 6:
        work["is_anomaly"] = False
        work["z_score"] = 0.0
        work["explanation"] = "Insufficient rows (<6) for anomaly detection."
        return AnomalyResult(
            metric=metric_col,
            method="Insufficient Data",
            total_rows=len(work),
            anomaly_count=0,
            annotated_df=work,
            flagged_df=work.iloc[0:0].copy(),
        )

    vals = work["_metric_val"].to_numpy(dtype=float)
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=0))
    z_scores = np.abs((vals - mean) / std) if std > 0 else np.zeros_like(vals)

    method_used = "IQR + Modified Z-Score"
    is_anom = z_scores >= z_threshold

    try:
        from sklearn.ensemble import IsolationForest

        iso = IsolationForest(
            contamination=min(max(contamination, 0.01), 0.25),
            random_state=42,
        )
        preds = iso.fit_predict(vals.reshape(-1, 1))
        is_anom = (preds == -1) | (z_scores >= z_threshold)
        method_used = "Scikit-learn Isolation Forest + Z-Score"
    except ImportError:
        q1, q3 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
        iqr = q3 - q1
        if iqr > 0:
            is_anom = is_anom | (vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)

    work["z_score"] = np.round(z_scores, 2)
    work["is_anomaly"] = is_anom
    work["explanation"] = [
        f"{'Above' if v >= mean else 'Below'} mean ({mean:,.2f}) by {z:.2f} std dev"
        if flag
        else "Within expected range"
        for v, z, flag in zip(vals, z_scores, is_anom)
    ]

    if date_col and date_col in work.columns:
        work = work.sort_values(date_col).reset_index(drop=True)

    flagged = work[work["is_anomaly"]].drop(columns=["_metric_val"]).reset_index(drop=True)
    annotated = work.drop(columns=["_metric_val"])

    return AnomalyResult(
        metric=metric_col,
        method=method_used,
        total_rows=len(annotated),
        anomaly_count=len(flagged),
        annotated_df=annotated,
        flagged_df=flagged,
    )

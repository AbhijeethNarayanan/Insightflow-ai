"""Unit & integration tests for Phases 4, 6 & 7: BI Dashboard, Anomalies, Forecasting, What-If."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from ai.insights import generate_grounded_insights
from analytics.analytics_engine import compute_dashboard_analytics
from analytics.anomalies import detect_anomalies
from analytics.forecasting import run_validated_forecast
from analytics.simulator import run_accounting_what_if
from core.data_loader import load_dataset

DATASETS = Path(__file__).resolve().parent.parent / "eval" / "datasets"


class TestAnalyticsAndML(unittest.TestCase):
    def test_dashboard_kpis_match_independent_calculations(self) -> None:
        df = load_dataset(DATASETS / "sample_retail_24m.csv").get_raw_copy()
        analytics = compute_dashboard_analytics(df)

        expected_rev = round(float(df["revenue"].sum()), 2)
        expected_prof = round(float(df["profit"].sum()), 2)
        expected_margin = round((expected_prof / expected_rev) * 100.0, 2)

        self.assertEqual(analytics.kpis["total_revenue"], expected_rev)
        self.assertEqual(analytics.kpis["total_profit"], expected_prof)
        self.assertEqual(analytics.kpis["profit_margin_pct"], expected_margin)
        self.assertIsNotNone(analytics.monthly_trend)
        self.assertIsNotNone(analytics.yearly_trend)
        self.assertIsNotNone(analytics.category_breakdown)
        self.assertIsNotNone(analytics.region_breakdown)
        self.assertIsNotNone(analytics.customer_breakdown)

    def test_non_sales_dataset_does_not_fabricate_sales_kpis(self) -> None:
        df = load_dataset(DATASETS / "sample_saas_metrics.csv").get_raw_copy()
        analytics = compute_dashboard_analytics(df)
        self.assertNotIn("total_revenue", analytics.kpis)
        self.assertNotIn("total_profit", analytics.kpis)
        self.assertIn("primary_sum", analytics.kpis)

    def test_anomaly_detection_flags_injected_outlier(self) -> None:
        df = load_dataset(DATASETS / "sample_retail_24m.csv").get_raw_copy()
        res = detect_anomalies(df, metric_col="revenue", date_col="order_date")
        self.assertGreaterEqual(res.anomaly_count, 1)
        self.assertIn(18500.0, res.flagged_df["revenue"].tolist())

    def test_forecasting_chronological_validation_and_eligibility(self) -> None:
        df_24m = load_dataset(DATASETS / "sample_retail_24m.csv").get_raw_copy()
        res = run_validated_forecast(df_24m, date_col="order_date", metric_col="revenue", horizon=3)
        self.assertTrue(res.eligible)
        self.assertEqual(len(res.forecast_df), 3)
        self.assertGreaterEqual(len(res.model_comparison), 4)
        self.assertTrue({"lower_80", "upper_80", "lower_95", "upper_95"}.issubset(res.forecast_df.columns))

        # Short series must be rejected cleanly
        short_df = df_24m.head(6)
        short_res = run_validated_forecast(short_df, date_col="order_date", metric_col="revenue", horizon=3)
        self.assertFalse(short_res.eligible)

    def test_what_if_accounting_math(self) -> None:
        sim = run_accounting_what_if(
            baseline_revenue=100000.0,
            baseline_profit=25000.0,
            price_change_pct=10.0,
            volume_change_pct=0.0,
            cost_change_pct=0.0,
        )
        self.assertEqual(sim.simulated_revenue, 110000.0)
        self.assertEqual(sim.simulated_profit, 35000.0)
        self.assertEqual(sim.profit_delta, 10000.0)

    def test_business_insights_structure(self) -> None:
        df = load_dataset(DATASETS / "sample_retail_24m.csv").get_raw_copy()
        analytics = compute_dashboard_analytics(df)
        insights = generate_grounded_insights(analytics.to_insight_summary())
        self.assertGreaterEqual(len(insights), 4)
        for ins in insights:
            self.assertTrue(ins.finding and ins.evidence and ins.time_period and ins.interpretation and ins.limitations)


if __name__ == "__main__":
    unittest.main()

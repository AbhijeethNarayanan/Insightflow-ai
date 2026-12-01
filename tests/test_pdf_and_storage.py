"""Phase 7 & Phase 9 tests for Executive PDF generation and SQLite session isolation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ai.insights import generate_grounded_insights
from analytics.analytics_engine import compute_dashboard_analytics
from analytics.anomalies import detect_anomalies
from analytics.forecasting import run_validated_forecast
from analytics.pdf_reporter import generate_executive_pdf
from analytics.simulator import run_accounting_what_if
from core.data_loader import load_dataset
from core.data_profiler import profile_dataset
from storage.sqlite_db import SQLiteRepository

DATASETS = Path(__file__).resolve().parent.parent / "eval" / "datasets"


class TestPDFAndStorage(unittest.TestCase):
    def test_executive_pdf_generates_valid_pdf_bytes(self) -> None:
        df = load_dataset(DATASETS / "sample_retail_24m.csv").get_raw_copy()
        profile = profile_dataset(df)
        analytics = compute_dashboard_analytics(df)
        anom = detect_anomalies(df, metric_col="revenue").to_summary()
        fc = run_validated_forecast(df, date_col="order_date", metric_col="revenue", horizon=3).to_summary()
        sim = run_accounting_what_if(analytics.kpis["total_revenue"], analytics.kpis["total_profit"], 5.0).to_dict()
        insights = generate_grounded_insights(analytics.to_insight_summary(), anom, fc)

        pdf_bytes = generate_executive_pdf(
            dataset_name="sample_retail_24m.csv",
            profile=profile,
            analytics=analytics,
            insights=insights,
            anomaly_summary=anom,
            forecast_summary=fc,
            what_if_summary=sim,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 5000)

    def test_sqlite_session_isolation_and_audit_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = SQLiteRepository(Path(tmpdir) / "test.db")
            s1 = repo.ensure_session("session-alpha", privacy_tier="strict")
            s2 = repo.ensure_session("session-beta", privacy_tier="schema_only")

            repo.log_query(s1, "Total revenue?", "query_plan", {"op": "aggregate"}, "ok", 1, "strict")
            repo.log_query(s2, "Top region?", "query_plan", {"op": "group_by"}, "ok", 4, "schema_only")
            repo.save_custom_metric(s1, "net_margin", "SUM(profit)/SUM(revenue)", "Net margin")

            h1 = repo.get_query_history(s1)
            h2 = repo.get_query_history(s2)
            self.assertEqual(len(h1), 1)
            self.assertEqual(h1[0]["question"], "Total revenue?")
            self.assertEqual(len(h2), 1)
            self.assertEqual(h2[0]["question"], "Top region?")
            self.assertEqual(len(repo.list_custom_metrics(s1)), 1)
            self.assertEqual(len(repo.list_custom_metrics(s2)), 0)


if __name__ == "__main__":
    unittest.main()

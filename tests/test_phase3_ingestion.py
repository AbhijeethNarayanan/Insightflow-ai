"""Automated unit & integration tests for Phase 3 ingestion, profiling, and cleaning."""

from __future__ import annotations

import unittest
from pathlib import Path

from config.settings import PrivacyTier
from core.data_cleaner import apply_approved_cleaning, propose_cleaning_operations
from core.data_loader import DataLoadError, list_excel_sheets, load_dataset
from core.data_profiler import profile_dataset

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "eval" / "datasets"


class TestPhase3IngestionAndProfiling(unittest.TestCase):
    def test_load_csv_sample_and_profile(self) -> None:
        raw = load_dataset(SAMPLES_DIR / "sample_retail_sales.csv")
        self.assertEqual(raw.file_format, "csv")
        self.assertEqual(len(raw.raw_df), 12)

        profile = profile_dataset(raw.get_raw_copy())
        self.assertEqual(profile.row_count, 12)
        self.assertEqual(profile.duplicate_row_count, 1)
        self.assertEqual(profile.total_missing_cells, 1)
        self.assertIn("Revenue", profile.currency_string_columns)
        self.assertIn("Order Date", profile.datetime_columns)
        self.assertIn("Profit", profile.numeric_columns)

        # Verify IQR outlier detection catches the 9500.0 profit outlier
        profit_col = next(c for c in profile.columns if c.name == "Profit")
        self.assertGreaterEqual(profit_col.outlier_count_iqr, 1)

        # Verify transparent quality score arithmetic
        q = profile.quality
        expected_total = round(
            q.completeness_score
            + q.uniqueness_score
            + q.type_consistency_score
            + q.outlier_health_score
            + q.structural_score,
            1,
        )
        self.assertEqual(q.total_score, expected_total)
        self.assertTrue(0.0 <= q.total_score <= 100.0)

    def test_multi_sheet_excel_loading(self) -> None:
        xlsx_path = SAMPLES_DIR / "sample_multi_sheet.xlsx"
        sheets = list_excel_sheets(xlsx_path)
        self.assertEqual(sheets, ["Orders", "Returns"])

        returns_ds = load_dataset(xlsx_path, sheet_name="Returns")
        self.assertEqual(returns_ds.sheet_name, "Returns")
        self.assertEqual(len(returns_ds.raw_df), 2)
        self.assertIn("Refund", returns_ds.raw_df.columns)

    def test_validation_rejects_empty_bad_format_and_oversized(self) -> None:
        with self.assertRaises(DataLoadError):
            load_dataset(b"", filename_override="empty.csv")

        with self.assertRaises(DataLoadError):
            load_dataset(b"hello", filename_override="notes.txt")

        with self.assertRaises(DataLoadError):
            load_dataset(b"not-a-zip-file", filename_override="fake.xlsx")

        with self.assertRaises(DataLoadError):
            load_dataset(b"a,b\n1,2\n" * 10, filename_override="legacy.xls")

    def test_cleaning_preserves_original_and_logs_transforms(self) -> None:
        raw = load_dataset(SAMPLES_DIR / "sample_retail_sales.csv")
        original_snapshot = raw.get_raw_copy()
        profile = profile_dataset(original_snapshot)
        proposals = propose_cleaning_operations(original_snapshot, profile)

        # Destructive proposals must NOT default to checked
        dup_prop = next(p for p in proposals if p.proposal_id == "drop_duplicates")
        self.assertTrue(dup_prop.destructive)
        self.assertFalse(dup_prop.recommended_default)

        approved = {"normalize_headers", "trim_whitespace", "parse_currency_numeric", "parse_dates", "drop_duplicates"}
        cleaned_df, audit_log, rename_map = apply_approved_cleaning(original_snapshot, proposals, approved)

        # Original raw_df must remain completely untouched
        self.assertEqual(len(raw.raw_df), 12)
        self.assertIn("Order Date", raw.raw_df.columns)

        # Cleaned copy reflects approved transforms
        self.assertEqual(len(cleaned_df), 11)
        self.assertIn("revenue", cleaned_df.columns)
        self.assertTrue(cleaned_df["revenue"].dtype.kind in ("f", "i"))
        self.assertEqual(len(audit_log), 5)
        self.assertEqual(rename_map["Order Date"], "order_date")

        # Post-cleaning quality score should improve
        cleaned_profile = profile_dataset(cleaned_df)
        self.assertGreater(cleaned_profile.quality.total_score, profile.quality.total_score)

    def test_schema_card_respects_strict_privacy(self) -> None:
        raw = load_dataset(SAMPLES_DIR / "sample_retail_sales.csv")
        profile = profile_dataset(raw.get_raw_copy())

        strict_card = profile.to_schema_card(PrivacyTier.STRICT)
        self.assertIsNone(strict_card["row_count"])
        self.assertNotIn("min", strict_card["columns"][0])
        self.assertNotIn("approved_sample_rows", strict_card)


if __name__ == "__main__":
    unittest.main()

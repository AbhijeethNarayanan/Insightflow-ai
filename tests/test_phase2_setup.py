"""Automated unit tests for Phase 2 configuration, health checks, and GeminiClient."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ai.gemini_client import GeminiClient, GeminiClientError
from config.settings import PrivacyTier, load_settings
from core.health import run_environment_checks


class TestPhase2Setup(unittest.TestCase):
    def test_settings_defaults_without_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(env_file=env_path)
                self.assertFalse(settings.has_api_key)
                self.assertEqual(settings.masked_api_key, "Not configured")
                self.assertEqual(settings.privacy_tier, PrivacyTier.SCHEMA_ONLY)
                self.assertEqual(settings.gemini_model, "gemini-3.5-flash-lite")

    def test_settings_masks_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                "GEMINI_API_KEY=AIzaSyTestKey1234567890\n"
                "INSIGHTFLOW_PRIVACY_TIER=strict\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(env_file=env_path)
                self.assertTrue(settings.has_api_key)
                self.assertEqual(settings.masked_api_key, "AIza...7890")
                self.assertEqual(settings.privacy_tier, PrivacyTier.STRICT)

    def test_gemini_client_live_ping_mocked(self) -> None:
        mock_sdk = MagicMock()
        mock_sdk.models.generate_content.return_value = SimpleNamespace(text="OK")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaSyMockSecret9999"}, clear=True):
            settings = load_settings(env_file=Path("/nonexistent/.env"))
            client = GeminiClient(settings=settings, sdk_client=mock_sdk)
            status = client.check_connection(run_live_ping=True)

            self.assertTrue(status.ok)
            self.assertIn("OK", status.message)
            mock_sdk.models.generate_content.assert_called_once()

    def test_gemini_client_scrubs_api_key_on_error(self) -> None:
        secret = "AIzaSySuperSecretLeakTest"
        mock_sdk = MagicMock()
        mock_sdk.models.generate_content.side_effect = RuntimeError(
            f"HTTP 403 error using key={secret}"
        )

        with patch.dict(os.environ, {"GEMINI_API_KEY": secret}, clear=True):
            settings = load_settings(env_file=Path("/nonexistent/.env"))
            client = GeminiClient(settings=settings, sdk_client=mock_sdk)
            with self.assertRaises(GeminiClientError) as ctx:
                client.generate_text("hello")
            self.assertNotIn(secret, str(ctx.exception))
            self.assertIn("[REDACTED_API_KEY]", str(ctx.exception))

    def test_environment_checks_structure(self) -> None:
        settings = load_settings(env_file=Path("/nonexistent/.env"))
        checks = run_environment_checks(settings)
        names = [c.component for c in checks]
        self.assertIn("Python Runtime", names)
        self.assertIn("Gemini API Key", names)
        self.assertIn("Privacy & Query Guardrails", names)
        self.assertIn("Core Python Dependencies", names)


if __name__ == "__main__":
    unittest.main()

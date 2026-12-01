"""Reusable Google Gemini API client built on the official google-genai SDK.

Uses `from google import genai` and `client.models.generate_content(...)`.
Avoids deprecated sampling parameters (temperature, top_p, top_k) and scrubs
API keys from any surfaced error messages.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

from config.settings import AppSettings


class GeminiClientError(RuntimeError):
    """Sanitized exception raised when a Gemini API call fails."""


@dataclass(frozen=True)
class GeminiTextResult:
    """Structured response returned by GeminiClient.generate_text()."""

    text: str
    model: str
    latency_ms: float


@dataclass(frozen=True)
class GeminiHealthStatus:
    """Result of a Gemini API connectivity/readiness check."""

    ok: bool
    model: str
    message: str
    latency_ms: Optional[float] = None


class GeminiClient:
    """Thin, testable wrapper around the official Google Gen AI Python SDK."""

    def __init__(self, settings: AppSettings, sdk_client: Optional[Any] = None) -> None:
        self._settings = settings
        self._sdk_client = sdk_client

    @property
    def model(self) -> str:
        return self._settings.gemini_model

    def _scrub_secret(self, text: str) -> str:
        """Ensure the raw API key never leaks into UI alerts or logs."""
        secret = self._settings.gemini_api_key
        if secret and secret in text:
            return text.replace(secret, "[REDACTED_API_KEY]")
        return text

    def _get_client(self) -> Any:
        """Lazily initialize the official google.genai.Client."""
        if self._sdk_client is not None:
            return self._sdk_client

        if not self._settings.has_api_key:
            raise GeminiClientError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and add your key."
            )

        try:
            from google import genai
        except ImportError as exc:
            raise GeminiClientError(
                "The 'google-genai' package is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self._sdk_client = genai.Client(api_key=self._settings.gemini_api_key)
        return self._sdk_client

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        thinking_level: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
    ) -> GeminiTextResult:
        """Generate text using client.models.generate_content()."""
        client = self._get_client()
        config_kwargs: dict[str, Any] = {}

        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens

        config: Any = None
        if config_kwargs or thinking_level:
            try:
                from google.genai import types

                if thinking_level:
                    config_kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_level=thinking_level
                    )
                config = types.GenerateContentConfig(**config_kwargs)
            except ImportError:
                # Allows lightweight unit tests with mocked SDK clients
                config = config_kwargs

        start = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {
                "model": self._settings.gemini_model,
                "contents": prompt,
            }
            if config is not None:
                kwargs["config"] = config

            response = client.models.generate_content(**kwargs)
            latency_ms = round((time.perf_counter() - start) * 1000, 1)
            text = (getattr(response, "text", None) or "").strip()
            return GeminiTextResult(
                text=text,
                model=self._settings.gemini_model,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            safe_msg = self._scrub_secret(str(exc))
            raise GeminiClientError(f"Gemini request failed: {safe_msg}") from exc

    def check_connection(self, run_live_ping: bool = False) -> GeminiHealthStatus:
        """Verify API key configuration and optionally ping the configured Gemini model."""
        if not self._settings.has_api_key:
            return GeminiHealthStatus(
                ok=False,
                model=self._settings.gemini_model,
                message="GEMINI_API_KEY is missing or still set to the placeholder value.",
            )

        if not run_live_ping:
            return GeminiHealthStatus(
                ok=True,
                model=self._settings.gemini_model,
                message="API key detected. Click 'Test Gemini API Connection' to run a live ping.",
            )

        try:
            result = self.generate_text(
                prompt="Reply with exactly: OK",
                max_output_tokens=16,
            )
            if not result.text:
                return GeminiHealthStatus(
                    ok=False,
                    model=result.model,
                    message="Connected to Gemini API, but received an empty response.",
                    latency_ms=result.latency_ms,
                )
            return GeminiHealthStatus(
                ok=True,
                model=result.model,
                message=f"Connected successfully (response: '{result.text[:32]}').",
                latency_ms=result.latency_ms,
            )
        except GeminiClientError as exc:
            return GeminiHealthStatus(
                ok=False,
                model=self._settings.gemini_model,
                message=str(exc),
            )

"""Pluggable async LLM client supporting Google Gemini (default) and OpenAI."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Literal, Optional

from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    """Raised when LLM configuration is missing or generation fails."""


class LLMClient:
    """Unified async text/JSON generator over Google Gemini and OpenAI."""

    def __init__(
        self,
        *,
        provider: Optional[Literal["gemini", "openai"]] = None,
        model: Optional[str] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider: Literal["gemini", "openai"] = (
            provider or self.settings.llm_provider
        )
        if self.provider == "gemini":
            self.model = model or self.settings.gemini_model
            self._api_key = self.settings.gemini_api_key.strip()
        elif self.provider == "openai":
            self.model = model or self.settings.openai_model
            self._api_key = self.settings.openai_api_key.strip()
        else:
            raise LLMClientError(
                f"Unsupported LLM_PROVIDER '{self.provider}'. Expected 'gemini' or 'openai'."
            )

    def _require_api_key(self) -> str:
        if not self._api_key:
            env_name = (
                "GEMINI_API_KEY" if self.provider == "gemini" else "OPENAI_API_KEY"
            )
            raise LLMClientError(
                f"{env_name} is not set in .env (active LLM_PROVIDER={self.provider})."
            )
        return self._api_key

    async def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        """Generate plain text completion asynchronously."""
        if not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        api_key = self._require_api_key()

        try:
            if self.provider == "gemini":
                config = genai_types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                )
                try:
                    client = genai.Client(api_key=api_key)
                    response = await client.aio.models.generate_content(
                        model=self.model,
                        contents=prompt,
                        config=config,
                    )
                except Exception as primary_exc:
                    if api_key.startswith("AQ.") and "API_KEY_INVALID" in str(primary_exc):
                        v_client = genai.Client(vertexai=True, api_key=api_key)
                        response = await v_client.aio.models.generate_content(
                            model=self.model,
                            contents=prompt,
                            config=config,
                        )
                    else:
                        raise
                text = (response.text or "").strip()
                if not text:
                    raise LLMClientError("Gemini returned an empty response.")
                return text

            # OpenAI provider
            async with AsyncOpenAI(api_key=api_key) as client:
                messages: list[dict[str, str]] = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                messages.append({"role": "user", "content": prompt})

                completion = await client.chat.completions.create(
                    model=self.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                choice = completion.choices[0].message.content if completion.choices else ""
                text = (choice or "").strip()
                if not text:
                    raise LLMClientError("OpenAI returned an empty response.")
                return text
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(
                f"{self.provider.upper()} request failed ({self.model}): {exc}"
            ) from exc

    async def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        temperature: float = 0.4,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Generate and parse a structured JSON object response."""
        json_instruction = (
            f"{system_instruction or ''}\n"
            "Respond strictly with valid JSON object without markdown commentary."
        ).strip()
        raw = await self.generate_text(
            prompt,
            system_instruction=json_instruction,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"LLM output was not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise LLMClientError("Expected top-level JSON object from LLM.")
        return parsed

    async def health_check(self) -> dict[str, Any]:
        """Send a lightweight ping completion to verify API key & network reachability."""
        start = time.perf_counter()
        try:
            reply = await self.generate_text(
                "Reply with the single word: OK",
                temperature=0.0,
                max_tokens=256,
            )
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            snippet = reply.splitlines()[0][:40]
            return {
                "ok": True,
                "provider": self.provider,
                "model": self.model,
                "detail": f"{self.provider}/{self.model} responded '{snippet}' ({elapsed_ms} ms)",
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": self.provider,
                "model": self.model,
                "detail": str(exc),
            }

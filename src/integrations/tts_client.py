"""Pluggable async TTS client supporting free Microsoft Edge-TTS (default) and ElevenLabs."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Optional, Union

import edge_tts
import httpx

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1"


class TTSClientError(RuntimeError):
    """Raised when text-to-speech synthesis fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        raw_payload: Optional[str] = None,
        api_name: str = "TTS Service",
        endpoint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.raw_payload = raw_payload
        self.api_name = api_name
        self.endpoint = endpoint


class TTSClient:
    """Async voice synthesis wrapper writing MP3 files to LOCAL_TMP_DIR."""

    def __init__(
        self,
        *,
        provider: Optional[Literal["edge", "elevenlabs"]] = None,
        voice: Optional[str] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider: Literal["edge", "elevenlabs"] = (
            provider or self.settings.tts_provider
        )
        if self.provider == "edge":
            self.voice = voice or self.settings.edge_tts_voice
        elif self.provider == "elevenlabs":
            self.voice = voice or self.settings.elevenlabs_voice_id
        else:
            raise TTSClientError(
                f"Unsupported TTS_PROVIDER '{self.provider}'. Expected 'edge' or 'elevenlabs'."
            )

    async def synthesize(
        self,
        text: str,
        *,
        output_path: Optional[Union[Path, str]] = None,
        voice: Optional[str] = None,
    ) -> Path:
        """Synthesize speech into an MP3 file inside /sdcard/YT_Agent/tmp/."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("TTS input text must not be empty.")

        if output_path is not None:
            target_path = Path(output_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            scratch_dir = self.settings.ensure_scratch_dir()
            target_path = scratch_dir / f"tts_{self.provider}_{uuid.uuid4().hex[:10]}.mp3"

        selected_voice = voice or self.voice

        try:
            if self.provider == "edge":
                communicate = edge_tts.Communicate(
                    text=cleaned_text,
                    voice=selected_voice,
                )
                await communicate.save(str(target_path))
            else:
                await self._synthesize_elevenlabs(
                    text=cleaned_text,
                    voice_id=selected_voice,
                    output_path=target_path,
                )
        except TTSClientError:
            target_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            target_path.unlink(missing_ok=True)
            raise TTSClientError(
                f"{self.provider.upper()} synthesis failed: {exc}",
                api_name=f"{self.provider.upper()} TTS ({selected_voice})",
            ) from exc

        if not target_path.is_file() or target_path.stat().st_size == 0:
            target_path.unlink(missing_ok=True)
            raise TTSClientError(
                f"{self.provider.upper()} produced an empty or missing MP3 output file."
            )

        return target_path

    async def _synthesize_elevenlabs(
        self,
        *,
        text: str,
        voice_id: str,
        output_path: Path,
    ) -> None:
        api_key = self.settings.elevenlabs_api_key.strip()
        if not api_key:
            raise TTSClientError(
                "ELEVENLABS_API_KEY is not set in .env (active TTS_PROVIDER=elevenlabs)."
            )

        url = f"{ELEVENLABS_BASE_URL}/text-to-speech/{voice_id}"
        headers = {
            "xi-api-key": api_key,
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
        }
        payload = {
            "text": text,
            "model_id": self.settings.elevenlabs_model_id,
        }

        async with httpx.AsyncClient(timeout=45.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise TTSClientError(
                        f"ElevenLabs HTTP {resp.status_code}: {err_body[:200]}",
                        status_code=resp.status_code,
                        raw_payload=err_body[:1000],
                        api_name="ElevenLabs TTS API",
                        endpoint=url,
                    )
                with output_path.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=32768):
                        fh.write(chunk)

    async def list_voices(self) -> list[dict[str, Any]]:
        """List available voices for the active TTS provider."""
        if self.provider == "edge":
            voices = await edge_tts.list_voices()
            return [
                {
                    "name": v.get("ShortName"),
                    "locale": v.get("Locale"),
                    "gender": v.get("Gender"),
                }
                for v in voices
            ]

        api_key = self.settings.elevenlabs_api_key.strip()
        if not api_key:
            raise TTSClientError("ELEVENLABS_API_KEY is not set in .env.")
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                f"{ELEVENLABS_BASE_URL}/voices",
                headers={"xi-api-key": api_key},
            )
            resp.raise_for_status()
            data = resp.json()
            return [
                {
                    "voice_id": v.get("voice_id"),
                    "name": v.get("name"),
                    "category": v.get("category"),
                }
                for v in data.get("voices", [])
            ]

    async def health_check(self, cleanup: bool = True) -> dict[str, Any]:
        """Generate a short test MP3 clip to verify TTS synthesis end-to-end."""
        start = time.perf_counter()
        mp3_path: Optional[Path] = None
        try:
            mp3_path = await self.synthesize(
                "YouTube Automation Agent voice check complete."
            )
            size_kb = mp3_path.stat().st_size / 1024.0
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return {
                "ok": True,
                "provider": self.provider,
                "voice": self.voice,
                "detail": (
                    f"{self.provider} ({self.voice}) generated {size_kb:.1f} KB MP3 "
                    f"in {elapsed_ms} ms"
                ),
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": self.provider,
                "voice": self.voice,
                "detail": str(exc),
            }
        finally:
            if cleanup and mp3_path is not None:
                mp3_path.unlink(missing_ok=True)

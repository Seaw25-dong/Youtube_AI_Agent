"""Async AI Image Generation client for Stage 3 scenes and Stage 4 thumbnails.

Model chain:
  - Primary scene model    : GEMINI_IMAGE_MODEL (gemini-3.1-flash-image)
  - Fallback 1 scene model : GEMINI_IMAGE_FALLBACK_MODEL (gemini-3.1-flash-lite-image)
  - Cover thumbnail model  : GEMINI_THUMBNAIL_MODEL (gemini-3-pro-image) -> scene models
  - Free-tier resilience   : If GEMINI_API_KEY is on Google AI Studio Free Tier where image
                             generation quota is 0 ("check your plan and billing details"),
                             caches the billing-quota notice briefly to skip redundant 429
                             retries and seamlessly falls back to key-free Pollinations Flux
                             AI (when ai_image_free_fallback=True) so 9:16 / 16:9 AI artwork
                             always renders cleanly.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional, Union

import aiohttp

from src.api_diagnostics import redact_secrets
from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
POLLINATIONS_IMAGE_BASE = "https://image.pollinations.ai/prompt"
MIN_VALID_IMAGE_BYTES = 10 * 1024  # 10 KB


class ImageClientError(RuntimeError):
    """Structured error raised when AI image generation fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        raw_payload: Optional[str] = None,
        api_name: str = "Gemini Image API",
        endpoint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.raw_payload = raw_payload
        self.api_name = api_name
        self.endpoint = endpoint


class ImageClient:
    """Async Gemini AI image generator with pacing, retry, and multi-tier fallback."""

    _pacing_lock = asyncio.Lock()
    _last_request_ts: float = 0.0
    _min_interval_sec: float = 1.0

    # Short-lived circuit breaker (600s) if Google reports Free-Tier billing limit = 0
    _gemini_billing_blocked_until: float = 0.0
    _gemini_billing_note: str = ""

    def __init__(self, *, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._api_key = self.settings.gemini_api_key.strip()

    def _require_api_key(self) -> str:
        if not self._api_key:
            raise ImageClientError(
                "GEMINI_API_KEY is not set in .env.",
                status_code=401,
                api_name="Gemini Image API",
            )
        return self._api_key

    @classmethod
    async def _respect_pacing(cls) -> None:
        """Enforce >= 1.0s spacing between consecutive scene image requests."""
        async with cls._pacing_lock:
            now = time.monotonic()
            elapsed = now - cls._last_request_ts
            if elapsed < cls._min_interval_sec:
                await asyncio.sleep(cls._min_interval_sec - elapsed)
            cls._last_request_ts = time.monotonic()

    @staticmethod
    def _aspect_ratio_for_format(format_type: str) -> str:
        return "9:16" if str(format_type).upper() == "SHORTS" else "16:9"

    @staticmethod
    def _dimensions_for_aspect(aspect_ratio: str) -> tuple[int, int]:
        return (768, 1344) if aspect_ratio == "9:16" else (1344, 768)

    @staticmethod
    def _compose_visual_prompt(prompt: str, style_bible: str, aspect_ratio: str) -> str:
        orientation_hint = (
            "vertical 9:16 portrait composition"
            if aspect_ratio == "9:16"
            else "widescreen 16:9 cinematic composition"
        )
        clean_prompt = prompt.strip()
        clean_style = style_bible.strip()
        return (
            f"{clean_prompt}. "
            f"Style: {clean_style}, {orientation_hint}. "
            "Pure visual scene only, no text, no words, no letters, no logos, no watermark."
        )

    async def _save_image_matching_extension(
        self,
        raw_bytes: bytes,
        mime_type: str,
        target_path: Path,
        *,
        trim_bottom_badge: bool = False,
        target_aspect: str = "9:16",
    ) -> None:
        """Save raw image bytes, converting/cropping via FFmpeg when needed."""
        ext = target_path.suffix.lower()
        is_png_bytes = (
            "png" in mime_type.lower() or raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        )
        is_jpg_bytes = (
            "jpeg" in mime_type.lower()
            or "jpg" in mime_type.lower()
            or raw_bytes[:2] == b"\xff\xd8"
        )

        target_path.parent.mkdir(parents=True, exist_ok=True)
        if not trim_bottom_badge and (
            (ext == ".png" and is_png_bytes)
            or (ext in (".jpg", ".jpeg") and is_jpg_bytes)
        ):
            target_path.write_bytes(raw_bytes)
            return

        src_ext = ".png" if is_png_bytes else (".jpg" if is_jpg_bytes else ".img")
        tmp_in = target_path.with_suffix(f".raw_tmp{src_ext}")
        tmp_in.write_bytes(raw_bytes)
        try:
            cmd = ["ffmpeg", "-y", "-i", str(tmp_in)]
            if trim_bottom_badge:
                out_w, out_h = (720, 1280) if target_aspect == "9:16" else (1280, 720)
                vf = (
                    f"crop=iw:ih*0.945:0:0,"
                    f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
                    f"crop={out_w}:{out_h},setsar=1"
                )
                cmd += ["-vf", vf]
            cmd += ["-frames:v", "1"]
            if ext in (".jpg", ".jpeg"):
                cmd += ["-q:v", "2"]
            cmd.append(str(target_path))

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=25.0)
            if proc.returncode != 0 or not target_path.is_file():
                err_txt = stderr_b.decode("utf-8", errors="replace")[:200]
                raise ImageClientError(
                    f"FFmpeg image format conversion failed: {err_txt}",
                    api_name="FFmpeg Image Converter",
                )
        finally:
            tmp_in.unlink(missing_ok=True)

    async def _call_gemini_model_once(
        self,
        *,
        model_name: str,
        full_prompt: str,
        aspect_ratio: str,
    ) -> tuple[bytes, str]:
        """Call Gemini v1beta generateContent with 1 retry on transient 429/5xx."""
        api_key = self._require_api_key()
        clean_model = model_name.replace("models/", "").strip()
        endpoint_public = f"{GEMINI_API_BASE}/{clean_model}:generateContent"
        url = f"{endpoint_public}?key={api_key}"

        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": aspect_ratio},
            },
        }

        last_err: Optional[ImageClientError] = None
        for attempt in range(2):
            await self._respect_pacing()
            try:
                timeout = aiohttp.ClientTimeout(total=55.0)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(url, json=payload) as resp:
                        body_text = await resp.text()
                        if resp.status >= 400:
                            redacted_body = redact_secrets(body_text, self.settings)
                            last_err = ImageClientError(
                                f"Gemini Image ({clean_model}) HTTP {resp.status}: {redacted_body[:240]}",
                                status_code=resp.status,
                                raw_payload=redacted_body[:1000],
                                api_name=f"Gemini Image ({clean_model})",
                                endpoint=endpoint_public,
                            )
                            is_billing_zero = (
                                resp.status == 429
                                and "plan and billing details" in body_text.lower()
                            )
                            if is_billing_zero:
                                ImageClient._gemini_billing_blocked_until = (
                                    time.monotonic() + 600.0
                                )
                                ImageClient._gemini_billing_note = (
                                    "Gemini Free-Tier image quota=0 (billing required)"
                                )
                                raise last_err

                            if resp.status in (429, 500, 502, 503, 504) and attempt == 0:
                                logger.warning(
                                    "Transient HTTP %s from %s; retrying in 2.0s...",
                                    resp.status,
                                    clean_model,
                                )
                                await asyncio.sleep(2.0)
                                continue
                            raise last_err

                        data = await resp.json(content_type=None)
            except ImageClientError:
                raise
            except Exception as exc:
                last_err = ImageClientError(
                    f"Gemini Image ({clean_model}) network/timeout error: "
                    f"{redact_secrets(str(exc), self.settings)}",
                    api_name=f"Gemini Image ({clean_model})",
                    endpoint=endpoint_public,
                )
                if attempt == 0:
                    await asyncio.sleep(2.0)
                    continue
                raise last_err from exc

            candidates = data.get("candidates") or []
            for cand in candidates:
                parts = (cand.get("content") or {}).get("parts") or []
                for part in parts:
                    inline = part.get("inlineData") or part.get("inline_data")
                    if isinstance(inline, dict) and inline.get("data"):
                        raw_b64 = inline["data"]
                        mime_type = str(
                            inline.get("mimeType")
                            or inline.get("mime_type")
                            or "image/png"
                        )
                        return base64.b64decode(raw_b64), mime_type

            redacted_dump = redact_secrets(str(data)[:600], self.settings)
            raise ImageClientError(
                f"Gemini Image ({clean_model}) returned HTTP 200 without inlineData image bytes.",
                status_code=200,
                raw_payload=redacted_dump,
                api_name=f"Gemini Image ({clean_model})",
                endpoint=endpoint_public,
            )

        assert last_err is not None
        raise last_err

    async def _call_free_flux_fallback(
        self,
        *,
        full_prompt: str,
        aspect_ratio: str,
    ) -> tuple[bytes, str]:
        """Free zero-key AI image fallback when Gemini key is on unbilled Free Tier."""
        width, height = self._dimensions_for_aspect(aspect_ratio)
        seed = int(hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()[:8], 16) % 999999
        encoded_prompt = urllib.parse.quote(full_prompt[:480], safe="")
        url = (
            f"{POLLINATIONS_IMAGE_BASE}/{encoded_prompt}"
            f"?width={width}&height={height}&seed={seed}&nologo=true"
        )

        last_err: Optional[ImageClientError] = None
        for attempt in range(2):
            await self._respect_pacing()
            try:
                timeout = aiohttp.ClientTimeout(total=45.0)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(url) as resp:
                        if resp.status >= 400:
                            body_txt = (await resp.text())[:240]
                            last_err = ImageClientError(
                                f"Flux AI Fallback HTTP {resp.status}: {body_txt}",
                                status_code=resp.status,
                                raw_payload=body_txt,
                                api_name="Flux AI Image Fallback",
                                endpoint=POLLINATIONS_IMAGE_BASE,
                            )
                            if resp.status in (429, 500, 502, 503, 504) and attempt == 0:
                                await asyncio.sleep(2.0)
                                continue
                            raise last_err
                        raw_bytes = await resp.read()
                        mime = resp.headers.get("Content-Type", "image/jpeg")
                        return raw_bytes, mime
            except ImageClientError:
                raise
            except Exception as exc:
                last_err = ImageClientError(
                    f"Flux AI Fallback network error: {exc}",
                    api_name="Flux AI Image Fallback",
                    endpoint=POLLINATIONS_IMAGE_BASE,
                )
                if attempt == 0:
                    await asyncio.sleep(2.0)
                    continue
                raise last_err from exc

        assert last_err is not None
        raise last_err

    async def _generate_with_model_chain(
        self,
        *,
        models: list[str],
        prompt: str,
        style_bible: str,
        output_path: Union[str, Path],
        format_type: str = "SHORTS",
    ) -> dict[str, Any]:
        aspect_ratio = self._aspect_ratio_for_format(format_type)
        full_prompt = self._compose_visual_prompt(prompt, style_bible, aspect_ratio)
        target = Path(output_path)

        unique_models: list[str] = []
        for m in models:
            clean_m = m.strip()
            if clean_m and clean_m not in unique_models:
                unique_models.append(clean_m)

        last_exc: Optional[Exception] = None

        # Try Gemini image models unless Free-Tier 0-quota circuit breaker is active
        if self._api_key and time.monotonic() >= ImageClient._gemini_billing_blocked_until:
            for idx, model_name in enumerate(unique_models):
                try:
                    t0 = time.perf_counter()
                    raw_bytes, mime_type = await self._call_gemini_model_once(
                        model_name=model_name,
                        full_prompt=full_prompt,
                        aspect_ratio=aspect_ratio,
                    )
                    await self._save_image_matching_extension(
                        raw_bytes, mime_type, target
                    )
                    if (
                        not target.is_file()
                        or target.stat().st_size <= MIN_VALID_IMAGE_BYTES
                    ):
                        sz = target.stat().st_size if target.is_file() else 0
                        target.unlink(missing_ok=True)
                        raise ImageClientError(
                            f"Image from {model_name} too small ({sz} bytes <= 10 KB)."
                        )

                    return {
                        "ok": True,
                        "path": str(target),
                        "model_used": model_name,
                        "is_fallback_model": idx > 0,
                        "aspect_ratio": aspect_ratio,
                        "size_bytes": target.stat().st_size,
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                    }
                except Exception as exc:
                    last_exc = exc
                    if time.monotonic() < ImageClient._gemini_billing_blocked_until:
                        logger.warning(
                            "Gemini Image models returned Free-Tier 0-quota (billing required); "
                            "cascading to free Flux AI image engine."
                        )
                        break
                    if idx < len(unique_models) - 1:
                        logger.warning(
                            "Image model '%s' failed (%s) -> falling back to '%s'",
                            model_name,
                            exc,
                            unique_models[idx + 1],
                        )

        # Free AI Image Fallback (ensures real 9:16 / 16:9 AI visuals even on unbilled Gemini keys)
        if self.settings.ai_image_free_fallback:
            try:
                t0 = time.perf_counter()
                raw_bytes, mime_type = await self._call_free_flux_fallback(
                    full_prompt=full_prompt,
                    aspect_ratio=aspect_ratio,
                )
                await self._save_image_matching_extension(
                    raw_bytes,
                    mime_type,
                    target,
                    trim_bottom_badge=True,
                    target_aspect=aspect_ratio,
                )
                if (
                    not target.is_file()
                    or target.stat().st_size <= MIN_VALID_IMAGE_BYTES
                ):
                    sz = target.stat().st_size if target.is_file() else 0
                    target.unlink(missing_ok=True)
                    raise ImageClientError(
                        f"Fallback AI image too small ({sz} bytes <= 10 KB)."
                    )

                return {
                    "ok": True,
                    "path": str(target),
                    "model_used": "flux-ai-free",
                    "is_fallback_model": True,
                    "aspect_ratio": aspect_ratio,
                    "size_bytes": target.stat().st_size,
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                }
            except Exception as exc:
                last_exc = exc

        if last_exc is not None:
            raise last_exc
        raise ImageClientError("No AI image generation model succeeded.")

    async def generate_scene_image(
        self,
        prompt: str,
        style_bible: str,
        output_path: Union[str, Path],
        format_type: str = "SHORTS",
    ) -> dict[str, Any]:
        """Generate a 9:16 or 16:9 scene illustration with primary -> lite -> free AI fallback."""
        return await self._generate_with_model_chain(
            models=[
                self.settings.gemini_image_model,
                self.settings.gemini_image_fallback_model,
            ],
            prompt=prompt,
            style_bible=style_bible,
            output_path=output_path,
            format_type=format_type,
        )

    async def generate_thumbnail(
        self,
        prompt: str,
        style_bible: str,
        output_path: Union[str, Path],
        format_type: str = "SHORTS",
    ) -> dict[str, Any]:
        """Generate high-contrast cover thumbnail using gemini-3-pro-image -> flash -> free AI."""
        return await self._generate_with_model_chain(
            models=[
                self.settings.gemini_thumbnail_model,
                self.settings.gemini_image_model,
                self.settings.gemini_image_fallback_model,
            ],
            prompt=prompt,
            style_bible=style_bible,
            output_path=output_path,
            format_type=format_type,
        )

    async def health_check(self) -> dict[str, Any]:
        """Verify GET /v1beta/models/{GEMINI_IMAGE_MODEL} metadata endpoint returns HTTP 200."""
        start = time.perf_counter()
        try:
            api_key = self._require_api_key()
            clean_model = self.settings.gemini_image_model.replace("models/", "").strip()
            url = f"{GEMINI_API_BASE}/{clean_model}?key={api_key}"
            timeout = aiohttp.ClientTimeout(total=10.0)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url) as resp:
                    body = await resp.text()
                    elapsed_ms = int((time.perf_counter() - start) * 1000)
                    if resp.status == 200:
                        fb_note = (
                            " + Flux AI free fallback active"
                            if self.settings.ai_image_free_fallback
                            else ""
                        )
                        return {
                            "ok": True,
                            "code": 200,
                            "model": clean_model,
                            "latency_ms": elapsed_ms,
                            "detail": (
                                f"Model '{clean_model}' endpoint OK ({elapsed_ms} ms)"
                                f"{fb_note}"
                            ),
                        }
                    return {
                        "ok": False,
                        "code": resp.status,
                        "model": clean_model,
                        "latency_ms": elapsed_ms,
                        "detail": f"HTTP {resp.status}: {redact_secrets(body[:160], self.settings)}",
                    }
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return {
                "ok": False,
                "code": 0,
                "model": self.settings.gemini_image_model,
                "latency_ms": elapsed_ms,
                "detail": redact_secrets(str(exc), self.settings),
            }

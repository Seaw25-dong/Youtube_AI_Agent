"""Multi-Provider Anti-429 / Anti-402 Async AI Image Generation Client (Mobile-Lite v1.2).

Evaluates enabled providers according to `IMAGE_PROVIDER_ORDER`
(default: `cloudflare,fal,pollinations,stock`):
  1. Cloudflare Workers AI (`cloudflare`) — FLUX.1 [schnell], 1.5s pacing, raw binary or base64 JSON.
  2. fal.ai (`fal`) — `fal-ai/flux/schnell`, `portrait_16_9` (SHORTS) or `landscape_16_9` (LONG_FORM).
  3. Pollinations (`pollinations` / `flux-ai-free`) — global `POLLINATIONS_DELAY_SEC` (16.5s) spacing,
     catches HTTP 402 (`FREE_LIMIT`) and HTTP 429 with live Discord wait callback and 18s -> 28s -> 40s retry.
  4. Gemini Image (`gemini`) — ONLY attempted when `GEMINI_IMAGE_ENABLED=true`.

Every saved image is strictly validated (`size > 10 KB` AND opens/decodes cleanly via Pillow).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
import shutil
import time
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional, Union

import aiohttp
from PIL import Image, ImageFilter, ImageStat

from src.api_diagnostics import redact_secrets
from src.config import Settings, get_settings
from src.integrations.retry_utils import WaitCallback, async_retry

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
CLOUDFLARE_AI_BASE = "https://api.cloudflare.com/client/v4/accounts"
FAL_FLUX_SCHNELL_URL = "https://fal.run/fal-ai/flux/schnell"
POLLINATIONS_IMAGE_BASE = "https://image.pollinations.ai/prompt"

MIN_VALID_IMAGE_BYTES = 10 * 1024  # 10 KB

SCENE_1_SUNRISE_PREFIX = (
    "majestic wide cinematic landscape at golden sunrise over tranquil mountains and warm light rays, "
)

FLUX_CLARITY_SUFFIX = (
    ", sharp focus edge to edge, deep depth of field f/8, "
    "crisp high-detail wide cinematic photography, natural balanced lighting, "
    "rich textures, no text, no watermark"
)

NEGATIVE_VISUAL_PROMPT = (
    "blurry, out of focus, heavy bokeh, deformed hands, extra fingers, "
    "close-up hands, horror, creepy, ghost, figure in white dress, "
    "dark hair covering face, modern asphalt road, yellow traffic lines, low resolution, text, watermark"
)

SACRED_BLUR_RETRY_PROMPTS: tuple[str, ...] = (
    "cinematic wide shot of Jesus Christ in radiant white robes standing on a sunlit green hillside at golden dawn, warm divine light rays, sharp focus edge to edge, f/8 classical realism",
    "majestic weathered wooden cross standing tall on a sunlit Calvary hill at golden sunrise with dramatic clouds and sunbeams, crisp sharp focus f/8 cinematic photography",
    "open leather-bound Holy Bible resting on an ancient carved wooden table bathed in golden morning sunbeams inside a stone chapel, crisp sharp focus f/8 classical realism",
    "wide panoramic sunlit Sea of Galilee with an ancient wooden fishing boat near olive-lined rocky shores at golden dawn, crystal clear sharp focus f/8 cinematic photography",
)

# Backwards-compatible alias pointing to the primary sacred blur-retry prompt
SHARP_LANDSCAPE_RETRY_PROMPT = SACRED_BLUR_RETRY_PROMPTS[0]

_BLUR_REPLACEMENT = "wide-angle cinematic shot, crisp sharp focus"
_SAFE_SANCTUARY_REPLACEMENT = "serene sunlit nature sanctuary, wide cinematic view"
_ANCIENT_PATH_REPLACEMENT = "ancient dusty stone biblical path"

# Ordered longest-first so compound blur/macro/bokeh phrases are replaced cleanly in one pass
_BLUR_BAN_REGEXES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\b(?:extreme|tight|intimate)\s+close[\s-]*ups?(?:\s+(?:shots?|views?|frames?))?\b",
        r"\bmacro\s+(?:close[\s-]*ups?|shots?|photography|lens|views?|focus|details?)\b",
        r"\bmacro\b",
        r"\b(?:shallow|narrow)\s+depth\s+of\s+field\b",
        r"\b(?:heavy|soft|creamy|dreamy|blurred|blurry|background)?\s*bokeh(?:\s+(?:background|lights?|effects?|blur))?\b",
        r"\b(?:heavily\s+)?(?:blurred|blurry|out[\s-]*of[\s-]*focus)\s+(?:background|foreground|edges|frame|shot|view)\b",
        r"\bout[\s-]*of[\s-]*focus\b",
        r"\bsoft[\s-]*focus\b",
        r"\b(?:heavily\s+)?blurr(?:ed|y|ing)\b",
        r"\bdreamy\s+haze\b",
    )
)

# Ordered longest-first: ONLY strips explicit horror, creepy dark-room tropes, and close-up hands/fingers.
# NEVER strips sacred Christian motifs (Jesus, Christ, Savior, Shepherd, white robe, Cross, Calvary, Bible, Galilee, cathedral).
_ANATOMY_HORROR_BAN_REGEXES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\b(?:extreme\s+)?close[\s-]*ups?\s+of\s+(?:a\s+|an\s+|the\s+|human\s+|two\s+|weathered\s+|aged\s+|praying\s+|trembling\s+|open\s+)?(?:hands?|fingers?|palms?|wrists?|faces?)(?:\s+(?:holding|grasping|reaching|touching|cupping|clutching)\s+[a-zA-Z0-9\s\-]{1,36}?(?=\s+(?:with|in|at|under|and|against)\b|[,.]|$))?",
        r"\b(?:a\s+|the\s+)?(?:shadowy|hooded|ghostly|eerie|creepy|mysterious|pale|lone)?\s*(?:woman|girl|figure|person|silhouette|ghost)\s+in\s+(?:a\s+)?white\s+dress(?:\s+with\s+long\s+dark\s+hair(?:\s+covering\s+(?:her\s+|their\s+|the\s+)?face)?)?\b",
        r"\b(?:with\s+)?long\s+dark\s+hair(?:\s+covering\s+(?:her\s+|their\s+|the\s+)?face)\b",
        r"\b(?:long\s+)?dark\s+hair\s+covering\s+(?:her\s+|their\s+|the\s+)?face\b",
        r"\bhair\s+covering\s+(?:her\s+|their\s+|the\s+)?face\b",
        r"\bwhite\s+dress\b",
        r"\b(?:standing\s+|sitting\s+)?in\s+(?:a\s+|the\s+)?dark\s+rooms?\b",
        r"\bdark\s+rooms?\b",
        r"\bfloating\s+doors?(?:\s+in\s+pitch\s+darkness)?\b",
        r"\bpitch\s+darkness\b",
        r"\b(?:shadowy|ghostly|eerie|creepy)\s+(?:figures?|silhouettes?|shapes?|presences?)\b",
        r"\b(?:human\s+hands?|close[\s-]*up\s+hands?|deformed\s+hands?|extra\s+fingers?)\b",
        r"\b(?:hands?|fingers?|palms?|wrists?)\s+(?:holding|grasping|clutching|cupping)\s+(?:a\s+|an\s+|the\s+)?[a-zA-Z\-]+\b",
        r"\b(?:fingers?|palms?|wrists?)\b",
        r"\bclose[\s-]*ups?(?:\s+of\s+(?:hands?|faces?)|\s+(?:hands?|faces?|shots?))?\b",
        r"\b(?:creepy|eerie|haunting|ghostly|ghosts?|horror|nightmarish|nightmares?)\b",
    )
)

# Replace modern road/classroom anachronisms with historically authentic Biblical paths
_MODERN_ANACHRONISM_REGEXES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\b(?:modern\s+)?(?:paved\s+)?asphalt\s+(?:roads?|highways?|streets?)(?:\s+with\s+(?:painted\s+)?yellow\s+(?:traffic\s+)?lines?)?\b",
        r"\bpaved\s+(?:roads?|highways?|streets?)(?:\s+with\s+(?:painted\s+)?yellow\s+(?:traffic\s+)?lines?)?\b",
        r"\bpainted\s+yellow\s+(?:traffic\s+|road\s+)?lines?\b",
        r"\byellow\s+traffic\s+lines?\b",
        r"\bmodern\s+(?:highways?|freeways?|streetlights?|classrooms?)\b",
        r"\basphalt\b",
    )
)

# Whitelist detector for sacred Christ-centered / Biblical prompts
_SACRED_PROMPT_WHITELIST_RE = re.compile(
    r"\b(?:"
    r"jesus|christ|savior|saviour|messiah|good\s+shepherd|shepherd|"
    r"cross|calvary|crucifix|bible|scriptures?|apostles?|disciples?|"
    r"galilee|jerusalem|judea|damascus|cathedral|chapel|altar|robes?"
    r")\b",
    re.IGNORECASE,
)

# Genuine horror / dark-room triggers ONLY (never triggers on `Jesus`, `man`, `robe`, `figure`, `cathedral`, etc.)
_SCENE_1_GENUINE_HORROR_RE = re.compile(
    r"\b(?:"
    r"horror|creepy|eerie|haunting|nightmares?|nightmarish|ghost(?:ly|s)?|"
    r"dark\s+rooms?|pitch\s+darkness|floating\s+doors?|"
    r"white\s+dress|long\s+dark\s+hair|hair\s+covering(?:\s+(?:her|their|the))?\s+face|"
    r"shadowy\s+figures?"
    r")\b",
    re.IGNORECASE,
)


def _strip_banned_visual_clauses(raw_text: str) -> str:
    """Replace horror/close-up-hand triggers, blur/bokeh terms, and modern-road anachronisms."""
    text = str(raw_text or "").strip()
    if not text:
        return ""

    for rx in _MODERN_ANACHRONISM_REGEXES:
        text = rx.sub(f" {_ANCIENT_PATH_REPLACEMENT} ", text)

    for rx in _ANATOMY_HORROR_BAN_REGEXES:
        text = rx.sub(f" {_SAFE_SANCTUARY_REPLACEMENT} ", text)

    for rx in _BLUR_BAN_REGEXES:
        text = rx.sub(f" {_BLUR_REPLACEMENT} ", text)

    # Collapse repeated replacement phrases & tidy stray prepositions/punctuation
    for phrase in (_SAFE_SANCTUARY_REPLACEMENT, _BLUR_REPLACEMENT, _ANCIENT_PATH_REPLACEMENT):
        dup_rx = re.compile(
            rf"(?:{re.escape(phrase)})(?:\s*(?:,|and|with|in|of|\.)?\s*{re.escape(phrase)})+",
            re.IGNORECASE,
        )
        text = dup_rx.sub(f"{phrase}, ", text)

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([,.])\s*", r"\1 ", text)
    text = re.sub(r"(?:[,.]\s*){2,}", ", ", text)
    return text.strip(" ,.")


def sanitize_image_prompt(prompt: str, is_first_scene: bool = False) -> str:
    """Deterministically sanitize AI image prompts while preserving sacred Christian & Biblical imagery.

    - Preserves `Jesus`, `Jesus Christ`, `Savior`, `Shepherd`, `white robes`, `Cross`, `Calvary`,
      `Bible`, `Scripture`, `apostle`, `Galilee`, `cathedral`, `chapel`, `sunrise` 100% intact.
    - Strips explicit horror/creepy tropes, close-up hands/fingers, heavy bokeh/blur, and modern asphalt roads.
    - Only applies Scene 1 (`is_first_scene=True`) sunrise override if genuine horror/dark-room triggers appear
      (never overrides benign sacred prompts depicting Jesus Christ or Biblical scenes).
    - Appends `FLUX_CLARITY_SUFFIX` once without duplication.
    """
    raw = str(prompt or "").strip()
    has_sacred_subject = bool(_SACRED_PROMPT_WHITELIST_RE.search(raw))
    has_genuine_horror = bool(_SCENE_1_GENUINE_HORROR_RE.search(raw))
    scene1_needs_sunrise = is_first_scene and (
        not raw or (has_genuine_horror and not has_sacred_subject)
    )

    cleaned = _strip_banned_visual_clauses(raw)

    if scene1_needs_sunrise:
        # Scrub any lingering dark-horror subject words from a non-sacred horror Scene 1 prompt
        cleaned = re.sub(
            r"\b(?:woman|girl|long\s+dark\s+hair|dark\s+room|darkness|nightmares?)\b",
            "sunlit horizon",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\b(?:sunlit horizon)(?:\s*(?:,|with|in|and)?\s*sunlit horizon)+\b",
            "sunlit horizon",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = _strip_banned_visual_clauses(cleaned)

    if not cleaned:
        cleaned = _SAFE_SANCTUARY_REPLACEMENT

    if scene1_needs_sunrise and not cleaned.lower().startswith(
        "majestic wide cinematic landscape at golden sunrise"
    ):
        cleaned = f"{SCENE_1_SUNRISE_PREFIX}{cleaned}"

    # Remove older trailing "no text, no watermark" boilerplate before appending canonical FLUX_CLARITY_SUFFIX
    cleaned = re.sub(
        r"[,.]?\s*(?:pure visual scene only,\s*)?(?:no text(?:,\s*no words)?(?:,\s*no letters)?(?:,\s*no logos)?(?:,\s*no watermark)?)\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" ,.")

    if "sharp focus edge to edge" not in cleaned.lower():
        cleaned = f"{cleaned}{FLUX_CLARITY_SUFFIX}"
    elif "no watermark" not in cleaned.lower():
        cleaned = f"{cleaned}, no text, no watermark"

    return re.sub(r"\s+", " ", cleaned).strip()


def score_pil_image_sharpness(img: Image.Image) -> float:
    """Compute lightweight Pillow edge-sharpness score (`FIND_EDGES` stddev on `320x180` grayscale).

    Crops 2px outer border so `FIND_EDGES` boundary frame artifact never inflates blurry images.
    """
    gray = img.convert("L").resize((320, 180), Image.Resampling.BILINEAR)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    inner = edges.crop((2, 2, 318, 178))
    return round(float(ImageStat.Stat(inner).stddev[0]), 2)


def compute_image_sharpness(image_path: Union[str, Path]) -> float:
    """Measure edge sharpness score of a saved image file using Pillow only (zero OpenCV)."""
    with Image.open(image_path) as img:
        return score_pil_image_sharpness(img)

AI_PROVIDER_LABELS: dict[str, str] = {
    "cloudflare": "Cloudflare FLUX",
    "fal": "fal.ai FLUX",
    "pollinations": "Pollinations FLUX",
    "gemini": "Gemini Image",
}

_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36"
)


class ImageClientError(RuntimeError):
    """Structured error raised when AI image generation fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        raw_payload: Optional[str] = None,
        headers: Optional[Mapping[str, Any]] = None,
        api_name: str = "AI Image API",
        endpoint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.raw_payload = raw_payload
        self.headers = headers
        self.api_name = api_name
        self.endpoint = endpoint


def validate_saved_image_file(target_path: Path) -> tuple[int, int, str, int]:
    """Validate `size > 10 KB` and full Pillow decode integrity.

    Returns `(width, height, format_name, size_bytes)` or raises `ImageClientError`.
    """
    if not target_path.is_file():
        raise ImageClientError(f"Saved image file does not exist: {target_path.name}")

    size_bytes = target_path.stat().st_size
    if size_bytes <= MIN_VALID_IMAGE_BYTES:
        target_path.unlink(missing_ok=True)
        raise ImageClientError(
            f"Generated image too small ({size_bytes} bytes <= 10 KB minimum)."
        )

    try:
        with Image.open(target_path) as img_verify:
            img_verify.verify()
        with Image.open(target_path) as img_load:
            img_load.load()
            width, height = img_load.size
            fmt = str(img_load.format or "UNKNOWN")
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        raise ImageClientError(
            f"Generated image failed Pillow integrity verification: {exc}"
        ) from exc

    if width < 64 or height < 64:
        target_path.unlink(missing_ok=True)
        raise ImageClientError(
            f"Generated image dimensions invalid ({width}x{height})."
        )

    return width, height, fmt, size_bytes


class ImageClient:
    """Async multi-provider AI image generator with anti-429/402 pacing, retry & Pillow validation."""

    # Per-provider global pacing locks across the single Termux process
    _cf_lock = asyncio.Lock()
    _cf_last_ts: float = 0.0
    _cf_delay_sec: float = 1.5

    _fal_lock = asyncio.Lock()
    _fal_last_ts: float = 0.0
    _fal_delay_sec: float = 1.0

    _pollinations_lock = asyncio.Lock()
    _pollinations_last_ts: float = 0.0

    _gemini_lock = asyncio.Lock()
    _gemini_last_ts: float = 0.0
    _gemini_delay_sec: float = 1.2

    # Short-lived circuit breaker (600s) if Google reports Free-Tier billing limit = 0
    _gemini_billing_blocked_until: float = 0.0
    _gemini_billing_note: str = ""
    _blur_retry_cursor: int = 0

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        on_wait: Optional[WaitCallback] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.on_wait = on_wait
        self._gemini_api_key = self.settings.gemini_api_key.strip()
        self._cf_account_id = self.settings.cloudflare_account_id.strip()
        self._cf_api_token = self.settings.cloudflare_api_token.strip()
        self._cf_model = (
            self.settings.cloudflare_image_model.strip()
            or "@cf/black-forest-labs/flux-1-schnell"
        )
        self._fal_key = self.settings.fal_key.strip()

    def is_provider_enabled(self, provider: str) -> bool:
        """Check whether an AI image provider has valid credentials/flags configured."""
        name = provider.strip().lower()
        if name == "cloudflare":
            return bool(self._cf_account_id and self._cf_api_token)
        if name == "fal":
            return bool(self._fal_key)
        if name == "pollinations":
            return True
        if name == "gemini":
            return bool(
                self.settings.gemini_image_enabled
                and self._gemini_api_key
                and time.monotonic() >= ImageClient._gemini_billing_blocked_until
            )
        return False

    def get_enabled_ai_providers(self) -> list[str]:
        """Return ordered list of enabled AI image providers (excluding `stock`)."""
        providers: list[str] = []
        for token in self.settings.parsed_image_provider_order:
            if token in AI_PROVIDER_LABELS and self.is_provider_enabled(token):
                if token not in providers:
                    providers.append(token)
        if not providers and self.settings.ai_image_free_fallback:
            providers.append("pollinations")
        return providers

    @classmethod
    async def _respect_cf_pacing(cls) -> None:
        async with cls._cf_lock:
            now = time.monotonic()
            if cls._cf_last_ts > 0.0:
                elapsed = now - cls._cf_last_ts
                if elapsed < cls._cf_delay_sec:
                    await asyncio.sleep(cls._cf_delay_sec - elapsed)
            cls._cf_last_ts = time.monotonic()

    @classmethod
    async def _respect_fal_pacing(cls) -> None:
        async with cls._fal_lock:
            now = time.monotonic()
            if cls._fal_last_ts > 0.0:
                elapsed = now - cls._fal_last_ts
                if elapsed < cls._fal_delay_sec:
                    await asyncio.sleep(cls._fal_delay_sec - elapsed)
            cls._fal_last_ts = time.monotonic()

    @classmethod
    async def _respect_pollinations_pacing(cls, delay_sec: float) -> None:
        """Enforce global `POLLINATIONS_DELAY_SEC` (16.5s) spacing between anonymous requests."""
        effective_delay = max(0.0, float(delay_sec))
        async with cls._pollinations_lock:
            now = time.monotonic()
            if cls._pollinations_last_ts > 0.0 and effective_delay > 0.0:
                elapsed = now - cls._pollinations_last_ts
                if elapsed < effective_delay:
                    wait_rem = effective_delay - elapsed
                    logger.debug(
                        "Pollinations global pacing: waiting %.1fs to stay clear of 402 FREE_LIMIT",
                        wait_rem,
                    )
                    await asyncio.sleep(wait_rem)
            cls._pollinations_last_ts = time.monotonic()

    @classmethod
    def _mark_pollinations_completed(cls) -> None:
        cls._pollinations_last_ts = max(cls._pollinations_last_ts, time.monotonic())

    @classmethod
    async def _respect_gemini_pacing(cls) -> None:
        async with cls._gemini_lock:
            now = time.monotonic()
            if cls._gemini_last_ts > 0.0:
                elapsed = now - cls._gemini_last_ts
                if elapsed < cls._gemini_delay_sec:
                    await asyncio.sleep(cls._gemini_delay_sec - elapsed)
            cls._gemini_last_ts = time.monotonic()

    @staticmethod
    def _aspect_ratio_for_format(format_type: str) -> str:
        return "9:16" if str(format_type).upper() == "SHORTS" else "16:9"

    @staticmethod
    def _dimensions_for_aspect(aspect_ratio: str) -> tuple[int, int]:
        """Primary HD AI image request dimensions (Pollinations 1344x768 / 768x1344)."""
        return (768, 1344) if aspect_ratio == "9:16" else (1344, 768)

    @staticmethod
    def _fallback_dimensions_for_aspect(aspect_ratio: str) -> tuple[int, int]:
        """Fallback 720p dimensions if Pollinations rejects or times out on 1344px."""
        return (720, 1280) if aspect_ratio == "9:16" else (1280, 720)

    @staticmethod
    def _cloudflare_dimensions_for_aspect(aspect_ratio: str) -> tuple[int, int]:
        """Aspect-matched dimensions supported by Cloudflare Workers AI `flux-1-schnell`."""
        return (576, 1024) if aspect_ratio == "9:16" else (1024, 576)

    @staticmethod
    def _compose_visual_prompt(
        prompt: str,
        style_bible: str,
        aspect_ratio: str,
        *,
        is_first_scene: bool = False,
    ) -> str:
        orientation_hint = (
            "vertical 9:16 portrait composition"
            if aspect_ratio == "9:16"
            else "widescreen 16:9 cinematic landscape composition"
        )
        clean_style = _strip_banned_visual_clauses(style_bible)
        style_clause = (
            f"{clean_style}, {orientation_hint}"
            if clean_style
            else orientation_hint
        )
        combined = f"{prompt.strip()}, {style_clause}" if prompt.strip() else style_clause
        return sanitize_image_prompt(combined, is_first_scene=is_first_scene)

    async def _save_image_matching_extension(
        self,
        raw_bytes: bytes,
        mime_type: str,
        target_path: Path,
        *,
        trim_bottom_badge: bool = False,
        enforce_aspect_crop: bool = False,
        target_aspect: str = "9:16",
    ) -> None:
        """Save raw image bytes, converting/cropping via FFmpeg or Pillow cleanly."""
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
        if (
            not trim_bottom_badge
            and not enforce_aspect_crop
            and (
                (ext == ".png" and is_png_bytes)
                or (ext in (".jpg", ".jpeg") and is_jpg_bytes)
            )
        ):
            target_path.write_bytes(raw_bytes)
            return

        src_ext = ".png" if is_png_bytes else (".jpg" if is_jpg_bytes else ".img")
        tmp_in = target_path.with_suffix(f".raw_tmp{src_ext}")
        tmp_in.write_bytes(raw_bytes)
        try:
            cmd = ["ffmpeg", "-y", "-i", str(tmp_in)]
            out_w, out_h = (
                (self.settings.shorts_width, self.settings.shorts_height)
                if target_aspect == "9:16"
                else (self.settings.long_form_width, self.settings.long_form_height)
            )
            if trim_bottom_badge and enforce_aspect_crop:
                vf = (
                    f"crop=iw:trunc(ih*0.945/2)*2:0:0,"
                    f"scale={out_w}:{out_h}:flags=lanczos:force_original_aspect_ratio=increase,"
                    f"crop={out_w}:{out_h},setsar=1"
                )
                cmd += ["-vf", vf]
            elif trim_bottom_badge:
                # Preserve native HD pixels (e.g. 1344x768 / 768x1344) — only trim bottom 5.5% badge
                vf = "crop=iw:trunc(ih*0.945/2)*2:0:0,setsar=1"
                cmd += ["-vf", vf]
            elif enforce_aspect_crop:
                vf = (
                    f"scale={out_w}:{out_h}:flags=lanczos:force_original_aspect_ratio=increase,"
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
            _, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=30.0)
            if proc.returncode != 0 or not target_path.is_file():
                err_txt = stderr_b.decode("utf-8", errors="replace")[:220]
                raise ImageClientError(
                    f"FFmpeg image format conversion failed: {err_txt}",
                    api_name="FFmpeg Image Converter",
                )
        finally:
            tmp_in.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Provider 1: Cloudflare Workers AI (`cloudflare`)
    # ------------------------------------------------------------------
    async def _call_cloudflare(
        self,
        *,
        full_prompt: str,
        aspect_ratio: str = "16:9",
        on_wait: Optional[WaitCallback],
        retry_counter: list[int],
    ) -> tuple[bytes, str, str]:
        if not self.is_provider_enabled("cloudflare"):
            raise ImageClientError(
                "Cloudflare Workers AI credentials (CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN) not configured.",
                status_code=401,
                api_name="Cloudflare Workers AI",
            )

        url = f"{CLOUDFLARE_AI_BASE}/{self._cf_account_id}/ai/run/{self._cf_model}"
        endpoint_public = f"{CLOUDFLARE_AI_BASE}/***/ai/run/{self._cf_model}"
        headers = {
            "Authorization": f"Bearer {self._cf_api_token}",
            "Content-Type": "application/json",
            "User-Agent": _BROWSER_USER_AGENT,
        }
        cf_w, cf_h = self._cloudflare_dimensions_for_aspect(aspect_ratio)
        default_payload: dict[str, Any] = {
            "prompt": full_prompt[:1800],
            "num_steps": 4,
        }
        sized_payload: dict[str, Any] = {
            **default_payload,
            "width": cf_w,
            "height": cf_h,
        }
        # Pass explicit negative_prompt on non-FLUX Cloudflare models (e.g. SDXL / DreamShaper)
        if "flux" not in self._cf_model.lower():
            sized_payload["negative_prompt"] = NEGATIVE_VISUAL_PROMPT
        use_default_payload = False

        async def _once() -> tuple[bytes, str, str]:
            nonlocal use_default_payload
            await self._respect_cf_pacing()
            timeout = aiohttp.ClientTimeout(total=55.0)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                active_payload = default_payload if use_default_payload else sized_payload
                async with session.post(url, headers=headers, json=active_payload) as resp:
                    resp_headers = dict(resp.headers)
                    content_type = resp.headers.get("Content-Type", "").lower()
                    raw_body = await resp.read()
                    ImageClient._cf_last_ts = time.monotonic()

                    # Graceful fallback if a Cloudflare model rejects explicit width/height dimensions
                    if resp.status in (400, 422) and not use_default_payload:
                        logger.warning(
                            "Cloudflare model '%s' rejected explicit %dx%d dimensions (HTTP %d); "
                            "falling back to default payload.",
                            self._cf_model,
                            cf_w,
                            cf_h,
                            resp.status,
                        )
                        use_default_payload = True
                        await self._respect_cf_pacing()
                        async with session.post(
                            url, headers=headers, json=default_payload
                        ) as fb_resp:
                            resp_headers = dict(fb_resp.headers)
                            content_type = fb_resp.headers.get("Content-Type", "").lower()
                            raw_body = await fb_resp.read()
                            resp_status = fb_resp.status
                            ImageClient._cf_last_ts = time.monotonic()
                    else:
                        resp_status = resp.status

                    if resp_status >= 400:
                        body_txt = redact_secrets(
                            raw_body.decode("utf-8", errors="replace")[:500],
                            self.settings,
                        )
                        raise ImageClientError(
                            f"Cloudflare Workers AI HTTP {resp_status}: {body_txt[:220]}",
                            status_code=resp_status,
                            raw_payload=body_txt,
                            headers=resp_headers,
                            api_name=f"Cloudflare Workers AI ({self._cf_model})",
                            endpoint=endpoint_public,
                        )

                    # Case A: Raw binary PNG / JPEG response
                    is_binary_magic = (
                        raw_body[:8] == b"\x89PNG\r\n\x1a\n"
                        or raw_body[:2] == b"\xff\xd8"
                        or raw_body[:4] == b"RIFF"
                    )
                    if is_binary_magic or (
                        "image/" in content_type and not raw_body.lstrip().startswith(b"{")
                    ):
                        mime = content_type.split(";")[0].strip() or "image/png"
                        return raw_body, mime, self._cf_model

                    # Case B: JSON {"result": {"image": "<base64>"}}
                    try:
                        decoded_json = json.loads(raw_body.decode("utf-8", errors="replace"))
                    except Exception as exc:
                        raise ImageClientError(
                            f"Cloudflare Workers AI returned unrecognized payload ({len(raw_body)} bytes, content-type={content_type}).",
                            status_code=502,
                            api_name=f"Cloudflare Workers AI ({self._cf_model})",
                            endpoint=endpoint_public,
                        ) from exc

                    result_obj = decoded_json.get("result")
                    b64_img = ""
                    if isinstance(result_obj, dict):
                        b64_img = str(result_obj.get("image") or "")
                    elif isinstance(decoded_json.get("image"), str):
                        b64_img = str(decoded_json["image"])

                    if not b64_img:
                        redacted_dump = redact_secrets(
                            json.dumps(decoded_json, ensure_ascii=False)[:400],
                            self.settings,
                        )
                        raise ImageClientError(
                            f"Cloudflare Workers AI JSON response missing base64 image: {redacted_dump}",
                            status_code=502,
                            raw_payload=redacted_dump,
                            api_name=f"Cloudflare Workers AI ({self._cf_model})",
                            endpoint=endpoint_public,
                        )

                    if "," in b64_img and b64_img.startswith("data:"):
                        b64_img = b64_img.split(",", 1)[1]
                    img_bytes = base64.b64decode(b64_img)
                    mime = "image/png" if img_bytes[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
                    return img_bytes, mime, self._cf_model

        def _on_retry(_attempt: int, status_code: Optional[int], _reason: str) -> None:
            if status_code in (429, 402):
                retry_counter[0] += 1

        return await async_retry(
            _once,
            max_retries=3,
            base_delay=4.0,
            max_wait=30.0,
            on_wait=on_wait,
            on_retry_count=_on_retry,
            operation_name="Cloudflare Workers AI",
        )

    # ------------------------------------------------------------------
    # Provider 2: fal.ai (`fal`)
    # ------------------------------------------------------------------
    async def _call_fal(
        self,
        *,
        full_prompt: str,
        aspect_ratio: str,
        on_wait: Optional[WaitCallback],
        retry_counter: list[int],
    ) -> tuple[bytes, str, str]:
        if not self.is_provider_enabled("fal"):
            raise ImageClientError(
                "FAL_KEY is not configured in .env.",
                status_code=401,
                api_name="fal.ai FLUX",
                endpoint=FAL_FLUX_SCHNELL_URL,
            )

        image_size = "portrait_16_9" if aspect_ratio == "9:16" else "landscape_16_9"
        headers = {
            "Authorization": f"Key {self._fal_key}",
            "Content-Type": "application/json",
            "User-Agent": _BROWSER_USER_AGENT,
        }
        payload = {
            "prompt": full_prompt[:1800],
            "image_size": image_size,
            "num_inference_steps": 4,
            "num_images": 1,
        }

        async def _once() -> tuple[bytes, str, str]:
            await self._respect_fal_pacing()
            timeout = aiohttp.ClientTimeout(total=55.0)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    FAL_FLUX_SCHNELL_URL, headers=headers, json=payload
                ) as resp:
                    resp_headers = dict(resp.headers)
                    body_txt = await resp.text()
                    ImageClient._fal_last_ts = time.monotonic()

                    if resp.status >= 400:
                        redacted = redact_secrets(body_txt[:500], self.settings)
                        raise ImageClientError(
                            f"fal.ai HTTP {resp.status}: {redacted[:220]}",
                            status_code=resp.status,
                            raw_payload=redacted,
                            headers=resp_headers,
                            api_name="fal.ai (flux/schnell)",
                            endpoint=FAL_FLUX_SCHNELL_URL,
                        )

                    data = json.loads(body_txt)
                    images = data.get("images") or []
                    if not images or not isinstance(images[0], dict) or not images[0].get("url"):
                        raise ImageClientError(
                            "fal.ai response did not include an image URL.",
                            status_code=502,
                            raw_payload=redact_secrets(body_txt[:400], self.settings),
                            api_name="fal.ai (flux/schnell)",
                            endpoint=FAL_FLUX_SCHNELL_URL,
                        )

                    img_url = str(images[0]["url"])
                    content_type_hint = str(images[0].get("content_type") or "image/jpeg")

                    if img_url.startswith("data:"):
                        header_part, b64_part = img_url.split(",", 1)
                        mime = header_part.split(";")[0].replace("data:", "") or content_type_hint
                        return base64.b64decode(b64_part), mime, "fal-ai/flux/schnell"

                    async with session.get(
                        img_url, headers={"User-Agent": _BROWSER_USER_AGENT}
                    ) as dl_resp:
                        if dl_resp.status >= 400:
                            raise ImageClientError(
                                f"fal.ai image download HTTP {dl_resp.status}",
                                status_code=dl_resp.status,
                                headers=dict(dl_resp.headers),
                                api_name="fal.ai CDN",
                                endpoint=FAL_FLUX_SCHNELL_URL,
                            )
                        raw_bytes = await dl_resp.read()
                        mime = dl_resp.headers.get("Content-Type", content_type_hint)
                        return raw_bytes, mime, "fal-ai/flux/schnell"

        def _on_retry(_attempt: int, status_code: Optional[int], _reason: str) -> None:
            if status_code in (429, 402):
                retry_counter[0] += 1

        return await async_retry(
            _once,
            max_retries=3,
            base_delay=4.0,
            max_wait=30.0,
            on_wait=on_wait,
            on_retry_count=_on_retry,
            operation_name="fal.ai FLUX",
        )

    # ------------------------------------------------------------------
    # Provider 3: Pollinations (`pollinations` / `flux-ai-free`)
    # ------------------------------------------------------------------
    async def _call_pollinations(
        self,
        *,
        full_prompt: str,
        aspect_ratio: str,
        on_wait: Optional[WaitCallback],
        retry_counter: list[int],
    ) -> tuple[bytes, str, str]:
        primary_w, primary_h = self._dimensions_for_aspect(aspect_ratio)
        fallback_w, fallback_h = self._fallback_dimensions_for_aspect(aspect_ratio)
        base_seed = (
            int(hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()[:8], 16) % 999900
        )
        encoded_prompt = urllib.parse.quote(full_prompt[:720], safe="")
        call_attempt = 0
        use_fallback_dims = False

        async def _once() -> tuple[bytes, str, str]:
            nonlocal call_attempt, use_fallback_dims
            seed = base_seed + call_attempt
            call_attempt += 1
            req_w, req_h = (
                (fallback_w, fallback_h) if use_fallback_dims else (primary_w, primary_h)
            )
            url = (
                f"{POLLINATIONS_IMAGE_BASE}/{encoded_prompt}"
                f"?width={req_w}&height={req_h}&seed={seed}&nologo=true"
            )
            await self._respect_pollinations_pacing(self.settings.pollinations_delay_sec)
            try:
                timeout = aiohttp.ClientTimeout(total=55.0)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(
                        url,
                        headers={"User-Agent": _BROWSER_USER_AGENT},
                    ) as resp:
                        resp_headers = dict(resp.headers)
                        if resp.status in (400, 413, 422) and not use_fallback_dims:
                            logger.warning(
                                "Pollinations rejected %dx%d (HTTP %d); falling back to %dx%d",
                                primary_w,
                                primary_h,
                                resp.status,
                                fallback_w,
                                fallback_h,
                            )
                            use_fallback_dims = True
                            self._mark_pollinations_completed()
                            await self._respect_pollinations_pacing(
                                self.settings.pollinations_delay_sec
                            )
                            fb_url = (
                                f"{POLLINATIONS_IMAGE_BASE}/{encoded_prompt}"
                                f"?width={fallback_w}&height={fallback_h}&seed={seed + 50}&nologo=true"
                            )
                            async with session.get(
                                fb_url,
                                headers={"User-Agent": _BROWSER_USER_AGENT},
                            ) as fb_resp:
                                resp_headers = dict(fb_resp.headers)
                                if fb_resp.status >= 400:
                                    body_txt = (await fb_resp.text())[:320]
                                    raise ImageClientError(
                                        f"Pollinations FLUX HTTP {fb_resp.status}: {body_txt}",
                                        status_code=fb_resp.status,
                                        raw_payload=body_txt,
                                        headers=resp_headers,
                                        api_name="Pollinations FLUX",
                                        endpoint=POLLINATIONS_IMAGE_BASE,
                                    )
                                raw_bytes = await fb_resp.read()
                                mime = fb_resp.headers.get("Content-Type", "image/jpeg")
                        else:
                            if resp.status >= 400:
                                if resp.status not in (402, 429):
                                    use_fallback_dims = True
                                body_txt = (await resp.text())[:320]
                                raise ImageClientError(
                                    f"Pollinations FLUX HTTP {resp.status}: {body_txt}",
                                    status_code=resp.status,
                                    raw_payload=body_txt,
                                    headers=resp_headers,
                                    api_name="Pollinations FLUX",
                                    endpoint=POLLINATIONS_IMAGE_BASE,
                                )
                            raw_bytes = await resp.read()
                            mime = resp.headers.get("Content-Type", "image/jpeg")

                        if "text/html" in mime.lower() or raw_bytes.lstrip()[:15].lower().startswith(b"<!doctype html"):
                            raise ImageClientError(
                                "Pollinations returned HTML challenge/error page instead of image bytes.",
                                status_code=429,
                                raw_payload=raw_bytes.decode("utf-8", errors="replace")[:240],
                                headers=resp_headers,
                                api_name="Pollinations FLUX",
                                endpoint=POLLINATIONS_IMAGE_BASE,
                            )
                        return raw_bytes, mime, "pollinations/flux"
            except asyncio.TimeoutError:
                use_fallback_dims = True
                raise
            finally:
                self._mark_pollinations_completed()

        def _on_retry(_attempt: int, status_code: Optional[int], _reason: str) -> None:
            if status_code in (402, 429):
                retry_counter[0] += 1

        return await async_retry(
            _once,
            max_retries=3,
            base_delay=18.0,
            max_wait=45.0,
            backoff_delays=(18.0, 28.0, 40.0),
            on_wait=on_wait,
            on_retry_count=_on_retry,
            operation_name="Pollinations FLUX",
        )

    # ------------------------------------------------------------------
    # Provider 4: Gemini Image (`gemini` — ONLY when GEMINI_IMAGE_ENABLED=true)
    # ------------------------------------------------------------------
    async def _call_gemini_models(
        self,
        *,
        models: list[str],
        full_prompt: str,
        aspect_ratio: str,
        on_wait: Optional[WaitCallback],
        retry_counter: list[int],
    ) -> tuple[bytes, str, str]:
        if not self.is_provider_enabled("gemini"):
            raise ImageClientError(
                "Gemini Image provider is disabled (GEMINI_IMAGE_ENABLED=false or quota blocked).",
                status_code=403,
                api_name="Gemini Image API",
            )

        unique_models: list[str] = []
        for m in models:
            clean_m = m.replace("models/", "").strip()
            if clean_m and clean_m not in unique_models:
                unique_models.append(clean_m)

        last_err: Optional[Exception] = None
        for model_name in unique_models:
            if time.monotonic() < ImageClient._gemini_billing_blocked_until:
                break
            endpoint_public = f"{GEMINI_API_BASE}/{model_name}:generateContent"
            url = f"{endpoint_public}?key={self._gemini_api_key}"
            payload: dict[str, Any] = {
                "contents": [{"parts": [{"text": full_prompt}]}],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {"aspectRatio": aspect_ratio},
                },
            }

            async def _once() -> tuple[bytes, str, str]:
                await self._respect_gemini_pacing()
                timeout = aiohttp.ClientTimeout(total=55.0)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(url, json=payload) as resp:
                        resp_headers = dict(resp.headers)
                        body_text = await resp.text()
                        if resp.status >= 400:
                            redacted_body = redact_secrets(body_text, self.settings)
                            is_billing_zero = resp.status == 429 and (
                                "plan and billing details" in body_text.lower()
                                or "limit: 0" in body_text.lower()
                            )
                            if is_billing_zero:
                                ImageClient._gemini_billing_blocked_until = (
                                    time.monotonic() + 600.0
                                )
                                ImageClient._gemini_billing_note = (
                                    "Gemini Free-Tier image quota=0 (billing required)"
                                )
                            raise ImageClientError(
                                f"Gemini Image ({model_name}) HTTP {resp.status}: {redacted_body[:220]}",
                                status_code=resp.status,
                                raw_payload=redacted_body[:1000],
                                headers=resp_headers,
                                api_name=f"Gemini Image ({model_name})",
                                endpoint=endpoint_public,
                            )
                        data = json.loads(body_text)

                for cand in data.get("candidates") or []:
                    for part in (cand.get("content") or {}).get("parts") or []:
                        inline = part.get("inlineData") or part.get("inline_data")
                        if isinstance(inline, dict) and inline.get("data"):
                            mime = str(
                                inline.get("mimeType")
                                or inline.get("mime_type")
                                or "image/png"
                            )
                            return base64.b64decode(inline["data"]), mime, model_name

                raise ImageClientError(
                    f"Gemini Image ({model_name}) returned HTTP 200 without inlineData image bytes.",
                    status_code=502,
                    api_name=f"Gemini Image ({model_name})",
                    endpoint=endpoint_public,
                )

            def _should_retry(
                _exc: BaseException,
                status_code: Optional[int],
                combined_text: str,
            ) -> bool:
                if time.monotonic() < ImageClient._gemini_billing_blocked_until:
                    return False
                if status_code in (400, 401, 403, 404):
                    return False
                if status_code == 429 and "limit: 0" in combined_text.lower():
                    return False
                return status_code in (429, 500, 502, 503, 504) or "timeout" in combined_text.lower()

            def _on_retry(_attempt: int, status_code: Optional[int], _reason: str) -> None:
                if status_code in (402, 429):
                    retry_counter[0] += 1

            try:
                return await async_retry(
                    _once,
                    max_retries=2,
                    base_delay=5.0,
                    max_wait=30.0,
                    should_retry=_should_retry,
                    on_wait=on_wait,
                    on_retry_count=_on_retry,
                    operation_name=f"Gemini Image ({model_name})",
                )
            except Exception as exc:
                last_err = exc
                continue

        if last_err is not None:
            raise last_err
        raise ImageClientError("No Gemini Image model succeeded.")

    # ------------------------------------------------------------------
    # Unified Single-Provider & Multi-Provider Entry Points
    # ------------------------------------------------------------------
    async def _dispatch_single_attempt(
        self,
        prov: str,
        *,
        full_prompt: str,
        aspect_ratio: str,
        target: Path,
        is_thumbnail: bool,
        wait_cb: Optional[WaitCallback],
        retry_counter: list[int],
    ) -> tuple[str, int, int, str, int]:
        """Call `prov`, save image to `target`, and verify Pillow integrity."""
        if prov == "cloudflare":
            raw_bytes, mime_type, model_used = await self._call_cloudflare(
                full_prompt=full_prompt,
                aspect_ratio=aspect_ratio,
                on_wait=wait_cb,
                retry_counter=retry_counter,
            )
            trim_badge = False
        elif prov == "fal":
            raw_bytes, mime_type, model_used = await self._call_fal(
                full_prompt=full_prompt,
                aspect_ratio=aspect_ratio,
                on_wait=wait_cb,
                retry_counter=retry_counter,
            )
            trim_badge = False
        elif prov == "pollinations":
            raw_bytes, mime_type, model_used = await self._call_pollinations(
                full_prompt=full_prompt,
                aspect_ratio=aspect_ratio,
                on_wait=wait_cb,
                retry_counter=retry_counter,
            )
            trim_badge = True
        elif prov == "gemini":
            gemini_models = (
                [
                    self.settings.gemini_thumbnail_model,
                    self.settings.gemini_image_model,
                    self.settings.gemini_image_fallback_model,
                ]
                if is_thumbnail
                else [
                    self.settings.gemini_image_model,
                    self.settings.gemini_image_fallback_model,
                ]
            )
            raw_bytes, mime_type, model_used = await self._call_gemini_models(
                models=gemini_models,
                full_prompt=full_prompt,
                aspect_ratio=aspect_ratio,
                on_wait=wait_cb,
                retry_counter=retry_counter,
            )
            trim_badge = False
        else:
            raise ImageClientError(f"Unknown AI image provider '{prov}'.")

        await self._save_image_matching_extension(
            raw_bytes,
            mime_type,
            target,
            trim_bottom_badge=trim_badge,
            enforce_aspect_crop=is_thumbnail,
            target_aspect=aspect_ratio,
        )
        width, height, img_fmt, size_bytes = validate_saved_image_file(target)
        return model_used, width, height, img_fmt, size_bytes

    async def generate_with_provider(
        self,
        provider: str,
        *,
        prompt: str,
        style_bible: str,
        output_path: Union[str, Path],
        format_type: str = "SHORTS",
        is_thumbnail: bool = False,
        is_first_scene: bool = False,
        on_wait: Optional[WaitCallback] = None,
    ) -> dict[str, Any]:
        """Generate, sanitize prompt, Pillow-validate, and enforce `IMAGE_MIN_SHARPNESS` blur guard."""
        prov = provider.strip().lower()
        if not self.is_provider_enabled(prov):
            raise ImageClientError(f"Image provider '{prov}' is not enabled/configured.")

        # YouTube cover thumbnails always use standard 16:9 HD aspect ratio
        aspect_ratio = "16:9" if is_thumbnail else self._aspect_ratio_for_format(format_type)
        full_prompt = self._compose_visual_prompt(
            prompt,
            style_bible,
            aspect_ratio,
            is_first_scene=is_first_scene,
        )
        target = Path(output_path)
        wait_cb = on_wait or self.on_wait
        retry_counter = [0]
        t0 = time.perf_counter()

        model_used, width, height, img_fmt, size_bytes = await self._dispatch_single_attempt(
            prov,
            full_prompt=full_prompt,
            aspect_ratio=aspect_ratio,
            target=target,
            is_thumbnail=is_thumbnail,
            wait_cb=wait_cb,
            retry_counter=retry_counter,
        )
        sharpness_score = compute_image_sharpness(target)
        min_sharpness = float(self.settings.image_min_sharpness)
        blur_retried = False

        if min_sharpness > 0.0 and sharpness_score < min_sharpness:
            sacred_fb = SACRED_BLUR_RETRY_PROMPTS[
                ImageClient._blur_retry_cursor % len(SACRED_BLUR_RETRY_PROMPTS)
            ]
            ImageClient._blur_retry_cursor += 1
            logger.warning(
                "⚠️ Image blur detected (score=%.1f < %.1f) — retrying once with crisp sacred fallback",
                sharpness_score,
                min_sharpness,
            )
            blur_retried = True
            backup_path = target.with_suffix(f".blur_bak{target.suffix or '.png'}")
            shutil.copy2(target, backup_path)
            try:
                retry_prompt = self._compose_visual_prompt(
                    sacred_fb,
                    "reverent classical Christian realism, radiant golden sunlight, deep f/8 focus",
                    aspect_ratio,
                    is_first_scene=is_first_scene,
                )
                r_model, r_w, r_h, r_fmt, r_bytes = await self._dispatch_single_attempt(
                    prov,
                    full_prompt=retry_prompt,
                    aspect_ratio=aspect_ratio,
                    target=target,
                    is_thumbnail=is_thumbnail,
                    wait_cb=wait_cb,
                    retry_counter=retry_counter,
                )
                retry_sharpness = compute_image_sharpness(target)
                if retry_sharpness >= sharpness_score:
                    logger.info(
                        "Sharpness retry improved image clarity: %.1f -> %.1f (provider=%s)",
                        sharpness_score,
                        retry_sharpness,
                        prov,
                    )
                    sharpness_score = retry_sharpness
                    model_used, width, height, img_fmt, size_bytes = (
                        r_model,
                        r_w,
                        r_h,
                        r_fmt,
                        r_bytes,
                    )
                else:
                    logger.info(
                        "Sharpness retry scored %.1f (< initial %.1f); keeping sharper first image.",
                        retry_sharpness,
                        sharpness_score,
                    )
                    shutil.copy2(backup_path, target)
            except Exception as exc:
                logger.warning(
                    "Sharpness retry attempt encountered %s; keeping valid initial image (score=%.1f).",
                    redact_secrets(str(exc), self.settings)[:120],
                    sharpness_score,
                )
                if backup_path.is_file():
                    shutil.copy2(backup_path, target)
            finally:
                backup_path.unlink(missing_ok=True)

        latency_ms = int((time.perf_counter() - t0) * 1000)

        return {
            "ok": True,
            "path": str(target),
            "provider": prov,
            "provider_label": AI_PROVIDER_LABELS.get(prov, prov),
            "model_used": model_used,
            "aspect_ratio": aspect_ratio,
            "width": width,
            "height": height,
            "format": img_fmt,
            "size_bytes": size_bytes,
            "sharpness_score": sharpness_score,
            "blur_retry_used": blur_retried,
            "sanitized_prompt": full_prompt,
            "latency_ms": latency_ms,
            "rate_limit_retries": retry_counter[0],
        }

    async def _generate_across_providers(
        self,
        *,
        prompt: str,
        style_bible: str,
        output_path: Union[str, Path],
        format_type: str = "SHORTS",
        is_thumbnail: bool = False,
        is_first_scene: bool = False,
        providers: Optional[list[str]] = None,
        on_wait: Optional[WaitCallback] = None,
    ) -> dict[str, Any]:
        candidate_providers = (
            [p for p in providers if self.is_provider_enabled(p)]
            if providers is not None
            else self.get_enabled_ai_providers()
        )
        if not candidate_providers:
            raise ImageClientError(
                "No AI image providers are enabled in IMAGE_PROVIDER_ORDER."
            )

        total_retries = 0
        errors_by_provider: list[str] = []
        last_exc: Optional[Exception] = None

        for idx, prov in enumerate(candidate_providers):
            try:
                res = await self.generate_with_provider(
                    prov,
                    prompt=prompt,
                    style_bible=style_bible,
                    output_path=output_path,
                    format_type=format_type,
                    is_thumbnail=is_thumbnail,
                    is_first_scene=is_first_scene,
                    on_wait=on_wait,
                )
                res["is_fallback_model"] = idx > 0
                res["rate_limit_retries"] = int(res.get("rate_limit_retries", 0)) + total_retries
                res["attempted_providers"] = candidate_providers[: idx + 1]
                res["prior_errors"] = errors_by_provider
                return res
            except Exception as exc:
                last_exc = exc
                err_short = redact_secrets(str(exc), self.settings)[:140]
                errors_by_provider.append(f"{prov}: {err_short}")
                if idx < len(candidate_providers) - 1:
                    logger.warning(
                        "AI image provider '%s' failed (%s) -> cascading to '%s'",
                        prov,
                        err_short,
                        candidate_providers[idx + 1],
                    )

        if last_exc is not None:
            raise last_exc
        raise ImageClientError("All configured AI image providers failed.")

    async def generate_scene_image(
        self,
        prompt: str,
        style_bible: str,
        output_path: Union[str, Path],
        format_type: str = "SHORTS",
        *,
        is_first_scene: bool = False,
        on_wait: Optional[WaitCallback] = None,
    ) -> dict[str, Any]:
        """Generate a 9:16 or 16:9 scene illustration following `IMAGE_PROVIDER_ORDER`."""
        return await self._generate_across_providers(
            prompt=prompt,
            style_bible=style_bible,
            output_path=output_path,
            format_type=format_type,
            is_thumbnail=False,
            is_first_scene=is_first_scene,
            on_wait=on_wait,
        )

    async def generate_thumbnail(
        self,
        prompt: str,
        style_bible: str,
        output_path: Union[str, Path],
        format_type: str = "SHORTS",
        *,
        on_wait: Optional[WaitCallback] = None,
    ) -> dict[str, Any]:
        """Generate high-contrast cover thumbnail following `IMAGE_PROVIDER_ORDER`."""
        return await self._generate_across_providers(
            prompt=prompt,
            style_bible=style_bible,
            output_path=output_path,
            format_type=format_type,
            is_thumbnail=True,
            on_wait=on_wait,
        )

    async def health_check(self) -> dict[str, Any]:
        """Verify active AI image provider stack, Cloudflare AI status, and Pollinations pacing."""
        start = time.perf_counter()
        full_order = ",".join(self.settings.parsed_image_provider_order)
        enabled = self.get_enabled_ai_providers()
        active_chain = " -> ".join(enabled) if enabled else "none"
        poll_note = f"Pollinations delay={self.settings.pollinations_delay_sec}s"

        # 1. If Cloudflare Workers AI is configured, verify token against Cloudflare API
        if "cloudflare" in enabled:
            try:
                verify_url = "https://api.cloudflare.com/client/v4/user/tokens/verify"
                timeout = aiohttp.ClientTimeout(total=10.0)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(
                        verify_url,
                        headers={"Authorization": f"Bearer {self._cf_api_token}"},
                    ) as resp:
                        elapsed_ms = int((time.perf_counter() - start) * 1000)
                        if resp.status == 200:
                            return {
                                "ok": True,
                                "code": 200,
                                "model": self._cf_model,
                                "latency_ms": elapsed_ms,
                                "detail": (
                                    f"Order=[{full_order}] | Cloudflare AI: ACTIVE ({self._cf_model}) | "
                                    f"{poll_note} | Active AI: {active_chain}"
                                ),
                            }
                        body = await resp.text()
                        return {
                            "ok": False,
                            "code": resp.status,
                            "model": self._cf_model,
                            "latency_ms": elapsed_ms,
                            "detail": (
                                f"Cloudflare token verify HTTP {resp.status}: "
                                f"{redact_secrets(body[:140], self.settings)} | Order=[{full_order}]"
                            ),
                        }
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                return {
                    "ok": False,
                    "code": 0,
                    "model": self._cf_model,
                    "latency_ms": elapsed_ms,
                    "detail": redact_secrets(str(exc), self.settings),
                }

        cf_status = "Cloudflare AI: unconfigured (skipped)"

        # 2. If Gemini Image is explicitly enabled, verify Gemini image model metadata endpoint
        if "gemini" in enabled:
            try:
                clean_model = self.settings.gemini_image_model.replace("models/", "").strip()
                url = f"{GEMINI_API_BASE}/{clean_model}?key={self._gemini_api_key}"
                timeout = aiohttp.ClientTimeout(total=10.0)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(url) as resp:
                        body = await resp.text()
                        elapsed_ms = int((time.perf_counter() - start) * 1000)
                        if resp.status == 200:
                            return {
                                "ok": True,
                                "code": 200,
                                "model": clean_model,
                                "latency_ms": elapsed_ms,
                                "detail": (
                                    f"Order=[{full_order}] | {cf_status} | Gemini Image '{clean_model}' OK | "
                                    f"{poll_note}"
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

        # 3. fal.ai or Pollinations free-tier chain active (GEMINI_IMAGE_ENABLED=false by design)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        if enabled:
            primary = AI_PROVIDER_LABELS.get(enabled[0], enabled[0])
            return {
                "ok": True,
                "code": 200,
                "model": primary,
                "latency_ms": elapsed_ms,
                "detail": (
                    f"Order=[{full_order}] | {cf_status} | Active={active_chain} | "
                    f"{poll_note} | GEMINI_IMAGE_ENABLED={str(self.settings.gemini_image_enabled).lower()}"
                ),
            }

        return {
            "ok": False,
            "code": 400,
            "model": "none",
            "latency_ms": elapsed_ms,
            "detail": f"No AI image providers enabled in Order=[{full_order}].",
        }

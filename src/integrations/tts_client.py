"""4G-Hardened Async TTS Client supporting Microsoft Edge-TTS (default) and ElevenLabs.

Upgraded for Mobile-Lite v1.2 Long-Form (24-scene) resilience over mobile 4G networks:
  - Strict spoken-script language detection (`detect_spoken_language`) ignoring user `notes`/metadata.
  - Text sanitization (`sanitize_tts_text`) stripping Markdown, emojis, control chars & normalizing quotes/dashes.
  - Sentence-boundary chunking (`split_tts_sentence_chunks`, <= 420 chars per WebSocket turn) with FFmpeg concat.
  - Inter-scene pacing (`TTS_SCENE_DELAY_SEC`, default 1.0s) preventing Microsoft 4G IP throttling.
  - 4-attempt exponential backoff (`2s -> 5s -> 10s -> 15s` + jitter) on `close code 1006`,
    `NoAudioReceived`, `WSServerHandshakeError`, `ClientError`, `TimeoutError`, and `TTSClientError`
    with live Discord `on_wait` callback updates.
  - Automatic same-language fallback voice chain when primary voice still fails after retries.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
import unicodedata
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Optional, Union

import aiohttp
import edge_tts
from edge_tts import exceptions as edge_exceptions
import httpx

from src.config import Settings, get_settings
from src.integrations.retry_utils import WaitCallback

logger = logging.getLogger(__name__)

ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1"

MAX_EDGE_CHUNK_CHARS = 420
EDGE_RETRY_BACKOFF_SEC: tuple[float, ...] = (2.0, 5.0, 10.0, 15.0)

ENGLISH_FALLBACK_VOICES: tuple[str, ...] = (
    "en-US-ChristopherNeural",
    "en-US-AndrewNeural",
    "en-US-BrianNeural",
    "en-US-GuyNeural",
)

VIETNAMESE_FALLBACK_VOICES: tuple[str, ...] = (
    "vi-VN-NamMinhNeural",
    "vi-VN-HoaiMyNeural",
)

_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

# Emoji, pictographs, dingbats, transport, variation selectors, ZWJ
_EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)

_MARKDOWN_NOISE_RE = re.compile(r"[*_#`~<>|\\^]+")
_BRACKET_STAGE_DIR_RE = re.compile(r"\[[^\]]{1,80}\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,:])\s+")

_TTS_PACING_LOCK = asyncio.Lock()
_LAST_TTS_SCENE_TS: float = 0.0


async def _respect_tts_pacing(delay_sec: float) -> None:
    """Enforce `TTS_SCENE_DELAY_SEC` (default 1.0s) between consecutive scene TTS requests."""
    global _LAST_TTS_SCENE_TS
    if delay_sec <= 0:
        return
    async with _TTS_PACING_LOCK:
        now = time.monotonic()
        if _LAST_TTS_SCENE_TS > 0.0:
            elapsed = now - _LAST_TTS_SCENE_TS
            if elapsed < delay_sec:
                await asyncio.sleep(delay_sec - elapsed)
        _LAST_TTS_SCENE_TS = time.monotonic()


def _mark_tts_completed() -> None:
    global _LAST_TTS_SCENE_TS
    _LAST_TTS_SCENE_TS = max(_LAST_TTS_SCENE_TS, time.monotonic())


def sanitize_tts_text(raw_text: str) -> str:
    """Sanitize spoken narration text before sending to Edge-TTS SSML WebSocket.

    - Strips bracketed stage notes (`[Music]`), Markdown symbols, emojis & control chars.
    - Normalizes curly quotes, em/en-dashes, and ellipses.
    - Collapses extra whitespace; returns `""` if no speakable text remains.
    """
    if not raw_text:
        return ""

    text = _BRACKET_STAGE_DIR_RE.sub(" ", str(raw_text))
    # Normalize curly quotes & typographic punctuation
    translation_table = str.maketrans(
        {
            "“": '"',
            "”": '"',
            "„": '"',
            "«": '"',
            "»": '"',
            "‘": "'",
            "’": "'",
            "‚": "'",
            "—": ", ",
            "–": " - ",
            "―": ", ",
            "…": "...",
            "\u00a0": " ",
        }
    )
    text = text.translate(translation_table)
    text = _MARKDOWN_NOISE_RE.sub(" ", text)
    text = _EMOJI_RE.sub(" ", text)

    # Strip control/unassigned Unicode characters (categories C*)
    cleaned_chars: list[str] = []
    for ch in text:
        if ch in ("\n", "\r", "\t"):
            cleaned_chars.append(" ")
        elif unicodedata.category(ch).startswith("C"):
            continue
        else:
            cleaned_chars.append(ch)

    collapsed = re.sub(r"\s+", " ", "".join(cleaned_chars)).strip()
    # Must contain at least one letter or digit to be speakable
    if not any(ch.isalnum() for ch in collapsed):
        return ""
    return collapsed


def detect_spoken_language(
    texts: Sequence[str],
    *,
    title: str = "",
    channel_default_language: str = "en",
) -> Literal["vi", "en"]:
    """Detect narration language STRICTLY from spoken script `texts` & `title` (+ channel default).

    NEVER pass `notes` or Discord UI metadata here so Vietnamese hints like `'6 phút'`
    cannot misroute an English script to a Vietnamese neural voice.
    """
    combined = " ".join([*(t for t in texts if t), title or ""]).strip()
    words = re.findall(r"[^\W\d_]+", combined, flags=re.UNICODE)
    if not words:
        return "vi" if str(channel_default_language).lower().startswith("vi") else "en"

    vi_words = sum(1 for w in words if _VIETNAMESE_DIACRITIC_RE.search(w))
    ratio = vi_words / len(words)

    # Real Vietnamese prose has ~35-70% words carrying Vietnamese-specific diacritics;
    # English scripts have 0% (or near-0% even with a proper noun).
    if vi_words >= 2 and ratio >= 0.08:
        return "vi"
    if len(words) <= 4 and vi_words >= 1:
        return "vi"
    return "en"


def resolve_voice_for_language(
    language: str,
    configured_voice: Optional[str] = None,
) -> str:
    """Select primary Edge-TTS voice matching `language` (`'en'` or `'vi'`)."""
    lang = "vi" if str(language).lower().startswith("vi") else "en"
    cfg_v = (configured_voice or "").strip()
    if lang == "vi":
        if cfg_v.lower().startswith("vi-"):
            return cfg_v
        return VIETNAMESE_FALLBACK_VOICES[0]

    if cfg_v.lower().startswith("en-"):
        return cfg_v
    return ENGLISH_FALLBACK_VOICES[0]


def build_voice_fallback_chain(
    primary_voice: str,
    language: Optional[str] = None,
) -> list[str]:
    """Build ordered deduplicated Edge-TTS fallback voice chain for the target language."""
    if language:
        is_vi = str(language).lower().startswith("vi")
    else:
        is_vi = primary_voice.strip().lower().startswith("vi-")

    pool = VIETNAMESE_FALLBACK_VOICES if is_vi else ENGLISH_FALLBACK_VOICES
    matched_primary = resolve_voice_for_language("vi" if is_vi else "en", primary_voice)

    chain: list[str] = []
    for candidate in (matched_primary, *pool):
        c = candidate.strip()
        if c and c not in chain:
            chain.append(c)
    return chain


def split_tts_sentence_chunks(
    text: str,
    max_chars: int = MAX_EDGE_CHUNK_CHARS,
) -> list[str]:
    """Split text longer than `max_chars` (420) cleanly at sentence/clause/word boundaries."""
    cleaned = sanitize_tts_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    current = ""

    def _flush() -> None:
        nonlocal current
        if current:
            chunks.append(current)
            current = ""

    for sent in sentences:
        if len(sent) <= max_chars:
            candidate = f"{current} {sent}".strip() if current else sent
            if len(candidate) <= max_chars:
                current = candidate
            else:
                _flush()
                current = sent
            continue

        # Single sentence exceeds max_chars -> split by clauses (, :) then words
        _flush()
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sent) if c.strip()]
        for clause in clauses:
            if len(clause) <= max_chars:
                candidate = f"{current} {clause}".strip() if current else clause
                if len(candidate) <= max_chars:
                    current = candidate
                else:
                    _flush()
                    current = clause
            else:
                _flush()
                words = clause.split()
                for word in words:
                    w = word[:max_chars]
                    cand_w = f"{current} {w}".strip() if current else w
                    if len(cand_w) <= max_chars:
                        current = cand_w
                    else:
                        _flush()
                        current = w
        _flush()

    _flush()
    return [c for c in chunks if sanitize_tts_text(c)]


def _is_retryable_edge_error(exc: BaseException) -> bool:
    """Identify retryable 4G / Edge-TTS WebSocket drops (`close code 1006`, timeouts, etc.)."""
    retryable_types = (
        edge_exceptions.NoAudioReceived,
        edge_exceptions.WebSocketError,
        edge_exceptions.SkewAdjustmentError,
        edge_exceptions.EdgeTTSException,
        aiohttp.WSServerHandshakeError,
        aiohttp.ClientError,
        asyncio.TimeoutError,
        TimeoutError,
        ConnectionError,
        OSError,
        TTSClientError,
    )
    if isinstance(exc, retryable_types):
        return True
    low = str(exc).lower()
    return any(
        tok in low
        for tok in (
            "1006",
            "close code",
            "no audio",
            "handshake",
            "websocket",
            "timeout",
            "timed out",
            "connection",
            "reset",
        )
    )


async def _concat_audio_files_ffmpeg(
    part_files: list[Path],
    target_path: Path,
) -> None:
    """Concatenate multiple synthesized audio sub-chunks into `target_path` via FFmpeg."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    concat_txt = target_path.with_suffix(".tts_parts.txt")
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in part_files) + "\n",
        encoding="utf-8",
    )
    ext = target_path.suffix.lower()
    if ext == ".wav":
        codec_args = ["-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le"]
    elif ext == ".mp3":
        codec_args = ["-c", "copy"]
    else:
        codec_args = ["-ar", "44100", "-ac", "2"]

    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            *codec_args,
            str(target_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=45.0)
        if proc.returncode != 0 or not target_path.is_file() or target_path.stat().st_size == 0:
            err_txt = stderr_b.decode("utf-8", errors="replace")[:220]
            raise TTSClientError(f"FFmpeg TTS chunk concat failed: {err_txt}")
    finally:
        concat_txt.unlink(missing_ok=True)


class TTSClientError(RuntimeError):
    """Raised when text-to-speech synthesis fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        raw_payload: Optional[str] = None,
        api_name: str = "Edge-TTS Service",
        endpoint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.raw_payload = raw_payload
        self.api_name = api_name
        self.endpoint = endpoint


class TTSClient:
    """Async voice synthesis wrapper with 4G anti-1006 retry, fallback voices & sentence chunking."""

    def __init__(
        self,
        *,
        provider: Optional[Literal["edge", "elevenlabs"]] = None,
        voice: Optional[str] = None,
        settings: Optional[Settings] = None,
        on_wait: Optional[WaitCallback] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.on_wait = on_wait
        self.last_voice_used: str = ""
        self.total_retries: int = 0
        self.provider: Literal["edge", "elevenlabs"] = (
            provider or self.settings.tts_provider
        )
        if self.provider == "edge":
            self.voice = (voice or self.settings.edge_tts_voice).strip()
        elif self.provider == "elevenlabs":
            self.voice = (voice or self.settings.elevenlabs_voice_id).strip()
        else:
            raise TTSClientError(
                f"Unsupported TTS_PROVIDER '{self.provider}'. Expected 'edge' or 'elevenlabs'."
            )

    async def _synthesize_edge_single_chunk_with_voice(
        self,
        *,
        chunk_text: str,
        voice_name: str,
        out_mp3: Path,
        on_wait: Optional[WaitCallback],
    ) -> None:
        """Synthesize one <=420-char chunk with a specific voice, retrying up to 4 times on 1006/4G drops."""
        max_retries = len(EDGE_RETRY_BACKOFF_SEC)  # 4 retries: 2s -> 5s -> 10s -> 15s
        attempt = 0

        while True:
            out_mp3.unlink(missing_ok=True)
            try:
                communicate = edge_tts.Communicate(
                    text=chunk_text,
                    voice=voice_name,
                )
                await asyncio.wait_for(communicate.save(str(out_mp3)), timeout=45.0)
                if not out_mp3.is_file() or out_mp3.stat().st_size < 128:
                    out_mp3.unlink(missing_ok=True)
                    raise TTSClientError(
                        f"Edge-TTS ({voice_name}) produced empty audio buffer."
                    )
                _mark_tts_completed()
                return
            except asyncio.CancelledError:
                out_mp3.unlink(missing_ok=True)
                raise
            except Exception as exc:
                out_mp3.unlink(missing_ok=True)
                _mark_tts_completed()
                if not _is_retryable_edge_error(exc) or attempt >= max_retries:
                    status_code = getattr(exc, "status", None) or getattr(
                        exc, "status_code", None
                    )
                    raise TTSClientError(
                        f"Edge-TTS ({voice_name}) failed after {attempt} retries: {exc}",
                        status_code=int(status_code)
                        if isinstance(status_code, int)
                        else None,
                        raw_payload=str(exc)[:600],
                        api_name=f"Edge-TTS ({voice_name})",
                        endpoint="wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1",
                    ) from exc

                base_wait = EDGE_RETRY_BACKOFF_SEC[attempt]
                wait_sec = base_wait + random.uniform(0.2, 0.9)
                attempt += 1
                self.total_retries += 1
                err_tag = (
                    "WebSocket 1006"
                    if "1006" in str(exc)
                    else exc.__class__.__name__
                )
                reason = f"Edge-TTS ({voice_name} • {err_tag})"
                logger.warning(
                    "[%s] 4G transient drop (%s) — waiting %.1fs before retry %d/%d",
                    voice_name,
                    exc,
                    wait_sec,
                    attempt,
                    max_retries,
                )
                if on_wait is not None:
                    try:
                        await on_wait(wait_sec, reason, attempt, max_retries)
                    except Exception as cb_exc:
                        logger.debug("TTS on_wait callback notice: %s", cb_exc)
                await asyncio.sleep(wait_sec)

    async def _synthesize_edge_chunk_with_fallbacks(
        self,
        *,
        chunk_text: str,
        voice_chain: list[str],
        out_mp3: Path,
        on_wait: Optional[WaitCallback],
    ) -> str:
        """Try primary voice (4 retries) -> cascade through backup voices for the same language."""
        last_err: Optional[TTSClientError] = None
        for v_idx, candidate_voice in enumerate(voice_chain):
            try:
                await self._synthesize_edge_single_chunk_with_voice(
                    chunk_text=chunk_text,
                    voice_name=candidate_voice,
                    out_mp3=out_mp3,
                    on_wait=on_wait,
                )
                return candidate_voice
            except TTSClientError as exc:
                last_err = exc
                if v_idx < len(voice_chain) - 1:
                    next_voice = voice_chain[v_idx + 1]
                    logger.warning(
                        "Edge-TTS voice '%s' exhausted retries (%s) -> switching to fallback voice '%s'",
                        candidate_voice,
                        exc,
                        next_voice,
                    )
                    if on_wait is not None:
                        try:
                            await on_wait(
                                1.5,
                                f"Đổi sang giọng dự phòng {next_voice}",
                                v_idx + 1,
                                len(voice_chain) - 1,
                            )
                        except Exception:
                            pass
                    await asyncio.sleep(1.5)
                    continue
                raise
        assert last_err is not None
        raise last_err

    async def synthesize(
        self,
        text: str,
        *,
        output_path: Optional[Union[Path, str]] = None,
        voice: Optional[str] = None,
        language: Optional[str] = None,
        on_wait: Optional[WaitCallback] = None,
    ) -> Path:
        """Sanitize, chunk (>420 chars), pace, and synthesize speech into `.mp3` or `.wav`."""
        sanitized = sanitize_tts_text(text)
        if not sanitized:
            raise ValueError("TTS input text is empty after sanitization.")

        if output_path is not None:
            target_path = Path(output_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            scratch_dir = self.settings.ensure_scratch_dir()
            target_path = (
                scratch_dir / f"tts_{self.provider}_{uuid.uuid4().hex[:10]}.mp3"
            )

        wait_cb = on_wait or self.on_wait

        # Enforce configurable inter-scene pacing (default 1.0s) before hitting TTS API
        await _respect_tts_pacing(self.settings.tts_scene_delay_sec)

        if self.provider == "elevenlabs":
            selected_voice = voice or self.voice
            try:
                await self._synthesize_elevenlabs(
                    text=sanitized,
                    voice_id=selected_voice,
                    output_path=target_path,
                )
            except TTSClientError:
                target_path.unlink(missing_ok=True)
                raise
            except Exception as exc:
                target_path.unlink(missing_ok=True)
                raise TTSClientError(
                    f"ELEVENLABS synthesis failed: {exc}",
                    api_name=f"ELEVENLABS TTS ({selected_voice})",
                ) from exc
            finally:
                _mark_tts_completed()

            if not target_path.is_file() or target_path.stat().st_size == 0:
                target_path.unlink(missing_ok=True)
                raise TTSClientError("ELEVENLABS produced an empty output file.")
            self.last_voice_used = selected_voice
            return target_path

        # Edge-TTS path: resolve language-matched fallback voice chain & sentence chunks (<=420 chars)
        detected_lang = language or detect_spoken_language([sanitized])
        base_voice = voice or resolve_voice_for_language(detected_lang, self.voice)
        voice_chain = build_voice_fallback_chain(base_voice, language=detected_lang)
        chunks = split_tts_sentence_chunks(sanitized, max_chars=MAX_EDGE_CHUNK_CHARS)
        if not chunks:
            raise ValueError("No speakable sentence chunks remained after sanitization.")

        active_chain = list(voice_chain)
        part_mp3s: list[Path] = []
        try:
            for c_idx, chunk_str in enumerate(chunks):
                if c_idx > 0:
                    # Gentle 0.4s micro-pause between sub-chunks of a long scene over 4G
                    await asyncio.sleep(0.4)
                part_path = target_path.with_suffix(f".part{c_idx:02d}.mp3")
                part_mp3s.append(part_path)
                used_voice = await self._synthesize_edge_chunk_with_fallbacks(
                    chunk_text=chunk_str,
                    voice_chain=active_chain,
                    out_mp3=part_path,
                    on_wait=wait_cb,
                )
                self.last_voice_used = used_voice
                # Stick with the working voice for remaining chunks of the same scene for uniform tone
                if used_voice != active_chain[0]:
                    active_chain = [
                        used_voice,
                        *(v for v in active_chain if v != used_voice),
                    ]

            if len(part_mp3s) == 1 and target_path.suffix.lower() == ".mp3":
                part_mp3s[0].replace(target_path)
                part_mp3s.clear()
            else:
                await _concat_audio_files_ffmpeg(part_mp3s, target_path)
        except Exception:
            target_path.unlink(missing_ok=True)
            raise
        finally:
            for p in part_mp3s:
                p.unlink(missing_ok=True)

        if not target_path.is_file() or target_path.stat().st_size == 0:
            target_path.unlink(missing_ok=True)
            raise TTSClientError("EDGE produced an empty or missing audio output file.")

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
            used_v = self.last_voice_used or self.voice
            return {
                "ok": True,
                "provider": self.provider,
                "voice": used_v,
                "detail": (
                    f"{self.provider} ({used_v}) generated {size_kb:.1f} KB MP3 "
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

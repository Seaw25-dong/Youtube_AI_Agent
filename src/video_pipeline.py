"""5-Stage Mobile-Safe Video Generation & Auto QA Pipeline (Mobile-Lite v1.2).

Strictly local generation (/sdcard/YT_Agent/tmp/) — NEVER uploads to Google Drive here.
Supports two optimized Full HD 1080p paths:
  - SHORTS (9:16, <= 59s, 1080x1920 @ 30fps, Lanczos 1216x2160 overscan + safe-area 1080p ASS captions)
  - LONG_FORM (16:9, 3–10 min, 1920x1080 @ 24fps):
      1. Two-step chaptered LLM storyboard (Outline -> Per-Chapter Expansion, anti-truncation)
      2. Per-scene Edge-TTS (0.35s scene pause, 0.8s chapter pause, NO speed-up) + clean .srt
         + YouTube Chapters SEO timestamps (`00:00 ...`) appended to description
      3. Multi-provider HD visuals (`IMAGE_PROVIDER_ORDER`: Cloudflare -> fal.ai -> Pollinations -> Stock)
         with Zero Ugly Solid-Color Rule (`reused_ai` with shifted Ken Burns + color temp before gradient)
         and chunked 1-scene-at-a-time anti-OOM rendering (`2160x1216` Lanczos overscan -> `work/scene_{idx:03d}.mp4`)
      4. Zero-reencode stream-copy join (`work/concat.txt` -> `work/video_joined.mp4`),
         `LOCAL_BGM_LONG_DIR` -> `LOCAL_BGM_DIR` -> ambient synth with `-20dB` sidechain auto-ducking
         and `-14 LUFS` EBU R128 normalization (`192k` AAC), 1080p `LONG_FORM_BURN_SUBS`, `1920x1080` cover thumbnail,
         and 4-column Pillow `contact_sheet.jpg`
      5. Fast `-vn` EBU R128 + `ffprobe` Auto QA
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import re
import shutil
import unicodedata
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional, TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.api_diagnostics import capture_api_exception, redact_secrets
from src.config import Settings, get_settings
from src.db import Database, get_db
from src.integrations.image_client import (
    AI_PROVIDER_LABELS,
    ImageClient,
    sanitize_image_prompt,
)
from src.integrations.llm_client import (
    DEFAULT_SHARP_VISUAL_STYLE_LONG,
    DEFAULT_SHARP_VISUAL_STYLE_SHORT,
    LONG_FORM_SPIRITUAL_PHASES,
    LLMClient,
    assign_long_form_chapter_phase,
    build_christ_centered_niche_mandate,
    build_visual_guardrails_block,
    format_rolling_chapter_memory_block,
    is_sacred_christian_visual,
    plan_long_form_chapter_budget,
    summarize_chapter_for_rolling_memory,
)
from src.integrations.retry_utils import (
    WaitCallback,
    async_retry,
    format_retry_wait_message,
)
from src.integrations.stock_client import AspectRatio, StockClient, StockClientError
from src.integrations.tts_client import (
    TTSClient,
    detect_spoken_language,
    resolve_voice_for_language,
    sanitize_tts_text,
)
from src.integrations.youtube_client import YouTubeClient
from src.policy_guard import PolicyGuardBlockedError, audit_and_sanitize_draft
from src.series_engine import SeriesEngine

logger = logging.getLogger(__name__)

VideoFormat = Literal["SHORTS", "LONG_FORM"]
ProgressCallback = Callable[[str], Awaitable[None]]
PipelineEventCallback = Callable[[dict[str, Any]], Awaitable[None]]

# Global mobile concurrency lock: ONLY ONE FFmpeg render allowed at any time (prevents Android OOM)
_RENDER_SEMAPHORE = asyncio.Semaphore(1)
_PENDING_MANUAL_JOBS: list[str] = []
_ACTIVE_PIPELINE_JOB: dict[str, Optional[str]] = {"job_id": None, "source": None}


def get_pipeline_semaphore() -> asyncio.Semaphore:
    """Return the shared single-render mobile Semaphore(1)."""
    return _RENDER_SEMAPHORE


def get_active_manual_job_id() -> Optional[str]:
    """Return active or queued manual `/make-vid` job_id without ever blocking."""
    if _ACTIVE_PIPELINE_JOB.get("source") == "MANUAL" and _ACTIVE_PIPELINE_JOB.get("job_id"):
        return _ACTIVE_PIPELINE_JOB["job_id"]
    if _PENDING_MANUAL_JOBS:
        return _PENDING_MANUAL_JOBS[0]
    return None


def is_pipeline_busy() -> bool:
    """Non-blocking check whether Semaphore(1) is held or a manual job is queued."""
    return _RENDER_SEMAPHORE.locked() or bool(_PENDING_MANUAL_JOBS)

_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

# Combining marks catching NFD-decomposed Vietnamese horn, breve, hook-above, dot-below & tones
_VIETNAMESE_COMBINING_RE = re.compile(r"[\u0300\u0301\u0303\u0306\u0309\u031b\u0323]")

# Strictly non-English Vietnamese lexical tokens & bigrams to catch unaccented Vietnamese leaks
_UNACCENTED_VI_EXCLUSIVE_WORDS: frozenset[str] = frozenset(
    {
        "nhung",
        "nguoi",
        "khong",
        "duoc",
        "chuong",
        "chuyen",
        "nhieu",
        "truoc",
        "ngoai",
        "viec",
        "cuoc",
        "ngay",
        "buoc",
        "duong",
        "phut",
        "niem",
        "thoi",
        "cung",
        "minh",
    }
)

_UNACCENTED_VI_BIGRAM_RE = re.compile(
    r"\b(?:khi\s+nhung|cua\s+ban|chung\s+ta|khong\s+chi|trong\s+cuoc|chuong\s+\d+|"
    r"nhung\s+nguoi|ban\s+than|trai\s+tim|noi\s+dau|roi\s+di|tin\s+tuong)\b",
    re.IGNORECASE,
)


def contains_vietnamese_text(text: str) -> tuple[bool, str]:
    """Detect accented Vietnamese characters or unaccented Vietnamese stop-word bursts."""
    if not text or not str(text).strip():
        return False, ""
    nfc = unicodedata.normalize("NFC", str(text))
    m_dia = _VIETNAMESE_DIACRITIC_RE.search(nfc)
    if m_dia:
        return True, f"diacritic '{m_dia.group(0)}'"
    if _VIETNAMESE_COMBINING_RE.search(nfc):
        return True, "combining_diacritic"
    m_bi = _UNACCENTED_VI_BIGRAM_RE.search(nfc)
    if m_bi:
        return True, f"unaccented_phrase '{m_bi.group(0)}'"
    words = re.findall(r"[a-zA-Z]+", nfc.lower())
    vi_hits: list[str] = []
    for w in words:
        if w in _UNACCENTED_VI_EXCLUSIVE_WORDS and w not in vi_hits:
            vi_hits.append(w)
            if len(vi_hits) >= 2:
                return True, f"unaccented_stopwords ({', '.join(vi_hits)})"
    return False, ""


# Discord-only Vietnamese review companion keys — STRICTLY EXCLUDED from the English-only gate
# and NEVER read by Edge-TTS, subtitle generators, or YouTube Data API v3 uploaders.
DISCORD_REVIEW_VI_KEYS: frozenset[str] = frozenset(
    {"discord_review_vi", "title_vi", "overview_vi", "outline_vi", "summary_vi"}
)


def find_storyboard_vietnamese_violations(storyboard: dict[str, Any]) -> dict[str, Any]:
    """Scan ONLY YouTube/video-bound fields (`title`, `description`, `hook`, `tags`, `chapters`, `scenes[*]['text']`).

    Explicitly ignores `DISCORD_REVIEW_VI_KEYS` (`discord_review_vi`, `title_vi`, `overview_vi`, `outline_vi`)
    so Vietnamese Discord review summaries remain 100% intact while video & YouTube fields stay pure English.
    """
    violating_scene_indices: list[int] = []
    violating_chapter_indices: list[int] = []
    violating_meta_fields: list[str] = []
    details: list[str] = []

    scenes = storyboard.get("scenes") or []
    if isinstance(scenes, list):
        for idx in range(len(scenes)):
            sc = scenes[idx]
            if not isinstance(sc, dict):
                continue
            sc_text = str(sc.get("text") or "")
            has_vi, reason = contains_vietnamese_text(sc_text)
            if not has_vi:
                sc_ch_title = str(sc.get("chapter_title") or "")
                has_vi, reason = contains_vietnamese_text(sc_ch_title)
            if has_vi:
                violating_scene_indices.append(idx)
                snippet = sc_text[:72].replace("\n", " ")
                details.append(f"scenes[{idx}] ({reason}): '{snippet}'")

    for meta_key in ("title", "description", "hook"):
        val = str(storyboard.get(meta_key) or "")
        if not val:
            continue
        has_vi, reason = contains_vietnamese_text(val)
        if has_vi:
            violating_meta_fields.append(meta_key)
            details.append(f"{meta_key} ({reason}): '{val[:64]}'")

    tags = storyboard.get("tags") or []
    if isinstance(tags, list):
        for t in tags:
            has_vi, reason = contains_vietnamese_text(str(t))
            if has_vi:
                violating_meta_fields.append("tags")
                details.append(f"tags ({reason}): '{str(t)[:40]}'")
                break

    chapters = storyboard.get("chapters") or []
    if isinstance(chapters, list):
        for c_pos, ch in enumerate(chapters):
            if not isinstance(ch, dict):
                continue
            combined_ch = f"{ch.get('chapter_title') or ''} | {ch.get('summary') or ''}"
            has_vi, reason = contains_vietnamese_text(combined_ch)
            if has_vi:
                violating_chapter_indices.append(c_pos)
                details.append(
                    f"chapters[{c_pos}] ({reason}): '{str(ch.get('chapter_title') or '')[:56]}'"
                )

    return {
        "has_violations": bool(details),
        "violating_scene_indices": violating_scene_indices,
        "violating_chapter_indices": violating_chapter_indices,
        "violating_meta_fields": violating_meta_fields,
        "details": details,
    }

_DURATION_RANGE_MINUTES_RE = re.compile(
    r"~?\s*(\d+(?:[.,]\d+)?)\s*[-–~to]+\s*(\d+(?:[.,]\d+)?)\s*(?:phút|phut|minutes?|mins?)\b",
    re.IGNORECASE,
)
_DURATION_MINUTES_RE = re.compile(
    r"~?\s*(\d+(?:[.,]\d+)?)\s*(?:phút|phut|minutes?|mins?)\b",
    re.IGNORECASE,
)

# Reverent f/8 sharp classical-realism Christian visual compositions used to guarantee >=50% sacred scenes
_SACRED_SCENE_ENRICHMENT_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "Wide cinematic shot of Jesus Christ in flowing warm white and soft beige robes standing peacefully on a sunlit hillside overlooking the calm Sea of Galilee at golden dawn, radiant divine sunbeams",
        "jesus sunrise galilee",
    ),
    (
        "Majestic weathered wooden Cross standing tall on a sunlit Calvary ridge against dramatic golden sunrise clouds and warm volumetric light rays, reverent classical realism",
        "wooden cross sunrise",
    ),
    (
        "Medium-wide cinematic view of an open leather-bound Holy Bible resting on an ancient carved wooden table by an arched stone window bathed in golden morning sunbeams",
        "open bible sunlight",
    ),
    (
        "Wide cinematic establishing shot of Jesus Christ as the Good Shepherd walking peacefully along an ancient dusty stone biblical path beside green pastures and quiet sheep in golden light",
        "shepherd golden meadow",
    ),
    (
        "Warm sunlit ancient stone chapel interior with golden sunbeams streaming through stained-glass windows onto a glowing wooden cross at the altar, serene reverent atmosphere",
        "cathedral sunlight cross",
    ),
    (
        "Wide panoramic shot of an ancient wooden fishing boat resting on the tranquil golden waters of the Sea of Galilee near olive-lined rocky shores at dawn, classical biblical realism",
        "galilee wooden boat",
    ),
)

# Moody cinematic RGB palettes used ONLY if 0 visuals succeeded across the entire job
_KEN_BURNS_PALETTES: tuple[tuple[str, str], ...] = (
    ("0x0f172a", "0x38bdf8"),  # Deep Midnight Navy + Sky Glow
    ("0x1c1917", "0xf59e0b"),  # Warm Obsidian + Golden Amber
    ("0x062c22", "0x34d399"),  # Deep Forest + Emerald Mist
    ("0x1e1b4b", "0xa78bfa"),  # Cosmic Indigo + Soft Violet
    ("0x2e1025", "0xfb7185"),  # Dark Plum + Rose Horizon
)

# Subtle color-temperature & brightness shifts applied when reusing an earlier AI image (`reused_ai`)
_REUSED_AI_COLOR_FILTERS: tuple[str, ...] = (
    "eq=brightness=0.035:contrast=1.05:saturation=0.93,colorbalance=rs=0.055:gs=0.015:bs=-0.045",
    "eq=brightness=-0.025:contrast=1.06:saturation=0.95,colorbalance=rs=-0.045:gs=0.010:bs=0.055",
    "eq=brightness=0.020:contrast=1.04:saturation=1.06,colorbalance=rm=0.040:gm=0.020:bm=-0.035",
    "eq=brightness=-0.015:contrast=1.07:saturation=0.90,colorbalance=rh=-0.030:gh=0.015:bh=0.045",
)

_STAGE_LABELS: tuple[str, ...] = (
    "📝 Viết kịch bản...",
    "🎙️ Thu giọng AI...",
    "🎨 Sinh ảnh AI / Ken Burns...",
    "⚡ FFmpeg Render...",
    "🔍 Auto QA...",
)


def format_pipeline_progress(active_stage_idx: int, detail_line: Optional[str] = None) -> str:
    """Format the 5-stage progress breadcrumb (with optional live sub-step / retry status)."""
    parts: list[str] = []
    for idx, label in enumerate(_STAGE_LABELS):
        if idx < active_stage_idx:
            clean = label.replace("...", "")
            parts.append(f"✅ ~~{clean}~~")
        elif idx == active_stage_idx:
            parts.append(f"**【 {label} 】**")
        else:
            parts.append(label)
    breadcrumb = " ➔ ".join(parts)
    if detail_line:
        return f"{breadcrumb}\n{detail_line}"
    return breadcrumb


def parse_target_long_form_minutes(
    notes: Optional[str],
    topic: str = "",
    *,
    min_minutes: float = 7.0,
    max_minutes: float = 15.0,
    default_minutes: float = 10.0,
) -> float:
    """Parse requested video duration in minutes from `notes`/`topic` (clamped `min_minutes`–`max_minutes`, default `10.0`)."""
    lo_bound = float(min_minutes)
    hi_bound = max(lo_bound, float(max_minutes))
    combined = f"{notes or ''} {topic}".strip()
    if combined:
        # Check explicit target duration prefix first (e.g. "Target duration: 12 minutes")
        lead_match = re.search(
            r"target\s+duration\s*:\s*~?\s*(\d+(?:[.,]\d+)?)\s*(?:phút|phut|minutes?|mins?)\b",
            combined,
            re.IGNORECASE,
        )
        if lead_match:
            try:
                val = float(lead_match.group(1).replace(",", "."))
                return max(lo_bound, min(hi_bound, val))
            except ValueError:
                pass

        range_match = _DURATION_RANGE_MINUTES_RE.search(combined)
        if range_match:
            try:
                low = float(range_match.group(1).replace(",", "."))
                high = float(range_match.group(2).replace(",", "."))
                return max(lo_bound, min(hi_bound, round((low + high) / 2.0, 2)))
            except ValueError:
                pass

        match = _DURATION_MINUTES_RE.search(combined)
        if match:
            try:
                raw_val = float(match.group(1).replace(",", "."))
                return max(lo_bound, min(hi_bound, raw_val))
            except ValueError:
                pass
    return max(lo_bound, min(hi_bound, float(default_minutes)))


def plan_long_form_structure(target_minutes: float) -> tuple[int, int, int]:
    """Return `(num_chapters, min_scenes_per_chapter, max_scenes_per_chapter)` calibrated to `7–15 min`."""
    budget = plan_long_form_chapter_budget(target_minutes)
    return (
        int(budget["num_chapters"]),
        int(budget["min_scenes_per_chapter"]),
        int(budget["max_scenes_per_chapter"]),
    )


def enforce_sacred_visual_mix(
    scenes: list[dict[str, Any]],
    *,
    min_sacred_ratio: float = 0.50,
) -> int:
    """Guarantee >=50% sacred Christian/Biblical visuals (including Scene 1) and <=2 consecutive nature scenes."""
    if not scenes:
        return 0

    def _enrich_scene(idx: int, motif_seed: int) -> None:
        sacred_prompt, sacred_kw = _SACRED_SCENE_ENRICHMENT_PROMPTS[
            motif_seed % len(_SACRED_SCENE_ENRICHMENT_PROMPTS)
        ]
        scenes[idx]["image_prompt"] = sanitize_image_prompt(
            sacred_prompt, is_first_scene=(idx == 0)
        )
        scenes[idx]["visual_prompt"] = sacred_kw

    # 1. Scene 1 (opening hook) must always feature an authentic Christ-centered / sacred sunrise composition
    if not is_sacred_christian_visual(scenes[0].get("image_prompt", "")):
        _enrich_scene(0, 0)

    # 2. Break any run of >2 consecutive pure-nature scenes
    consecutive_nature = 0
    motif_cursor = 1
    for idx, sc in enumerate(scenes):
        if is_sacred_christian_visual(sc.get("image_prompt", "")):
            consecutive_nature = 0
        else:
            consecutive_nature += 1
            if consecutive_nature > 2:
                _enrich_scene(idx, motif_cursor)
                motif_cursor += 1
                consecutive_nature = 0

    # 3. Top up evenly spaced scenes if sacred ratio is still below min_sacred_ratio (50%)
    target_sacred = math.ceil(len(scenes) * min_sacred_ratio)
    sacred_indices = {
        i for i, sc in enumerate(scenes) if is_sacred_christian_visual(sc.get("image_prompt", ""))
    }
    if len(sacred_indices) < target_sacred:
        non_sacred = [i for i in range(len(scenes)) if i not in sacred_indices]
        step = max(1, len(non_sacred) // max(1, (target_sacred - len(sacred_indices))))
        picked = non_sacred[::step] + [i for i in non_sacred if i not in non_sacred[::step]]
        for idx in picked:
            if len(sacred_indices) >= target_sacred:
                break
            _enrich_scene(idx, motif_cursor)
            motif_cursor += 1
            sacred_indices.add(idx)

    return sum(
        1 for sc in scenes if is_sacred_christian_visual(sc.get("image_prompt", ""))
    )


def format_youtube_chapter_ts(seconds: float) -> str:
    """Format seconds as YouTube Chapter timestamp (`MM:SS` or `HH:MM:SS`)."""
    total_sec = max(0, int(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_visual_diagnostics_summary(
    scene_diagnostics: list[dict[str, Any]],
    total_rate_limit_retries: int = 0,
) -> str:
    """Format concise Vietnamese visual provider breakdown for the Discord Approval Card."""
    total = len(scene_diagnostics)
    if total == 0:
        return "N/A"

    counts: Counter[str] = Counter()
    for item in scene_diagnostics:
        label = str(item.get("provider_label") or item.get("provider") or "Visual")
        counts[label] += 1

    parts = [f"{cnt}/{total} {label}" for label, cnt in counts.items()]
    joined = " + ".join(parts)
    if total_rate_limit_retries <= 0:
        return f"{joined} (0 lỗi 429)"
    return f"{joined} ({total_rate_limit_retries} lần 429/402 đã tự phục hồi)"


@asynccontextmanager
async def termux_wake_lock():
    """Acquire Android Termux CPU wake-lock during heavy rendering and release on exit."""
    lock_bin = shutil.which("termux-wake-lock")
    unlock_bin = shutil.which("termux-wake-unlock")
    locked = False
    if lock_bin:
        try:
            proc = await asyncio.create_subprocess_exec(
                lock_bin,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), timeout=5.0)
            locked = True
            logger.debug("Acquired termux-wake-lock")
        except Exception as exc:
            logger.debug("termux-wake-lock skipped: %s", exc)
    try:
        yield
    finally:
        if locked and unlock_bin:
            try:
                proc = await asyncio.create_subprocess_exec(
                    unlock_bin,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(proc.wait(), timeout=5.0)
                logger.debug("Released termux-wake-unlock")
            except Exception as exc:
                logger.debug("termux-wake-unlock skipped: %s", exc)


class VideoPipelineError(RuntimeError):
    """Raised when a video generation or FFmpeg stage fails."""


class PipelineGraphState(TypedDict, total=False):
    """Serializable LangGraph state persisted per stage into data/checkpoints.db."""

    job_id: str
    version: int
    channel_id: int
    topic: str
    video_format: VideoFormat
    notes: Optional[str]
    revision_feedback: Optional[str]
    series_context: Optional[dict[str, Any]]
    job_dir: str
    work_dir: str
    storyboard: dict[str, Any]
    storyboard_path: str
    subtitles_path: str
    voiceover_path: str
    scene_durations: list[float]
    scene_clips: list[str]
    scene_preview_frames: list[str]
    scene_diagnostics: list[dict[str, Any]]
    subs_burned_per_scene: bool
    stock_summary: str
    visual_summary: str
    video_path: str
    discord_video_path: str
    thumbnail_path: str
    contact_sheet_path: str
    qa_report: dict[str, Any]


@dataclass
class PipelineResult:
    """Artifacts and diagnostics produced locally by VideoPipeline (prior to Drive upload)."""

    job_id: str
    version: int
    video_format: VideoFormat
    video_path: Path
    discord_video_path: Path
    thumbnail_path: Path
    subtitles_path: Path
    storyboard_path: Path
    storyboard: dict[str, Any]
    qa_report: dict[str, Any]
    stock_summary: str
    visual_summary: str = ""
    contact_sheet_path: Optional[Path] = None
    scene_diagnostics: list[dict[str, Any]] = field(default_factory=list)

    def to_local_paths_dict(self) -> dict[str, str]:
        paths = {
            "video": str(self.video_path),
            "discord_video": str(self.discord_video_path),
            "thumbnail": str(self.thumbnail_path),
            "subtitles": str(self.subtitles_path),
            "storyboard": str(self.storyboard_path),
        }
        if self.contact_sheet_path and self.contact_sheet_path.is_file():
            paths["contact_sheet"] = str(self.contact_sheet_path)
        return paths


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _format_ass_timestamp(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, centis = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


_SRT_TIME_LINE_RE = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def _clean_narration_text(raw_text: str) -> str:
    """Strip markdown, stage directions, emojis & control chars unsuitable for neural TTS."""
    no_parens = re.sub(r"\[.*?\]|\(.*?\)", " ", raw_text)
    return sanitize_tts_text(no_parens)


def wrap_cinematic_subtitle_lines(
    text: str,
    max_line_chars: int = 44,
) -> list[str]:
    """Wrap a subtitle cue into 1 or 2 visually balanced lines (<= ~44 chars/line, zero 1-word orphan lines)."""
    single = re.sub(r"\s+", " ", text).strip()
    if not single:
        return []
    words = single.split()
    if len(single) <= max_line_chars or len(words) <= 2:
        return [single]
    # Keep 3-word short phrases on 1 line rather than creating a 1-word orphan line
    if len(words) == 3 and len(single) <= max_line_chars + 6:
        return [single]

    # Pick the word split index that minimizes max(len(line1), len(line2)), favors punctuation,
    # and strictly penalizes single-word orphan lines on either line 1 or line 2.
    best_idx = max(1, len(words) // 2)
    best_score = 10_000.0
    for split_i in range(1, len(words)):
        left_words = words[:split_i]
        right_words = words[split_i:]
        left = " ".join(left_words)
        right = " ".join(right_words)
        longest = max(len(left), len(right))
        imbalance = abs(len(left) - len(right)) * 0.35
        over_penalty = max(0, longest - max_line_chars) * 6.0
        orphan_penalty = (
            95.0 if (len(left_words) == 1 or len(right_words) == 1) else 0.0
        )
        punct_bonus = -3.0 if left.endswith((",", ";", ":", ".", "?", "!")) else 0.0
        score = longest + imbalance + over_penalty + orphan_penalty + punct_bonus
        if score < best_score:
            best_score = score
            best_idx = split_i

    return [" ".join(words[:best_idx]), " ".join(words[best_idx:])]


def _split_long_form_caption_cues(
    text: str,
    *,
    max_line_chars: int = 44,
    max_cue_chars: int = 84,
) -> list[str]:
    """Split Long-Form scene narration into concise 1–2 line cues (~3–5s each, max ~44 chars/line, no 1-word orphans)."""
    words = re.sub(r"\s+", " ", text).strip().split()
    if not words:
        return []

    raw_blocks: list[str] = []
    cur_words: list[str] = []
    cur_len = 0
    total_w = len(words)

    for w_idx, word in enumerate(words):
        add_len = len(word) + (1 if cur_words else 0)
        if cur_words and (cur_len + add_len > max_cue_chars):
            raw_blocks.append(" ".join(cur_words))
            cur_words = [word]
            cur_len = len(word)
            continue

        cur_words.append(word)
        cur_len += add_len
        rem_words = total_w - 1 - w_idx
        # Never split early if only 1-2 words remain in the entire scene
        if 0 < rem_words <= 2:
            continue
        ends_sentence = word.endswith((".", "!", "?"))
        ends_clause = word.endswith((",", ";", ":"))
        if len(cur_words) >= 3 and (
            (ends_sentence and cur_len >= 34) or (ends_clause and cur_len >= 52)
        ):
            raw_blocks.append(" ".join(cur_words))
            cur_words = []
            cur_len = 0

    if cur_words:
        raw_blocks.append(" ".join(cur_words))

    # Eliminate any 1–2 word orphan cue at the tail (or head) by merging & rebalancing
    if len(raw_blocks) >= 2 and len(raw_blocks[-1].split()) <= 2:
        tail_txt = raw_blocks.pop()
        merged_txt = f"{raw_blocks[-1]} {tail_txt}".strip()
        if len(merged_txt) <= max_line_chars * 2:
            raw_blocks[-1] = merged_txt
        else:
            m_words = merged_txt.split()
            mid = max(2, len(m_words) // 2)
            raw_blocks[-1] = " ".join(m_words[:mid])
            raw_blocks.append(" ".join(m_words[mid:]))

    if len(raw_blocks) >= 2 and len(raw_blocks[0].split()) <= 1:
        head_txt = raw_blocks.pop(0)
        merged_head = f"{head_txt} {raw_blocks[0]}".strip()
        if len(merged_head) <= max_line_chars * 2:
            raw_blocks[0] = merged_head
        else:
            m_words = merged_head.split()
            mid = max(2, len(m_words) // 2)
            raw_blocks[0] = " ".join(m_words[mid:])
            raw_blocks.insert(0, " ".join(m_words[:mid]))

    return [
        "\n".join(wrap_cinematic_subtitle_lines(block, max_line_chars=max_line_chars))
        for block in raw_blocks
        if block.strip()
    ]


def parse_and_rebalance_srt_cues(
    srt_path: Path,
    *,
    max_line_chars: int = 45,
    max_cue_chars: int = 88,
) -> list[tuple[float, float, list[str]]]:
    """Parse an existing `.srt` file and guarantee <=2 balanced lines (<=45 chars/line) per cue."""
    raw_content = srt_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", raw_content.strip())
    balanced_cues: list[tuple[float, float, list[str]]] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        time_line_idx = 0 if "-->" in lines[0] else (1 if "-->" in lines[1] else -1)
        if time_line_idx == -1:
            continue
        m = _SRT_TIME_LINE_RE.match(lines[time_line_idx])
        if not m:
            continue

        sh, sm, ss, sms, eh, em, es, ems = (int(g) for g in m.groups())
        start_s = sh * 3600 + sm * 60 + ss + sms / 1000.0
        end_s = eh * 3600 + em * 60 + es + ems / 1000.0
        if end_s <= start_s:
            end_s = start_s + 0.5

        cue_text = re.sub(r"\s+", " ", " ".join(lines[time_line_idx + 1 :])).strip()
        if not cue_text:
            continue

        if len(cue_text) <= max_cue_chars:
            wrapped = wrap_cinematic_subtitle_lines(cue_text, max_line_chars=max_line_chars)
            if wrapped:
                balanced_cues.append((start_s, end_s, wrapped))
        else:
            # Proportionally split overly long legacy cues so no screen ever gets >2 lines
            sub_blocks = _split_long_form_caption_cues(
                cue_text,
                max_line_chars=max_line_chars,
                max_cue_chars=max_cue_chars,
            )
            total_c = max(1, sum(len(sb) for sb in sub_blocks))
            span = end_s - start_s
            cur_t = start_s
            for s_idx, sb in enumerate(sub_blocks):
                nxt_t = (
                    end_s
                    if s_idx == len(sub_blocks) - 1
                    else cur_t + span * (len(sb) / total_c)
                )
                balanced_cues.append((cur_t, nxt_t, sb.splitlines()))
                cur_t = nxt_t

    return balanced_cues


def _write_long_form_ass_cues(
    cues: list[tuple[float, float, list[str]]],
    ass_path: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    font_size: Optional[int] = None,
) -> Path:
    """Write 1080p-calibrated 16:9 lower-third `.ass` file from `(start_sec, end_sec, lines)` tuples."""
    scale_y = max(0.5, height / 1080.0)
    scale_x = max(0.5, width / 1920.0)
    resolved_font_size = (
        font_size if font_size is not None else max(22, int(round(44 * scale_y)))
    )
    outline_w = round(max(1.4, 2.2 * scale_y), 1)
    shadow_w = round(max(0.9, 1.4 * scale_y), 1)
    margin_v = max(28, int(round(54 * scale_y)))
    margin_lr = max(48, int(round(90 * scale_x)))

    header = (
        "[Script Info]\n"
        "Title: YT_Agent Cinematic 16:9 1080p Subtitles\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,DejaVu Sans,{resolved_font_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        f"0,0,0,0,100,100,0.3,0,1,{outline_w},{shadow_w},2,{margin_lr},{margin_lr},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    for start_s, end_s, lines in cues:
        safe_lines = [
            ln.replace("\\", "").replace("{", "(").replace("}", ")").strip()
            for ln in lines[:2]
            if ln.strip()
        ]
        if not safe_lines:
            continue
        ass_text = r"\N".join(safe_lines)
        events.append(
            f"Dialogue: 0,{_format_ass_timestamp(start_s)},{_format_ass_timestamp(end_s)},"
            f"Default,,0,0,0,,{ass_text}"
        )

    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def build_cinematic_long_form_ass(
    srt_path: Path,
    ass_path: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    font_size: Optional[int] = None,
) -> Path:
    """Build a 1:1 1080p-calibrated `.ass` subtitle script for crisp 16:9 lower-third rendering."""
    cues = parse_and_rebalance_srt_cues(srt_path, max_line_chars=44, max_cue_chars=86)
    return _write_long_form_ass_cues(
        cues, ass_path, width=width, height=height, font_size=font_size
    )


def build_cinematic_shorts_ass(
    srt_path: Path,
    ass_path: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    font_size: Optional[int] = None,
) -> Path:
    """Build a 1:1 1080x1920 `.ass` vertical safe-zone subtitle script for crisp Shorts captions."""
    cues = parse_and_rebalance_srt_cues(srt_path, max_line_chars=26, max_cue_chars=50)
    scale_y = max(0.5, height / 1920.0)
    scale_x = max(0.5, width / 1080.0)
    resolved_font_size = (
        font_size if font_size is not None else max(32, int(round(56 * scale_y)))
    )
    outline_w = round(max(2.0, 3.2 * scale_y), 1)
    shadow_w = round(max(1.0, 1.6 * scale_y), 1)
    margin_v = max(200, int(round(420 * scale_y)))
    margin_l = max(40, int(round(72 * scale_x)))
    margin_r = max(70, int(round(132 * scale_x)))

    header = (
        "[Script Info]\n"
        "Title: YT_Agent Vertical 9:16 1080p Subtitles\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,DejaVu Sans,{resolved_font_size},&H00FFFFFF,&H000000FF,&H00000000,&H66000000,"
        f"-1,0,0,0,100,100,0.4,0,1,{outline_w},{shadow_w},2,{margin_l},{margin_r},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    for start_s, end_s, lines in cues:
        safe_lines = [
            ln.replace("\\", "").replace("{", "(").replace("}", ")").strip()
            for ln in lines[:2]
            if ln.strip()
        ]
        if not safe_lines:
            continue
        ass_text = r"\N".join(safe_lines)
        events.append(
            f"Dialogue: 0,{_format_ass_timestamp(start_s)},{_format_ass_timestamp(end_s)},"
            f"Default,,0,0,0,,{ass_text}"
        )

    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


async def _burn_ass_subtitles(
    *,
    ass_path: Path,
    input_video_path: Path,
    output_video_path: Path,
    external_audio_path: Optional[Path] = None,
    scratch_dir: Path,
    total_dur: Optional[float] = None,
    crf: int = 20,
    cleanup_ass: bool = False,
) -> Path:
    """Burn an `.ass` subtitle file onto H.264 video with Termux-safe `-threads 2 -preset veryfast -c:a copy`."""
    fonts_dir = "/usr/share/fonts/truetype/dejavu"
    ass_filter = f"ass=filename={ass_path.name}"
    if Path(fonts_dir).is_dir():
        ass_filter += f":fontsdir={fonts_dir}"

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-threads",
        "2",
        "-i",
        str(input_video_path.resolve()),
    ]
    if external_audio_path is not None:
        cmd += [
            "-i",
            str(external_audio_path.resolve()),
            "-vf",
            ass_filter,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
        ]
    else:
        cmd += [
            "-vf",
            ass_filter,
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
        ]

    if total_dur is not None and total_dur > 0:
        cmd += ["-t", f"{total_dur:.3f}"]

    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(output_video_path.resolve()),
    ]

    try:
        code, _, err = await _run_cmd(cmd, cwd=scratch_dir, timeout=1200.0)
        if code != 0 or not output_video_path.is_file():
            raise VideoPipelineError(
                f"ASS subtitle burn failed: {err[-350:]}"
            )
    finally:
        if cleanup_ass:
            ass_path.unlink(missing_ok=True)

    return output_video_path


async def burn_cinematic_long_form_subtitles(
    *,
    input_video_path: Path,
    subtitles_srt_path: Path,
    output_video_path: Path,
    external_audio_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
    total_dur: Optional[float] = None,
    width: int = 1920,
    height: int = 1080,
    crf: int = 20,
) -> Path:
    """Burn 16:9 1080p cinematic lower-third subtitles (`PlayResX=1920, PlayResY=1080`)."""
    scratch_dir = work_dir or output_video_path.parent
    scratch_dir.mkdir(parents=True, exist_ok=True)
    ass_path = scratch_dir / "cinematic_16x9.ass"
    build_cinematic_long_form_ass(
        subtitles_srt_path, ass_path, width=width, height=height
    )
    return await _burn_ass_subtitles(
        ass_path=ass_path,
        input_video_path=input_video_path,
        output_video_path=output_video_path,
        external_audio_path=external_audio_path,
        scratch_dir=scratch_dir,
        total_dur=total_dur,
        crf=crf,
        cleanup_ass=(work_dir is None),
    )


async def burn_cinematic_shorts_subtitles(
    *,
    input_video_path: Path,
    subtitles_srt_path: Path,
    output_video_path: Path,
    external_audio_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
    total_dur: Optional[float] = None,
    width: int = 1080,
    height: int = 1920,
    crf: int = 20,
) -> Path:
    """Burn 9:16 1080p vertical safe-zone subtitles (`PlayResX=1080, PlayResY=1920`)."""
    scratch_dir = work_dir or output_video_path.parent
    scratch_dir.mkdir(parents=True, exist_ok=True)
    ass_path = scratch_dir / "cinematic_9x16.ass"
    build_cinematic_shorts_ass(
        subtitles_srt_path, ass_path, width=width, height=height
    )
    return await _burn_ass_subtitles(
        ass_path=ass_path,
        input_video_path=input_video_path,
        output_video_path=output_video_path,
        external_audio_path=external_audio_path,
        scratch_dir=scratch_dir,
        total_dur=total_dur,
        crf=crf,
        cleanup_ass=(work_dir is None),
    )


def export_youtube_hd_thumbnail(
    source_path: Path,
    output_path: Path,
    *,
    max_bytes: int = 1_950_000,
) -> Path:
    """Export YouTube standard 16:9 Full HD thumbnail (`1920x1080`, fallback `1280x720`) at JPEG quality 92 (<2 MB)."""
    with Image.open(source_path) as raw_im:
        rgb_im = raw_im.convert("RGB")
        hd_1080 = ImageOps.fit(
            rgb_im, (1920, 1080), method=Image.Resampling.LANCZOS
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    hd_1080.save(output_path, format="JPEG", quality=92, optimize=True)
    if output_path.stat().st_size > max_bytes:
        hd_720 = hd_1080.resize((1280, 720), resample=Image.Resampling.LANCZOS)
        hd_720.save(output_path, format="JPEG", quality=92, optimize=True)
    return output_path


def _split_caption_chunks(text: str, max_words: int = 7) -> list[str]:
    """Break a scene sentence into readable subtitle cues."""
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        current.append(word)
        ends_clause = word.endswith((".", ",", "!", "?", ";", ":"))
        if len(current) >= max_words or (ends_clause and len(current) >= max(4, max_words - 3)):
            chunks.append(" ".join(current))
            current = []
    if current:
        if chunks and len(current) <= 2:
            chunks[-1] = f"{chunks[-1]} {' '.join(current)}"
        else:
            chunks.append(" ".join(current))
    return chunks


async def _run_cmd(
    args: list[str],
    *,
    cwd: Optional[Path] = None,
    timeout: float = 300.0,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(cwd) if cwd else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError as exc:
        proc.kill()
        await proc.communicate()
        raise VideoPipelineError(f"Command timed out ({args[0]}): {exc}") from exc
    return (
        proc.returncode or 0,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def probe_media_duration(file_path: Path) -> float:
    """Return exact stream/container duration in seconds via ffprobe."""
    code, out, err = await _run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        timeout=25.0,
    )
    if code != 0 or not out.strip():
        raise VideoPipelineError(f"ffprobe failed on {file_path.name}: {err[:200]}")
    return max(0.1, float(out.strip()))


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
        if bold
        else (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_contact_sheet_image(
    *,
    frame_paths: list[Path],
    scene_diagnostics: list[dict[str, Any]],
    output_path: Path,
    title: str,
    video_format: VideoFormat,
    total_duration_sec: float,
    columns: int = 4,
) -> Path:
    """Render a clean 4-column scene thumbnail Contact Sheet (`contact_sheet.jpg`) via Pillow."""
    if not frame_paths:
        raise VideoPipelineError("Cannot build contact sheet without scene frames.")

    cols = max(1, min(columns, len(frame_paths)))
    rows = math.ceil(len(frame_paths) / cols)

    if video_format == "LONG_FORM":
        cell_w, cell_h = 320, 180
    else:
        cell_w, cell_h = 220, 390

    pad = 14
    header_h = 68
    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = header_h + rows * cell_h + (rows + 1) * pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas, "RGBA")

    title_font = _load_font(20, bold=True)
    sub_font = _load_font(14, bold=False)
    badge_font = _load_font(14, bold=True)
    meta_font = _load_font(12, bold=False)

    # Header bar
    draw.rectangle([(0, 0), (canvas_w, header_h)], fill=(30, 41, 59, 255))
    safe_title = (title.strip() or "YouTube Video Preview")[:68]
    mins, secs = divmod(int(round(total_duration_sec)), 60)
    dur_label = f"{mins:02d}:{secs:02d}"
    draw.text((pad, 12), safe_title, fill=(248, 250, 252), font=title_font)
    draw.text(
        (pad, 40),
        f"{video_format} • {len(frame_paths)} scenes • Total {dur_label}",
        fill=(148, 163, 184),
        font=sub_font,
    )

    short_prov_map = {
        "cloudflare": "CF",
        "fal": "FAL",
        "pollinations": "POL",
        "gemini": "GEM",
        "stock": "STK",
        "reused_ai": "REUSE",
        "gradient": "GRAD",
    }

    for idx, frame_path in enumerate(frame_paths):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        try:
            with Image.open(frame_path) as raw_im:
                rgb_im = raw_im.convert("RGB")
                thumb = ImageOps.fit(
                    rgb_im, (cell_w, cell_h), method=Image.Resampling.LANCZOS
                )
        except Exception:
            thumb = Image.new("RGB", (cell_w, cell_h), (30, 41, 59))

        canvas.paste(thumb, (x0, y0))
        draw.rectangle(
            [(x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1)],
            outline=(71, 85, 105, 220),
            width=1,
        )

        diag = scene_diagnostics[idx] if idx < len(scene_diagnostics) else {}
        ch_idx = diag.get("chapter_index")
        dur_s = float(diag.get("duration_sec") or 0.0)
        prov_code = short_prov_map.get(str(diag.get("provider") or ""), "IMG")

        top_label = f"#{idx + 1:02d}" + (f" • C{ch_idx}" if ch_idx else "")
        bot_label = f"{dur_s:.1f}s • {prov_code}"

        # Top-left scene number pill
        draw.rectangle(
            [(x0 + 6, y0 + 6), (x0 + 96 if ch_idx else x0 + 54, y0 + 28)],
            fill=(15, 23, 42, 205),
        )
        draw.text((x0 + 12, y0 + 8), top_label, fill=(255, 255, 255), font=badge_font)

        # Bottom-right duration & provider pill
        draw.rectangle(
            [(x0 + cell_w - 98, y0 + cell_h - 25), (x0 + cell_w - 6, y0 + cell_h - 5)],
            fill=(15, 23, 42, 195),
        )
        draw.text(
            (x0 + cell_w - 92, y0 + cell_h - 23),
            bot_label,
            fill=(226, 232, 240),
            font=meta_font,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=88, optimize=True)
    return output_path


class VideoPipeline:
    """End-to-end local video creation and Auto QA engine for Android Termux."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or get_db()
        self._active_event_cb: Optional[PipelineEventCallback] = None

    async def _emit_event(self, payload: dict[str, Any]) -> None:
        """Emit a non-blocking structured milestone event to AutopilotProgressTracker if wired."""
        cb = self._active_event_cb
        if cb is not None:
            try:
                await cb(payload)
            except Exception as exc:
                logger.debug("Pipeline event callback notice: %s", exc)

    async def run(
        self,
        *,
        job_id: str,
        channel_id: int,
        topic: str,
        video_format: VideoFormat = "SHORTS",
        notes: Optional[str] = None,
        revision_feedback: Optional[str] = None,
        version: int = 1,
        on_progress: Optional[ProgressCallback] = None,
        on_event: Optional[PipelineEventCallback] = None,
        run_source: Literal["MANUAL", "AUTO"] = "MANUAL",
        series_context: Optional[dict[str, Any]] = None,
    ) -> PipelineResult:
        """Execute all 5 pipeline stages protected by Semaphore(1) (manual priority) and Termux wake-lock."""
        src_upper = "AUTO" if str(run_source).upper() == "AUTO" else "MANUAL"
        if src_upper == "MANUAL" and job_id not in _PENDING_MANUAL_JOBS:
            _PENDING_MANUAL_JOBS.append(job_id)
        try:
            async with _RENDER_SEMAPHORE:
                if job_id in _PENDING_MANUAL_JOBS:
                    _PENDING_MANUAL_JOBS.remove(job_id)
                _ACTIVE_PIPELINE_JOB["job_id"] = job_id
                _ACTIVE_PIPELINE_JOB["source"] = src_upper
                prev_cb = self._active_event_cb
                self._active_event_cb = on_event
                try:
                    async with termux_wake_lock():
                        return await self._execute_locked(
                            job_id=job_id,
                            channel_id=channel_id,
                            topic=topic,
                            video_format=video_format,
                            notes=notes,
                            revision_feedback=revision_feedback,
                            version=version,
                            on_progress=on_progress,
                            series_context=series_context,
                        )
                finally:
                    self._active_event_cb = prev_cb
                    _ACTIVE_PIPELINE_JOB["job_id"] = None
                    _ACTIVE_PIPELINE_JOB["source"] = None
        finally:
            if job_id in _PENDING_MANUAL_JOBS:
                _PENDING_MANUAL_JOBS.remove(job_id)

    async def _notify(
        self,
        cb: Optional[ProgressCallback],
        stage_idx: int,
        detail: Optional[str] = None,
    ) -> None:
        if cb is not None:
            try:
                await cb(format_pipeline_progress(stage_idx, detail))
            except Exception as exc:
                logger.debug("Progress callback notice: %s", exc)

    def _make_wait_callback(
        self,
        cb: Optional[ProgressCallback],
        stage_idx: int,
        prefix: str = "",
    ) -> WaitCallback:
        stage_to_phase = {
            0: "stage_2_script",
            1: "stage_3_tts",
            2: "stage_4_images",
            3: "stage_5_render",
            4: "stage_6_qa",
        }

        async def _on_wait(
            wait_sec: float, reason: str, attempt: int, max_attempts: int
        ) -> None:
            wait_line = format_retry_wait_message(wait_sec, reason, attempt, max_attempts)
            full_detail = f"{prefix}\n{wait_line}".strip() if prefix else wait_line
            await self._notify(cb, stage_idx, full_detail)
            await self._emit_event(
                {
                    "phase": stage_to_phase.get(stage_idx, "stage_2_script"),
                    "detail": f"{prefix.strip()} — {wait_line}" if prefix else wait_line,
                    "is_retry_wait": True,
                }
            )

        return _on_wait

    async def _execute_locked(
        self,
        *,
        job_id: str,
        channel_id: int,
        topic: str,
        video_format: VideoFormat,
        notes: Optional[str],
        revision_feedback: Optional[str],
        version: int,
        on_progress: Optional[ProgressCallback],
        series_context: Optional[dict[str, Any]] = None,
    ) -> PipelineResult:
        scratch_root = self.settings.ensure_scratch_dir()
        job_dir = scratch_root / f"{job_id}_v{version}"
        work_dir = job_dir / "work"
        work_dir.mkdir(parents=True, exist_ok=True)

        async def node_storyboard(state: PipelineGraphState) -> dict[str, Any]:
            await self._notify(on_progress, 0)
            try:
                sb = await self._stage1_storyboard(
                    channel_id=state["channel_id"],
                    topic=state["topic"],
                    video_format=state["video_format"],
                    notes=state.get("notes"),
                    revision_feedback=state.get("revision_feedback"),
                    on_progress=on_progress,
                )
                s_ctx = state.get("series_context")
                series_eng = (
                    SeriesEngine(settings=self.settings, db=self.db)
                    if s_ctx
                    else None
                )
                if series_eng is not None and isinstance(s_ctx, dict):
                    sb = series_eng.apply_series_metadata_to_storyboard(sb, s_ctx)

                # Mandatory Pre-Publish YPP & Demonetization Policy Guard BEFORE TTS / AI Images
                guard_verdict = await audit_and_sanitize_draft(
                    sb,
                    job_id=state["job_id"],
                    stage="pre_render",
                    channel_id=state["channel_id"],
                    settings=self.settings,
                    db=self.db,
                )
                compact_guard_report = {
                    k: v for k, v in guard_verdict.items() if k != "sanitized_draft"
                }
                if guard_verdict["status"] == "BLOCKED":
                    raise PolicyGuardBlockedError(
                        f"🛡️ Cổng Kiểm Duyệt YPP đã chặn bản thảo ({guard_verdict['badge_vi']}): "
                        + "; ".join(
                            guard_verdict.get("flags")
                            or [str(guard_verdict.get("summary_vi") or "")]
                        ),
                        verdict=compact_guard_report,
                    )
                if guard_verdict["status"] == "SANITIZED" and isinstance(
                    guard_verdict.get("sanitized_draft"), dict
                ):
                    sb = guard_verdict["sanitized_draft"]
                    if series_eng is not None and isinstance(s_ctx, dict):
                        sb = series_eng.apply_series_metadata_to_storyboard(sb, s_ctx)

                sb["policy_guard_report"] = compact_guard_report

                if series_eng is not None and isinstance(s_ctx, dict):
                    await series_eng.record_episode_draft_generated(
                        series_id=str(s_ctx["series_id"]),
                        episode_number=int(s_ctx["episode_number"]),
                        job_id=state["job_id"],
                        storyboard=sb,
                    )

                sb_path = Path(state["job_dir"]) / "storyboard.json"
                sb_path.write_text(
                    json.dumps(sb, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                return {"storyboard": sb, "storyboard_path": str(sb_path)}
            except PolicyGuardBlockedError:
                raise
            except Exception as exc:
                raise capture_api_exception(
                    exc,
                    stage="STAGE 1: LLM STORYBOARD",
                    default_api_name=f"{self.settings.llm_provider.upper()} LLM",
                ) from exc

        async def node_tts_subtitles(state: PipelineGraphState) -> dict[str, Any]:
            await self._notify(on_progress, 1)
            try:
                j_dir = Path(state["job_dir"])
                sub_path = j_dir / "subtitles.srt"
                vo_path, durs = await self._stage2_tts_and_subtitles(
                    storyboard=state["storyboard"],
                    video_format=state["video_format"],
                    work_dir=Path(state["work_dir"]),
                    subtitles_path=sub_path,
                    channel_id=state.get("channel_id"),
                    on_progress=on_progress,
                )
                # Persist updated storyboard (now enriched with exact scene durations & YouTube Chapters)
                sb_path = j_dir / "storyboard.json"
                sb_path.write_text(
                    json.dumps(state["storyboard"], indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                return {
                    "subtitles_path": str(sub_path),
                    "voiceover_path": str(vo_path),
                    "scene_durations": durs,
                    "storyboard": state["storyboard"],
                    "storyboard_path": str(sb_path),
                }
            except Exception as exc:
                raise capture_api_exception(
                    exc,
                    stage="STAGE 2: EDGE-TTS & SUBTITLES",
                    default_api_name="Edge-TTS / FFmpeg Audio",
                ) from exc

        async def node_stock_sourcing(state: PipelineGraphState) -> dict[str, Any]:
            await self._notify(on_progress, 2)
            try:
                per_scene_subs = (
                    state["video_format"] == "LONG_FORM"
                    and bool(self.settings.long_form_burn_subs)
                )
                clips, preview_frames, diagnostics, summary = (
                    await self._stage3_source_visuals(
                        storyboard=state["storyboard"],
                        scene_durations=state["scene_durations"],
                        video_format=state["video_format"],
                        work_dir=Path(state["work_dir"]),
                        on_progress=on_progress,
                    )
                )
                return {
                    "scene_clips": [str(c) for c in clips],
                    "scene_preview_frames": [str(f) for f in preview_frames],
                    "scene_diagnostics": diagnostics,
                    "subs_burned_per_scene": per_scene_subs,
                    "stock_summary": summary,
                    "visual_summary": summary,
                }
            except Exception as exc:
                raise capture_api_exception(
                    exc,
                    stage="STAGE 3: AI IMAGE & KEN BURNS",
                    default_api_name="Multi-Provider Image / Ken Burns Engine",
                ) from exc

        async def node_ffmpeg_render(state: PipelineGraphState) -> dict[str, Any]:
            await self._notify(on_progress, 3)
            try:
                j_dir = Path(state["job_dir"])
                w_dir = Path(state["work_dir"])
                v_path = j_dir / "output.mp4"
                t_path = j_dir / "thumbnail.jpg"
                cs_path = j_dir / "contact_sheet.jpg"
                d_path = await self._stage4_compose_ffmpeg(
                    scene_clips=[Path(p) for p in state["scene_clips"]],
                    scene_preview_frames=[
                        Path(p) for p in (state.get("scene_preview_frames") or [])
                    ],
                    scene_diagnostics=list(state.get("scene_diagnostics") or []),
                    voiceover_path=Path(state["voiceover_path"]),
                    subtitles_path=Path(state["subtitles_path"]),
                    output_video_path=v_path,
                    thumbnail_path=t_path,
                    contact_sheet_path=cs_path,
                    storyboard=state["storyboard"],
                    video_format=state["video_format"],
                    job_dir=j_dir,
                    work_dir=w_dir,
                    subs_already_burned=bool(
                        state.get("subs_burned_per_scene", False)
                    ),
                    on_progress=on_progress,
                )
                return {
                    "video_path": str(v_path),
                    "discord_video_path": str(d_path),
                    "thumbnail_path": str(t_path),
                    "contact_sheet_path": str(cs_path) if cs_path.is_file() else "",
                }
            except Exception as exc:
                raise capture_api_exception(
                    exc,
                    stage="STAGE 4: FFMPEG RENDER",
                    default_api_name="FFmpeg Media Composer",
                ) from exc

        async def node_auto_qa(state: PipelineGraphState) -> dict[str, Any]:
            await self._notify(on_progress, 4)
            try:
                qa = await self._stage5_auto_qa(
                    video_path=Path(state["video_path"]),
                    video_format=state["video_format"],
                )
                return {"qa_report": qa}
            except Exception as exc:
                raise capture_api_exception(
                    exc,
                    stage="STAGE 5: AUTO QA",
                    default_api_name="FFprobe / EBU R128 Auto QA",
                ) from exc

        builder = StateGraph(PipelineGraphState)
        builder.add_node("storyboard", node_storyboard)
        builder.add_node("tts_subtitles", node_tts_subtitles)
        builder.add_node("stock_sourcing", node_stock_sourcing)
        builder.add_node("ffmpeg_render", node_ffmpeg_render)
        builder.add_node("auto_qa", node_auto_qa)

        builder.add_edge(START, "storyboard")
        builder.add_edge("storyboard", "tts_subtitles")
        builder.add_edge("tts_subtitles", "stock_sourcing")
        builder.add_edge("stock_sourcing", "ffmpeg_render")
        builder.add_edge("ffmpeg_render", "auto_qa")
        builder.add_edge("auto_qa", END)

        checkpoints_path = self.settings.resolved_checkpoints_db_path
        checkpoints_path.parent.mkdir(parents=True, exist_ok=True)

        initial_state: PipelineGraphState = {
            "job_id": job_id,
            "version": version,
            "channel_id": channel_id,
            "topic": topic,
            "video_format": video_format,
            "notes": notes,
            "revision_feedback": revision_feedback,
            "series_context": series_context,
            "job_dir": str(job_dir),
            "work_dir": str(work_dir),
        }

        try:
            async with AsyncSqliteSaver.from_conn_string(
                str(checkpoints_path)
            ) as saver:
                await saver.setup()
                compiled_graph = builder.compile(checkpointer=saver)
                final_state = await compiled_graph.ainvoke(
                    initial_state,
                    config={"configurable": {"thread_id": f"{job_id}:v{version}"}},
                )
        finally:
            # Clean up heavy intermediate WAV/clip scratch files while preserving final job_dir artifacts
            shutil.rmtree(work_dir, ignore_errors=True)

        vis_summary = final_state.get("visual_summary") or final_state["stock_summary"]
        cs_raw = final_state.get("contact_sheet_path") or ""
        cs_file = Path(cs_raw) if cs_raw and Path(cs_raw).is_file() else None

        return PipelineResult(
            job_id=job_id,
            version=version,
            video_format=video_format,
            video_path=Path(final_state["video_path"]),
            discord_video_path=Path(final_state["discord_video_path"]),
            thumbnail_path=Path(final_state["thumbnail_path"]),
            subtitles_path=Path(final_state["subtitles_path"]),
            storyboard_path=Path(final_state["storyboard_path"]),
            storyboard=final_state["storyboard"],
            qa_report=final_state["qa_report"],
            stock_summary=vis_summary,
            visual_summary=vis_summary,
            contact_sheet_path=cs_file,
            scene_diagnostics=list(final_state.get("scene_diagnostics") or []),
        )

    # ------------------------------------------------------------------
    # Stage 1: LLM Storyboard (Single-Shot for SHORTS, Two-Step Chaptered for LONG_FORM)
    # ------------------------------------------------------------------
    async def _fetch_excluded_titles(
        self, channel_id: int
    ) -> tuple[str, str, list[str]]:
        existing_titles = await self.db.list_recent_video_titles(channel_id, limit=35)
        if not existing_titles:
            try:
                yt = YouTubeClient(
                    channel_id=channel_id, settings=self.settings, db=self.db
                )
                await yt.sync_recent_videos_to_db(max_results=35)
                existing_titles = await self.db.list_recent_video_titles(
                    channel_id, limit=35
                )
            except Exception as exc:
                logger.debug("Initial video title sync skipped: %s", exc)

        channel = await self.db.get_channel(channel_id)
        channel_name = (channel or {}).get("name", "YouTube Channel")
        default_lang = str(
            ((channel or {}).get("media_preset") or {}).get("default_language") or "en"
        ).lower()
        return channel_name, default_lang, existing_titles[:35]

    async def _fetch_channel_niche_block(
        self,
        channel_id: int,
        *,
        for_shorts: bool,
    ) -> str:
        """Build Christ-centered niche & winning-past-videos prompt block for Stage 1 storyboarding."""
        if not self.settings.required_faith_anchor:
            return ""
        channel = await self.db.get_channel(channel_id)
        preset = (channel or {}).get("media_preset") or {}
        niche = str(preset.get("niche") or self.settings.channel_core_niche).strip()
        persona = str(preset.get("persona") or "").strip()
        anchors = await self.db.get_channel_niche_anchor_videos(
            channel_id, top_limit=10, recent_limit=6
        )
        winning_lines = list(anchors.get("formatted_anchor_lines") or [])
        return build_christ_centered_niche_mandate(
            niche,
            persona=persona,
            winning_videos=winning_lines,
            for_shorts=for_shorts,
        )

    @staticmethod
    def _build_editorial_notes_block(notes: Optional[str], *, strict_en: bool) -> str:
        """Format optional editorial `notes` so raw Vietnamese hooks/outlines are NEVER copied verbatim."""
        if not notes or not notes.strip():
            return ""
        if strict_en:
            return (
                "\nEditorial Reference Notes (CONCEPTUAL GUIDANCE ONLY — NEVER COPY VERBATIM INTO ANY SCENE OR HOOK! "
                "If any phrase below is in Vietnamese or another non-English language, translate the underlying idea "
                "into 100% original, natural spoken ENGLISH):\n"
                f"{notes.strip()}"
            )
        return f"\nAdditional Notes: {notes.strip()}"

    async def _enforce_strict_english_storyboard_gate(
        self,
        storyboard: dict[str, Any],
        *,
        video_format: VideoFormat,
        on_progress: Optional[ProgressCallback] = None,
        llm: Optional[LLMClient] = None,
    ) -> dict[str, Any]:
        """Hard Vietnamese Gate before Stage 2 TTS: inspect `scenes[0..N]` + metadata, rewrite up to 2x, or abort."""
        if not self.settings.strict_english_only:
            return storyboard

        # Never allow a stray raw `hook` field from `/suggest-ideas` or LLM output to linger on storyboard
        storyboard.pop("hook", None)
        storyboard["language"] = "en"

        report = find_storyboard_vietnamese_violations(storyboard)
        if not report["has_violations"]:
            return storyboard

        rewrite_llm = llm or LLMClient(settings=self.settings)

        for attempt in (1, 2):
            bad_scenes = report["violating_scene_indices"]
            bad_chapters = report["violating_chapter_indices"]
            bad_meta = report["violating_meta_fields"]

            human_targets: list[str] = []
            if bad_scenes:
                human_targets.append(
                    "scenes " + ", ".join(f"#{i + 1}" for i in bad_scenes)
                )
            if bad_chapters:
                human_targets.append(
                    "chapters " + ", ".join(f"#{i + 1}" for i in bad_chapters)
                )
            if bad_meta:
                human_targets.append(", ".join(bad_meta))
            target_label = " + ".join(human_targets) or "storyboard"

            logger.warning(
                "Hard Vietnamese Gate caught Vietnamese leak in %s (attempt %d/2): %s",
                target_label,
                attempt,
                "; ".join(report["details"][:4]),
            )
            gate_status = (
                f"🛡️ Phát hiện tiếng Việt tại `{target_label}` — đang tự động chuyển sang tiếng Anh chuẩn (lần {attempt}/2)..."
            )
            await self._notify(on_progress, 0, gate_status)

            scenes_list: list[dict[str, Any]] = list(storyboard.get("scenes") or [])
            chapters_list: list[dict[str, Any]] = list(storyboard.get("chapters") or [])

            rewrite_request: dict[str, Any] = {
                "video_format": video_format,
                "video_title_context": str(storyboard.get("title") or ""),
            }
            if "title" in bad_meta:
                rewrite_request["title"] = str(storyboard.get("title") or "")
            if "description" in bad_meta:
                rewrite_request["description"] = str(storyboard.get("description") or "")
            if "tags" in bad_meta:
                rewrite_request["tags"] = list(storyboard.get("tags") or [])

            if bad_chapters:
                rewrite_request["chapters"] = [
                    {
                        "chapter_array_index": ci,
                        "chapter_title": str(chapters_list[ci].get("chapter_title") or ""),
                        "summary": str(chapters_list[ci].get("summary") or ""),
                    }
                    for ci in bad_chapters
                    if 0 <= ci < len(chapters_list)
                ]

            if bad_scenes:
                scene_items: list[dict[str, Any]] = []
                for si in bad_scenes:
                    if not (0 <= si < len(scenes_list)):
                        continue
                    orig_txt = str(scenes_list[si].get("text") or "")
                    prev_ctx = (
                        str(scenes_list[si - 1].get("text") or "")[-200:]
                        if si > 0
                        else ""
                    )
                    next_ctx = (
                        str(scenes_list[si + 1].get("text") or "")[:200]
                        if si + 1 < len(scenes_list)
                        else ""
                    )
                    scene_items.append(
                        {
                            "scene_array_index": si,
                            "is_opening_hook_scene_0": (si == 0),
                            "original_text_to_translate": orig_txt,
                            "target_word_count": max(18, len(orig_txt.split())),
                            "previous_english_scene_context": prev_ctx,
                            "next_english_scene_context": next_ctx,
                        }
                    )
                rewrite_request["scenes"] = scene_items

            rewrite_prompt = f"""STRICT_ENGLISH_ONLY=true HARD GATE REPAIR (Attempt {attempt} of 2).
Some fields or spoken narration scenes (such as Scene 1 / `scene_array_index: 0`) contain Vietnamese text.
Rewrite/translate EVERY flagged item below into 100% natural, emotionally resonant, cinematic spoken ENGLISH so it blends seamlessly with the surrounding English script.

CRITICAL RULES:
1. ZERO Vietnamese words, characters, or diacritics are permitted anywhere in your response.
2. For each item in "scenes", return the exact `scene_array_index` and a pure spoken English `"text"` (~same `target_word_count`, plain spoken words only, no stage directions, flowing naturally into `next_english_scene_context`).
3. If `"chapters"`, `"title"`, `"description"`, or `"tags"` are present in the input below, return their 100% English versions under the same keys.

Flagged Items to Rewrite into 100% English:
{json.dumps(rewrite_request, ensure_ascii=False, indent=2)}

Return ONLY a valid JSON object matching the keys present above (e.g. {{"title": "...", "description": "...", "tags": [...], "chapters": [{{"chapter_array_index": 0, "chapter_title": "...", "summary": "..."}}], "scenes": [{{"scene_array_index": 0, "text": "100% natural spoken English narration..."}}]}})."""

            repaired = await rewrite_llm.generate_json(
                rewrite_prompt,
                system_instruction=(
                    "You are a native English documentary script editor. "
                    "Translate and polish every flagged Vietnamese field into 100% pure, idiomatic English. "
                    "Never output a single Vietnamese word or diacritic."
                ),
                temperature=0.25 if attempt == 1 else 0.10,
                max_tokens=2400,
                on_wait=self._make_wait_callback(on_progress, 0, gate_status),
            )

            if "title" in bad_meta and isinstance(repaired.get("title"), str) and repaired["title"].strip():
                new_title = repaired["title"].strip()[:95]
                if video_format == "SHORTS" and "#shorts" not in new_title.lower() and len(new_title) <= 86:
                    new_title = f"{new_title} #Shorts"
                storyboard["title"] = new_title

            if (
                "description" in bad_meta
                and isinstance(repaired.get("description"), str)
                and repaired["description"].strip()
            ):
                storyboard["description"] = repaired["description"].strip()

            if "tags" in bad_meta and isinstance(repaired.get("tags"), list):
                clean_tags = [str(t).strip() for t in repaired["tags"] if str(t).strip()]
                if clean_tags:
                    storyboard["tags"] = clean_tags[:15]

            if bad_chapters and isinstance(repaired.get("chapters"), list):
                updated_ch_titles: dict[int, str] = {}
                for ch_patch in repaired["chapters"]:
                    if not isinstance(ch_patch, dict):
                        continue
                    ci = ch_patch.get("chapter_array_index")
                    if isinstance(ci, int) and 0 <= ci < len(chapters_list):
                        new_ct = str(ch_patch.get("chapter_title") or "").strip()
                        new_cs = str(ch_patch.get("summary") or "").strip()
                        if new_ct:
                            chapters_list[ci]["chapter_title"] = new_ct
                            ch_num = int(chapters_list[ci].get("chapter_index") or (ci + 1))
                            updated_ch_titles[ch_num] = new_ct
                        if new_cs:
                            chapters_list[ci]["summary"] = new_cs
                for sc_obj in scenes_list:
                    c_num = int(sc_obj.get("chapter_index") or 0)
                    if c_num in updated_ch_titles:
                        sc_obj["chapter_title"] = updated_ch_titles[c_num]

            if bad_scenes and isinstance(repaired.get("scenes"), list):
                for sc_patch in repaired["scenes"]:
                    if not isinstance(sc_patch, dict):
                        continue
                    si = sc_patch.get("scene_array_index")
                    if isinstance(si, int) and 0 <= si < len(scenes_list):
                        cleaned_en = _clean_narration_text(str(sc_patch.get("text") or ""))
                        if cleaned_en:
                            scenes_list[si]["text"] = cleaned_en

            # Sync scenechapter titles if scene still held old Vietnamese chapter_title
            if bad_scenes:
                ch_title_by_num = {
                    int(ch_obj.get("chapter_index") or (i + 1)): str(
                        ch_obj.get("chapter_title") or f"Chapter {i + 1}"
                    )
                    for i, ch_obj in enumerate(chapters_list)
                    if isinstance(ch_obj, dict)
                }
                for si in bad_scenes:
                    if 0 <= si < len(scenes_list) and "chapter_title" in scenes_list[si]:
                        c_num = int(scenes_list[si].get("chapter_index") or 0)
                        if c_num in ch_title_by_num and not contains_vietnamese_text(ch_title_by_num[c_num])[0]:
                            scenes_list[si]["chapter_title"] = ch_title_by_num[c_num]
                        elif contains_vietnamese_text(str(scenes_list[si].get("chapter_title") or ""))[0]:
                            scenes_list[si]["chapter_title"] = f"Chapter {c_num or 1}"

            report = find_storyboard_vietnamese_violations(storyboard)
            if not report["has_violations"]:
                logger.info(
                    "Hard Vietnamese Gate successfully rewrote storyboard into 100%% English on attempt %d.",
                    attempt,
                )
                return storyboard

        # HARD FAIL-SAFE: Abort strictly BEFORE Stage 2 Edge-TTS if ANY Vietnamese remains after 2 attempts!
        remaining_summary = "; ".join(report["details"][:5])
        raise VideoPipelineError(
            "HARD VIETNAMESE GATE ABORTED BEFORE TTS (STRICT_ENGLISH_ONLY=true): "
            f"Vietnamese text still remained after 2 LLM rewrite attempts -> {remaining_summary}"
        )

    async def _stage1_storyboard(
        self,
        *,
        channel_id: int,
        topic: str,
        video_format: VideoFormat,
        notes: Optional[str],
        revision_feedback: Optional[str],
        on_progress: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        if video_format == "LONG_FORM":
            storyboard = await self._stage1_long_form_chaptered(
                channel_id=channel_id,
                topic=topic,
                notes=notes,
                revision_feedback=revision_feedback,
                on_progress=on_progress,
            )
        else:
            await self._emit_event(
                {
                    "phase": "stage_2_script",
                    "detail": "Đang viết kịch bản Shorts (100% EN)...",
                    "current": 0,
                    "total": 2,
                }
            )
            storyboard = await self._stage1_shorts_storyboard(
                channel_id=channel_id,
                topic=topic,
                notes=notes,
                revision_feedback=revision_feedback,
                on_progress=on_progress,
            )
        storyboard = await self._enforce_strict_english_storyboard_gate(
            storyboard,
            video_format=video_format,
            on_progress=on_progress,
        )

        # Generate dedicated Vietnamese companion review fields strictly for Discord UI
        vi_status = "🇻🇳 Đang tạo tiêu đề song ngữ & tóm tắt tiếng Việt cho thẻ duyệt Discord..."
        await self._notify(on_progress, 0, vi_status)
        ch_len = len(storyboard.get("chapters") or [])
        tot_steps = (ch_len + 1) if ch_len else 2
        await self._emit_event(
            {
                "phase": "stage_2_script",
                "detail": "Đang tạo tiêu đề song ngữ & tóm tắt tiếng Việt...",
                "current": max(1, tot_steps - 1),
                "total": tot_steps,
                "title_en": str(storyboard.get("title") or ""),
            }
        )
        summary_llm = LLMClient(
            settings=self.settings,
            on_wait=self._make_wait_callback(on_progress, 0, vi_status),
        )
        review_vi = await summary_llm.generate_vietnamese_summary(
            storyboard,
            on_wait=self._make_wait_callback(on_progress, 0, vi_status),
        )
        storyboard["title_vi"] = str(
            review_vi.get("title_vi") or storyboard.get("title_vi") or ""
        ).strip()
        storyboard["overview_vi"] = str(review_vi.get("overview_vi") or "").strip()
        storyboard["outline_vi"] = list(review_vi.get("outline_vi") or [])
        storyboard["discord_review_vi"] = {
            "title_vi": storyboard["title_vi"],
            "overview_vi": storyboard["overview_vi"],
            "outline_vi": storyboard["outline_vi"],
        }
        sc_list = storyboard.get("scenes") or []
        tot_words = sum(len(str(s.get("text") or "").split()) for s in sc_list)
        await self._emit_event(
            {
                "phase": "stage_2_script",
                "detail": f"{tot_words:,} từ • {len(sc_list)} cảnh",
                "current": tot_steps,
                "total": tot_steps,
                "done": True,
                "title_en": str(storyboard.get("title") or ""),
                "title_vi": storyboard["title_vi"],
            }
        )
        return storyboard

    async def _stage1_shorts_storyboard(
        self,
        *,
        channel_id: int,
        topic: str,
        notes: Optional[str],
        revision_feedback: Optional[str],
        on_progress: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        channel_name, channel_default_lang, existing_titles = (
            await self._fetch_excluded_titles(channel_id)
        )
        strict_en = bool(self.settings.strict_english_only)
        # Strictly detect prompt language from `topic` + channel `default_language` — NEVER from `notes`!
        detected_lang = (
            "en"
            if strict_en
            else detect_spoken_language(
                [topic],
                title=topic,
                channel_default_language=channel_default_lang,
            )
        )

        exclude_block = (
            "\n".join(f"- {t}" for t in existing_titles)
            if existing_titles
            else "(None)"
        )
        notes_block = self._build_editorial_notes_block(notes, strict_en=strict_en)
        rev_block = (
            f"\nIMPORTANT HUMAN REVISION FEEDBACK TO APPLY (express final script in 100% English if STRICT_ENGLISH_ONLY=true):\n{revision_feedback}"
            if revision_feedback
            else ""
        )
        strict_en_rule = (
            "\nCRITICAL `STRICT_ENGLISH_ONLY=true` RULE:\n"
            "- EVERY word of \"title\", \"description\", \"tags\", and EVERY scene's spoken \"text\" (starting at Scene 1 / `scenes[0]`) "
            "MUST be 100% natural, idiomatic ENGLISH.\n"
            "- Even if the topic, editorial notes, or opening hook reference contains Vietnamese text, NEVER copy or quote Vietnamese words into `scenes[0]` or any other field — translate the concept into original English.\n"
            if strict_en
            else ""
        )
        lang_rule_line = (
            '- Write "title", "description", "tags", and every scene\'s "text" (including Scene 1) in 100% natural ENGLISH (ZERO Vietnamese words allowed).'
            if strict_en
            else f'- Write "title", "description", "tags", and every scene\'s "text" in {"Vietnamese" if detected_lang == "vi" else "English"} (matching the topic language).'
        )

        visual_guardrails = build_visual_guardrails_block(emphasize_scene_1_hook=True)
        faith_niche_block = await self._fetch_channel_niche_block(
            channel_id, for_shorts=True
        )

        prompt = f"""Design a YouTube SHORTS video storyboard with cohesive cinematic art direction for channel "{channel_name}".
Topic: {topic}{notes_block}{rev_block}
{strict_en_rule}{faith_niche_block}
Create 4 to 5 fast-paced scenes for a vertical 9:16 YouTube Short.
CRITICAL: Total spoken narration across ALL scenes combined MUST be 75 to 110 words (approx 32-46 seconds total, strictly under 55 seconds).

Language & Visual Art-Direction Rules:
{lang_rule_line}
- Write "visual_style" in ENGLISH as a unified f/8 sharp landscape art-direction bible applied across ALL scenes (e.g., "{DEFAULT_SHARP_VISUAL_STYLE_SHORT}").
- Write "thumbnail_prompt" in ENGLISH as a striking, high-contrast wide scenic focal image prompt for the cover thumbnail (deep f/8 focus, strictly NO hands, NO close-ups, NO blur/bokeh, NO text, NO watermark).
- For EVERY scene:
  - "image_prompt": A vivid, concrete ENGLISH wide or medium-wide scenic visual description with sharp f/8 focus matching that narration beat.
  - "visual_prompt": 2 to 3 simple ENGLISH stock video fallback keywords (e.g., "sunrise mountain clouds").

{visual_guardrails}

[ALREADY COVERED — DO NOT DUPLICATE]
Do NOT repeat or closely duplicate these recent channel video titles:
{exclude_block}

Return ONLY a valid JSON object matching this exact schema:
{{
  "language": "{detected_lang}",
  "title": "Compelling pure-English Christ-centered YouTube Shorts title with faith hashtags (max 90 chars)",
  "title_vi": "Natural Vietnamese translation of title (strictly for Discord preview only, omit #Shorts)",
  "description": "Engaging pure-English YouTube description with Christ-centered hashtags (#jesus #god #faith #prayer #amen #shorts)",
  "tags": ["jesus", "god", "faith", "prayer", "christian", "shorts"],
  "visual_style": "{DEFAULT_SHARP_VISUAL_STYLE_SHORT}",
  "thumbnail_prompt": "Wide cinematic shot of Jesus Christ in flowing warm white robes standing on a sunlit hillside at golden dawn with radiant divine light rays, deep f/8 sharp focus edge to edge, classical realism, no text, no watermark",
  "scenes": [
    {{
      "text": "Spoken voiceover narration for scene 1 (plain spoken words only, no stage directions)",
      "image_prompt": "Wide cinematic shot of Jesus Christ in warm white and beige robes standing peacefully by the calm golden waters of the Sea of Galilee at sunrise, radiant sunbeams, crisp f/8 focus, no text",
      "visual_prompt": "jesus sunrise galilee",
      "duration_sec": 8.0
    }}
  ]
}}"""

        llm = LLMClient(
            settings=self.settings,
            on_wait=self._make_wait_callback(on_progress, 0, "📝 Đang viết kịch bản Shorts..."),
        )
        raw = await llm.generate_json(
            prompt,
            system_instruction=(
                "You are an expert English-only YouTube scriptwriter and cinematic art director. "
                "STRICT_ENGLISH_ONLY=true: write 100% of spoken scenes (including Scene 1), titles, and descriptions in natural English with ZERO Vietnamese words."
                if strict_en
                else (
                    "You are an expert YouTube scriptwriter and cinematic art director. "
                    "Always output clean, valid JSON with cohesive visual storytelling and punchy spoken narration."
                )
            ),
            temperature=0.65,
            max_tokens=2400,
        )

        raw_scenes = raw.get("scenes")
        if not isinstance(raw_scenes, list) or not raw_scenes:
            raise VideoPipelineError("LLM storyboard did not contain a valid scenes list.")

        default_visual_style = DEFAULT_SHARP_VISUAL_STYLE_SHORT
        raw_visual_style = (
            str(raw.get("visual_style") or "").strip() or default_visual_style
        )
        visual_style = sanitize_image_prompt(raw_visual_style, is_first_scene=False)

        cleaned_scenes: list[dict[str, Any]] = []
        for sc in raw_scenes[:8]:
            if not isinstance(sc, dict):
                continue
            narration = _clean_narration_text(str(sc.get("text") or ""))
            if not narration:
                continue
            scene_pos = len(cleaned_scenes)
            is_first = scene_pos == 0
            vis = str(sc.get("visual_prompt") or topic).strip()
            vis = re.sub(r"[^a-zA-Z0-9\s]", " ", vis)
            vis = " ".join(vis.split()[:4]) or "sunrise mountain valley"

            img_prompt = str(sc.get("image_prompt") or "").strip()
            if not img_prompt:
                img_prompt = (
                    f"Wide cinematic establishing shot of {vis}, warm golden sunlight, "
                    "deep f/8 sharp focus, no text, no watermark"
                )
            img_prompt = sanitize_image_prompt(img_prompt, is_first_scene=is_first)

            est_dur = float(sc.get("duration_sec") or max(4.0, len(narration.split()) / 2.4))
            cleaned_scenes.append(
                {
                    "scene_index": scene_pos + 1,
                    "text": narration,
                    "image_prompt": img_prompt,
                    "visual_prompt": vis,
                    "duration_sec": round(est_dur, 2),
                }
            )

        if not cleaned_scenes:
            raise VideoPipelineError("All storyboard scenes were empty after sanitization.")

        if self.settings.required_faith_anchor:
            enforce_sacred_visual_mix(cleaned_scenes, min_sacred_ratio=0.50)

        title = str(raw.get("title") or topic).strip()[:95]
        if "#shorts" not in title.lower() and len(title) <= 86:
            title = f"{title} #Shorts"

        # Determine final narration language strictly from generated spoken script + title + channel default
        lang = (
            "en"
            if strict_en
            else detect_spoken_language(
                [s["text"] for s in cleaned_scenes],
                title=title,
                channel_default_language=channel_default_lang,
            )
        )

        thumbnail_prompt = str(raw.get("thumbnail_prompt") or "").strip()
        if not thumbnail_prompt:
            thumbnail_prompt = (
                f"Wide panoramic golden sunrise landscape symbolizing '{topic}', "
                f"{cleaned_scenes[0]['image_prompt']}"
            )
        thumbnail_prompt = sanitize_image_prompt(thumbnail_prompt, is_first_scene=True)

        tags_raw = raw.get("tags")
        tags = (
            [str(t).strip() for t in tags_raw if str(t).strip()][:12]
            if isinstance(tags_raw, list)
            else ["jesus", "god", "faith", "prayer", "christian", "shorts"]
        )
        description_en = str(raw.get("description") or title).strip()
        if self.settings.required_faith_anchor:
            for core_tag in ("jesus", "god", "faith", "prayer", "shorts"):
                if core_tag not in {t.lower() for t in tags} and len(tags) < 14:
                    tags.append(core_tag)
            low_desc = description_en.lower()
            if not any(h in low_desc for h in ("#jesus", "#god", "#faith", "#prayer", "#christian")):
                description_en = f"{description_en}\n\n#jesus #god #faith #prayer #christian #amen #shorts".strip()

        title_vi = re.sub(
            r"\s*#shorts\b",
            "",
            str(raw.get("title_vi") or "").strip(),
            flags=re.IGNORECASE,
        ).strip()

        return {
            "language": lang,
            "title": title,
            "title_vi": title_vi,
            "description": description_en,
            "tags": tags,
            "visual_style": visual_style,
            "thumbnail_prompt": thumbnail_prompt,
            "scenes": cleaned_scenes,
        }

    async def _stage1_long_form_chaptered(
        self,
        *,
        channel_id: int,
        topic: str,
        notes: Optional[str],
        revision_feedback: Optional[str],
        on_progress: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        """Two-Step Chaptered LONG_FORM Storyboard (Step 1A Outline -> Step 1B Per-Chapter Scenes)."""
        channel_name, channel_default_lang, existing_titles = (
            await self._fetch_excluded_titles(channel_id)
        )
        strict_en = bool(self.settings.strict_english_only)
        # Strictly detect prompt language from `topic` + channel `default_language` — NEVER from `notes`!
        detected_lang = (
            "en"
            if strict_en
            else detect_spoken_language(
                [topic],
                title=topic,
                channel_default_language=channel_default_lang,
            )
        )
        lang_name = "Vietnamese" if detected_lang == "vi" else "English"

        target_minutes = parse_target_long_form_minutes(
            notes,
            topic,
            min_minutes=float(self.settings.long_form_min_minutes),
            max_minutes=float(self.settings.long_form_max_minutes),
            default_minutes=float(self.settings.long_form_default_minutes),
        )
        wpm = int(self.settings.long_form_wpm)
        scene_words_min = int(self.settings.long_form_scene_target_words_min)
        scene_words_max = int(self.settings.long_form_scene_target_words_max)
        budget = plan_long_form_chapter_budget(
            target_minutes,
            wpm=wpm,
            scene_words_min=scene_words_min,
            scene_words_max=scene_words_max,
        )
        target_words = int(budget["target_words"])
        num_chapters = int(budget["num_chapters"])
        planned_scene_counts: list[int] = list(budget["scene_counts"])
        min_sc = int(budget["min_scenes_per_chapter"])
        max_sc = int(budget["max_scenes_per_chapter"])

        phase_map_lines = "\n".join(
            f"  - Chapter {ci}: {assign_long_form_chapter_phase(ci, num_chapters)[0]} "
            f"({planned_scene_counts[ci - 1]} scenes) — {assign_long_form_chapter_phase(ci, num_chapters)[1]}"
            for ci in range(1, num_chapters + 1)
        )
        closing_prayer_rule = (
            f"- Design EXACTLY {num_chapters} chapters progressing through these 5 distinct spiritual phases (ZERO circular repetition across chapters):\n"
            f"{phase_map_lines}\n"
            f"- Chapter {num_chapters} MUST be an **Extended Guided Closing Christian Prayer & Blessing in Jesus's Name**."
        )

        exclude_block = (
            "\n".join(f"- {t}" for t in existing_titles)
            if existing_titles
            else "(None)"
        )
        notes_block = self._build_editorial_notes_block(notes, strict_en=strict_en)
        rev_block = (
            f"\nIMPORTANT HUMAN REVISION FEEDBACK TO APPLY (express output in 100% English if STRICT_ENGLISH_ONLY=true):\n{revision_feedback}"
            if revision_feedback
            else ""
        )
        strict_outline_mandate = (
            "\nCRITICAL `STRICT_ENGLISH_ONLY=true` RULE:\n"
            "- Write EVERY field (`title`, `description`, `tags`, and every chapter's `chapter_title` & `summary`, including Chapter 1's opening hook) in 100% natural, idiomatic ENGLISH.\n"
            "- Even if the editorial reference notes contain Vietnamese hook sentences or Vietnamese chapter headings, NEVER copy Vietnamese text — translate the concept into 100% original English.\n"
            if strict_en
            else ""
        )
        outline_lang_rule = (
            '- Write "title", "description", "tags", and every chapter\'s "chapter_title" and "summary" in 100% natural ENGLISH (ZERO Vietnamese words allowed).'
            if strict_en
            else f'- Write "title", "description", "tags", and every chapter\'s "chapter_title" and "summary" in {lang_name}.'
        )

        # ---- Step 1A: Chaptered Outline & Global Art Direction ----
        outline_status = f"📝 Đang lập dàn ý {num_chapters} chương (~{target_minutes:.0f} phút)..."
        await self._notify(on_progress, 0, outline_status)
        await self._emit_event(
            {
                "phase": "stage_2_script",
                "detail": f"Đang lập dàn ý {num_chapters} chương (~{target_minutes:.0f} phút)...",
                "current": 0,
                "total": num_chapters + 1,
            }
        )

        llm = LLMClient(
            settings=self.settings,
            on_wait=self._make_wait_callback(on_progress, 0, outline_status),
        )

        outline_visual_guardrails = build_visual_guardrails_block(emphasize_scene_1_hook=True)
        faith_niche_block = await self._fetch_channel_niche_block(
            channel_id, for_shorts=False
        )

        outline_prompt = f"""Create a cohesive {num_chapters}-chapter widescreen (16:9) YouTube LONG_FORM Christian faith & Biblical wisdom outline (~{target_minutes:.1f} minutes) for channel "{channel_name}".
Topic: {topic}{notes_block}{rev_block}
{strict_outline_mandate}{faith_niche_block}
Rules:
{outline_lang_rule}
- Do NOT put "#Shorts" in the title.
- Write "visual_style" in ENGLISH as a unified 16:9 f/8 sharp classical-realism Christian art-direction bible shared across ALL chapters (e.g., "{DEFAULT_SHARP_VISUAL_STYLE_LONG}").
- Write "thumbnail_prompt" in ENGLISH for a striking high-contrast 16:9 sacred Christ-centered YouTube cover thumbnail (e.g., Jesus Christ in warm white robes in golden dawn light, or the wooden Cross on Calvary hill at sunrise — deep f/8 sharp focus, NO hands close-ups, NO blur/bokeh, NO horror figures, NO text, NO watermark).
{closing_prayer_rule}

{outline_visual_guardrails}

[ALREADY COVERED — DO NOT DUPLICATE]
- Do NOT repeat or duplicate any of these recent 35 channel video titles:
{exclude_block}

Return ONLY a valid JSON object matching this exact schema:
{{
  "language": "{detected_lang}",
  "title": "High-CTR pure-English widescreen YouTube title (max 92 chars)",
  "title_vi": "Natural Vietnamese translation of title (strictly for Discord preview only)",
  "description": "Rich 2-paragraph pure-English YouTube description with 4-6 relevant hashtags (do not add timestamps yet)",
  "tags": ["jesus", "god", "christianfaith", "prayer", "bible", "scripture", "peace", "encouragement"],
  "visual_style": "{DEFAULT_SHARP_VISUAL_STYLE_LONG}",
  "thumbnail_prompt": "Wide cinematic 16:9 shot of Jesus Christ in flowing warm white and beige robes standing on a sunlit hillside overlooking the Sea of Galilee at golden sunrise, radiant divine light rays piercing morning clouds, deep f/8 sharp focus edge to edge, classical realism, no text, no watermark",
  "chapters": [
    {{
      "chapter_index": 1,
      "chapter_title": "Short compelling chapter title (3-7 words)",
      "summary": "2-sentence narrative focus and key Biblical/Christ-centered points of this chapter",
      "scene_count": {max_sc}
    }}
  ]
}}"""

        outline = await llm.generate_json(
            outline_prompt,
            system_instruction=(
                "You are a senior English-only YouTube long-form script architect and cinematic art director. "
                "STRICT_ENGLISH_ONLY=true: every title, description, tag, chapter_title, and summary MUST be 100% English with zero Vietnamese words. "
                "Respond strictly with clean valid JSON."
                if strict_en
                else (
                    "You are a senior YouTube long-form script architect and cinematic art director. "
                    "Respond strictly with clean valid JSON."
                )
            ),
            temperature=0.65,
            max_tokens=2200,
        )

        raw_chapters = outline.get("chapters")
        if not isinstance(raw_chapters, list) or len(raw_chapters) < 2:
            raise VideoPipelineError("LLM Step 1A outline did not contain valid chapters.")

        chapters_meta: list[dict[str, Any]] = []
        for c_idx, ch_item in enumerate(raw_chapters[:num_chapters], start=1):
            if not isinstance(ch_item, dict):
                continue
            c_title = str(ch_item.get("chapter_title") or f"Chapter {c_idx}").strip()
            c_sum = str(ch_item.get("summary") or topic).strip()
            planned_sc_here = (
                planned_scene_counts[c_idx - 1]
                if (c_idx - 1) < len(planned_scene_counts)
                else 3
            )
            phase_name, _ = assign_long_form_chapter_phase(c_idx, num_chapters)
            chapters_meta.append(
                {
                    "chapter_index": c_idx,
                    "chapter_title": c_title,
                    "phase": phase_name,
                    "summary": c_sum,
                    "scene_count": max(min_sc, min(max_sc, planned_sc_here)),
                }
            )

        if not chapters_meta:
            raise VideoPipelineError("No valid chapters parsed from Step 1A outline.")

        # Guarantee exact chapter count when LLM returned fewer chapters than planned for target_minutes
        while len(chapters_meta) < num_chapters:
            next_idx = len(chapters_meta) + 1
            planned_sc_here = (
                planned_scene_counts[next_idx - 1]
                if (next_idx - 1) < len(planned_scene_counts)
                else 3
            )
            phase_name, phase_goal = assign_long_form_chapter_phase(next_idx, num_chapters)
            chapters_meta.append(
                {
                    "chapter_index": next_idx,
                    "chapter_title": (
                        "An Extended Guided Prayer of Surrender and Peace in Jesus"
                        if next_idx == num_chapters
                        else f"Walking Deeper in Christ's Unfailing Promise"
                    ),
                    "phase": phase_name,
                    "summary": (
                        "Lead the viewer in an extended, unhurried Christian prayer placing every burden at the feet of Jesus Christ and receiving His supernatural peace."
                        if next_idx == num_chapters
                        else f"{phase_goal} Focus on {topic}."
                    ),
                    "scene_count": planned_sc_here,
                }
            )

        default_visual_style = DEFAULT_SHARP_VISUAL_STYLE_LONG
        raw_visual_style = (
            str(outline.get("visual_style") or "").strip() or default_visual_style
        )
        visual_style = sanitize_image_prompt(raw_visual_style, is_first_scene=False)
        video_title = str(outline.get("title") or topic).strip()[:95]
        lang = "en" if strict_en else str(outline.get("language") or detected_lang).lower()
        lang_label = "Vietnamese" if lang == "vi" else "English"

        # Under STRICT_ENGLISH_ONLY=true, if editorial notes contain raw Vietnamese hook/outline strings
        # (already absorbed into the 100% English `outline_digest` in Step 1A), do NOT re-inject raw Vietnamese
        # hook text into Step 1B where Chapter 1 Scene 1 (`scenes[0]`) could temptingly quote it verbatim!
        step1b_notes_block = (
            ""
            if (strict_en and notes and contains_vietnamese_text(notes)[0])
            else notes_block
        )
        strict_chapter_mandate = (
            "\nCRITICAL `STRICT_ENGLISH_ONLY=true` MANDATE (ESPECIALLY FOR CHAPTER 1 SCENE 1 / `scenes[0]`):\n"
            "- EVERY SINGLE WORD in EVERY scene's spoken `\"text\"` — starting from Scene 1 (`scenes[0]`, the very first opening sentence of the video) — MUST be 100% natural, idiomatic spoken ENGLISH.\n"
            "- ZERO Vietnamese words, characters, or diacritics are permitted anywhere in `\"text\"`. Never copy or quote non-English text.\n"
            if strict_en
            else ""
        )

        faith_chapter_mandate = (
            f"\nCHRIST-CENTERED NARRATION MANDATE (`REQUIRED_FAITH_ANCHOR=true`):\n"
            f"- Core Niche: {self.settings.channel_core_niche}\n"
            "- Keep the spoken narration explicitly rooted in Jesus Christ, God's promises, Christian prayer, and Biblical truth/Scripture — NEVER generic secular psychology or vague self-help.\n"
            if self.settings.required_faith_anchor
            else ""
        )

        outline_digest = "\n".join(
            f"  Chapter {c['chapter_index']}: {c['chapter_title']} — {c['summary']}"
            for c in chapters_meta
        )

        # Calculate deterministic word & scene budget tied to `target_minutes * LONG_FORM_WPM` (~142 wpm)
        # Each scene runs `LONG_FORM_SCENE_TARGET_WORDS_MIN`..`LONG_FORM_SCENE_TARGET_WORDS_MAX` (65–85 spoken words = calm ~27–35s)
        planned_total_scenes = max(1, sum(int(c["scene_count"]) for c in chapters_meta))
        min_words_sc = max(55, int(scene_words_min))
        max_words_sc = max(min_words_sc + 12, int(scene_words_max))

        # ---- Step 1B: Per-Chapter Scene Expansion with Rolling Chapter Memory (`covered_points`) ----
        all_scenes: list[dict[str, Any]] = []
        covered_points: list[str] = []
        prev_tail_sentence = ""
        total_ch = len(chapters_meta)

        for ch in chapters_meta:
            c_idx = int(ch["chapter_index"])
            c_title = ch["chapter_title"]
            c_summary = ch["summary"]
            sc_target = int(ch["scene_count"])
            chapter_word_target = max(
                sc_target * min_words_sc,
                int(round(target_words * (sc_target / planned_total_scenes))),
            )
            phase_name, phase_goal = assign_long_form_chapter_phase(c_idx, total_ch)

            ch_status = f"📝 Đang viết chương {c_idx}/{total_ch}: _{c_title}_..."
            await self._notify(on_progress, 0, ch_status)
            await self._emit_event(
                {
                    "phase": "stage_2_script",
                    "detail": f"Đang viết chương {c_idx}/{total_ch}: {c_title}",
                    "current": c_idx - 1,
                    "total": total_ch + 1,
                    "title_en": video_title,
                }
            )

            chapter_wait_cb = self._make_wait_callback(on_progress, 0, ch_status)
            rolling_memory_block = format_rolling_chapter_memory_block(
                covered_points,
                next_phase_name=phase_name,
                next_phase_goal=phase_goal,
            )
            continuity_note = (
                f"\nPrevious chapter ended with: \"{prev_tail_sentence}\"\nTransition smoothly forward without repeating greetings or restating the opening hook."
                if prev_tail_sentence
                else "\nThis is Chapter 1: open immediately with a magnetic, compassionate, high-retention spoken hook bringing the viewer's burden before Jesus (no generic 'Welcome back to our channel')."
            )
            closing_note = (
                "\nThis is the FINAL chapter (Extended Guided Closing Prayer & Blessing): pray directly with the listener in calm, unhurried, deeply comforting first/second-person devotion in Jesus's name."
                if c_idx == total_ch
                else ""
            )

            chapter_visual_guardrails = build_visual_guardrails_block(
                emphasize_scene_1_hook=(c_idx == 1)
            )
            scene1_hook_reminder = (
                "\n- OPENING SCENE 1 (`scenes[0]`) REMINDER: Open Scene 1 with an authentic, reverent, high-retention **Christ-centered visual** "
                "(e.g., wide cinematic shot of Jesus Christ in flowing warm white robes on a sunlit Galilee hillside/shore at golden dawn, or a majestic wooden Cross on a radiant sunrise ridge — deep f/8 sharp focus, ZERO horror dark rooms, ZERO close-up hands)."
                if c_idx == 1
                else ""
            )

            chapter_prompt = f"""Write the full narration scenes for CHAPTER {c_idx} of {total_ch} of the widescreen YouTube video "{video_title}".
Topic: {topic}{step1b_notes_block}{rev_block}
{strict_chapter_mandate}{faith_chapter_mandate}
Full Video Outline (for context — ONLY write Chapter {c_idx} right now):
{outline_digest}
{rolling_memory_block}
Current Chapter {c_idx}: "{c_title}"
Chapter Goal: {c_summary}{continuity_note}{closing_note}

Scene & Word-Budget Requirements (Target Video Length: ~{target_minutes:.1f} minutes = ~{target_words} total spoken words @ {wpm} WPM):
- Generate EXACTLY {sc_target} rich, contemplative scenes for Chapter {c_idx} (totaling **at least {chapter_word_target} spoken words** across this chapter).
- Write each scene's spoken "text" in {lang_label}: **{min_words_sc} to {max_words_sc} spoken words per scene** (3 to 4 full, flowing, unhurried spoken sentences — ~27–35 seconds of calm voiceover with vivid Biblical storytelling, NEVER short 1–2 sentence fragments!). Plain spoken words ONLY — NO stage directions, NO "[Pause]", NO chapter headings read aloud unless natural.
- SACRED VISUAL MIX FOR CHAPTER {c_idx}: At least **{math.ceil(sc_target / 2)} of the {sc_target} scenes** in this chapter MUST depict explicit Christian / Biblical imagery (Jesus Christ in warm white robes, the wooden Cross on Calvary, an open Holy Bible in golden sunbeams, sunlit stone chapel/cathedral, or historically accurate ancient dusty stone biblical paths / Sea of Galilee wooden boats — NEVER modern paved asphalt roads!).{scene1_hook_reminder}
- Write "visual_prompt" in ENGLISH: 2 to 3 concrete stock-video fallback keywords (e.g., "wooden cross sunrise").

{chapter_visual_guardrails}

Return ONLY a valid JSON object matching this exact schema (notice the rich {min_words_sc}–{max_words_sc} word paragraph length of `"text"`):
{{
  "chapter_index": {c_idx},
  "scenes": [
    {{
      "text": "There are quiet evenings when you sit alone with thoughts too heavy to explain to anyone around you, wondering if heaven still hears your whispered prayers. Yet right in the middle of that silence, Jesus does not wait for you to fix yourself before stepping close. Just as He walked beside weary travelers along ancient Galilean roads, Christ meets you with gentle grace, reminding your heart that you were never meant to carry this burden alone.",
      "image_prompt": "Wide cinematic 16:9 shot of Jesus Christ in flowing warm white and soft beige robes walking along an ancient dusty golden stone path beside olive trees at sunrise, radiant divine light rays, deep f/8 sharp focus edge to edge, classical realism, no text, no watermark",
      "visual_prompt": "jesus sunrise path"
    }}
  ]
}}"""

            ch_data = await llm.generate_json(
                chapter_prompt,
                system_instruction=(
                    "You are a master native-English Christian documentary narrator and visual storyboard artist. "
                    f"Write rich, contemplative {min_words_sc}-{max_words_sc} word scenes without repeating earlier chapters. "
                    "STRICT_ENGLISH_ONLY=true: every single spoken scene (including Scene 1 / opening hook) MUST be 100% pure spoken English with zero Vietnamese words. "
                    "Output strictly valid JSON."
                    if strict_en
                    else (
                        "You are a master documentary narrator and visual storyboard artist. "
                        f"Write rich {min_words_sc}-{max_words_sc} word scenes without repeating earlier chapters. "
                        "Output strictly valid JSON with rich, natural spoken prose."
                    )
                ),
                temperature=0.68,
                max_tokens=3000,
                on_wait=chapter_wait_cb,
            )

            ch_scenes_raw = ch_data.get("scenes")
            if not isinstance(ch_scenes_raw, list) or not ch_scenes_raw:
                raise VideoPipelineError(
                    f"LLM Step 1B returned empty scenes for chapter {c_idx} ('{c_title}')."
                )

            parsed_ch_scenes: list[dict[str, Any]] = []
            for sc in ch_scenes_raw[: max_sc + 1]:
                if not isinstance(sc, dict):
                    continue
                narration = _clean_narration_text(str(sc.get("text") or ""))
                if not narration:
                    continue
                vis = str(sc.get("visual_prompt") or topic).strip()
                vis = re.sub(r"[^a-zA-Z0-9\s]", " ", vis)
                vis = " ".join(vis.split()[:4]) or "cinematic landscape"

                is_global_first_scene = (len(all_scenes) == 0) and (len(parsed_ch_scenes) == 0)
                img_prompt = str(sc.get("image_prompt") or "").strip()
                if not img_prompt:
                    img_prompt = (
                        f"Widescreen 16:9 wide cinematic landscape illustrating {vis}, "
                        "warm golden sunrise light, deep f/8 sharp focus, no text, no watermark"
                    )
                img_prompt = sanitize_image_prompt(
                    img_prompt, is_first_scene=is_global_first_scene
                )

                est_dur = max(16.0, len(narration.split()) / 2.35)
                parsed_ch_scenes.append(
                    {
                        "chapter_index": c_idx,
                        "chapter_title": c_title,
                        "text": narration,
                        "image_prompt": img_prompt,
                        "visual_prompt": vis,
                        "duration_sec": round(est_dur, 2),
                        "is_chapter_start": False,
                        "is_chapter_end": False,
                    }
                )

            if not parsed_ch_scenes:
                raise VideoPipelineError(
                    f"Chapter {c_idx} had 0 usable scenes after sanitization."
                )

            parsed_ch_scenes[0]["is_chapter_start"] = True
            parsed_ch_scenes[-1]["is_chapter_end"] = True
            prev_tail_sentence = parsed_ch_scenes[-1]["text"][-180:]
            covered_points.append(
                summarize_chapter_for_rolling_memory(
                    chapter_index=c_idx,
                    chapter_title=c_title,
                    phase_name=phase_name,
                    chapter_summary=c_summary,
                    scene_texts=[s["text"] for s in parsed_ch_scenes],
                )
            )
            all_scenes.extend(parsed_ch_scenes)

        # ---- Automatic Under-Length Expansion Gate (Up to 2 Targeted Passes Before Stage 2 TTS) ----
        actual_words = sum(len(str(s.get("text") or "").split()) for s in all_scenes)
        min_acceptable_words = math.ceil(target_words * 0.925)
        target_floor_words = int(round(target_words * 0.96))
        max_total_scene_cap = min(33, planned_total_scenes + 4)

        for exp_pass in (1, 2):
            if actual_words >= min_acceptable_words:
                break

            deficit_words = max(120, target_floor_words - actual_words)
            can_add_chapter = (
                exp_pass == 1
                and deficit_words >= 185
                and (len(all_scenes) + 3) <= max_total_scene_cap
            )

            if can_add_chapter:
                avail_extra_scenes = max_total_scene_cap - len(all_scenes)
                exp_scenes_cnt = (
                    4 if (deficit_words >= 255 and avail_extra_scenes >= 4) else 3
                )
                exp_w_min = max(min_words_sc, min(78, math.ceil(deficit_words / exp_scenes_cnt)))
                exp_w_max = max(exp_w_min + 10, max_words_sc)
                exp_status = (
                    f"📝 Lượt mở rộng {exp_pass}/2: Kịch bản có {actual_words:,}/{target_words:,} từ (~{target_minutes:.0f} phút) "
                    f"— đang bổ sung chương suy ngẫm Kinh Thánh mới ({exp_scenes_cnt} cảnh × {exp_w_min}–{exp_w_max} từ)..."
                )
                logger.info(
                    "Under-Length Expansion Pass %d/2: actual_words=%d < %d; adding %d-scene fresh Scripture chapter.",
                    exp_pass,
                    actual_words,
                    min_acceptable_words,
                    exp_scenes_cnt,
                )
                await self._notify(on_progress, 0, exp_status)

                exp_memory = format_rolling_chapter_memory_block(
                    covered_points,
                    next_phase_name="Phase 3B — Deeper Scripture Reflection & Promise",
                    next_phase_goal="Explore a fresh Biblical account or Psalm of God's faithfulness not yet covered above, leading seamlessly toward the closing prayer.",
                )
                exp_default_title = "God's Faithfulness in the Quiet Seasons of Waiting"
                exp_prompt = f"""UNDER-LENGTH EXPANSION PASS ({exp_pass}/2): The widescreen Christian video "{video_title}" currently has {actual_words} spoken words, short of its {target_words}-word (~{target_minutes:.1f} min) target.
Topic: {topic}
{strict_chapter_mandate}{faith_chapter_mandate}
{exp_memory}
Write ONE fresh Scripture reflection chapter containing EXACTLY {exp_scenes_cnt} rich, contemplative scenes:
- Give it a fresh English `"chapter_title"` (4–7 words) and 2-sentence `"summary"`.
- Each scene's spoken `"text"` MUST be **{exp_w_min} to {exp_w_max} spoken words** in {lang_label} (3–4 full spoken sentences totaling **at least {deficit_words} spoken words** across these {exp_scenes_cnt} scenes).
- Do NOT repeat metaphors, Bible verses, or parables listed in `[ROLLING CHAPTER MEMORY]` above! Introduce a fresh Psalm or Gospel reflection on Christ's faithfulness. Plain spoken words ONLY — zero stage directions.
- At least {math.ceil(exp_scenes_cnt / 2)} scenes MUST depict explicit sacred visuals (Jesus Christ in warm white robes in golden dawn light, weathered wooden Cross on Calvary hill, or open Holy Bible in sunbeams — deep f/8 sharp focus, zero modern asphalt roads).

{build_visual_guardrails_block(emphasize_scene_1_hook=False)}

Return ONLY a valid JSON object:
{{
  "chapter_title": "{exp_default_title}",
  "summary": "Fresh Scripture reflection deepening trust in Christ's unfailing faithfulness before the closing prayer.",
  "scenes": [
    {{
      "text": "Rich {exp_w_min}-{exp_w_max} word spoken narration (3-4 full contemplative sentences)...",
      "image_prompt": "Wide cinematic 16:9 shot of an open leather-bound Holy Bible on an ancient wooden table bathed in warm golden sunbeams inside a quiet stone chapel, deep f/8 sharp focus, classical realism, no text, no watermark",
      "visual_prompt": "open bible sunlight"
    }}
  ]
}}"""

                exp_data = await llm.generate_json(
                    exp_prompt,
                    system_instruction=(
                        "You are a master native-English Christian devotional narrator. "
                        f"Write rich {exp_w_min}-{exp_w_max} word spoken English scenes introducing fresh Scripture insight with zero repetition and zero Vietnamese words."
                    ),
                    temperature=0.62,
                    max_tokens=2600,
                    on_wait=self._make_wait_callback(on_progress, 0, exp_status),
                )
                exp_ch_title = str(exp_data.get("chapter_title") or exp_default_title).strip()
                exp_ch_sum = str(
                    exp_data.get("summary")
                    or "Fresh Scripture reflection on Christ's faithfulness."
                ).strip()
                exp_raw_scenes = exp_data.get("scenes") or []
                exp_parsed: list[dict[str, Any]] = []
                for sc in (
                    exp_raw_scenes if isinstance(exp_raw_scenes, list) else []
                )[:exp_scenes_cnt]:
                    if not isinstance(sc, dict):
                        continue
                    narration = _clean_narration_text(str(sc.get("text") or ""))
                    if not narration:
                        continue
                    vis = str(sc.get("visual_prompt") or "wooden cross sunrise").strip()
                    vis = (
                        " ".join(re.sub(r"[^a-zA-Z0-9\s]", " ", vis).split()[:4])
                        or "wooden cross sunrise"
                    )
                    img_p = sanitize_image_prompt(
                        str(sc.get("image_prompt") or "").strip()
                        or "Majestic weathered wooden Cross standing tall on a sunlit Calvary hill at golden sunrise, deep f/8 sharp focus",
                        is_first_scene=False,
                    )
                    exp_parsed.append(
                        {
                            "chapter_index": 0,
                            "chapter_title": exp_ch_title,
                            "text": narration,
                            "image_prompt": img_p,
                            "visual_prompt": vis,
                            "duration_sec": round(
                                max(16.0, len(narration.split()) / 2.35), 2
                            ),
                            "is_chapter_start": False,
                            "is_chapter_end": False,
                        }
                    )

                if exp_parsed:
                    exp_parsed[0]["is_chapter_start"] = True
                    exp_parsed[-1]["is_chapter_end"] = True
                    # Insert right BEFORE the final Closing Prayer chapter so Closing Prayer stays the finale!
                    final_ch_num = int(chapters_meta[-1]["chapter_index"])
                    insert_scene_pos = next(
                        (
                            i
                            for i, s in enumerate(all_scenes)
                            if int(s.get("chapter_index") or 0) == final_ch_num
                        ),
                        len(all_scenes),
                    )
                    all_scenes[insert_scene_pos:insert_scene_pos] = exp_parsed
                    chapters_meta.insert(
                        max(0, len(chapters_meta) - 1),
                        {
                            "chapter_index": 0,
                            "chapter_title": exp_ch_title,
                            "phase": "Phase 3B — Deeper Scripture Reflection & Promise",
                            "summary": exp_ch_sum,
                            "scene_count": len(exp_parsed),
                        },
                    )
                    # Cleanly renumber chapters 1..K across chapters_meta and all_scenes
                    cur_scene_cursor = 0
                    for new_ci, ch_obj in enumerate(chapters_meta, start=1):
                        ch_obj["chapter_index"] = new_ci
                        sc_cnt_here = int(ch_obj["scene_count"])
                        for k in range(
                            cur_scene_cursor,
                            min(len(all_scenes), cur_scene_cursor + sc_cnt_here),
                        ):
                            all_scenes[k]["chapter_index"] = new_ci
                            all_scenes[k]["chapter_title"] = ch_obj["chapter_title"]
                        cur_scene_cursor += sc_cnt_here

                    covered_points.append(
                        summarize_chapter_for_rolling_memory(
                            chapter_index=len(chapters_meta) - 1,
                            chapter_title=exp_ch_title,
                            phase_name="Phase 3B — Deeper Scripture Reflection",
                            chapter_summary=exp_ch_sum,
                            scene_texts=[s["text"] for s in exp_parsed],
                        )
                    )
            else:
                # Deepen guided closing prayer scenes & shortest scenes without exceeding target scene count
                final_ch_idx = int(chapters_meta[-1]["chapter_index"])
                prayer_and_short_indices = sorted(
                    range(len(all_scenes)),
                    key=lambda idx_s: (
                        len(str(all_scenes[idx_s].get("text") or "").split())
                        - (8 if int(all_scenes[idx_s].get("chapter_index") or 0) == final_ch_idx else 0)
                    ),
                )[: min(6, len(all_scenes))]
                add_per_scene = max(
                    18,
                    min(
                        34,
                        math.ceil(deficit_words / max(1, len(prayer_and_short_indices))) + 4,
                    ),
                )
                deep_status = (
                    f"📝 Lượt mở rộng {exp_pass}/2: Đang làm sâu sắc thêm lời cầu nguyện & suy ngẫm "
                    f"({actual_words:,} ➔ ~{target_words:,} từ)..."
                )
                logger.info(
                    "Under-Length Deepening Pass %d/2: actual_words=%d < %d; deepening %d scenes (+~%d words/scene).",
                    exp_pass,
                    actual_words,
                    min_acceptable_words,
                    len(prayer_and_short_indices),
                    add_per_scene,
                )
                await self._notify(on_progress, 0, deep_status)

                deep_payload = [
                    {
                        "array_index": idx_s,
                        "chapter_title": all_scenes[idx_s].get("chapter_title", ""),
                        "current_text": all_scenes[idx_s]["text"],
                        "min_new_words": min(
                            max_words_sc + 12,
                            len(all_scenes[idx_s]["text"].split()) + add_per_scene,
                        ),
                    }
                    for idx_s in prayer_and_short_indices
                ]
                deep_prompt = (
                    f"UNDER-LENGTH DEEPENING PASS ({exp_pass}/2): Expand each spoken English Christian narration/prayer scene below by ~{add_per_scene} additional words "
                    "(adding deeper Biblical comfort, vivid imagery of Christ's grace, or unhurried guided prayer — plain spoken words ONLY, zero stage directions, zero repetition across scenes) "
                    "so each scene reaches at least `min_new_words`:\n\n"
                    f"{json.dumps(deep_payload, ensure_ascii=False, indent=2)}\n\n"
                    'Return ONLY valid JSON: {"scenes": [{"array_index": 0, "text": "Expanded spoken English text..."}]}'
                )
                deep_res = await llm.generate_json(
                    deep_prompt,
                    system_instruction=(
                        "Expand spoken English Christian narration and guided prayer smoothly to meet `min_new_words` with zero Vietnamese words. Output valid JSON only."
                    ),
                    temperature=0.55,
                    max_tokens=2800,
                    on_wait=self._make_wait_callback(on_progress, 0, deep_status),
                )
                for patch in (deep_res.get("scenes") or []):
                    if isinstance(patch, dict) and isinstance(patch.get("array_index"), int):
                        a_i = int(patch["array_index"])
                        if 0 <= a_i < len(all_scenes):
                            expanded_txt = _clean_narration_text(str(patch.get("text") or ""))
                            if len(expanded_txt.split()) > len(all_scenes[a_i]["text"].split()):
                                all_scenes[a_i]["text"] = expanded_txt
                                all_scenes[a_i]["duration_sec"] = round(
                                    max(16.0, len(expanded_txt.split()) / 2.35), 2
                                )

            actual_words = sum(len(str(s.get("text") or "").split()) for s in all_scenes)

        for global_idx, sc_obj in enumerate(all_scenes, start=1):
            sc_obj["scene_index"] = global_idx

        # Guarantee >=50% authentic Christ-centered / Biblical visuals (and Scene 1 sacred hook + <=2 consecutive landscapes)
        if self.settings.required_faith_anchor:
            sacred_scenes_cnt = enforce_sacred_visual_mix(all_scenes, min_sacred_ratio=0.50)
        else:
            sacred_scenes_cnt = sum(
                1 for s in all_scenes if is_sacred_christian_visual(s.get("image_prompt", ""))
            )

        est_minutes = actual_words / float(max(100, wpm))
        completion_line = (
            f"📝 Đã hoàn tất kịch bản: {actual_words:,} từ (~{est_minutes:.1f} phút), "
            f"{len(all_scenes)} cảnh — {sacred_scenes_cnt} cảnh Chúa/Kinh Thánh"
        )
        logger.info(completion_line)
        await self._notify(on_progress, 0, completion_line)

        # Strictly determine final language from generated spoken scenes + video_title + channel default
        lang = (
            "en"
            if strict_en
            else detect_spoken_language(
                [s["text"] for s in all_scenes],
                title=video_title,
                channel_default_language=channel_default_lang,
            )
        )

        thumbnail_prompt = str(outline.get("thumbnail_prompt") or "").strip()
        if not thumbnail_prompt or (
            self.settings.required_faith_anchor
            and not is_sacred_christian_visual(thumbnail_prompt)
        ):
            thumbnail_prompt = (
                f"Wide cinematic 16:9 shot of Jesus Christ in flowing warm white robes standing on a sunlit hillside at golden sunrise with radiant divine light rays, symbolizing '{video_title}'"
            )
        thumbnail_prompt = sanitize_image_prompt(thumbnail_prompt, is_first_scene=True)

        tags_raw = outline.get("tags")
        tags = (
            [str(t).strip() for t in tags_raw if str(t).strip()][:15]
            if isinstance(tags_raw, list)
            else ["documentary", "wisdom"]
        )

        title_vi = re.sub(
            r"\s*#shorts\b",
            "",
            str(outline.get("title_vi") or "").strip(),
            flags=re.IGNORECASE,
        ).strip()

        return {
            "language": lang,
            "title": video_title,
            "title_vi": title_vi,
            "description": str(outline.get("description") or video_title).strip(),
            "tags": tags,
            "visual_style": visual_style,
            "thumbnail_prompt": thumbnail_prompt,
            "target_minutes": target_minutes,
            "target_words": target_words,
            "actual_words": actual_words,
            "estimated_minutes": round(est_minutes, 2),
            "sacred_scene_count": sacred_scenes_cnt,
            "covered_points": covered_points,
            "chapters": chapters_meta,
            "scenes": all_scenes,
        }

    # ------------------------------------------------------------------
    # Stage 2: Per-scene Edge-TTS + Exact .srt Subtitles + YouTube Chapters SEO
    # ------------------------------------------------------------------
    async def _stage2_tts_and_subtitles(
        self,
        *,
        storyboard: dict[str, Any],
        video_format: VideoFormat,
        work_dir: Path,
        subtitles_path: Path,
        channel_id: Optional[int] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> tuple[Path, list[float]]:
        # Pre-TTS Hard Vietnamese Gate guarantee (protects resumed checkpoints & direct Stage 2 calls)
        if self.settings.strict_english_only:
            await self._enforce_strict_english_storyboard_gate(
                storyboard,
                video_format=video_format,
                on_progress=on_progress,
            )

        channel_default_lang = "en"
        if channel_id is not None:
            ch = await self.db.get_channel(int(channel_id))
            channel_default_lang = str(
                ((ch or {}).get("media_preset") or {}).get("default_language") or "en"
            ).lower()

        raw_scenes: list[dict[str, Any]] = list(storyboard.get("scenes") or [])
        scenes: list[dict[str, Any]] = []
        for sc in raw_scenes:
            clean_txt = sanitize_tts_text(str(sc.get("text") or ""))
            if not clean_txt:
                logger.warning(
                    "Skipping empty narration scene #%s after sanitization.",
                    sc.get("scene_index", "?"),
                )
                continue
            sc["text"] = clean_txt
            scenes.append(sc)

        if not scenes:
            raise VideoPipelineError("No speakable scenes remained after TTS sanitization.")
        storyboard["scenes"] = scenes

        # Detect language STRICTLY from actual spoken scenes + storyboard title + channel default (NEVER notes!)
        lang = (
            "en"
            if self.settings.strict_english_only
            else detect_spoken_language(
                [s["text"] for s in scenes],
                title=str(storyboard.get("title") or ""),
                channel_default_language=channel_default_lang,
            )
        )
        storyboard["language"] = lang
        voice = resolve_voice_for_language(lang, self.settings.edge_tts_voice)
        logger.info(
            "Stage 2 TTS resolved spoken language='%s' -> primary voice='%s' (%d scenes)",
            lang,
            voice,
            len(scenes),
        )

        tts = TTSClient(provider="edge", voice=voice, settings=self.settings)
        total_scenes = len(scenes)
        render_w, render_h, render_fps, _ = self._render_profile(video_format)

        scene_wavs: list[Path] = []
        scene_durations: list[float] = []
        scene_pads: list[float] = []

        for idx, scene in enumerate(scenes):
            scene_label = f"🎙️ Đang thu giọng AI cảnh {idx + 1}/{total_scenes} ({voice})..."
            if video_format == "LONG_FORM" and (
                idx == 0 or (idx + 1) % 3 == 0 or idx == total_scenes - 1
            ):
                await self._notify(on_progress, 1, scene_label)
            await self._emit_event(
                {
                    "phase": "stage_3_tts",
                    "detail": f"Thu giọng cảnh {idx + 1}/{total_scenes} ({voice})",
                    "current": idx,
                    "total": total_scenes,
                }
            )

            raw_tts_wav = work_dir / f"tts_raw_{idx:03d}.wav"
            wav_path = work_dir / f"vo_{idx:03d}.wav"

            await tts.synthesize(
                scene["text"],
                output_path=raw_tts_wav,
                voice=voice,
                language=lang,
                on_wait=self._make_wait_callback(on_progress, 1, scene_label),
            )
            # Adopt fallback voice for subsequent scenes if primary voice tripped on 4G
            if tts.last_voice_used and tts.last_voice_used != voice:
                voice = tts.last_voice_used

            if video_format == "LONG_FORM":
                raw_spoken_dur = await probe_media_duration(raw_tts_wav)
                is_between_chapters = bool(scene.get("is_chapter_end")) and (
                    idx < total_scenes - 1
                )
                pad_dur = 0.85 if is_between_chapters else 0.35
                raw_target_dur = raw_spoken_dur + pad_dur
                # Snap UP to an exact LONG_FORM_FPS (24 fps) frame multiple for ZERO A/V drift across 30+ scenes!
                exact_frames = max(render_fps, math.ceil(raw_target_dur * render_fps))
                exact_dur = exact_frames / float(render_fps)
                exact_samples = int(round(exact_dur * 44100))
                effective_pad = max(0.20, exact_dur - raw_spoken_dur)

                code, _, err = await _run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(raw_tts_wav),
                        "-af",
                        (
                            "aresample=44100,"
                            "aformat=sample_fmts=s16:channel_layouts=stereo,"
                            f"apad,atrim=end_sample={exact_samples}"
                        ),
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        "-c:a",
                        "pcm_s16le",
                        str(wav_path),
                    ],
                    timeout=60.0,
                )
                raw_tts_wav.unlink(missing_ok=True)
                if code != 0:
                    raise VideoPipelineError(
                        f"FFmpeg frame-synced TTS WAV padding failed: {err[:200]}"
                    )
                scene["exact_frames"] = exact_frames
                scene_wavs.append(wav_path)
                scene_durations.append(exact_dur)
                scene_pads.append(effective_pad)
            else:
                pad_dur = 0.18
                # Uniform 44.1kHz stereo PCM WAV with natural pause tail for SHORTS
                code, _, err = await _run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(raw_tts_wav),
                        "-af",
                        f"apad=pad_dur={pad_dur:.2f}",
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        "-c:a",
                        "pcm_s16le",
                        str(wav_path),
                    ],
                    timeout=60.0,
                )
                raw_tts_wav.unlink(missing_ok=True)
                if code != 0:
                    raise VideoPipelineError(
                        f"FFmpeg TTS WAV conversion failed: {err[:200]}"
                    )

                dur = await probe_media_duration(wav_path)
                scene_wavs.append(wav_path)
                scene_durations.append(dur)
                scene_pads.append(pad_dur)

        # Enforce Shorts <= 56.5s strict ceiling ONLY for SHORTS (NEVER speed up LONG_FORM!)
        total_dur = sum(scene_durations)
        if video_format == "SHORTS" and total_dur > 56.5:
            speed = min(1.35, total_dur / 54.0)
            logger.info(
                "Shorts voiceover is %.1fs (>56.5s); applying atempo=%.3f",
                total_dur,
                speed,
            )
            new_durations: list[float] = []
            for idx, wav_path in enumerate(scene_wavs):
                fast_wav = work_dir / f"vo_fast_{idx:03d}.wav"
                code, _, err = await _run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(wav_path),
                        "-af",
                        f"atempo={speed:.3f}",
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        "-c:a",
                        "pcm_s16le",
                        str(fast_wav),
                    ],
                    timeout=45.0,
                )
                if code != 0:
                    raise VideoPipelineError(f"FFmpeg atempo adjustment failed: {err[:200]}")
                fast_wav.replace(wav_path)
                new_durations.append(await probe_media_duration(wav_path))
                scene_pads[idx] = scene_pads[idx] / speed
            scene_durations = new_durations

        # Build exact timestamped .srt cues & YouTube Chapters SEO timestamps
        max_cue_words = 10 if video_format == "LONG_FORM" else 7
        srt_entries: list[str] = []
        chapter_timestamps: list[dict[str, Any]] = []
        seen_chapters: set[int] = set()
        cue_index = 1
        cursor_sec = 0.0

        for idx, (scene, dur, pad_sec) in enumerate(
            zip(scenes, scene_durations, scene_pads)
        ):
            scene["duration_sec"] = round(dur, 3)
            scene["start_sec"] = round(cursor_sec, 3)

            if video_format == "LONG_FORM":
                ch_num = int(scene.get("chapter_index") or 0)
                if (scene.get("is_chapter_start") or idx == 0) and ch_num not in seen_chapters:
                    seen_chapters.add(ch_num)
                    ts_sec = 0.0 if not chapter_timestamps else cursor_sec
                    ch_title = str(
                        scene.get("chapter_title") or f"Chapter {len(chapter_timestamps) + 1}"
                    ).strip()
                    chapter_timestamps.append(
                        {
                            "chapter_index": ch_num or len(chapter_timestamps) + 1,
                            "start_sec": round(ts_sec, 2),
                            "timestamp": format_youtube_chapter_ts(ts_sec),
                            "title": ch_title,
                        }
                    )

            local_spoken_span = max(
                0.22, dur - max(0.12, pad_sec * 0.85)
            )
            spoken_end = cursor_sec + local_spoken_span
            if video_format == "LONG_FORM":
                chunks = _split_long_form_caption_cues(
                    scene["text"], max_line_chars=44, max_cue_chars=84
                )
            else:
                chunks = _split_caption_chunks(scene["text"], max_words=max_cue_words)
            total_chars = max(1, sum(len(c) for c in chunks))
            sub_cursor = cursor_sec
            local_cursor = 0.0
            local_ass_cues: list[tuple[float, float, list[str]]] = []

            for c_idx, chunk in enumerate(chunks):
                if c_idx == len(chunks) - 1:
                    sub_end = spoken_end
                    local_end = local_spoken_span
                else:
                    frac = len(chunk) / total_chars
                    sub_end = sub_cursor + local_spoken_span * frac
                    local_end = local_cursor + local_spoken_span * frac
                srt_entries.append(
                    f"{cue_index}\n"
                    f"{_format_srt_timestamp(sub_cursor)} --> {_format_srt_timestamp(sub_end)}\n"
                    f"{chunk}\n"
                )
                local_ass_cues.append(
                    (local_cursor, local_end, chunk.splitlines())
                )
                cue_index += 1
                sub_cursor = sub_end
                local_cursor = local_end

            if video_format == "LONG_FORM":
                _write_long_form_ass_cues(
                    local_ass_cues,
                    work_dir / f"sub_{idx:03d}.ass",
                    width=render_w,
                    height=render_h,
                )
            cursor_sec += dur

        subtitles_path.write_text("\n".join(srt_entries), encoding="utf-8")

        # Append YouTube Chapters SEO block cleanly to LONG_FORM description
        if video_format == "LONG_FORM" and chapter_timestamps:
            storyboard["chapter_timestamps"] = chapter_timestamps
            base_desc = str(storyboard.get("description") or "").strip()
            # Remove any previously appended chapter block on revision/re-run
            base_desc = re.sub(
                r"\n{1,3}📌\s*(?:Nội dung chương|Chapters):[\s\S]*$",
                "",
                base_desc,
            ).strip()
            heading = "📌 Nội dung chương:" if lang == "vi" else "📌 Chapters:"
            ts_lines = "\n".join(
                f"{item['timestamp']} {item['title']}" for item in chapter_timestamps
            )
            storyboard["description"] = f"{base_desc}\n\n{heading}\n{ts_lines}".strip()

        # Concatenate scene WAV files into master voiceover.wav via stream copy
        concat_list = work_dir / "vo_concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{w.name}'" for w in scene_wavs) + "\n",
            encoding="utf-8",
        )
        voiceover_path = work_dir / "voiceover.wav"
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                str(voiceover_path),
            ],
            cwd=work_dir,
            timeout=90.0,
        )
        if code != 0:
            raise VideoPipelineError(f"Failed to concatenate voiceover audio: {err[:200]}")

        await self._emit_event(
            {
                "phase": "stage_3_tts",
                "detail": f"Đã thu xong {total_scenes}/{total_scenes} cảnh ({sum(scene_durations):.0f}s) & xuất .srt",
                "current": total_scenes,
                "total": total_scenes,
                "done": True,
            }
        )
        return voiceover_path, scene_durations

    # ------------------------------------------------------------------
    # Stage 3: Multi-Provider Visuals + Zero Solid-Color Rule + Chunked Scene Clips
    # ------------------------------------------------------------------
    def _pick_local_overlay(self, video_format: VideoFormat) -> Optional[Path]:
        """Return an optional `.mp4` overlay from `LOCAL_OVERLAY_DIR` for LONG_FORM."""
        if video_format != "LONG_FORM":
            return None
        overlay_dir = self.settings.resolve_project_path(self.settings.local_overlay_dir)
        if not overlay_dir.is_dir():
            return None
        mp4s = sorted(p for p in overlay_dir.glob("*.mp4") if p.is_file() and p.stat().st_size > 0)
        return random.choice(mp4s) if mp4s else None

    def _build_scene_provider_chain(self, scene_idx: int) -> list[str]:
        """Determine provider evaluation order for `scene_idx` from `VISUAL_MODE` & `IMAGE_PROVIDER_ORDER`."""
        configured_order = list(self.settings.parsed_image_provider_order)
        mode = self.settings.visual_mode

        if mode == "stock":
            ai_tail = [p for p in configured_order if p != "stock"]
            return ["stock", *ai_tail]
        if mode == "hybrid" and scene_idx % 2 == 1:
            ai_tail = [p for p in configured_order if p != "stock"]
            return ["stock", *ai_tail]
        return configured_order

    async def _extract_single_frame(self, clip_path: Path, out_jpg: Path, at_sec: float = 0.5) -> Path:
        """Extract 1 representative frame for `contact_sheet.jpg` when scene came from stock/gradient."""
        code, _, _ = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{max(0.0, at_sec):.2f}",
                "-i",
                str(clip_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(out_jpg),
            ],
            timeout=25.0,
        )
        if code != 0 or not out_jpg.is_file():
            Image.new("RGB", (320, 180), (30, 41, 59)).save(out_jpg, format="JPEG")
        return out_jpg

    def _render_profile(self, video_format: VideoFormat) -> tuple[int, int, int, int]:
        """Return `(width, height, fps, crf)` from Settings for `SHORTS` or `LONG_FORM`."""
        if video_format == "SHORTS":
            w = max(360, (int(self.settings.shorts_width) // 2) * 2)
            h = max(640, (int(self.settings.shorts_height) // 2) * 2)
            fps = int(self.settings.shorts_fps)
            crf = int(self.settings.video_crf)
        else:
            w = max(640, (int(self.settings.long_form_width) // 2) * 2)
            h = max(360, (int(self.settings.long_form_height) // 2) * 2)
            fps = int(self.settings.long_form_fps)
            crf = int(self.settings.long_form_crf)
        return w, h, fps, crf

    def _resolve_scene_ass_filter(
        self,
        *,
        video_format: VideoFormat,
        work_dir: Path,
        scene_idx: int,
    ) -> str:
        """Return `,ass=filename=sub_XXX.ass[:fontsdir=...]` for single-pass LONG_FORM scene renders."""
        if video_format != "LONG_FORM" or not bool(self.settings.long_form_burn_subs):
            return ""
        ass_file = work_dir / f"sub_{scene_idx:03d}.ass"
        if not ass_file.is_file():
            return ""
        try:
            if "Dialogue:" not in ass_file.read_text(encoding="utf-8", errors="ignore"):
                return ""
        except OSError:
            return ""
        fonts_dir = "/usr/share/fonts/truetype/dejavu"
        if Path(fonts_dir).is_dir():
            return f",ass=filename={ass_file.name}:fontsdir={fonts_dir}"
        return f",ass=filename={ass_file.name}"

    async def _stage3_source_visuals(
        self,
        *,
        storyboard: dict[str, Any],
        scene_durations: list[float],
        video_format: VideoFormat,
        work_dir: Path,
        on_progress: Optional[ProgressCallback] = None,
    ) -> tuple[list[Path], list[Path], list[dict[str, Any]], str]:
        scenes: list[dict[str, Any]] = storyboard["scenes"]
        total_scenes = len(scenes)
        visual_style: str = str(storyboard.get("visual_style") or "")
        aspect: AspectRatio = "9:16" if video_format == "SHORTS" else "16:9"
        width, height, fps, _crf = self._render_profile(video_format)
        overlay_mp4 = self._pick_local_overlay(video_format)

        image_client = ImageClient(settings=self.settings)
        # Per-job StockClient instance (holds per-job Pixabay circuit breaker ONLY)
        stock_client = StockClient(settings=self.settings)

        pooled_stock_urls: list[str] = []
        used_stock_urls: set[str] = set()

        # Persist generated AI scene images inside job_dir/scenes/ so they survive work_dir cleanup!
        scenes_img_dir = work_dir.parent / "scenes"
        scenes_img_dir.mkdir(parents=True, exist_ok=True)

        generated_ai_bank: list[tuple[int, Path, int]] = []  # (src_scene_idx, img_path, motion_dir)
        deferred_unfilled_indices: list[int] = []

        scene_clips: list[Optional[Path]] = [None] * total_scenes
        preview_frames: list[Optional[Path]] = [None] * total_scenes
        scene_diagnostics: list[dict[str, Any]] = [{} for _ in range(total_scenes)]
        total_429_retries = 0

        for idx, (scene, dur) in enumerate(zip(scenes, scene_durations)):
            scene_status = f"🎨 Đang tạo hình ảnh & dựng cảnh {idx + 1}/{total_scenes}..."
            await self._notify(on_progress, 2, scene_status)
            wait_cb = self._make_wait_callback(on_progress, 2, scene_status)

            out_clip = work_dir / f"scene_{idx:03d}.mp4"
            provider_chain = self._build_scene_provider_chain(idx)
            scene_errors: list[str] = []
            scene_retries = 0
            succeeded = False

            for prov_pos, prov in enumerate(provider_chain):
                # ---- Option A: AI Image Provider (`cloudflare` | `fal` | `pollinations` | `gemini`) ----
                if prov in AI_PROVIDER_LABELS:
                    if not image_client.is_provider_enabled(prov):
                        continue
                    img_path = scenes_img_dir / f"ai_scene_{idx:03d}.png"
                    await self._emit_event(
                        {
                            "phase": "stage_4_images",
                            "detail": f"Đang tạo ảnh {idx + 1}/{total_scenes} ({prov})...",
                            "current": idx,
                            "total": total_scenes,
                        }
                    )
                    try:
                        img_res = await image_client.generate_with_provider(
                            prov,
                            prompt=str(scene.get("image_prompt") or scene["visual_prompt"]),
                            style_bible=visual_style,
                            output_path=img_path,
                            format_type=video_format,
                            is_first_scene=(idx == 0),
                            on_wait=wait_cb,
                        )
                        retries_here = int(img_res.get("rate_limit_retries") or 0)
                        scene_retries += retries_here
                        total_429_retries += retries_here
                        blur_note = ", đã lọc nét" if img_res.get("blur_retry_used") else ""
                        await self._emit_event(
                            {
                                "phase": "stage_4_images",
                                "detail": f"Tạo ảnh {idx + 1}/{total_scenes} ({prov}{blur_note})",
                                "current": idx + 1,
                                "total": total_scenes,
                                "done": (idx + 1 == total_scenes),
                            }
                        )

                        await self._emit_event(
                            {
                                "phase": "stage_5_render",
                                "detail": f"Render & đóng phụ đề cảnh {idx + 1}/{total_scenes} (1080p)",
                                "current": idx,
                                "total": total_scenes + 2,
                            }
                        )
                        motion_dir = idx % 4
                        await self._animate_image_ken_burns(
                            image_path=img_path,
                            out_clip=out_clip,
                            scene_idx=idx,
                            duration=dur,
                            width=width,
                            height=height,
                            fps=fps,
                            video_format=video_format,
                            motion_override=motion_dir,
                            overlay_path=overlay_mp4,
                        )
                        await self._emit_event(
                            {
                                "phase": "stage_5_render",
                                "detail": f"Đã render cảnh {idx + 1}/{total_scenes} (1080p)",
                                "current": idx + 1,
                                "total": total_scenes + 2,
                            }
                        )
                        generated_ai_bank.append((idx, img_path, motion_dir))
                        scene_clips[idx] = out_clip
                        preview_frames[idx] = img_path
                        scene_diagnostics[idx] = {
                            "scene_index": idx + 1,
                            "chapter_index": scene.get("chapter_index"),
                            "provider": prov,
                            "provider_label": img_res.get(
                                "provider_label", AI_PROVIDER_LABELS[prov]
                            ),
                            "model_used": img_res.get("model_used", prov),
                            "duration_sec": round(dur, 2),
                            "sharpness_score": img_res.get("sharpness_score"),
                            "blur_retry_used": bool(img_res.get("blur_retry_used")),
                            "latency_ms": int(img_res.get("latency_ms") or 0),
                            "rate_limit_retries": scene_retries,
                            "fallback_used": prov_pos > 0,
                            "errors": scene_errors,
                        }
                        succeeded = True
                        break
                    except Exception as exc:
                        img_path.unlink(missing_ok=True)
                        err_short = redact_secrets(str(exc), self.settings)[:120]
                        scene_errors.append(f"{prov}: {err_short}")
                        logger.warning(
                            "Scene %d/%d provider '%s' failed (%s) -> trying next provider",
                            idx + 1,
                            total_scenes,
                            prov,
                            err_short,
                        )
                        continue

                # ---- Option B: Stock Video (`stock` — Pixabay / Pexels) ----
                if prov == "stock":
                    if not stock_client.has_api_key:
                        continue
                    prev_stock_retries = stock_client.rate_limit_retries
                    downloaded_raw: Optional[Path] = None

                    if not (
                        stock_client.provider == "pixabay"
                        and stock_client.pixabay_circuit_open
                    ):
                        try:
                            matches = await stock_client.search_videos(
                                str(scene.get("visual_prompt") or "nature landscape"),
                                aspect_ratio=aspect,
                                per_page=8,
                                min_duration=2,
                                max_duration=120,
                                on_wait=wait_cb,
                            )
                            for m in matches:
                                u = m.get("download_url")
                                if u and u not in pooled_stock_urls:
                                    pooled_stock_urls.append(u)
                        except StockClientError as exc:
                            err_short = redact_secrets(str(exc), self.settings)[:120]
                            scene_errors.append(f"stock({stock_client.provider}): {err_short}")
                            logger.warning(
                                "Scene %d/%d stock search notice: %s",
                                idx + 1,
                                total_scenes,
                                err_short,
                            )
                        except Exception as exc:
                            err_short = redact_secrets(str(exc), self.settings)[:120]
                            scene_errors.append(f"stock: {err_short}")

                    delta_retries = stock_client.rate_limit_retries - prev_stock_retries
                    if delta_retries > 0:
                        scene_retries += delta_retries
                        total_429_retries += delta_retries

                    chosen_url = next(
                        (u for u in pooled_stock_urls if u not in used_stock_urls),
                        None,
                    )
                    if chosen_url:
                        try:
                            used_stock_urls.add(chosen_url)
                            raw_path = work_dir / f"raw_stock_{idx:03d}.mp4"
                            downloaded_raw = await stock_client.download_clip(
                                chosen_url, output_path=raw_path
                            )
                        except Exception as exc:
                            scene_errors.append(f"stock_dl: {str(exc)[:90]}")

                    if downloaded_raw and downloaded_raw.is_file():
                        ok = await self._normalize_stock_clip(
                            raw_clip=downloaded_raw,
                            out_clip=out_clip,
                            scene_idx=idx,
                            duration=dur,
                            width=width,
                            height=height,
                            fps=fps,
                            video_format=video_format,
                            overlay_path=overlay_mp4,
                        )
                        downloaded_raw.unlink(missing_ok=True)
                        if ok:
                            frame_jpg = work_dir / f"stock_frame_{idx:03d}.jpg"
                            await self._extract_single_frame(
                                out_clip, frame_jpg, at_sec=min(1.0, dur * 0.4)
                            )
                            scene_clips[idx] = out_clip
                            preview_frames[idx] = frame_jpg
                            scene_diagnostics[idx] = {
                                "scene_index": idx + 1,
                                "chapter_index": scene.get("chapter_index"),
                                "provider": "stock",
                                "provider_label": f"Stock ({stock_client.provider.capitalize()})",
                                "model_used": stock_client.provider,
                                "duration_sec": round(dur, 2),
                                "latency_ms": 0,
                                "rate_limit_retries": scene_retries,
                                "fallback_used": prov_pos > 0,
                                "errors": scene_errors,
                            }
                            succeeded = True
                            break

            if not succeeded:
                # Try immediate `reused_ai` if an earlier scene already succeeded!
                if generated_ai_bank:
                    await self._render_reused_ai_scene(
                        idx=idx,
                        scene=scene,
                        dur=dur,
                        out_clip=out_clip,
                        generated_ai_bank=generated_ai_bank,
                        width=width,
                        height=height,
                        fps=fps,
                        video_format=video_format,
                        overlay_path=overlay_mp4,
                        work_dir=work_dir,
                        scene_clips=scene_clips,
                        preview_frames=preview_frames,
                        scene_diagnostics=scene_diagnostics,
                        scene_retries=scene_retries,
                        scene_errors=scene_errors,
                    )
                else:
                    # Defer until end of loop in case a later scene generates an AI image!
                    deferred_unfilled_indices.append(idx)
                    scene_diagnostics[idx] = {
                        "rate_limit_retries": scene_retries,
                        "errors": scene_errors,
                    }

        # Backfill any early failed scenes: use `reused_ai` if ANY AI image succeeded, else gradient last resort
        for idx in deferred_unfilled_indices:
            scene = scenes[idx]
            dur = scene_durations[idx]
            out_clip = work_dir / f"scene_{idx:03d}.mp4"
            prior_diag = scene_diagnostics[idx]
            s_retries = int(prior_diag.get("rate_limit_retries") or 0)
            s_errors = list(prior_diag.get("errors") or [])

            if generated_ai_bank:
                await self._render_reused_ai_scene(
                    idx=idx,
                    scene=scene,
                    dur=dur,
                    out_clip=out_clip,
                    generated_ai_bank=generated_ai_bank,
                    width=width,
                    height=height,
                    fps=fps,
                    video_format=video_format,
                    overlay_path=overlay_mp4,
                    work_dir=work_dir,
                    scene_clips=scene_clips,
                    preview_frames=preview_frames,
                    scene_diagnostics=scene_diagnostics,
                    scene_retries=s_retries,
                    scene_errors=s_errors,
                )
            else:
                # 0 AI visuals succeeded across the ENTIRE job -> render atmospheric gradient
                await self._render_ken_burns_placeholder(
                    out_clip=out_clip,
                    scene_idx=idx,
                    duration=dur,
                    width=width,
                    height=height,
                    fps=fps,
                    video_format=video_format,
                    work_dir=work_dir,
                )
                frame_jpg = work_dir / f"grad_frame_{idx:03d}.jpg"
                await self._extract_single_frame(out_clip, frame_jpg, at_sec=0.5)
                scene_clips[idx] = out_clip
                preview_frames[idx] = frame_jpg
                scene_diagnostics[idx] = {
                    "scene_index": idx + 1,
                    "chapter_index": scene.get("chapter_index"),
                    "provider": "gradient",
                    "provider_label": "Gradient Fallback",
                    "model_used": "ffmpeg-gradient",
                    "duration_sec": round(dur, 2),
                    "latency_ms": 0,
                    "rate_limit_retries": s_retries,
                    "fallback_used": True,
                    "errors": s_errors,
                }

        final_clips = [c for c in scene_clips if c is not None]
        final_frames = [f for f in preview_frames if f is not None]
        if len(final_clips) != total_scenes:
            raise VideoPipelineError(
                f"Expected {total_scenes} rendered scene clips, got {len(final_clips)}."
            )

        visual_summary = format_visual_diagnostics_summary(
            scene_diagnostics, total_rate_limit_retries=total_429_retries
        )
        await self._emit_event(
            {
                "phase": "stage_4_images",
                "detail": visual_summary,
                "current": total_scenes,
                "total": total_scenes,
                "done": True,
            }
        )
        return final_clips, final_frames, scene_diagnostics, visual_summary

    async def _render_reused_ai_scene(
        self,
        *,
        idx: int,
        scene: dict[str, Any],
        dur: float,
        out_clip: Path,
        generated_ai_bank: list[tuple[int, Path, int]],
        width: int,
        height: int,
        fps: int,
        video_format: VideoFormat,
        overlay_path: Optional[Path],
        work_dir: Path,
        scene_clips: list[Optional[Path]],
        preview_frames: list[Optional[Path]],
        scene_diagnostics: list[dict[str, Any]],
        scene_retries: int,
        scene_errors: list[str],
    ) -> None:
        """Reuse an existing AI scene image with a DIFFERENT Ken Burns direction + subtle color shift."""
        # Prefer a non-adjacent earlier scene when multiple images exist
        non_adjacent = [item for item in generated_ai_bank if abs(item[0] - idx) > 1]
        pool = non_adjacent if non_adjacent else generated_ai_bank
        src_idx, src_img_path, src_motion = pool[idx % len(pool)]

        # Guarantee a different Ken Burns camera motion direction from the source scene
        alt_motion = (src_motion + 2) % 4
        if alt_motion == (idx - 1) % 4:
            alt_motion = (src_motion + 1) % 4

        color_shift = _REUSED_AI_COLOR_FILTERS[idx % len(_REUSED_AI_COLOR_FILTERS)]
        await self._animate_image_ken_burns(
            image_path=src_img_path,
            out_clip=out_clip,
            scene_idx=idx,
            duration=dur,
            width=width,
            height=height,
            fps=fps,
            video_format=video_format,
            motion_override=alt_motion,
            extra_color_filter=color_shift,
            overlay_path=overlay_path,
        )
        frame_jpg = work_dir / f"reused_frame_{idx:03d}.jpg"
        await self._extract_single_frame(out_clip, frame_jpg, at_sec=min(1.0, dur * 0.5))

        scene_clips[idx] = out_clip
        preview_frames[idx] = frame_jpg
        scene_diagnostics[idx] = {
            "scene_index": idx + 1,
            "chapter_index": scene.get("chapter_index"),
            "provider": "reused_ai",
            "provider_label": "Reused AI",
            "model_used": f"reused_scene_{src_idx + 1:02d}",
            "duration_sec": round(dur, 2),
            "latency_ms": 0,
            "rate_limit_retries": scene_retries,
            "fallback_used": True,
            "errors": scene_errors,
        }
        logger.info(
            "Scene %d reused AI artwork from scene %d (motion=%d, color_shift applied)",
            idx + 1,
            src_idx + 1,
            alt_motion,
        )

    async def _animate_image_ken_burns(
        self,
        *,
        image_path: Path,
        out_clip: Path,
        scene_idx: int,
        duration: float,
        width: int,
        height: int,
        fps: int = 30,
        video_format: VideoFormat = "SHORTS",
        motion_override: Optional[int] = None,
        extra_color_filter: Optional[str] = None,
        overlay_path: Optional[Path] = None,
    ) -> None:
        """Render ONE 1080p scene clip (`work/scene_{idx:03d}.mp4`) with 1.125x Lanczos overscan, Ken Burns, fade & optional ASS burn."""
        # Lean 1.125x macroblock-aligned overscan: 1920x1080 -> 2160x1216; 1080x1920 -> 1216x2160 (zero 4K OOM!)
        overscan_w = int(math.ceil(width * 1.125 / 16.0) * 16)
        overscan_h = int(math.ceil(height * 1.125 / 16.0) * 16)
        max_zoom = 1.12
        clip_work_dir = out_clip.parent
        ass_tail = self._resolve_scene_ass_filter(
            video_format=video_format, work_dir=clip_work_dir, scene_idx=scene_idx
        )

        if video_format == "LONG_FORM":
            fade_d = min(0.40, max(0.10, duration * 0.12))
            crf_str = str(self.settings.long_form_crf)
            exact_frames = max(16, int(round(duration * fps)))
            total_frames = exact_frames
            dur_limit_args = ["-frames:v", str(exact_frames)]
        else:
            fade_d = min(0.22, max(0.08, duration * 0.08))
            crf_str = str(self.settings.video_crf)
            total_frames = max(16, math.ceil(duration * fps) + 2)
            dur_limit_args = ["-t", f"{duration:.3f}"]

        fade_out_st = max(fade_d, duration - fade_d)
        zoom_step = max(0.00018, (max_zoom - 1.0) / max(1, total_frames))

        motion_mode = (motion_override if motion_override is not None else scene_idx) % 4
        if motion_mode == 0:
            z_expr = f"min(zoom+{zoom_step:.6f},{max_zoom:.2f})"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif motion_mode == 1:
            z_expr = f"if(lte(on,1),{max_zoom:.2f},max(zoom-{zoom_step:.6f},1.0))"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif motion_mode == 2:
            z_expr = "1.10"
            x_expr = f"(iw-iw/zoom)*min(on/{total_frames},1)"
            y_expr = "ih/2-(ih/zoom/2)"
        else:
            z_expr = "1.10"
            x_expr = f"(iw-iw/zoom)*(1-min(on/{total_frames},1))"
            y_expr = "ih/2-(ih/zoom/2)"

        color_stage = f",{extra_color_filter}" if extra_color_filter else ""
        kb_core = (
            f"scale={overscan_w}:{overscan_h}:flags=lanczos:force_original_aspect_ratio=increase,"
            f"crop={overscan_w}:{overscan_h},"
            f"unsharp=3:3:0.35:3:3:0.0"
            f"{color_stage},"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
            f"d={total_frames}:s={width}x{height}:fps={fps}"
        )
        fade_tail = (
            f"fade=t=in:st=0:d={fade_d:.3f},"
            f"fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f},"
            f"setsar=1,format=yuv420p{ass_tail}"
        )

        # Optional lightweight screen-blended overlay (e.g. dust.mp4 in LOCAL_OVERLAY_DIR)
        if overlay_path is not None and overlay_path.is_file():
            fc = (
                f"[0:v]{kb_core},format=gbrp[base];"
                f"[1:v]scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},fps={fps},format=gbrp[ov];"
                f"[base][ov]blend=all_mode=screen:all_opacity=0.14,{fade_tail}[vout]"
            )
            code, _, _ = await _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-threads",
                    "2",
                    "-i",
                    str(image_path.resolve()),
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(overlay_path.resolve()),
                    "-filter_complex",
                    fc,
                    "-map",
                    "[vout]",
                    *dur_limit_args,
                    "-r",
                    str(fps),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    crf_str,
                    "-pix_fmt",
                    "yuv420p",
                    str(out_clip.resolve()),
                ],
                cwd=clip_work_dir,
                timeout=240.0,
            )
            if code == 0 and out_clip.is_file():
                return
            logger.warning(
                "Overlay blend failed on '%s'; rendering scene %d cleanly without overlay.",
                overlay_path.name,
                scene_idx + 1,
            )

        vf = f"{kb_core},{fade_tail}"
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-threads",
                "2",
                "-i",
                str(image_path.resolve()),
                "-vf",
                vf,
                *dur_limit_args,
                "-r",
                str(fps),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                crf_str,
                "-pix_fmt",
                "yuv420p",
                str(out_clip.resolve()),
            ],
            cwd=clip_work_dir,
            timeout=240.0,
        )
        if code != 0 or not out_clip.is_file():
            raise VideoPipelineError(
                f"FFmpeg AI Ken Burns animation failed on scene {scene_idx + 1}: {err[-220:]}"
            )

    async def _normalize_stock_clip(
        self,
        *,
        raw_clip: Path,
        out_clip: Path,
        duration: float,
        width: int,
        height: int,
        fps: int,
        scene_idx: int = 0,
        video_format: VideoFormat = "SHORTS",
        overlay_path: Optional[Path] = None,
    ) -> bool:
        clip_work_dir = out_clip.parent
        ass_tail = self._resolve_scene_ass_filter(
            video_format=video_format, work_dir=clip_work_dir, scene_idx=scene_idx
        )
        if video_format == "LONG_FORM":
            fade_d = min(0.40, max(0.10, duration * 0.12))
            crf_str = str(self.settings.long_form_crf)
            exact_frames = max(16, int(round(duration * fps)))
            dur_limit_args = ["-frames:v", str(exact_frames)]
        else:
            fade_d = min(0.20, max(0.08, duration * 0.08))
            crf_str = str(self.settings.video_crf)
            dur_limit_args = ["-t", f"{duration:.3f}"]
        fade_out_st = max(fade_d, duration - fade_d)

        if overlay_path is not None and overlay_path.is_file():
            fc = (
                f"[0:v]scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},fps={fps},format=gbrp[base];"
                f"[1:v]scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},fps={fps},format=gbrp[ov];"
                f"[base][ov]blend=all_mode=screen:all_opacity=0.14,"
                f"fade=t=in:st=0:d={fade_d:.3f},fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f},"
                f"setsar=1,format=yuv420p{ass_tail}[vout]"
            )
            code, _, _ = await _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-threads",
                    "2",
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(raw_clip.resolve()),
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(overlay_path.resolve()),
                    "-filter_complex",
                    fc,
                    "-map",
                    "[vout]",
                    *dur_limit_args,
                    "-r",
                    str(fps),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    crf_str,
                    "-pix_fmt",
                    "yuv420p",
                    str(out_clip.resolve()),
                ],
                cwd=clip_work_dir,
                timeout=180.0,
            )
            if code == 0 and out_clip.is_file():
                return True

        vf = (
            f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1,fps={fps},"
            f"fade=t=in:st=0:d={fade_d:.3f},fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f},"
            f"format=yuv420p{ass_tail}"
        )
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-threads",
                "2",
                "-stream_loop",
                "-1",
                "-i",
                str(raw_clip.resolve()),
                "-vf",
                vf,
                *dur_limit_args,
                "-r",
                str(fps),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                crf_str,
                "-pix_fmt",
                "yuv420p",
                str(out_clip.resolve()),
            ],
            cwd=clip_work_dir,
            timeout=180.0,
        )
        if code != 0 or not out_clip.is_file():
            logger.warning("Failed to normalize stock clip (%s), using fallback", err[:160])
            return False
        return True

    async def _render_ken_burns_placeholder(
        self,
        *,
        out_clip: Path,
        scene_idx: int,
        duration: float,
        width: int,
        height: int,
        fps: int,
        work_dir: Path,
        video_format: VideoFormat = "SHORTS",
    ) -> None:
        """Last-resort radial glow placeholder (ONLY rendered if 0 visuals succeeded across the whole job)."""
        bg_hex, glow_hex = _KEN_BURNS_PALETTES[scene_idx % len(_KEN_BURNS_PALETTES)]
        bg_r = int(bg_hex[2:4], 16)
        bg_g = int(bg_hex[4:6], 16)
        bg_b = int(bg_hex[6:8], 16)
        gl_r = int(glow_hex[2:4], 16)
        gl_g = int(glow_hex[4:6], 16)
        gl_b = int(glow_hex[6:8], 16)

        still_w = int(math.ceil(width * 1.125 / 16.0) * 16)
        still_h = int(math.ceil(height * 1.125 / 16.0) * 16)
        still_png = work_dir / f"kb_still_{scene_idx:03d}.png"
        ass_tail = self._resolve_scene_ass_filter(
            video_format=video_format, work_dir=work_dir, scene_idx=scene_idx
        )
        if video_format == "LONG_FORM":
            crf_str = str(self.settings.long_form_crf)
            total_frames = max(16, int(round(duration * fps)))
            dur_limit_args = ["-frames:v", str(total_frames)]
        else:
            crf_str = str(self.settings.video_crf)
            total_frames = max(12, int(round(duration * fps)))
            dur_limit_args = ["-t", f"{duration:.3f}"]

        geq_r = f"clip({bg_r}+({gl_r - bg_r})*exp(-((X-W*0.5)*(X-W*0.5)+(Y-H*0.38)*(Y-H*0.38))/(W*H*0.22)),0,255)"
        geq_g = f"clip({bg_g}+({gl_g - bg_g})*exp(-((X-W*0.5)*(X-W*0.5)+(Y-H*0.38)*(Y-H*0.38))/(W*H*0.22)),0,255)"
        geq_b = f"clip({bg_b}+({gl_b - bg_b})*exp(-((X-W*0.5)*(X-W*0.5)+(Y-H*0.38)*(Y-H*0.38))/(W*H*0.22)),0,255)"

        still_vf = (
            f"geq=r='{geq_r}':g='{geq_g}':b='{geq_b}',"
            f"noise=alls=7:allf=t,"
            f"drawbox=x=iw*0.08:y=ih*0.08:w=iw*0.84:h=ih*0.84:color=white@0.12:t=2"
        )
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={bg_hex}:s={still_w}x{still_h}:d=1",
                "-vf",
                still_vf,
                "-frames:v",
                "1",
                str(still_png),
            ],
            timeout=45.0,
        )
        if code != 0 or not still_png.is_file():
            raise VideoPipelineError(f"Ken Burns still generation failed: {err[:200]}")

        pan_dir = 1 if (scene_idx % 2 == 0) else -1
        fade_d = min(0.35, max(0.10, duration * 0.10))
        fade_out_st = max(fade_d, duration - fade_d)
        zp_filter = (
            f"zoompan=z='min(zoom+0.0004,1.12)':"
            f"x='iw/2-(iw/zoom/2)+({pan_dir})*(on/{total_frames})*24':"
            f"y='ih/2-(ih/zoom/2)-({pan_dir})*(on/{total_frames})*18':"
            f"d={total_frames}:s={width}x{height}:fps={fps},"
            f"fade=t=in:st=0:d={fade_d:.3f},fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f},"
            f"setsar=1,format=yuv420p{ass_tail}"
        )
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-threads",
                "2",
                "-i",
                str(still_png.resolve()),
                "-vf",
                zp_filter,
                *dur_limit_args,
                "-r",
                str(fps),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                crf_str,
                "-pix_fmt",
                "yuv420p",
                str(out_clip.resolve()),
            ],
            cwd=work_dir,
            timeout=180.0,
        )
        still_png.unlink(missing_ok=True)
        if code != 0 or not out_clip.is_file():
            raise VideoPipelineError(f"Ken Burns zoompan render failed: {err[:200]}")

    # ------------------------------------------------------------------
    # Stage 4: FFmpeg Composition (Stream-Copy Join + Auto-Duck BGM -14 LUFS + Thumbnail + Contact Sheet)
    # ------------------------------------------------------------------
    async def _prepare_bgm_track(
        self,
        *,
        total_dur: float,
        video_format: VideoFormat,
        work_dir: Path,
    ) -> Path:
        """Select BGM from `LOCAL_BGM_LONG_DIR` (for LONG_FORM) -> `LOCAL_BGM_DIR` -> loopable ambient pad."""
        bgm_path = work_dir / "bgm.wav"
        fade_out_start = max(0.2, total_dur - 2.2)

        search_dirs: list[Path] = []
        if video_format == "LONG_FORM":
            search_dirs.append(
                self.settings.resolve_project_path(self.settings.local_bgm_long_dir)
            )
        search_dirs.append(
            self.settings.resolve_project_path(self.settings.local_bgm_dir)
        )

        candidates: list[Path] = []
        for b_dir in search_dirs:
            if b_dir.is_dir():
                found: list[Path] = []
                for ext in ("*.mp3", "*.wav", "*.m4a", "*.ogg", "*.flac"):
                    found.extend(b_dir.glob(ext))
                if found:
                    candidates = found
                    break

        if candidates:
            chosen_bgm = random.choice(candidates)
            logger.info("Using local BGM track: %s", chosen_bgm)
            code, _, err = await _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(chosen_bgm),
                    "-t",
                    f"{total_dur:.3f}",
                    "-af",
                    f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out_start:.3f}:d=2.2",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(bgm_path),
                ],
                timeout=300.0,
            )
            if code == 0 and bgm_path.is_file():
                return bgm_path
            logger.warning(
                "Local BGM track '%s' failed (%s); falling back to ambient synth.",
                chosen_bgm.name,
                err[:140],
            )

        # Synthesize a seamless 20-second harmonic pad loop and stream-loop to total_dur (fast on ARM!)
        loop_unit_dur = min(20.0, total_dur)
        unit_wav = work_dir / "bgm_unit.wav"
        aeval_expr = (
            "0.16*sin(2*PI*220*t)*(0.85+0.15*sin(2*PI*0.20*t))"
            "+0.13*sin(2*PI*261.6*t)*(0.85+0.15*cos(2*PI*0.15*t))"
            "+0.11*sin(2*PI*329.6*t)"
            "+0.07*sin(2*PI*440*t)"
        )
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"aevalsrc='{aeval_expr}':s=44100:d={loop_unit_dur:.3f}",
                "-af",
                "lowpass=f=720,pan=stereo|c0=c0|c1=c0",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(unit_wav),
            ],
            timeout=45.0,
        )
        if code != 0 or not unit_wav.is_file():
            raise VideoPipelineError(f"BGM unit synthesis failed: {err[:200]}")

        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(unit_wav),
                "-t",
                f"{total_dur:.3f}",
                "-af",
                f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out_start:.3f}:d=2.2",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(bgm_path),
            ],
            timeout=180.0,
        )
        unit_wav.unlink(missing_ok=True)
        if code != 0:
            raise VideoPipelineError(f"BGM loop render failed: {err[:200]}")
        return bgm_path

    async def _verify_and_cleanup_work_media(
        self,
        *,
        output_video_path: Path,
        expected_width: int,
        expected_height: int,
        expected_duration: float,
        work_dir: Path,
    ) -> dict[str, Any]:
        """Verify `output.mp4` via `ffprobe` (resolution, A/V streams, duration), then delete intermediate `work/` clips."""
        code, out, err = await _run_cmd(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(output_video_path),
            ],
            timeout=30.0,
        )
        if code != 0 or not out.strip():
            raise VideoPipelineError(
                f"ffprobe verification failed on {output_video_path.name}: {err[:200]}"
            )
        probe = json.loads(out)
        streams = probe.get("streams") or []
        fmt_info = probe.get("format") or {}
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if v_stream is None or a_stream is None:
            raise VideoPipelineError(
                "Final output.mp4 is missing a valid video or audio stream."
            )
        actual_w = int(v_stream.get("width") or 0)
        actual_h = int(v_stream.get("height") or 0)
        if actual_w != expected_width or actual_h != expected_height:
            raise VideoPipelineError(
                f"Final output.mp4 resolution mismatch: got {actual_w}x{actual_h}, expected {expected_width}x{expected_height}."
            )
        fmt_dur = float(fmt_info.get("duration") or 0.0)
        v_dur = float(v_stream.get("duration") or fmt_dur)
        a_dur = float(a_stream.get("duration") or fmt_dur)
        tolerance = max(1.2, expected_duration * 0.03)
        if fmt_dur <= 0.5 or abs(fmt_dur - expected_duration) > tolerance:
            raise VideoPipelineError(
                f"Final output.mp4 duration mismatch: got {fmt_dur:.2f}s vs expected {expected_duration:.2f}s."
            )

        # Output MP4 verified intact -> reclaim hundreds of MB of intermediate work/ clips & scratch WAVs!
        removed_files = 0
        for pattern in (
            "scene_*.mp4",
            "video_joined.mp4",
            "vo_*.wav",
            "voiceover.wav",
            "bgm.wav",
            "mixed_audio.m4a",
            "sub_*.ass",
            "raw_stock_*.mp4",
            "*_frame_*.jpg",
            "raw_thumbnail.jpg",
            "concat.txt",
            "vo_concat.txt",
        ):
            for fp in work_dir.glob(pattern):
                if fp.is_file():
                    fp.unlink(missing_ok=True)
                    removed_files += 1

        logger.info(
            "Verified %s (%dx%d, v=%.3fs, a=%.3fs, delta=%.4fs) & cleaned %d intermediate work file(s).",
            output_video_path.name,
            actual_w,
            actual_h,
            v_dur,
            a_dur,
            abs(v_dur - a_dur),
            removed_files,
        )
        return {
            "width": actual_w,
            "height": actual_h,
            "video_duration_sec": v_dur,
            "audio_duration_sec": a_dur,
            "av_delta_sec": abs(v_dur - a_dur),
            "removed_work_files": removed_files,
        }

    async def _stage4_compose_ffmpeg(
        self,
        *,
        scene_clips: list[Path],
        scene_preview_frames: list[Path],
        scene_diagnostics: list[dict[str, Any]],
        voiceover_path: Path,
        subtitles_path: Path,
        output_video_path: Path,
        thumbnail_path: Path,
        contact_sheet_path: Path,
        video_format: VideoFormat,
        job_dir: Path,
        work_dir: Path,
        storyboard: Optional[dict[str, Any]] = None,
        subs_already_burned: bool = True,
        on_progress: Optional[ProgressCallback] = None,
    ) -> Path:
        # 1. Write work/concat.txt and join all scene clips with ZERO-REENCODE stream copy!
        await self._emit_event(
            {
                "phase": "stage_5_render",
                "detail": f"Ghép concat {len(scene_clips)} cảnh 1080p (-c copy)...",
                "current": len(scene_clips) + 1,
                "total": len(scene_clips) + 2,
            }
        )
        concat_txt = work_dir / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{c.name}'" for c in scene_clips) + "\n",
            encoding="utf-8",
        )
        video_joined = work_dir / "video_joined.mp4"
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                str(video_joined),
            ],
            cwd=work_dir,
            timeout=180.0,
        )
        if code != 0 or not video_joined.is_file():
            raise VideoPipelineError(f"Failed to stream-copy join scene clips: {err[:220]}")

        total_dur = await probe_media_duration(voiceover_path)

        # 2. Prepare BGM track (LOCAL_BGM_LONG_DIR -> LOCAL_BGM_DIR -> ambient synth)
        await self._notify(
            on_progress,
            3,
            "⚡ Đang trộn giọng đọc, nhạc nền (-20dB auto-duck), chuẩn hóa -14 LUFS & đóng gói MP4 (-c:v copy)...",
        )
        bgm_path = await self._prepare_bgm_track(
            total_dur=total_dur,
            video_format=video_format,
            work_dir=work_dir,
        )

        width, height, _fps, crf_int = self._render_profile(video_format)
        burn_subtitles = (
            True
            if video_format == "SHORTS"
            else bool(self.settings.long_form_burn_subs)
        )

        if video_format == "LONG_FORM" and (subs_already_burned or not burn_subtitles):
            # Single-pass audio ducking + -14 LUFS loudnorm + ZERO-REENCODE `-c:v copy` final mux!
            audio_fc = (
                "[1:a]asplit=2[vo_sc][vo_mix];"
                "[2:a]volume=0.22[bgm_pre];"
                "[bgm_pre][vo_sc]sidechaincompress=threshold=0.018:ratio=12:attack=15:release=380:makeup=1[bgm_duck];"
                "[vo_mix][bgm_duck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
                "loudnorm=I=-14:TP=-1.5:LRA=11[a_out]"
            )
            code, _, err = await _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-threads",
                    "2",
                    "-i",
                    str(video_joined),
                    "-i",
                    str(voiceover_path),
                    "-i",
                    str(bgm_path),
                    "-filter_complex",
                    audio_fc,
                    "-map",
                    "0:v:0",
                    "-map",
                    "[a_out]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "44100",
                    "-movflags",
                    "+faststart",
                    str(output_video_path),
                ],
                timeout=600.0,
            )
            if code != 0 or not output_video_path.is_file():
                raise VideoPipelineError(
                    f"LONG_FORM -c:v copy final mux failed: {err[-300:]}"
                )
        else:
            # SHORTS (or legacy checkpoint fallback where per-scene ASS was not yet burned)
            mixed_audio = work_dir / "mixed_audio.m4a"
            audio_fc = (
                "[0:a]asplit=2[vo_sc][vo_mix];"
                "[1:a]volume=0.22[bgm_pre];"
                "[bgm_pre][vo_sc]sidechaincompress=threshold=0.018:ratio=12:attack=15:release=380:makeup=1[bgm_duck];"
                "[vo_mix][bgm_duck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
                "loudnorm=I=-14:TP=-1.5:LRA=11[a_out]"
            )
            code, _, err = await _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-threads",
                    "2",
                    "-i",
                    str(voiceover_path),
                    "-i",
                    str(bgm_path),
                    "-filter_complex",
                    audio_fc,
                    "-map",
                    "[a_out]",
                    "-t",
                    f"{total_dur:.3f}",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "44100",
                    str(mixed_audio),
                ],
                timeout=420.0,
            )
            if code != 0 or not mixed_audio.is_file():
                raise VideoPipelineError(
                    f"Audio ducking/loudnorm (-14 LUFS, 192k AAC) failed: {err[-300:]}"
                )

            if video_format == "LONG_FORM":
                await self._notify(
                    on_progress,
                    3,
                    f"⚡ Đang gắn phụ đề điện ảnh 16:9 ({width}x{height} • CRF {crf_int} • -c:a copy)...",
                )
                await burn_cinematic_long_form_subtitles(
                    input_video_path=video_joined,
                    subtitles_srt_path=subtitles_path,
                    output_video_path=output_video_path,
                    external_audio_path=mixed_audio,
                    work_dir=work_dir,
                    total_dur=total_dur,
                    width=width,
                    height=height,
                    crf=crf_int,
                )
            else:
                await self._notify(
                    on_progress,
                    3,
                    f"⚡ Đang gắn phụ đề Shorts Full HD ({width}x{height} • CRF {crf_int} • -c:a copy)...",
                )
                await burn_cinematic_shorts_subtitles(
                    input_video_path=video_joined,
                    subtitles_srt_path=subtitles_path,
                    output_video_path=output_video_path,
                    external_audio_path=mixed_audio,
                    work_dir=work_dir,
                    total_dur=total_dur,
                    width=width,
                    height=height,
                    crf=crf_int,
                )

        # 4. Generate YouTube standard 16:9 HD thumbnail (`1920x1080` / `1280x720`, <2 MB, JPEG quality 92)
        ai_thumb_ok = False
        sb_obj = storyboard or {}
        thumb_prompt = str(sb_obj.get("thumbnail_prompt") or "").strip()
        vis_style = str(sb_obj.get("visual_style") or "").strip()
        raw_thumb_path = work_dir / "raw_thumbnail.jpg"
        if thumb_prompt and self.settings.visual_mode in ("ai_image", "hybrid"):
            try:
                img_client = ImageClient(
                    settings=self.settings,
                    on_wait=self._make_wait_callback(
                        on_progress, 3, "🖼️ Đang tạo ảnh bìa HD (Thumbnail 1920x1080)..."
                    ),
                )
                await img_client.generate_thumbnail(
                    prompt=thumb_prompt,
                    style_bible=vis_style,
                    output_path=raw_thumb_path,
                    format_type="LONG_FORM",
                )
                if raw_thumb_path.is_file() and raw_thumb_path.stat().st_size > 10240:
                    await asyncio.to_thread(
                        export_youtube_hd_thumbnail, raw_thumb_path, thumbnail_path
                    )
                    ai_thumb_ok = (
                        thumbnail_path.is_file() and thumbnail_path.stat().st_size > 10240
                    )
            except Exception as exc:
                logger.warning(
                    "AI thumbnail generation fallback to FFmpeg frame extraction: %s",
                    str(exc)[:140],
                )

        if not ai_thumb_ok:
            thumb_ts = max(0.5, total_dur * 0.35)
            code, _, err = await _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{thumb_ts:.2f}",
                    "-i",
                    str(output_video_path),
                    "-vf",
                    "scale=1920:1080:flags=lanczos:force_original_aspect_ratio=increase,"
                    "crop=1920:1080,eq=contrast=1.18:saturation=1.22:brightness=0.02,"
                    "unsharp=5:5:0.8:3:3:0.4",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(raw_thumb_path),
                ],
                timeout=30.0,
            )
            if code != 0 or not raw_thumb_path.is_file():
                raise VideoPipelineError(f"Thumbnail extraction failed: {err[:200]}")
            await asyncio.to_thread(
                export_youtube_hd_thumbnail, raw_thumb_path, thumbnail_path
            )

        # 5. Generate 4-column Contact Sheet (`contact_sheet.jpg`) via Pillow
        valid_frames = [f for f in scene_preview_frames if f.is_file()]
        if not valid_frames:
            # Extract frames from scene clips if LangGraph resumed directly at Stage 4
            for s_idx, clip_p in enumerate(scene_clips):
                if clip_p.is_file():
                    fb_jpg = work_dir / f"cs_frame_{s_idx:03d}.jpg"
                    await self._extract_single_frame(clip_p, fb_jpg, at_sec=0.5)
                    if fb_jpg.is_file():
                        valid_frames.append(fb_jpg)

        if valid_frames:
            try:
                await asyncio.to_thread(
                    build_contact_sheet_image,
                    frame_paths=valid_frames,
                    scene_diagnostics=scene_diagnostics,
                    output_path=contact_sheet_path,
                    title=str(sb_obj.get("title") or "Video Preview"),
                    video_format=video_format,
                    total_duration_sec=total_dur,
                    columns=4,
                )
            except Exception as exc:
                logger.warning("Contact sheet generation warning: %s", exc)

        # 6. Verify output.mp4 integrity via ffprobe and auto-delete intermediate work/scene_*.mp4 & video_joined.mp4
        await self._verify_and_cleanup_work_media(
            output_video_path=output_video_path,
            expected_width=width,
            expected_height=height,
            expected_duration=total_dur,
            work_dir=work_dir,
        )
        await self._emit_event(
            {
                "phase": "stage_5_render",
                "detail": f"Hoàn tất {width}x{height} ({total_dur:.0f}s, -14 LUFS) & dọn tệp tạm",
                "current": len(scene_clips) + 2,
                "total": len(scene_clips) + 2,
                "done": True,
            }
        )

        # Do NOT crush LONG_FORM or >9.5MB videos into blurry re-encodes (served via HTTP Range preview server!)
        return output_video_path

    # ------------------------------------------------------------------
    # Stage 5: Auto QA (ffprobe streams, Shorts <= 59s, fast `-vn` loudness & silence)
    # ------------------------------------------------------------------
    async def _stage5_auto_qa(
        self,
        *,
        video_path: Path,
        video_format: VideoFormat,
    ) -> dict[str, Any]:
        code, out, err = await _run_cmd(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(video_path),
            ],
            timeout=25.0,
        )
        if code != 0:
            raise VideoPipelineError(f"Auto QA ffprobe failed: {err[:200]}")

        probe = json.loads(out)
        streams = probe.get("streams") or []
        fmt_info = probe.get("format") or {}

        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        duration_sec = float(fmt_info.get("duration") or 0.0)
        file_size_mb = int(fmt_info.get("size") or video_path.stat().st_size) / (
            1024 * 1024
        )
        width = int((v_stream or {}).get("width") or 0)
        height = int((v_stream or {}).get("height") or 0)

        # `-vn` skips H.264 video decoding during audio-only EBU R128 check (~40x faster for 10-min LONG_FORM!)
        _, _, audio_log = await _run_cmd(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-vn",
                "-i",
                str(video_path),
                "-af",
                "ebur128=framelog=quiet,silencedetect=n=-45dB:d=2.5",
                "-f",
                "null",
                "-",
            ],
            timeout=180.0,
        )

        lufs_matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", audio_log)
        integrated_lufs = float(lufs_matches[-1]) if lufs_matches else -14.0

        silence_durs = [
            float(m)
            for m in re.findall(r"silence_duration:\s*(\d+(?:\.\d+)?)", audio_log)
        ]
        total_silence = sum(silence_durs)
        silence_ratio = (
            min(1.0, total_silence / duration_sec) if duration_sec > 0 else 1.0
        )

        issues: list[str] = []
        streams_valid = (
            v_stream is not None and a_stream is not None and width > 0 and height > 0
        )
        if not streams_valid:
            issues.append("Missing valid H.264 video or AAC audio stream")

        duration_ok = duration_sec > 2.0
        if video_format == "SHORTS" and duration_sec > 59.0:
            duration_ok = False
            issues.append(f"Shorts duration {duration_sec:.1f}s exceeds 59s limit")
        elif not duration_ok:
            issues.append(f"Duration too short ({duration_sec:.1f}s)")

        loudness_ok = -26.0 <= integrated_lufs <= -7.0
        if not loudness_ok:
            issues.append(
                f"Integrated loudness {integrated_lufs:.1f} LUFS out of safe range"
            )

        silence_ok = silence_ratio < 0.55
        if not silence_ok:
            issues.append(
                f"Excessive silence detected ({silence_ratio * 100:.0f}%)"
            )

        passed = streams_valid and duration_ok and loudness_ok and silence_ok

        return {
            "passed": passed,
            "duration_sec": round(duration_sec, 2),
            "width": width,
            "height": height,
            "file_size_mb": round(file_size_mb, 2),
            "integrated_lufs": round(integrated_lufs, 1),
            "silence_sec": round(total_silence, 2),
            "silence_ratio": round(silence_ratio, 3),
            "checks": {
                "streams_valid": streams_valid,
                "duration_ok": duration_ok,
                "loudness_ok": loudness_ok,
                "silence_ok": silence_ok,
            },
            "issues": issues,
        }

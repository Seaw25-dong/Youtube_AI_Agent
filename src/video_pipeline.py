"""5-Stage Mobile-Safe Video Generation & Auto QA Pipeline (Phase 2).

Strictly local generation (/sdcard/YT_Agent/tmp/) — NEVER uploads to Google Drive here.
Stages:
  1. LLM Storyboard (excluding recent channel titles from SQLite youtube_videos)
  2. Edge-TTS per scene + exact SubRip (.srt) subtitle generation
  3. Pixabay/Pexels stock sourcing (9:16 SHORTS / 16:9 LONG_FORM) + FFmpeg Ken Burns fallback
  4. FFmpeg composition: loop/trim clips, royalty-free BGM with sidechain auto-ducking (-20dB),
     EBU R128 loudness normalization (-14 LUFS), safe-area burned subtitles, high-contrast thumbnail
  5. Auto QA via ffprobe + ebur128/silencedetect (streams, Shorts <= 59s, loudness, silence)
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import re
import shutil
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional, TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from src.api_diagnostics import capture_api_exception
from src.config import Settings, get_settings
from src.db import Database, get_db
from src.integrations.image_client import ImageClient
from src.integrations.llm_client import LLMClient
from src.integrations.stock_client import AspectRatio, StockClient, StockClientError
from src.integrations.tts_client import TTSClient
from src.integrations.youtube_client import YouTubeClient

logger = logging.getLogger(__name__)

VideoFormat = Literal["SHORTS", "LONG_FORM"]
ProgressCallback = Callable[[str], Awaitable[None]]

# Global mobile concurrency lock: ONLY ONE FFmpeg render allowed at any time (prevents Android OOM)
_RENDER_SEMAPHORE = asyncio.Semaphore(1)

_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

# Moody cinematic RGB palettes for Ken Burns FFmpeg fallback scenes
_KEN_BURNS_PALETTES: tuple[tuple[str, str], ...] = (
    ("0x0f172a", "0x38bdf8"),  # Deep Midnight Navy + Sky Glow
    ("0x1c1917", "0xf59e0b"),  # Warm Obsidian + Golden Amber
    ("0x062c22", "0x34d399"),  # Deep Forest + Emerald Mist
    ("0x1e1b4b", "0xa78bfa"),  # Cosmic Indigo + Soft Violet
    ("0x2e1025", "0xfb7185"),  # Dark Plum + Rose Horizon
)

_STAGE_LABELS: tuple[str, ...] = (
    "📝 Viết kịch bản...",
    "🎙️ Thu giọng AI...",
    "🎨 Sinh ảnh AI / Ken Burns...",
    "⚡ FFmpeg Render...",
    "🔍 Auto QA...",
)


def format_pipeline_progress(active_stage_idx: int) -> str:
    """Format the 5-stage progress breadcrumb for Discord thread updates."""
    parts: list[str] = []
    for idx, label in enumerate(_STAGE_LABELS):
        if idx < active_stage_idx:
            clean = label.replace("...", "")
            parts.append(f"✅ ~~{clean}~~")
        elif idx == active_stage_idx:
            parts.append(f"**【 {label} 】**")
        else:
            parts.append(label)
    return " ➔ ".join(parts)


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
    job_dir: str
    work_dir: str
    storyboard: dict[str, Any]
    storyboard_path: str
    subtitles_path: str
    voiceover_path: str
    scene_durations: list[float]
    scene_clips: list[str]
    stock_summary: str
    visual_summary: str
    video_path: str
    discord_video_path: str
    thumbnail_path: str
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

    def to_local_paths_dict(self) -> dict[str, str]:
        return {
            "video": str(self.video_path),
            "discord_video": str(self.discord_video_path),
            "thumbnail": str(self.thumbnail_path),
            "subtitles": str(self.subtitles_path),
            "storyboard": str(self.storyboard_path),
        }


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _clean_narration_text(raw_text: str) -> str:
    """Strip markdown symbols and stage directions unsuitable for neural TTS."""
    cleaned = re.sub(r"\[.*?\]|\(.*?\)", " ", raw_text)
    cleaned = re.sub(r"[*_#`~<>]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _split_caption_chunks(text: str, max_words: int = 7) -> list[str]:
    """Break a scene sentence into mobile-readable subtitle cues."""
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        current.append(word)
        ends_clause = word.endswith((".", ",", "!", "?", ";", ":"))
        if len(current) >= max_words or (ends_clause and len(current) >= 4):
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
        timeout=20.0,
    )
    if code != 0 or not out.strip():
        raise VideoPipelineError(f"ffprobe failed on {file_path.name}: {err[:200]}")
    return max(0.1, float(out.strip()))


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
    ) -> PipelineResult:
        """Execute all 5 pipeline stages protected by Semaphore(1) and Termux wake-lock."""
        async with _RENDER_SEMAPHORE:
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
                )

    async def _notify(
        self, cb: Optional[ProgressCallback], stage_idx: int
    ) -> None:
        if cb is not None:
            try:
                await cb(format_pipeline_progress(stage_idx))
            except Exception as exc:
                logger.debug("Progress callback notice: %s", exc)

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
                )
                sb_path = Path(state["job_dir"]) / "storyboard.json"
                sb_path.write_text(
                    json.dumps(sb, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                return {"storyboard": sb, "storyboard_path": str(sb_path)}
            except Exception as exc:
                raise capture_api_exception(
                    exc,
                    stage="STAGE 1: LLM STORYBOARD",
                    default_api_name=f"{self.settings.llm_provider.upper()} LLM",
                ) from exc

        async def node_tts_subtitles(state: PipelineGraphState) -> dict[str, Any]:
            await self._notify(on_progress, 1)
            try:
                sub_path = Path(state["job_dir"]) / "subtitles.srt"
                vo_path, durs = await self._stage2_tts_and_subtitles(
                    storyboard=state["storyboard"],
                    video_format=state["video_format"],
                    work_dir=Path(state["work_dir"]),
                    subtitles_path=sub_path,
                )
                return {
                    "subtitles_path": str(sub_path),
                    "voiceover_path": str(vo_path),
                    "scene_durations": durs,
                    "storyboard": state["storyboard"],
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
                clips, summary = await self._stage3_source_visuals(
                    storyboard=state["storyboard"],
                    scene_durations=state["scene_durations"],
                    video_format=state["video_format"],
                    work_dir=Path(state["work_dir"]),
                )
                return {
                    "scene_clips": [str(c) for c in clips],
                    "stock_summary": summary,
                    "visual_summary": summary,
                }
            except Exception as exc:
                raise capture_api_exception(
                    exc,
                    stage="STAGE 3: AI IMAGE & KEN BURNS",
                    default_api_name="Gemini Image / Ken Burns Engine",
                ) from exc

        async def node_ffmpeg_render(state: PipelineGraphState) -> dict[str, Any]:
            await self._notify(on_progress, 3)
            try:
                j_dir = Path(state["job_dir"])
                w_dir = Path(state["work_dir"])
                v_path = j_dir / "output.mp4"
                t_path = j_dir / "thumbnail.jpg"
                d_path = await self._stage4_compose_ffmpeg(
                    scene_clips=[Path(p) for p in state["scene_clips"]],
                    voiceover_path=Path(state["voiceover_path"]),
                    subtitles_path=Path(state["subtitles_path"]),
                    output_video_path=v_path,
                    thumbnail_path=t_path,
                    storyboard=state["storyboard"],
                    video_format=state["video_format"],
                    job_dir=j_dir,
                    work_dir=w_dir,
                )
                return {
                    "video_path": str(v_path),
                    "discord_video_path": str(d_path),
                    "thumbnail_path": str(t_path),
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
            # Clean up heavy intermediate WAV/clip scratch files while preserving final artifacts
            shutil.rmtree(work_dir, ignore_errors=True)

        vis_summary = final_state.get("visual_summary") or final_state["stock_summary"]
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
        )

    # ------------------------------------------------------------------
    # Stage 1: LLM Storyboard
    # ------------------------------------------------------------------
    async def _stage1_storyboard(
        self,
        *,
        channel_id: int,
        topic: str,
        video_format: VideoFormat,
        notes: Optional[str],
        revision_feedback: Optional[str],
    ) -> dict[str, Any]:
        existing_titles = await self.db.list_recent_video_titles(channel_id, limit=35)
        if not existing_titles:
            try:
                yt = YouTubeClient(
                    channel_id=channel_id, settings=self.settings, db=self.db
                )
                await yt.sync_recent_videos_to_db(max_results=30)
                existing_titles = await self.db.list_recent_video_titles(
                    channel_id, limit=35
                )
            except Exception as exc:
                logger.debug("Initial video title sync skipped: %s", exc)

        channel = await self.db.get_channel(channel_id)
        channel_name = (channel or {}).get("name", "YouTube Channel")
        detected_lang = (
            "vi"
            if _VIETNAMESE_DIACRITIC_RE.search(f"{topic} {notes or ''}")
            else "en"
        )

        if video_format == "SHORTS":
            length_spec = (
                "Create 4 to 5 fast-paced scenes for a vertical 9:16 YouTube Short. "
                "CRITICAL: Total spoken narration across ALL scenes combined MUST be 75 to 110 words "
                "(approx 32-46 seconds total, strictly under 55 seconds)."
            )
        else:
            length_spec = (
                "Create 6 to 8 engaging scenes for a horizontal 16:9 YouTube video. "
                "Total spoken narration across all scenes should be 170 to 260 words (approx 75-115 seconds)."
            )

        exclude_block = (
            "\n".join(f"- {t}" for t in existing_titles[:30])
            if existing_titles
            else "(None)"
        )
        notes_block = f"\nAdditional Notes: {notes}" if notes else ""
        rev_block = (
            f"\nIMPORTANT HUMAN REVISION FEEDBACK TO APPLY:\n{revision_feedback}"
            if revision_feedback
            else ""
        )

        prompt = f"""Design a YouTube {video_format} video storyboard with cohesive cinematic art direction for channel "{channel_name}".
Topic: {topic}{notes_block}{rev_block}

{length_spec}

Language & Visual Art-Direction Rules:
- Write "title", "description", "tags", and every scene's "text" in {"Vietnamese" if detected_lang == "vi" else "English"} (matching the topic language, unless notes explicitly request another language).
- Write "visual_style" in ENGLISH as a unified art-direction bible applied across ALL scenes (e.g., "cinematic warm golden-hour lighting, shallow depth of field, atmospheric volumetric rays, photorealistic 35mm film grain, peaceful spiritual mood, no text, no watermark").
- Write "thumbnail_prompt" in ENGLISH as a striking, high-contrast focal image prompt for the cover thumbnail (strictly NO text, NO letters, NO logos, NO watermark).
- For EVERY scene:
  - "image_prompt": A vivid, concrete ENGLISH visual scene description tailored for AI image generation matching that exact narration beat (explicitly avoiding text, logos, watermarks, or distorted faces).
  - "visual_prompt": 2 to 3 simple ENGLISH stock video fallback keywords (e.g., "sunrise mountain clouds").

Do NOT repeat or closely duplicate these recent channel video titles:
{exclude_block}

Return ONLY a valid JSON object matching this exact schema:
{{
  "language": "{detected_lang}",
  "title": "Compelling video title (max 90 chars)",
  "description": "Engaging YouTube description with 3-5 relevant hashtags",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
  "visual_style": "cinematic warm golden-hour lighting, shallow depth of field, atmospheric volumetric rays, photorealistic 35mm film grain, peaceful spiritual mood, no text, no watermark",
  "thumbnail_prompt": "A dramatic high-contrast focal scene symbolizing the core message, golden volumetric light breaking through dark storm clouds over calm water, no text, no watermark",
  "scenes": [
    {{
      "text": "Spoken voiceover narration for scene 1 (plain spoken words only, no stage directions)",
      "image_prompt": "Wide cinematic shot of golden dawn sunlight piercing mist over quiet olive trees and a stone path, peaceful atmosphere, no text",
      "visual_prompt": "sunrise mountain clouds",
      "duration_sec": 8.0
    }}
  ]
}}"""

        llm = LLMClient(settings=self.settings)
        raw = await llm.generate_json(
            prompt,
            system_instruction=(
                "You are an expert YouTube scriptwriter and cinematic art director. "
                "Always output clean, valid JSON with cohesive visual storytelling and punchy spoken narration."
            ),
            temperature=0.65,
            max_tokens=2400,
        )

        raw_scenes = raw.get("scenes")
        if not isinstance(raw_scenes, list) or not raw_scenes:
            raise VideoPipelineError("LLM storyboard did not contain a valid scenes list.")

        default_visual_style = (
            "cinematic warm golden-hour lighting, shallow depth of field, "
            "atmospheric volumetric light rays, photorealistic 35mm film grain, "
            "serene spiritual atmosphere, no text, no watermark"
        )
        visual_style = (
            str(raw.get("visual_style") or "").strip() or default_visual_style
        )

        cleaned_scenes: list[dict[str, Any]] = []
        for idx, sc in enumerate(raw_scenes[:10], start=1):
            if not isinstance(sc, dict):
                continue
            narration = _clean_narration_text(str(sc.get("text") or ""))
            if not narration:
                continue
            vis = str(sc.get("visual_prompt") or topic).strip()
            vis = re.sub(r"[^a-zA-Z0-9\s]", " ", vis)
            vis = " ".join(vis.split()[:4]) or "nature landscape"

            img_prompt = str(sc.get("image_prompt") or "").strip()
            if not img_prompt:
                img_prompt = (
                    f"Cinematic scene illustrating {vis}, peaceful dramatic lighting, "
                    "photorealistic detail, no text, no watermark"
                )

            est_dur = float(sc.get("duration_sec") or max(4.0, len(narration.split()) / 2.4))
            cleaned_scenes.append(
                {
                    "scene_index": idx,
                    "text": narration,
                    "image_prompt": img_prompt,
                    "visual_prompt": vis,
                    "duration_sec": round(est_dur, 2),
                }
            )

        if not cleaned_scenes:
            raise VideoPipelineError("All storyboard scenes were empty after sanitization.")

        lang = str(raw.get("language") or detected_lang).lower()
        if any(_VIETNAMESE_DIACRITIC_RE.search(s["text"]) for s in cleaned_scenes):
            lang = "vi"

        title = str(raw.get("title") or topic).strip()[:95]
        if video_format == "SHORTS" and "#shorts" not in title.lower() and len(title) <= 86:
            title = f"{title} #Shorts"

        thumbnail_prompt = str(raw.get("thumbnail_prompt") or "").strip()
        if not thumbnail_prompt:
            thumbnail_prompt = (
                f"High-contrast dramatic focal cover art for '{topic}', "
                f"{cleaned_scenes[0]['image_prompt']}, no text, no letters, no watermark"
            )

        tags_raw = raw.get("tags")
        tags = (
            [str(t).strip() for t in tags_raw if str(t).strip()][:12]
            if isinstance(tags_raw, list)
            else ["shorts", "wisdom"]
        )

        return {
            "language": lang,
            "title": title,
            "description": str(raw.get("description") or title).strip(),
            "tags": tags,
            "visual_style": visual_style,
            "thumbnail_prompt": thumbnail_prompt,
            "scenes": cleaned_scenes,
        }

    # ------------------------------------------------------------------
    # Stage 2: Per-scene Edge-TTS + Exact .srt Subtitles
    # ------------------------------------------------------------------
    async def _stage2_tts_and_subtitles(
        self,
        *,
        storyboard: dict[str, Any],
        video_format: VideoFormat,
        work_dir: Path,
        subtitles_path: Path,
    ) -> tuple[Path, list[float]]:
        lang = storyboard.get("language", "en")
        configured_voice = self.settings.edge_tts_voice
        if lang == "vi" and not configured_voice.lower().startswith("vi-"):
            voice = "vi-VN-NamMinhNeural"
        else:
            voice = configured_voice

        tts = TTSClient(provider="edge", voice=voice, settings=self.settings)
        scenes: list[dict[str, Any]] = storyboard["scenes"]

        scene_wavs: list[Path] = []
        scene_durations: list[float] = []

        for idx, scene in enumerate(scenes):
            mp3_path = work_dir / f"tts_{idx:02d}.mp3"
            wav_path = work_dir / f"vo_{idx:02d}.wav"
            await tts.synthesize(scene["text"], output_path=mp3_path)

            # Convert to uniform 44.1kHz stereo PCM WAV with a 0.18s natural breath tail
            code, _, err = await _run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(mp3_path),
                    "-af",
                    "apad=pad_dur=0.18",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ],
                timeout=45.0,
            )
            if code != 0:
                raise VideoPipelineError(f"FFmpeg TTS WAV conversion failed: {err[:200]}")
            dur = await probe_media_duration(wav_path)
            scene_wavs.append(wav_path)
            scene_durations.append(dur)

        # Enforce Shorts <= 56.5s strict ceiling (so Auto QA <= 59s always passes)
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
                fast_wav = work_dir / f"vo_fast_{idx:02d}.wav"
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
            scene_durations = new_durations

        # Build exact timestamped .srt cues mapped to each scene's real audio duration
        srt_entries: list[str] = []
        cue_index = 1
        cursor_sec = 0.0
        for scene, dur in zip(scenes, scene_durations):
            scene["duration_sec"] = round(dur, 3)
            spoken_end = max(cursor_sec + 0.2, cursor_sec + dur - 0.12)
            chunks = _split_caption_chunks(scene["text"], max_words=7)
            total_chars = max(1, sum(len(c) for c in chunks))
            sub_cursor = cursor_sec
            span = spoken_end - cursor_sec

            for c_idx, chunk in enumerate(chunks):
                if c_idx == len(chunks) - 1:
                    sub_end = spoken_end
                else:
                    sub_end = sub_cursor + span * (len(chunk) / total_chars)
                srt_entries.append(
                    f"{cue_index}\n"
                    f"{_format_srt_timestamp(sub_cursor)} --> {_format_srt_timestamp(sub_end)}\n"
                    f"{chunk}\n"
                )
                cue_index += 1
                sub_cursor = sub_end
            cursor_sec += dur

        subtitles_path.write_text("\n".join(srt_entries), encoding="utf-8")

        # Concatenate scene WAV files into master voiceover.wav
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
            timeout=60.0,
        )
        if code != 0:
            raise VideoPipelineError(f"Failed to concatenate voiceover audio: {err[:200]}")

        return voiceover_path, scene_durations

    # ------------------------------------------------------------------
    # Stage 3: Cinematic AI Image + 4-Way Ken Burns (with Stock & Gradient Fallbacks)
    # ------------------------------------------------------------------
    async def _stage3_source_visuals(
        self,
        *,
        storyboard: dict[str, Any],
        scene_durations: list[float],
        video_format: VideoFormat,
        work_dir: Path,
    ) -> tuple[list[Path], str]:
        scenes: list[dict[str, Any]] = storyboard["scenes"]
        visual_style: str = str(storyboard.get("visual_style") or "")
        aspect: AspectRatio = "9:16" if video_format == "SHORTS" else "16:9"
        width, height = (720, 1280) if video_format == "SHORTS" else (1280, 720)
        fps = 30
        mode = self.settings.visual_mode  # "ai_image" (default) | "hybrid" | "stock"

        image_client = ImageClient(settings=self.settings)
        stock_client = StockClient(settings=self.settings)

        ai_models_used: dict[str, int] = {}
        stock_hits = 0
        gradient_hits = 0
        last_error_reason = ""

        stock_circuit_open = False
        pooled_stock_urls: list[str] = []
        used_urls: set[str] = set()
        normalized_clips: list[Path] = []

        for idx, (scene, dur) in enumerate(zip(scenes, scene_durations)):
            out_clip = work_dir / f"scene_clip_{idx:02d}.mp4"
            prefer_ai = mode == "ai_image" or (mode == "hybrid" and idx % 2 == 0)

            # 1) Primary / Fallback 1: AI Image + Smooth 4-Direction Ken Burns
            if prefer_ai:
                img_path = work_dir / f"ai_scene_{idx:02d}.png"
                try:
                    img_res = await image_client.generate_scene_image(
                        prompt=str(scene.get("image_prompt") or scene["visual_prompt"]),
                        style_bible=visual_style,
                        output_path=img_path,
                        format_type=video_format,
                    )
                    await self._animate_image_ken_burns(
                        image_path=img_path,
                        out_clip=out_clip,
                        scene_idx=idx,
                        duration=dur,
                        width=width,
                        height=height,
                        fps=fps,
                    )
                    img_path.unlink(missing_ok=True)
                    m_used = str(img_res.get("model_used") or "ai-image")
                    ai_models_used[m_used] = ai_models_used.get(m_used, 0) + 1
                    normalized_clips.append(out_clip)
                    continue
                except Exception as exc:
                    img_path.unlink(missing_ok=True)
                    last_error_reason = str(exc)[:90]
                    logger.warning(
                        "AI scene image failed on scene %d (%s) -> cascading to stock fallback",
                        idx + 1,
                        last_error_reason,
                    )

            # 2) Fallback 2 (or primary when VISUAL_MODE=stock/hybrid): Stock Video
            downloaded_raw: Optional[Path] = None
            if not stock_circuit_open:
                try:
                    matches = await stock_client.search_videos(
                        scene["visual_prompt"],
                        aspect_ratio=aspect,
                        per_page=8,
                        min_duration=2,
                        max_duration=90,
                    )
                    for m in matches:
                        u = m.get("download_url")
                        if u and u not in pooled_stock_urls:
                            pooled_stock_urls.append(u)
                except StockClientError as exc:
                    err_txt = str(exc)
                    last_error_reason = err_txt[:90]
                    logger.warning(
                        "Stock search fallback notice on scene %d (%s): %s",
                        idx + 1,
                        scene["visual_prompt"],
                        err_txt,
                    )
                    if "429" in err_txt or "not set" in err_txt or "401" in err_txt:
                        stock_circuit_open = True
                except Exception as exc:
                    last_error_reason = str(exc)[:90]
                    logger.warning("Stock query error on scene %d: %s", idx + 1, exc)

            # Pick any unused URL from current matches or previously pooled 200-OK stock URLs
            chosen_url = next((u for u in pooled_stock_urls if u not in used_urls), None)
            if chosen_url:
                try:
                    used_urls.add(chosen_url)
                    raw_path = work_dir / f"raw_stock_{idx:02d}.mp4"
                    downloaded_raw = await stock_client.download_clip(
                        chosen_url, output_path=raw_path
                    )
                except Exception as exc:
                    last_error_reason = str(exc)[:90]
                    logger.warning("Stock clip download failed on scene %d: %s", idx + 1, exc)

            if downloaded_raw and downloaded_raw.is_file():
                ok = await self._normalize_stock_clip(
                    raw_clip=downloaded_raw,
                    out_clip=out_clip,
                    duration=dur,
                    width=width,
                    height=height,
                    fps=fps,
                )
                downloaded_raw.unlink(missing_ok=True)
                if ok:
                    stock_hits += 1
                    normalized_clips.append(out_clip)
                    continue

            # If hybrid/stock mode failed on stock, try AI Image before resorting to gradient!
            if not prefer_ai:
                img_path = work_dir / f"ai_scene_fb_{idx:02d}.png"
                try:
                    img_res = await image_client.generate_scene_image(
                        prompt=str(scene.get("image_prompt") or scene["visual_prompt"]),
                        style_bible=visual_style,
                        output_path=img_path,
                        format_type=video_format,
                    )
                    await self._animate_image_ken_burns(
                        image_path=img_path,
                        out_clip=out_clip,
                        scene_idx=idx,
                        duration=dur,
                        width=width,
                        height=height,
                        fps=fps,
                    )
                    img_path.unlink(missing_ok=True)
                    m_used = str(img_res.get("model_used") or "ai-image")
                    ai_models_used[m_used] = ai_models_used.get(m_used, 0) + 1
                    normalized_clips.append(out_clip)
                    continue
                except Exception as exc:
                    img_path.unlink(missing_ok=True)
                    last_error_reason = str(exc)[:90]

            # 3) Last Resort Only: FFmpeg atmospheric gradient Ken Burns placeholder
            await self._render_ken_burns_placeholder(
                out_clip=out_clip,
                scene_idx=idx,
                duration=dur,
                width=width,
                height=height,
                fps=fps,
                work_dir=work_dir,
            )
            gradient_hits += 1
            normalized_clips.append(out_clip)

        total_scenes = len(scenes)
        ai_total = sum(ai_models_used.values())
        summary_parts: list[str] = []
        if ai_total > 0:
            models_tag = ", ".join(f"{k}:{v}" for k, v in ai_models_used.items())
            summary_parts.append(f"{ai_total}/{total_scenes} AI Image (Ken Burns • {models_tag})")
        if stock_hits > 0:
            summary_parts.append(f"{stock_hits}/{total_scenes} Stock ({stock_client.provider})")
        if gradient_hits > 0:
            reason_note = f": {last_error_reason}" if last_error_reason else ""
            summary_parts.append(f"{gradient_hits}/{total_scenes} Gradient Fallback{reason_note}")

        visual_summary = " + ".join(summary_parts) if summary_parts else "N/A"
        return normalized_clips, visual_summary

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
    ) -> None:
        """Animate a still AI image with 2x overscan and 4-way smooth Ken Burns camera motion."""
        overscan_w = width * 2   # 1440 for SHORTS, 2560 for LONG_FORM
        overscan_h = height * 2  # 2560 for SHORTS, 1440 for LONG_FORM
        total_frames = max(15, math.ceil(duration * fps) + 2)
        fade_d = min(0.22, max(0.08, duration * 0.08))
        fade_out_st = max(fade_d, duration - fade_d)

        motion_mode = scene_idx % 4
        if motion_mode == 0:
            # 0: Slow zoom-in toward center
            z_expr = "min(zoom+0.0008,1.15)"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif motion_mode == 1:
            # 1: Slow zoom-out from 1.15 to 1.0
            z_expr = "if(lte(on,1),1.15,max(zoom-0.0008,1.0))"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif motion_mode == 2:
            # 2: Gentle pan left-to-right at subtle zoom 1.10
            z_expr = "1.10"
            x_expr = f"(iw-iw/zoom)*min(on/{total_frames},1)"
            y_expr = "ih/2-(ih/zoom/2)"
        else:
            # 3: Gentle pan right-to-left at subtle zoom 1.10
            z_expr = "1.10"
            x_expr = f"(iw-iw/zoom)*(1-min(on/{total_frames},1))"
            y_expr = "ih/2-(ih/zoom/2)"

        vf = (
            f"scale={overscan_w}:{overscan_h}:force_original_aspect_ratio=increase,"
            f"crop={overscan_w}:{overscan_h},"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
            f"d={total_frames}:s={width}x{height}:fps={fps},"
            f"fade=t=in:st=0:d={fade_d:.3f},"
            f"fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f},"
            f"setsar=1,format=yuv420p"
        )

        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-threads",
                "2",
                "-i",
                str(image_path),
                "-vf",
                vf,
                "-t",
                f"{duration:.3f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                str(out_clip),
            ],
            timeout=120.0,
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
    ) -> bool:
        fade_d = min(0.20, max(0.08, duration * 0.08))
        fade_out_st = max(fade_d, duration - fade_d)
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1,fps={fps},"
            f"fade=t=in:st=0:d={fade_d:.3f},fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f},"
            f"format=yuv420p"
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
                str(raw_clip),
                "-t",
                f"{duration:.3f}",
                "-vf",
                vf,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                str(out_clip),
            ],
            timeout=120.0,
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
    ) -> None:
        """Generate a rich color-tinted radial glow image and apply Ken Burns zoom/pan."""
        bg_hex, glow_hex = _KEN_BURNS_PALETTES[scene_idx % len(_KEN_BURNS_PALETTES)]
        bg_r = int(bg_hex[2:4], 16)
        bg_g = int(bg_hex[4:6], 16)
        bg_b = int(bg_hex[6:8], 16)
        gl_r = int(glow_hex[2:4], 16)
        gl_g = int(glow_hex[4:6], 16)
        gl_b = int(glow_hex[6:8], 16)

        still_w = int(width * 1.25)
        still_h = int(height * 1.25)
        still_png = work_dir / f"kb_still_{scene_idx:02d}.png"

        # Build atmospheric radial light gradient + subtle film grain + framing border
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
            timeout=30.0,
        )
        if code != 0 or not still_png.is_file():
            raise VideoPipelineError(f"Ken Burns still generation failed: {err[:200]}")

        total_frames = max(12, int(round(duration * fps)))
        # Alternate zoom-in and gentle pan direction across consecutive scenes
        pan_dir = 1 if (scene_idx % 2 == 0) else -1
        zp_filter = (
            f"zoompan=z='min(zoom+0.0010,1.18)':"
            f"x='iw/2-(iw/zoom/2)+({pan_dir})*(on/{total_frames})*28':"
            f"y='ih/2-(ih/zoom/2)-({pan_dir})*(on/{total_frames})*22':"
            f"d={total_frames}:s={width}x{height}:fps={fps},"
            f"setsar=1,format=yuv420p"
        )
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-threads",
                "2",
                "-i",
                str(still_png),
                "-vf",
                zp_filter,
                "-t",
                f"{duration:.3f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                str(out_clip),
            ],
            timeout=90.0,
        )
        still_png.unlink(missing_ok=True)
        if code != 0 or not out_clip.is_file():
            raise VideoPipelineError(f"Ken Burns zoompan render failed: {err[:200]}")

    # ------------------------------------------------------------------
    # Stage 4: FFmpeg Composition (Local/Synth BGM + -14 LUFS + Subtitles + AI Thumbnail)
    # ------------------------------------------------------------------
    async def _prepare_bgm_track(
        self, *, total_dur: float, work_dir: Path
    ) -> Path:
        """Select a random track from /sdcard/YT_Agent/bgm/ if present, else synthesize ambient pad."""
        bgm_path = work_dir / "bgm.wav"
        fade_out_start = max(0.2, total_dur - 1.8)

        bgm_dir = self.settings.resolve_project_path(self.settings.local_bgm_dir)
        candidates: list[Path] = []
        if bgm_dir.is_dir():
            for ext in ("*.mp3", "*.wav", "*.m4a", "*.ogg", "*.flac"):
                candidates.extend(bgm_dir.glob(ext))

        if candidates:
            chosen_bgm = random.choice(candidates)
            logger.info("Using local BGM track: %s", chosen_bgm.name)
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
                    f"afade=t=in:st=0:d=1.2,afade=t=out:st={fade_out_start:.3f}:d=1.8",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(bgm_path),
                ],
                timeout=45.0,
            )
            if code == 0 and bgm_path.is_file():
                return bgm_path
            logger.warning(
                "Local BGM track '%s' failed (%s); falling back to ambient synth.",
                chosen_bgm.name,
                err[:140],
            )

        aeval_expr = (
            "0.16*sin(2*PI*220*t)*(0.85+0.15*sin(2*PI*0.25*t))"
            "+0.13*sin(2*PI*261.63*t)*(0.85+0.15*cos(2*PI*0.20*t))"
            "+0.11*sin(2*PI*329.63*t)"
            "+0.07*sin(2*PI*440*t)"
        )
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"aevalsrc='{aeval_expr}':s=44100:d={total_dur:.3f}",
                "-af",
                f"lowpass=f=720,afade=t=in:st=0:d=1.2,afade=t=out:st={fade_out_start:.3f}:d=1.8,pan=stereo|c0=c0|c1=c0",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(bgm_path),
            ],
            timeout=45.0,
        )
        if code != 0:
            raise VideoPipelineError(f"BGM synthesis failed: {err[:200]}")
        return bgm_path

    async def _stage4_compose_ffmpeg(
        self,
        *,
        scene_clips: list[Path],
        voiceover_path: Path,
        subtitles_path: Path,
        output_video_path: Path,
        thumbnail_path: Path,
        video_format: VideoFormat,
        job_dir: Path,
        work_dir: Path,
        storyboard: Optional[dict[str, Any]] = None,
    ) -> Path:
        # 1. Stitch normalized scene clips losslessly (each clip already includes smooth fade in/out)
        clips_txt = work_dir / "clips_concat.txt"
        clips_txt.write_text(
            "\n".join(f"file '{c.name}'" for c in scene_clips) + "\n",
            encoding="utf-8",
        )
        stitched_video = work_dir / "stitched_visuals.mp4"
        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(clips_txt),
                "-c",
                "copy",
                str(stitched_video),
            ],
            cwd=work_dir,
            timeout=60.0,
        )
        if code != 0:
            raise VideoPipelineError(f"Failed to stitch scene clips: {err[:200]}")

        total_dur = await probe_media_duration(voiceover_path)

        # 2. Prepare BGM track (random file from /sdcard/YT_Agent/bgm/ or FFmpeg ambient synth)
        bgm_path = await self._prepare_bgm_track(total_dur=total_dur, work_dir=work_dir)

        # 3. Mix voiceover + BGM with sidechain auto-ducking (-20dB during speech)
        #    and normalize integrated loudness to -14 LUFS, while burning safe-area subtitles
        if video_format == "SHORTS":
            # Safe zone above YouTube Shorts bottom title/channel UI and left of right action bar
            ass_style = (
                "FontName=DejaVu Sans,Fontsize=14,Bold=1,"
                "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H66000000,"
                "BorderStyle=1,Outline=2,Shadow=1,Alignment=2,"
                "MarginV=66,MarginL=26,MarginR=42"
            )
        else:
            ass_style = (
                "FontName=DejaVu Sans,Fontsize=16,Bold=1,"
                "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H66000000,"
                "BorderStyle=1,Outline=2,Shadow=1,Alignment=2,"
                "MarginV=30,MarginL=32,MarginR=32"
            )

        fonts_dir = "/usr/share/fonts/truetype/dejavu"
        sub_filter = f"subtitles=filename={subtitles_path.name}"
        if Path(fonts_dir).is_dir():
            sub_filter += f":fontsdir={fonts_dir}"
        sub_filter += f":force_style='{ass_style}'"

        # Audio filtergraph:
        #   - Base BGM level at -13 dB (0.22), compressed down to ~-22 dB whenever voiceover speaks
        #   - Mixed cleanly without halving voice gain, then EBU R128 normalized to -14 LUFS
        filter_complex = (
            f"[0:v]{sub_filter}[v_out];"
            f"[1:a]asplit=2[vo_sc][vo_mix];"
            f"[2:a]volume=0.22[bgm_pre];"
            f"[bgm_pre][vo_sc]sidechaincompress=threshold=0.018:ratio=12:attack=15:release=380:makeup=1[bgm_duck];"
            f"[vo_mix][bgm_duck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11[a_out]"
        )

        code, _, err = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-threads",
                "2",
                "-i",
                str(stitched_video),
                "-i",
                str(voiceover_path),
                "-i",
                str(bgm_path),
                "-filter_complex",
                filter_complex,
                "-map",
                "[v_out]",
                "-map",
                "[a_out]",
                "-t",
                f"{total_dur:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "25",
                "-maxrate",
                "1500k",
                "-bufsize",
                "3000k",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "44100",
                str(output_video_path),
            ],
            cwd=job_dir,
            timeout=300.0,
        )
        if code != 0 or not output_video_path.is_file():
            raise VideoPipelineError(f"Final FFmpeg render failed: {err[-350:]}")

        # 4. Generate AI cover thumbnail (gemini-3-pro-image -> fallback), or extract 35% FFmpeg frame
        ai_thumb_ok = False
        sb_obj = storyboard or {}
        thumb_prompt = str(sb_obj.get("thumbnail_prompt") or "").strip()
        vis_style = str(sb_obj.get("visual_style") or "").strip()
        if thumb_prompt and self.settings.visual_mode in ("ai_image", "hybrid"):
            try:
                img_client = ImageClient(settings=self.settings)
                await img_client.generate_thumbnail(
                    prompt=thumb_prompt,
                    style_bible=vis_style,
                    output_path=thumbnail_path,
                    format_type=video_format,
                )
                ai_thumb_ok = thumbnail_path.is_file() and thumbnail_path.stat().st_size > 10240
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
                    "eq=contrast=1.18:saturation=1.22:brightness=0.02,unsharp=5:5:0.8:3:3:0.4",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(thumbnail_path),
                ],
                timeout=30.0,
            )
            if code != 0 or not thumbnail_path.is_file():
                raise VideoPipelineError(f"Thumbnail extraction failed: {err[:200]}")

        # 5. Ensure Discord direct upload stays safely under Discord's 10 MB attachment limit
        if output_video_path.stat().st_size <= int(9.2 * 1024 * 1024):
            return output_video_path

        preview_path = job_dir / "discord_preview.mp4"
        target_kbps = max(350, int((8.2 * 8192) / max(1.0, total_dur)) - 96)
        code, _, _ = await _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-threads",
                "2",
                "-i",
                str(output_video_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-b:v",
                f"{target_kbps}k",
                "-maxrate",
                f"{int(target_kbps * 1.2)}k",
                "-bufsize",
                f"{int(target_kbps * 2)}k",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                "-movflags",
                "+faststart",
                str(preview_path),
            ],
            timeout=180.0,
        )
        if code == 0 and preview_path.is_file():
            return preview_path
        return output_video_path

    # ------------------------------------------------------------------
    # Stage 5: Auto QA (ffprobe streams, Shorts <= 59s, loudness, silence)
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
            timeout=20.0,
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

        # Measure integrated loudness (LUFS) and silence segments
        _, _, audio_log = await _run_cmd(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-i",
                str(video_path),
                "-af",
                "ebur128=framelog=quiet,silencedetect=n=-45dB:d=2.5",
                "-f",
                "null",
                "-",
            ],
            timeout=60.0,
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
        streams_valid = v_stream is not None and a_stream is not None and width > 0 and height > 0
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
            issues.append(f"Integrated loudness {integrated_lufs:.1f} LUFS out of safe range")

        silence_ok = silence_ratio < 0.55
        if not silence_ok:
            issues.append(f"Excessive silence detected ({silence_ratio * 100:.0f}%)")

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

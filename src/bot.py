"""Discord Bot Control Interface (Phase 2 Two-Step Workflow - discord.py v2.x).

Workflow:
  1. /make-vid -> Renders locally & attaches video.mp4 directly in a Discord Thread
     (NO Google Drive upload yet) + interactive Approval Card:
       - [ ✓ Phê duyệt & Tải lên Drive ] (Green) -> Background upload to Drive -> APPROVED
       - [ ✏️ Yêu cầu sửa ] (Modal feedback) -> Increments human_rev_count & regenerates
       - [ ✖ Hủy bỏ ] (Red) -> CANCELLED
  2. /schedule-vid -> Resumable upload of APPROVED job to YouTube (private + publishAt + thumbnail)
  3. /schedule-setup, /job-status, /schedule-list, /quota-status, /suggest-ideas, /ping, /channel-add
"""

from __future__ import annotations

import asyncio
import json
import logging
import platform
import re
import shutil
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

import discord
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from discord import app_commands
from discord.ext import commands

from src.api_diagnostics import (
    APIDiagnosticError,
    DiagnosticActionView,
    capture_api_exception,
    format_api_error_embed,
    format_diagnostics_report_embed,
    run_full_api_diagnostics,
)
from src.autopilot import (
    STUDIO_COLOR_GREY,
    STUDIO_COLOR_ORANGE,
    AutopilotEngine,
    build_autopilot_progress_embed,
    format_vn_schedule_bold_countdown,
    format_vn_schedule_time,
    get_vn_zone,
    parse_to_vn_datetime,
    resolve_manual_preset_slot,
)
from src.competitor_spy import CompetitorSpy, build_competitor_report_embeds
from src.config import Settings, get_settings
from src.db import DAILY_QUOTA_GUARD_LIMIT, Database, get_db
from src.growth_charts import (
    build_check_spikes_status_embed,
    build_growth_chart_embed,
    build_pinned_comments_embed,
    build_viral_spike_alert_embed,
    check_viral_spikes,
    generate_viral_pinned_comments,
    render_growth_chart_with_meta,
)
from src.integrations.gdrive_client import GDriveClient
from src.integrations.google_oauth import GoogleOAuthManager, OAuthFlowError
from src.integrations.llm_client import (
    IdeaFormatMode,
    LLMClient,
    normalize_idea_format_mode,
)
from src.integrations.youtube_client import YouTubeClient
from src.policy_guard import (
    PolicyGuardBlockedError,
    PrePublishPolicyGuard,
    build_policy_check_embed,
    format_policy_guard_embed_field,
)
from src.policy_watcher import (
    YouTubePolicyWatcher,
    build_policy_check_summary_embed,
)
from src.security import SecurityConfigError
from src.series_engine import (
    SeriesEngine,
    SeriesEngineError,
    build_series_completed_embed,
    build_series_created_embed,
    build_series_status_embed,
)
from src.slot_calculator import calculate_next_slots, parse_iso_utc, validate_slot_gap
from src.studio_utils import (
    STUDIO_COLOR_BLUE,
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_COLOR_RED,
    STUDIO_FOOTER_TEXT,
    STUDIO_STRUCTURE_SPEC,
    StudioLayoutStore,
    channel_slug_tail,
    ensure_studio_icon,
    strip_variation_selectors,
)
from src.trend_watcher import (
    TrendScope,
    TrendWatcher,
    build_trending_niches_embeds,
    normalize_trend_scope,
)
from src.video_pipeline import VideoFormat, VideoPipeline, format_pipeline_progress
from src.watchlist import (
    ChannelWatchlistManager,
    WatchlistError,
    WatchlistLimitError,
    build_watchlist_added_embed,
    build_watchlist_alert_embed,
    build_watchlist_list_embed,
)
from src.ypp_tracker import YPPProgressTracker, build_ypp_progress_embed

if TYPE_CHECKING:
    from src.scheduler import AgentBackgroundScheduler

logger = logging.getLogger(__name__)

VALID_DAYS = {"MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"}
TIME_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
MAX_DIRECT_DISCORD_VIDEO_BYTES = int(9.5 * 1024 * 1024)  # 9.5 MB


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _summarize_scene_diagnostics_detail(
    scene_diagnostics: Optional[list[dict[str, Any]]],
) -> str:
    if not scene_diagnostics:
        return ""
    total = len(scene_diagnostics)
    retries = sum(int(d.get("rate_limit_retries") or 0) for d in scene_diagnostics)
    reused = sum(1 for d in scene_diagnostics if d.get("provider") == "reused_ai")
    gradients = sum(1 for d in scene_diagnostics if d.get("provider") == "gradient")
    latencies = [
        int(d["latency_ms"])
        for d in scene_diagnostics
        if int(d.get("latency_ms") or 0) > 0
    ]
    notes: list[str] = [f"{total} cảnh"]
    if latencies:
        avg_s = (sum(latencies) / len(latencies)) / 1000.0
        notes.append(f"TB {avg_s:.1f}s/ảnh")
    if reused:
        notes.append(f"{reused} reused_ai")
    if gradients == 0:
        notes.append("0 màn màu trơn")
    if retries:
        notes.append(f"{retries} retry 429/402 OK")
    return " • ".join(notes)


def _parse_list_input(raw: str) -> list[str]:
    """Parse either JSON array '["MON", "WED"]' or comma-separated 'MON, WED'."""
    stripped = raw.strip()
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON list.")
        return [str(x).strip() for x in parsed if str(x).strip()]
    return [part.strip().strip("\"'") for part in stripped.split(",") if part.strip()]


def parse_publish_at_to_utc(
    raw: str,
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> tuple[datetime, str]:
    """Parse 'YYYY-MM-DD HH:MM' (in Asia/Ho_Chi_Minh) or ISO-8601 into UTC datetime + ISO Z string."""
    cleaned = raw.strip()
    local_tz = get_vn_zone(tz_name)

    dt: Optional[datetime] = None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M"):
        try:
            naive = datetime.strptime(cleaned, fmt)
            dt = naive.replace(tzinfo=local_tz)
            break
        except ValueError:
            continue

    if dt is None:
        iso_candidate = cleaned.replace("Z", "+00:00")
        try:
            parsed_iso = datetime.fromisoformat(iso_candidate)
            if parsed_iso.tzinfo is None:
                parsed_iso = parsed_iso.replace(tzinfo=local_tz)
            dt = parsed_iso
        except ValueError as exc:
            raise ValueError(
                f"Định dạng thời gian không hợp lệ '{raw}'. "
                "Hãy dùng 'YYYY-MM-DD HH:MM' (ví dụ: 2026-12-20 19:30)."
            ) from exc

    dt_utc = dt.astimezone(timezone.utc)
    if dt_utc <= datetime.now(timezone.utc) + timedelta(minutes=2):
        raise ValueError(
            "Thời điểm đăng lịch (publish_at) phải nằm trong tương lai ít nhất vài phút."
        )
    return dt_utc, dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def truncate_clean(text: str, max_len: int) -> str:
    """Truncate text cleanly on a word boundary and append '…' without ever slicing mid-word."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    limit = max(4, int(max_len))
    if len(cleaned) <= limit:
        return cleaned

    budget = limit - 1  # reserve 1 char for '…'
    window = cleaned[: budget + 1]
    last_space = window.rfind(" ")
    if last_space >= max(1, int(budget * 0.45)):
        cut = window[:last_space].rstrip(" ,;:-–—")
    else:
        cut = cleaned[:budget].rstrip(" ,;:-–—")
    return f"{cut}…"


def format_bilingual_title(
    title_en: str,
    title_vi: Optional[str],
    max_len: int = 180,
) -> str:
    """Format `English Title (Tiêu đề tiếng Việt)` truncated cleanly without breaking parentheses."""
    en = (title_en or "").strip()
    vi = (title_vi or "").strip().strip("()").strip()
    limit = max(8, int(max_len))

    if not vi or vi.lower() == en.lower():
        if len(en) <= limit:
            return en
        return en[: max(1, limit - 1)].rstrip() + "…"

    full = f"{en} ({vi})"
    if len(full) <= limit:
        return full

    # Reserve 3 chars for " (" and ")" so parentheses are ALWAYS balanced
    avail = limit - 3
    if avail < 10:
        return en[: max(1, limit - 1)].rstrip() + "…"

    en_share = max(5, int(round(avail * 0.56)))
    vi_share = max(4, avail - en_share)

    if len(en) <= en_share:
        en_part = en
        vi_budget = max(2, avail - len(en_part))
        vi_part = (
            vi
            if len(vi) <= vi_budget
            else (vi[: max(1, vi_budget - 1)].rstrip() + "…")
        )
    elif len(vi) <= vi_share:
        vi_part = vi
        en_budget = max(2, avail - len(vi_part))
        en_part = (
            en
            if len(en) <= en_budget
            else (en[: max(1, en_budget - 1)].rstrip() + "…")
        )
    else:
        en_part = en[: max(1, en_share - 1)].rstrip() + "…"
        vi_part = vi[: max(1, vi_share - 1)].rstrip() + "…"

    return f"{en_part} ({vi_part})"


def _extract_vi_review_fields(
    storyboard: dict[str, Any],
    request_data: Optional[dict[str, Any]] = None,
) -> tuple[str, str, list[str]]:
    """Extract `(title_vi, overview_vi, outline_vi)` safely from storyboard or job `request_json`."""
    req = request_data or {}
    rv = (
        storyboard.get("discord_review_vi")
        or req.get("discord_review_vi")
        or {}
    )
    if not isinstance(rv, dict):
        rv = {}

    title_vi = str(
        storyboard.get("title_vi")
        or rv.get("title_vi")
        or req.get("title_vi")
        or req.get("initial_title_vi")
        or ""
    ).strip()
    overview_vi = str(
        storyboard.get("overview_vi")
        or rv.get("overview_vi")
        or req.get("overview_vi")
        or ""
    ).strip()

    raw_outline = (
        storyboard.get("outline_vi")
        or rv.get("outline_vi")
        or req.get("outline_vi")
        or []
    )
    outline_vi: list[str] = []
    if isinstance(raw_outline, list):
        outline_vi = [str(item).strip() for item in raw_outline if str(item).strip()]
    elif isinstance(raw_outline, str) and raw_outline.strip():
        outline_vi = [
            ln.strip() for ln in raw_outline.splitlines() if ln.strip()
        ]

    return title_vi, overview_vi, outline_vi


def _format_vi_summary_embed_chunks(
    overview_vi: str,
    outline_vi: list[str],
    *,
    max_field_chars: int = 1000,
) -> list[str]:
    """Pack `overview_vi` + `outline_vi` bullets cleanly within Discord's 1024-char field limit."""
    lines: list[str] = []
    if overview_vi:
        lines.append(overview_vi)
    if outline_vi:
        if lines:
            lines.append("")
        for item in outline_vi:
            clean_bullet = re.sub(r"^[\s•\-*]+", "", item).strip()
            if clean_bullet:
                lines.append(f"• {clean_bullet}")

    if not lines:
        return []

    chunks: list[str] = []
    cur = ""
    for ln in lines:
        line_txt = ln[: max_field_chars - 4]
        candidate = f"{cur}\n{line_txt}" if cur else line_txt
        if len(candidate) <= max_field_chars:
            cur = candidate
        else:
            if cur:
                chunks.append(cur)
            cur = line_txt
    if cur:
        chunks.append(cur)
    return chunks[:2]


def _build_approval_embed(
    *,
    job_id: str,
    version: int,
    video_format: str,
    storyboard: dict[str, Any],
    qa_report: dict[str, Any],
    stock_summary: str,
    human_rev_count: int = 0,
    auto_rev_count: int = 0,
    state_label: str = "AWAITING_APPROVAL",
    scene_diagnostics: Optional[list[dict[str, Any]]] = None,
    preview_url: Optional[str] = None,
    burn_subs: bool = False,
    request_data: Optional[dict[str, Any]] = None,
) -> discord.Embed:
    qa_passed = bool(qa_report.get("passed"))
    color = discord.Color(STUDIO_COLOR_GOLD)
    if state_label in ("APPROVED", "SCHEDULED"):
        color = discord.Color(STUDIO_COLOR_EMERALD)
    elif state_label in ("CANCELLED", "FAILED"):
        color = discord.Color(STUDIO_COLOR_RED)
    elif state_label == "RUNNING":
        color = discord.Color(STUDIO_COLOR_BLUE)
    elif not qa_passed:
        color = discord.Color(STUDIO_COLOR_GOLD)

    en_title = str(storyboard.get("title") or job_id).strip()
    title_vi, overview_vi, outline_vi = _extract_vi_review_fields(
        storyboard, request_data
    )
    bilingual_heading = format_bilingual_title(en_title, title_vi, max_len=246)
    desc_preview = (storyboard.get("description") or "").strip()[:300]
    purity_note = (
        "🌐 _Bản đăng YouTube: **100% Tiếng Anh** "
        "(không kèm chữ tiếng Việt trong tiêu đề/mô tả/phụ đề)._"
    )
    desc_parts = [f"🌐 **YouTube Title (EN):** `{en_title}`"]
    if desc_preview:
        desc_parts.append(desc_preview)
    desc_parts.append(purity_note)

    embed = discord.Embed(
        title=f"🎬 {bilingual_heading}",
        description="\n\n".join(desc_parts)[:4000],
        color=color,
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(name="Job ID", value=f"`{job_id}` (v{version})", inline=True)
    embed.add_field(name="Định dạng", value=f"`{video_format}`", inline=True)
    embed.add_field(name="Trạng thái", value=f"`{state_label}`", inline=True)

    dur = float(qa_report.get("duration_sec") or 0.0)
    size_mb = qa_report.get("file_size_mb", 0)
    res = f"{qa_report.get('width', 0)}x{qa_report.get('height', 0)}"
    dur_txt = (
        f"{_format_mmss(dur)} ({dur:.1f}s)"
        if video_format == "LONG_FORM" or dur >= 60.0
        else f"{dur:.1f}s"
    )
    embed.add_field(
        name="Thông số Video",
        value=f"`{dur_txt}` | `{res}` | `{size_mb} MB`",
        inline=True,
    )

    lufs = qa_report.get("integrated_lufs", -14.0)
    qa_badge = "✅ PASS" if qa_passed else "⚠️ CẢNH BÁO"
    issues = qa_report.get("issues") or []
    qa_text = f"**{qa_badge}** (`{lufs} LUFS`)"
    if issues:
        qa_text += f"\n_{'; '.join(issues)}_"
    embed.add_field(name="Auto QA", value=qa_text, inline=True)

    chapters = storyboard.get("chapters") or storyboard.get("chapter_timestamps") or []
    scenes_list = storyboard.get("scenes") or []
    if video_format == "LONG_FORM" or chapters:
        sub_mode = "Burned + .srt" if burn_subs else "Clean HD + .srt CC"
        ch_count = len(chapters) if isinstance(chapters, list) and chapters else 1
        sc_count = len(scenes_list) if isinstance(scenes_list, list) else 0
        embed.add_field(
            name="Cấu trúc & Phụ đề",
            value=f"`{ch_count} chương` • `{sc_count} cảnh`\n`{sub_mode}`",
            inline=True,
        )
    else:
        embed.add_field(
            name="Sửa đổi (Auto / Human)",
            value=f"`{auto_rev_count}` / `{human_rev_count}`",
            inline=True,
        )

    vi_chunks = _format_vi_summary_embed_chunks(overview_vi, outline_vi)
    for c_idx, chunk_txt in enumerate(vi_chunks):
        sec_title = (
            "🇻🇳 Tóm tắt nội dung video (chỉ hiển thị trên Discord)"
            if c_idx == 0
            else "🇻🇳 Dàn ý chi tiết (tiếp)"
        )
        embed.add_field(name=sec_title, value=chunk_txt[:1024], inline=False)

    diag_note = _summarize_scene_diagnostics_detail(scene_diagnostics)
    vis_val = f"`{stock_summary}`"
    if diag_note:
        vis_val += f"\n_{diag_note}_"
    embed.add_field(name="🎨 Hình ảnh", value=vis_val, inline=False)

    pg_report = storyboard.get("policy_guard_report") or (
        (request_data or {}).get("policy_guard_report")
    )
    pg_name, pg_val = format_policy_guard_embed_field(
        pg_report if isinstance(pg_report, dict) else None
    )
    embed.add_field(name=pg_name, value=pg_val, inline=False)

    if preview_url:
        embed.add_field(
            name="🖥️ Xem Trước HD (HTTP Range Local Stream)",
            value=(
                f"{preview_url}\n"
                "_Bấm mở trực tiếp trên trình duyệt điện thoại — xem nét HD không tốn dung lượng Drive/4G_"
            ),
            inline=False,
        )

    embed.set_footer(
        text=f"{STUDIO_FOOTER_TEXT} • Phê duyệt để lưu Google Drive (video.mp4, thumbnail.jpg, subtitles.srt)"
    )
    return embed


class RevisionModal(discord.ui.Modal):
    """Modal collecting human revision feedback for [ ✏️ Yêu cầu sửa ]."""

    feedback = discord.ui.TextInput(
        label="Nội dung cần chỉnh sửa",
        style=discord.TextStyle.paragraph,
        placeholder="Ví dụ: Giọng đọc ngắn gọn hơn, đổi câu mở đầu ấn tượng hơn, thêm hashtag...",
        required=True,
        min_length=3,
        max_length=800,
    )

    def __init__(self, bot: "YTAgentBot", job_id: str) -> None:
        super().__init__(title=f"✏️ Yêu cầu sửa ({job_id})")
        self.bot = bot
        self.job_id = job_id

    async def on_submit(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        job = await self.bot.db.get_video_job(self.job_id)
        if job is None:
            await interaction.followup.send(
                f"❌ Không tìm thấy job `{self.job_id}`.", ephemeral=True
            )
            return

        if job["state"] in ("CANCELLED", "SCHEDULED"):
            await interaction.followup.send(
                f"⚠️ Job `{self.job_id}` đang ở trạng thái `{job['state']}`, không thể sửa.",
                ephemeral=True,
            )
            return

        feedback_text = str(self.feedback.value).strip()
        new_human_rev = int(job["human_rev_count"]) + 1
        new_version = int(job["current_version"]) + 1

        req = dict(job["request"])
        rev_history: list[dict[str, Any]] = list(req.get("revision_history") or [])
        rev_history.append({"version": new_version, "feedback": feedback_text})
        req["revision_history"] = rev_history
        req["latest_revision_feedback"] = feedback_text

        await self.bot.db.update_video_job(
            self.job_id,
            state="RUNNING",
            request_data=req,
            current_version=new_version,
            human_rev_count=new_human_rev,
            audit_event=f"Human revision #{new_human_rev}: {feedback_text[:120]}",
        )

        # Disable old buttons on the previous card if accessible
        if interaction.message is not None:
            try:
                await interaction.message.edit(view=None)
            except Exception:
                pass

        target_channel = interaction.channel
        if isinstance(target_channel, (discord.Thread, discord.TextChannel)):
            await target_channel.send(
                f"✏️ **Đã nhận yêu cầu sửa #{new_human_rev} (v{new_version}):**\n"
                f"> {feedback_text}\n"
                f"🔄 Đang khởi chạy lại pipeline..."
            )
            self.bot.spawn_job_pipeline(
                thread=target_channel,
                job_id=self.job_id,
                channel_id=int(job["channel_id"]),
                topic=str(req.get("topic") or "YouTube Video"),
                video_format=job["format"],  # type: ignore[arg-type]
                notes=req.get("notes"),
                revision_feedback=feedback_text,
                version=new_version,
            )


class JobActionDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"ytjob:(?P<action>approve|revise|cancel):(?P<job_id>vid_[0-9a-z_]+)",
):
    """Restart-persistent interactive buttons on the video Approval Card."""

    def __init__(self, action: str, job_id: str) -> None:
        self.action = action
        self.job_id = job_id

        if action == "approve":
            item = discord.ui.Button(
                label="✓ Phê duyệt & Tải lên Drive",
                style=discord.ButtonStyle.success,
                custom_id=f"ytjob:approve:{job_id}",
            )
        elif action == "revise":
            item = discord.ui.Button(
                label="✏️ Yêu cầu sửa",
                style=discord.ButtonStyle.secondary,
                custom_id=f"ytjob:revise:{job_id}",
            )
        else:
            item = discord.ui.Button(
                label="✖ Hủy bỏ",
                style=discord.ButtonStyle.danger,
                custom_id=f"ytjob:cancel:{job_id}",
            )
        super().__init__(item)

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "JobActionDynamicButton":
        return cls(action=match.group("action"), job_id=match.group("job_id"))

    async def callback(self, interaction: discord.Interaction) -> None:
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return

        # Modal response must be immediate without prior defer()
        if self.action == "revise":
            await interaction.response.send_modal(RevisionModal(bot, self.job_id))
            return

        # Strict timeout prevention: defer within <100ms BEFORE any SQLite or API call
        await interaction.response.defer(ephemeral=False)

        job = await bot.db.get_video_job(self.job_id)
        if job is None:
            await interaction.followup.send(
                f"❌ Không tìm thấy job `{self.job_id}` trong SQLite.", ephemeral=True
            )
            return

        if self.action == "cancel":
            if job["state"] == "SCHEDULED":
                await interaction.followup.send(
                    "⚠️ Video này đã lên lịch YouTube, không thể hủy tại đây.",
                    ephemeral=True,
                )
                return
            await bot.db.update_video_job(
                self.job_id,
                state="CANCELLED",
                audit_event=f"Cancelled by {interaction.user}",
            )
            if interaction.message is not None:
                req = job["request"]
                updated_embed = _build_approval_embed(
                    job_id=self.job_id,
                    version=int(job["current_version"]),
                    video_format=job["format"],
                    storyboard=req.get("storyboard") or {},
                    qa_report=req.get("qa_report") or {},
                    stock_summary=req.get("visual_summary") or req.get("stock_summary", "N/A"),
                    human_rev_count=int(job["human_rev_count"]),
                    auto_rev_count=int(job["auto_rev_count"]),
                    state_label="CANCELLED",
                    scene_diagnostics=req.get("scene_diagnostics"),
                    preview_url=req.get("preview_url"),
                    burn_subs=bool(bot.settings.long_form_burn_subs),
                    request_data=req,
                )
                await interaction.message.edit(embed=updated_embed, view=None)
            await interaction.followup.send(
                f"✖ **Đã hủy bỏ bản nháp `{self.job_id}`.**"
            )
            return

        # Action == "approve" -> Upload draft artifacts to Google Drive in background!
        if job["state"] == "APPROVED":
            folder_link = (job["gdrive_links"] or {}).get("folder_link", "")
            await interaction.followup.send(
                f"ℹ️ Job `{self.job_id}` đã được phê duyệt trước đó. "
                f"{f'[Xem thư mục Drive]({folder_link})' if folder_link else ''}",
                ephemeral=True,
            )
            return

        if interaction.message is not None:
            try:
                await interaction.message.edit(view=None)
            except Exception:
                pass

        status_msg = await interaction.followup.send(
            f"☁️ **Đang tải bộ tệp nháp `{self.job_id}` (`video.mp4`, `thumbnail.jpg`, `subtitles.srt`, `storyboard.json`) lên Google Drive...**",
            wait=True,
        )

        async def _upload_to_drive_task() -> None:
            try:
                drive_client = GDriveClient(
                    channel_id=int(job["channel_id"]),
                    settings=bot.settings,
                    db=bot.db,
                )
                drive_info = await drive_client.upload_job_artifacts(
                    job_id=self.job_id,
                    local_paths=job["local_paths"],
                )
                await bot.db.update_video_job(
                    self.job_id,
                    state="APPROVED",
                    gdrive_links=drive_info,
                    audit_event=f"Approved by {interaction.user} & uploaded to Google Drive ({drive_info['folder_id']})",
                )

                if interaction.message is not None:
                    req = job["request"]
                    approved_embed = _build_approval_embed(
                        job_id=self.job_id,
                        version=int(job["current_version"]),
                        video_format=job["format"],
                        storyboard=req.get("storyboard") or {},
                        qa_report=req.get("qa_report") or {},
                        stock_summary=req.get("visual_summary") or req.get("stock_summary", "N/A"),
                        human_rev_count=int(job["human_rev_count"]),
                        auto_rev_count=int(job["auto_rev_count"]),
                        state_label="APPROVED",
                        scene_diagnostics=req.get("scene_diagnostics"),
                        preview_url=req.get("preview_url"),
                        burn_subs=bool(bot.settings.long_form_burn_subs),
                        request_data=req,
                    )
                    try:
                        await interaction.message.edit(embed=approved_embed, view=None)
                    except Exception:
                        pass

                folder_link = drive_info["folder_link"]
                quick_view = build_quick_schedule_view(
                    self.job_id,
                    selected_mode="auto",
                    preset_hours=bot.settings.parsed_manual_preset_hours,
                )
                await status_msg.edit(
                    content=(
                        f"✅ **Đã phê duyệt & tải lên Google Drive thành công!**\n"
                        f"📂 Link Drive: [Xem thư mục]({folder_link})\n"
                        f"⚡ **Lên lịch YouTube 1 chạm (Giờ VN):** Chọn ngày ở hàng 1 rồi bấm khung giờ bên dưới "
                        f"_(hoặc gõ `/schedule-vid job_id:{self.job_id}`)_:"
                    ),
                    view=quick_view,
                )

                # Automatically archive approval record to #✅│kho-da-duyet if Studio is configured
                req = job["request"]
                sb_arch = req.get("storyboard") or {}
                qa_arch = req.get("qa_report") or {}
                en_arch_title = str(
                    sb_arch.get("title") or req.get("topic") or self.job_id
                ).strip()
                arch_title_vi, arch_overview_vi, _ = _extract_vi_review_fields(
                    sb_arch, req
                )
                bilingual_arch_title = format_bilingual_title(
                    en_arch_title, arch_title_vi, max_len=230
                )
                files_map = drive_info.get("files") or {}
                artifact_links = " • ".join(
                    f"[{k}]({v['link']})"
                    for k, v in files_map.items()
                    if isinstance(v, dict) and v.get("link")
                )
                approved_log_embed = discord.Embed(
                    title=f"✅ Đã Phê Duyệt: {bilingual_arch_title}",
                    description=(
                        f"Bản nháp **`{self.job_id}`** (`v{job['current_version']}` • `{job['format']}`) "
                        f"đã được **{interaction.user.display_name}** phê duyệt và sao lưu lên Google Drive.\n"
                        "🌐 _Bản đăng YouTube: **100% Tiếng Anh**._"
                    ),
                    color=discord.Color(STUDIO_COLOR_EMERALD),
                    timestamp=datetime.now(timezone.utc),
                )
                approved_log_embed.add_field(
                    name="🌐 Tiêu đề xuất bản YouTube (100% English)",
                    value=f"`{en_arch_title}`",
                    inline=False,
                )
                if arch_overview_vi:
                    approved_log_embed.add_field(
                        name="🇻🇳 Tóm tắt nội dung (Discord)",
                        value=arch_overview_vi[:500],
                        inline=False,
                    )
                dur_s = float(qa_arch.get("duration_sec") or 0.0)
                approved_log_embed.add_field(
                    name="Thông số",
                    value=(
                        f"`{_format_mmss(dur_s)}` | "
                        f"`{qa_arch.get('width', 0)}x{qa_arch.get('height', 0)}` | "
                        f"`{qa_arch.get('file_size_mb', 0)} MB`"
                    ),
                    inline=True,
                )
                approved_log_embed.add_field(
                    name="Google Drive",
                    value=f"📂 [Mở thư mục Job]({folder_link})"
                    + (f"\n{artifact_links}" if artifact_links else ""),
                    inline=False,
                )
                approved_log_embed.add_field(
                    name="⚡ Lên lịch nhanh 1 chạm (Giờ VN)",
                    value=(
                        "Bấm chọn ngày + khung giờ ngay bên dưới, hoặc gõ:\n"
                        f"`/schedule-vid job_id:{self.job_id} preset_hour:19:00`"
                    ),
                    inline=False,
                )
                approved_log_embed.set_footer(text=STUDIO_FOOTER_TEXT)
                vault_quick_view = build_quick_schedule_view(
                    self.job_id,
                    selected_mode="auto",
                    preset_hours=bot.settings.parsed_manual_preset_hours,
                )
                await bot.post_to_studio_channel(
                    "approved",
                    embed=approved_log_embed,
                    view=vault_quick_view,
                    guild_id=interaction.guild_id,
                )
            except Exception as exc:
                logger.exception("Google Drive upload failed for job %s", self.job_id)
                diag = capture_api_exception(
                    exc,
                    stage="GOOGLE DRIVE UPLOAD",
                    default_api_name="Google Drive API v3",
                )
                await bot.db.update_video_job(
                    self.job_id,
                    audit_event=f"Drive upload failed: {diag}",
                )
                if interaction.message is not None:
                    try:
                        await interaction.message.edit(
                            view=build_approval_view(self.job_id)
                        )
                    except Exception:
                        pass
                err_embed = format_api_error_embed("GOOGLE DRIVE UPLOAD", diag)
                diag_view = DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    settings=bot.settings,
                    db=bot.db,
                )
                await status_msg.edit(
                    content=f"⚠️ Đã khôi phục nút **`[ ✓ Phê duyệt & Tải lên Drive ]`** trên thẻ nháp để bạn thử lại sau khi kiểm tra lỗi:",
                    embed=err_embed,
                    view=diag_view,
                )

        bot._spawn_background_task(_upload_to_drive_task())


def build_approval_view(job_id: str) -> discord.ui.View:
    view = discord.ui.View(timeout=None)
    view.add_item(JobActionDynamicButton("approve", job_id))
    view.add_item(JobActionDynamicButton("revise", job_id))
    view.add_item(JobActionDynamicButton("cancel", job_id))
    return view


_QUICK_SCHEDULE_DAY_MODES: tuple[tuple[str, str], ...] = (
    ("auto", "Khung trống gần nhất"),
    ("0", "Hôm nay"),
    ("1", "Ngày mai (+1)"),
    ("2", "Ngày kia (+2)"),
)


class QuickScheduleDayDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"qsched:day:(?P<job_id>vid_[0-9a-z_]+):(?P<mode>auto|0|1|2)",
):
    """Row 0 day-offset selector on QuickScheduleView (restart-persistent)."""

    def __init__(self, job_id: str, mode: str, *, active: bool = False) -> None:
        self.job_id = job_id
        self.mode = mode
        base_label = dict(_QUICK_SCHEDULE_DAY_MODES).get(mode, "Khung trống gần nhất")
        label = f"✓ {base_label}" if active else base_label
        style = (
            discord.ButtonStyle.success if active else discord.ButtonStyle.secondary
        )
        super().__init__(
            discord.ui.Button(
                label=label,
                style=style,
                custom_id=f"qsched:day:{job_id}:{mode}",
                row=0,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "QuickScheduleDayDynamicButton":
        return cls(job_id=match.group("job_id"), mode=match.group("mode"))

    async def callback(self, interaction: discord.Interaction) -> None:
        bot = interaction.client
        hrs = (
            bot.settings.parsed_manual_preset_hours
            if isinstance(bot, YTAgentBot)
            else (7, 9, 11, 13, 15, 17, 19, 21, 23)
        )
        new_view = build_quick_schedule_view(
            self.job_id, selected_mode=self.mode, preset_hours=hrs
        )
        await interaction.response.edit_message(view=new_view)


class QuickScheduleHourDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"qsched:hr:(?P<job_id>vid_[0-9a-z_]+):(?P<mode>auto|0|1|2):(?P<hour>\d{1,2})",
):
    """Rows 1–2 preset VN hour buttons (`07h`..`23h`) on QuickScheduleView (restart-persistent)."""

    def __init__(self, job_id: str, mode: str, hour: int, *, row: int = 1) -> None:
        self.job_id = job_id
        self.mode = mode
        self.hour = int(hour)
        super().__init__(
            discord.ui.Button(
                label=f"{self.hour:02d}h",
                style=discord.ButtonStyle.primary,
                custom_id=f"qsched:hr:{job_id}:{mode}:{self.hour}",
                row=row,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "QuickScheduleHourDynamicButton":
        return cls(
            job_id=match.group("job_id"),
            mode=match.group("mode"),
            hour=int(match.group("hour")),
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return

        job = await bot.db.get_video_job(self.job_id)
        if job is None:
            await interaction.followup.send(
                f"❌ Không tìm thấy job `{self.job_id}` trong SQLite.", ephemeral=True
            )
            return
        if job["state"] == "SCHEDULED":
            await interaction.followup.send(
                f"ℹ️ Job `{self.job_id}` đã được lên lịch YouTube trước đó.",
                ephemeral=True,
            )
            if interaction.message is not None:
                try:
                    await interaction.message.edit(view=None)
                except Exception:
                    pass
            return
        if job["state"] != "APPROVED":
            await interaction.followup.send(
                f"⚠️ Job `{self.job_id}` đang ở trạng thái `{job['state']}` (cần `APPROVED`).",
                ephemeral=True,
            )
            return

        raw_booked = await bot.db.list_booked_publish_slots(int(job["channel_id"]))
        try:
            publish_dt_utc, publish_iso_utc, rolled = resolve_manual_preset_slot(
                preset_hour=self.hour,
                day_offset=self.mode,
                occupied_isos=raw_booked,
                tz_name=bot.settings.timezone,
            )
        except ValueError as exc:
            await interaction.followup.send(f"❌ {exc}", ephemeral=True)
            return

        rolled_note = (
            f"_(Khung `{self.hour:02d}:00` ngày đã chọn đã qua hoặc đã có video, hệ thống tự chuyển sang ngày trống gần nhất)_"
            if rolled
            else ""
        )
        ok = await bot.execute_manual_job_schedule(
            interaction=interaction,
            job=job,
            publish_dt_utc=publish_dt_utc,
            publish_iso_utc=publish_iso_utc,
            rolled_note=rolled_note,
        )
        if ok and interaction.message is not None:
            try:
                await interaction.message.edit(view=None)
            except Exception:
                pass


def build_quick_schedule_view(
    job_id: str,
    selected_mode: str = "auto",
    preset_hours: Sequence[int] = (7, 9, 11, 13, 15, 17, 19, 21, 23),
) -> discord.ui.View:
    """Build 3-row 1-tap `QuickScheduleView` (Row 0: 4 day selectors; Row 1–2: 9 preset VN hours)."""
    norm_mode = selected_mode if selected_mode in ("auto", "0", "1", "2") else "auto"
    view = discord.ui.View(timeout=None)
    for mode_key, _ in _QUICK_SCHEDULE_DAY_MODES:
        view.add_item(
            QuickScheduleDayDynamicButton(
                job_id, mode_key, active=(mode_key == norm_mode)
            )
        )
    hrs = list(preset_hours)[:10] or [7, 9, 11, 13, 15, 17, 19, 21, 23]
    for idx, hr in enumerate(hrs):
        target_row = 1 if idx < 5 else 2
        view.add_item(
            QuickScheduleHourDynamicButton(
                job_id, norm_mode, int(hr), row=target_row
            )
        )
    return view


class AutopilotProgressRefreshDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"autopilot:progress:refresh",
):
    """Persistent `🔄 Làm mới` button under `/autopilot-progress` updating stage/scene progress in-place."""

    def __init__(self) -> None:
        super().__init__(
            discord.ui.Button(
                label="🔄 Làm mới",
                style=discord.ButtonStyle.primary,
                custom_id="autopilot:progress:refresh",
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "AutopilotProgressRefreshDynamicButton":
        return cls()

    async def callback(self, interaction: discord.Interaction) -> None:
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return
        snap = await bot.get_live_autopilot_progress_snapshot()
        embed = build_autopilot_progress_embed(snap, tz_name=bot.settings.timezone)
        view = build_autopilot_progress_view()
        try:
            await interaction.response.edit_message(embed=embed, view=view)
        except discord.HTTPException:
            if not interaction.response.is_done():
                await interaction.response.defer()
            await interaction.edit_original_response(embed=embed, view=view)


def build_autopilot_progress_view() -> discord.ui.View:
    """Return persistent `AutopilotProgressView` containing the `🔄 Làm mới` button."""
    view = discord.ui.View(timeout=None)
    view.add_item(AutopilotProgressRefreshDynamicButton())
    return view


class YppProgressRefreshDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"ypp:progress:refresh",
):
    """Persistent `🔄 Cập nhật ngay` button under `/ypp-progress` refreshing live YPP stats in-place."""

    def __init__(self) -> None:
        super().__init__(
            discord.ui.Button(
                label="🔄 Cập nhật ngay",
                style=discord.ButtonStyle.primary,
                custom_id="ypp:progress:refresh",
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "YppProgressRefreshDynamicButton":
        return cls()

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return
        try:
            embed, view = await bot.build_live_ypp_embed_and_view(
                notes="button_refresh"
            )
            if interaction.message is not None:
                await interaction.message.edit(embed=embed, view=view)
            else:
                await interaction.edit_original_response(embed=embed, view=view)
        except Exception as exc:
            logger.exception("YPP refresh button error")
            diag = capture_api_exception(
                exc,
                stage="YPP PROGRESS REFRESH",
                default_api_name="YouTube Data API v3",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                ephemeral=True,
            )


def build_ypp_progress_view() -> discord.ui.View:
    """Return persistent View containing the `🔄 Cập nhật ngay` button for `/ypp-progress`."""
    view = discord.ui.View(timeout=None)
    view.add_item(YppProgressRefreshDynamicButton())
    return view


class TrendCreateIdeasDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"trend:ideas:(?P<rank>[1-3]):(?P<trend_id>\d+)",
):
    """Persistent `💡 Tạo ý tưởng: Trend #1/#2/#3` button turning a live Christian trend into 4 ready-to-render ideas."""

    def __init__(self, rank: int, trend_id: int) -> None:
        self.rank = int(rank)
        self.trend_id = int(trend_id)
        super().__init__(
            discord.ui.Button(
                label=f"💡 Tạo ý tưởng: Trend #{self.rank}",
                style=discord.ButtonStyle.primary,
                custom_id=f"trend:ideas:{self.rank}:{self.trend_id}",
                row=0,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "TrendCreateIdeasDynamicButton":
        return cls(
            rank=int(match.group("rank")),
            trend_id=int(match.group("trend_id")),
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return

        trend_row = await bot.db.get_trending_niche_by_id(self.trend_id)
        if trend_row is None:
            await interaction.followup.send(
                "⚠️ Không tìm thấy dữ liệu ngách trending này trong SQLite. Hãy bấm **`🔄 Quét lại`** trước."
            )
            return

        ch = await bot._resolve_active_channel()
        if ch is None:
            await interaction.followup.send(
                "❌ Chưa có kênh YouTube nào được liên kết. Hãy chạy `/channel-add` trước."
            )
            return

        channel_id = int(ch["id"])
        fmt_fit = str(trend_row.get("format_fit") or "BOTH").strip().upper()
        target_mode: IdeaFormatMode = (
            "SHORTS"
            if fmt_fit == "SHORTS"
            else ("LONG_FORM" if fmt_fit == "LONG_FORM" else "MIXED")
        )
        en_niche = str(trend_row.get("niche_name_en") or "Christian Prayer & Scripture").strip()
        vi_niche = str(trend_row.get("niche_name_vi") or "").strip()
        angles = [
            str(a).strip()
            for a in (trend_row.get("sample_angles_en") or [])
            if str(a).strip()
        ][:3]
        focus_seed = f"Breakout Christian Sub-Niche: {en_niche}"
        if angles:
            focus_seed += f" | Proven angle inspirations (create fresh 100% English variations): {'; '.join(angles)}"

        try:
            embed, view = await generate_ideas_embed_and_view(
                interaction,
                channel_id,
                excluded_ideas=[],
                count=4,
                format_mode=target_mode,
                focus=focus_seed,
                is_regenerate=False,
            )
        except Exception as exc:
            logger.exception("Trend #%d idea generation failed", self.rank)
            diag = capture_api_exception(
                exc,
                stage=f"TREND #{self.rank} -> SUGGEST IDEAS",
                default_api_name=f"{bot.settings.llm_provider.upper()} LLM",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                view=DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    settings=bot.settings,
                    db=bot.db,
                ),
            )
            return

        ideas_ch = await bot.resolve_studio_channel(
            "ideas", guild_id=interaction.guild_id
        )
        vault_note = ""
        if ideas_ch is not None and ideas_ch.id != interaction.channel_id:
            try:
                _, vault_view = await StudioControlPanelView._clone_ideas_view(
                    bot, channel_id, view
                )
                bilingual_lbl = f"{en_niche} ({vi_niche})" if vi_niche else en_niche
                await ideas_ch.send(
                    content=f"🔥 **Bộ ý tưởng sinh từ Trend #{self.rank}: `{bilingual_lbl}`**",
                    embed=embed,
                    view=vault_view,
                )
                vault_note = f"💾 _Đã lưu bản sao sẵn nút dựng vào {ideas_ch.mention}!_\n"
            except Exception as exc:
                logger.debug("Trend -> ideas vault mirror notice: %s", exc)

        await interaction.followup.send(
            content=f"{vault_note}🔥 **Đã tạo 4 ý tưởng theo Trend #{self.rank} (`{en_niche}`)** — bấm **`🎬/📱 Tạo #X`** để dựng ngay:",
            embed=embed,
            view=view,
        )


class TrendRescanDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"trend:rescan:(?P<scope>IN_NICHE|GLOBAL|BOTH):(?P<mode>fresh|again)",
):
    """Persistent `🔄 Quét lại` / `🔄 Quét mới` button on Trending Radar reports."""

    def __init__(self, scope: TrendScope = "BOTH", *, is_cached_view: bool = False) -> None:
        self.scope: TrendScope = normalize_trend_scope(scope)
        self.mode = "fresh" if is_cached_view else "again"
        lbl = "🔄 Quét mới" if is_cached_view else "🔄 Quét lại"
        super().__init__(
            discord.ui.Button(
                label=lbl,
                style=discord.ButtonStyle.secondary,
                custom_id=f"trend:rescan:{self.scope}:{self.mode}",
                row=0,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "TrendRescanDynamicButton":
        return cls(
            scope=normalize_trend_scope(match.group("scope")),
            is_cached_view=(match.group("mode") == "fresh"),
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return
        try:
            embeds, view, trend_ch = await bot.execute_trending_scan_and_post(
                scope=self.scope,
                guild_id=interaction.guild_id,
                exclude_channel_id=interaction.channel_id,
            )
            ch_note = (
                f"📡 _Đã lưu bản quét mới vào {trend_ch.mention}_\n"
                if (trend_ch is not None and trend_ch.id != interaction.channel_id)
                else ""
            )
            await interaction.followup.send(
                content=ch_note or None,
                embeds=embeds[:2],
                view=view,
            )
        except Exception as exc:
            logger.exception("Trend rescan button failed")
            diag = capture_api_exception(
                exc,
                stage="TREND RADAR RESCAN",
                default_api_name="YouTube Trend Watcher",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                view=DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    settings=bot.settings,
                    db=bot.db,
                ),
            )


def build_trending_action_view(
    *,
    in_niche_rows: Sequence[dict[str, Any]] = (),
    scope: TrendScope = "BOTH",
    is_cached_view: bool = False,
) -> discord.ui.View:
    """Build persistent `TrendingActionView` (`💡 Tạo ý tưởng: Trend #1..#3` + `🔄 Quét lại/Quét mới`)."""
    view = discord.ui.View(timeout=None)
    for idx, row in enumerate(list(in_niche_rows)[:3], start=1):
        tid = int(row.get("id") or 0)
        if tid > 0:
            view.add_item(TrendCreateIdeasDynamicButton(rank=idx, trend_id=tid))
    view.add_item(
        TrendRescanDynamicButton(scope=scope, is_cached_view=is_cached_view)
    )
    return view


class GrowthChartPeriodDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"growth:chart:(?P<days>7|30)",
):
    """Persistent `📈 7 ngày` / `📈 30 ngày` switcher & refresh button under `/growth-chart`."""

    def __init__(self, days: int, *, active: bool = False) -> None:
        self.days = 30 if int(days) >= 15 else 7
        prefix = "✓ " if active else "📈 "
        style = (
            discord.ButtonStyle.primary if active else discord.ButtonStyle.secondary
        )
        super().__init__(
            discord.ui.Button(
                label=f"{prefix}{self.days} ngày",
                style=style,
                custom_id=f"growth:chart:{self.days}",
                row=0,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "GrowthChartPeriodDynamicButton":
        return cls(days=int(match.group("days")))

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return
        try:
            chart_path, embed, view = await bot.build_growth_chart_response(
                days=self.days
            )
            await interaction.followup.send(
                embed=embed,
                file=discord.File(str(chart_path), filename=chart_path.name),
                view=view,
            )
        except Exception as exc:
            logger.exception("Growth chart button failed")
            diag = capture_api_exception(
                exc,
                stage=f"GROWTH CHART ({self.days}D)",
                default_api_name="GrowthChartRenderer",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                ephemeral=True,
            )


def build_growth_chart_view(active_days: int = 7) -> discord.ui.View:
    """Return persistent `7 ngày` / `30 ngày` selector View for `/growth-chart`."""
    clean_d = 30 if int(active_days) >= 15 else 7
    view = discord.ui.View(timeout=None)
    view.add_item(GrowthChartPeriodDynamicButton(7, active=(clean_d == 7)))
    view.add_item(GrowthChartPeriodDynamicButton(30, active=(clean_d == 30)))
    return view


class ViralSpikeActionDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"spike:(?P<action>comments|part2):(?P<video_id>[A-Za-z0-9_-]{6,20})",
):
    """Persistent `💬 Gợi ý Bình luận ghim` & `💡 Làm Phần 2 đón sóng` buttons on Viral Spike alerts."""

    def __init__(self, action: Literal["comments", "part2"], video_id: str) -> None:
        self.action = action
        self.video_id = video_id
        if action == "comments":
            lbl = "💬 Gợi ý Bình luận ghim"
            st = discord.ButtonStyle.success
        else:
            lbl = "💡 Làm Phần 2 đón sóng"
            st = discord.ButtonStyle.primary
        super().__init__(
            discord.ui.Button(
                label=lbl,
                style=st,
                custom_id=f"spike:{action}:{video_id}",
                row=0,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "ViralSpikeActionDynamicButton":
        act: Literal["comments", "part2"] = (
            "comments" if match.group("action") == "comments" else "part2"
        )
        return cls(action=act, video_id=match.group("video_id"))

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(
            ephemeral=(self.action == "comments")
        )
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return

        vid_row = await bot.db.get_youtube_video_by_id(self.video_id)
        vid_title = str((vid_row or {}).get("title") or self.video_id)
        dur_sec = int((vid_row or {}).get("duration_sec") or 0)
        is_short = (0 < dur_sec <= 180) or ("#shorts" in vid_title.lower())
        vid_fmt: IdeaFormatMode = "SHORTS" if is_short else "LONG_FORM"
        watch_url = f"https://youtu.be/{self.video_id}"

        if self.action == "comments":
            comments = await generate_viral_pinned_comments(
                video_title=vid_title,
                video_format=vid_fmt,
                settings=bot.settings,
            )
            em = build_pinned_comments_embed(vid_title, watch_url, comments)
            await interaction.followup.send(embed=em, ephemeral=True)
            return

        # action == "part2": generate 4 Part-2 sequel ideas & mirror to #💡│y-tuong-moi
        ch = await bot._resolve_active_channel()
        if ch is None:
            await interaction.followup.send(
                "❌ Chưa có kênh YouTube nào được liên kết (`/channel-add`)."
            )
            return
        channel_id = int(ch["id"])
        focus_seed = (
            f"Viral Breakout Sequel / Part 2 riding momentum of our hit video '{vid_title}' — "
            "deliver a fresh, deeper Christ-centered follow-up angle that satisfies viewers who loved the first video"
        )
        try:
            embed, view = await generate_ideas_embed_and_view(
                interaction,
                channel_id,
                excluded_ideas=[vid_title],
                count=4,
                format_mode=vid_fmt,
                focus=focus_seed,
                is_regenerate=False,
            )
        except Exception as exc:
            logger.exception("Viral Spike Part 2 idea generation failed")
            diag = capture_api_exception(
                exc,
                stage="VIRAL SPIKE -> PART 2 IDEAS",
                default_api_name=f"{bot.settings.llm_provider.upper()} LLM",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag)
            )
            return

        ideas_ch = await bot.resolve_studio_channel(
            "ideas", guild_id=interaction.guild_id
        )
        vault_note = ""
        if ideas_ch is not None and ideas_ch.id != interaction.channel_id:
            try:
                _, vault_view = await StudioControlPanelView._clone_ideas_view(
                    bot, channel_id, view
                )
                await ideas_ch.send(
                    content=f"🔥 **Bộ ý tưởng Phần 2 đón sóng video đang cắn đề xuất: `{vid_title[:100]}`**",
                    embed=embed,
                    view=vault_view,
                )
                vault_note = f"💾 _Đã lưu vào {ideas_ch.mention}!_\n"
            except Exception:
                pass

        await interaction.followup.send(
            content=f"{vault_note}🔥 **4 ý tưởng Phần 2 đón sóng `{vid_title[:90]}`** — bấm **`🎬/📱 Tạo #X`** để dựng ngay:",
            embed=embed,
            view=view,
        )


def build_viral_spike_action_view(video_id: str) -> discord.ui.View:
    """Build persistent `ViralSpikeActionView` (`💬 Gợi ý Bình luận ghim` + `💡 Làm Phần 2 đón sóng`)."""
    view = discord.ui.View(timeout=None)
    view.add_item(ViralSpikeActionDynamicButton("comments", video_id))
    view.add_item(ViralSpikeActionDynamicButton("part2", video_id))
    return view


class CompetitorIdeaDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"comp:idea:(?P<rank>[1-5]):(?P<video_id>[A-Za-z0-9_-]{6,20})",
):
    """Persistent `✨ Ý tưởng #1..#5` button on Competitor Tag-Radar reports (Row 0, max 5 buttons)."""

    def __init__(self, rank: int, video_id: str) -> None:
        self.rank = int(rank)
        self.video_id = video_id
        super().__init__(
            discord.ui.Button(
                label=f"✨ Ý tưởng #{self.rank}",
                style=discord.ButtonStyle.primary,
                custom_id=f"comp:idea:{self.rank}:{self.video_id}",
                row=0,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "CompetitorIdeaDynamicButton":
        return cls(
            rank=int(match.group("rank")),
            video_id=match.group("video_id"),
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return

        comp_row = await bot.db.get_competitor_scan_by_video_id(self.video_id)
        if comp_row is None:
            await interaction.followup.send(
                "⚠️ Không tìm thấy dữ liệu video đối thủ này trong SQLite. Hãy bấm **`🔄 Quét 5 vid mới ngay`** trước."
            )
            return

        ch = await bot._resolve_active_channel()
        if ch is None:
            await interaction.followup.send(
                "❌ Chưa có kênh YouTube nào được liên kết (`/channel-add`)."
            )
            return

        channel_id = int(ch["id"])
        an = comp_row.get("analysis_vi") if isinstance(comp_row.get("analysis_vi"), dict) else {}
        counter_en = str(an.get("counter_angle_en") or comp_row.get("title") or "").strip()
        w_tags = [
            str(t).strip()
            for t in (an.get("winning_tags") or comp_row.get("matched_tags") or [])
            if str(t).strip()
        ][:6]
        dur = int(comp_row.get("duration_sec") or 0)
        comp_title = str(comp_row.get("title") or "")
        is_short = (0 < dur <= 180) or ("#shorts" in comp_title.lower())
        fmt_mode: IdeaFormatMode = "SHORTS" if is_short else "LONG_FORM"

        tags_str = ", ".join(w_tags) if w_tags else "jesus, prayer, bible, faith"
        focus_seed = (
            f"100% Original Christ-centered Counter-Angle: {counter_en} | "
            f"High-traction niche tags to weave naturally: {tags_str} "
            f"(NEVER copy competitor title '{comp_title}' verbatim; outperform it with deeper Scripture & emotional warmth)"
        )

        try:
            embed, view = await generate_ideas_embed_and_view(
                interaction,
                channel_id,
                excluded_ideas=[comp_title],
                count=4,
                format_mode=fmt_mode,
                focus=focus_seed,
                is_regenerate=False,
            )
        except Exception as exc:
            logger.exception("Competitor #%d idea generation failed", self.rank)
            diag = capture_api_exception(
                exc,
                stage=f"COMPETITOR #{self.rank} -> IDEAS",
                default_api_name=f"{bot.settings.llm_provider.upper()} LLM",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag)
            )
            return

        ideas_ch = await bot.resolve_studio_channel(
            "ideas", guild_id=interaction.guild_id
        )
        vault_note = ""
        if ideas_ch is not None and ideas_ch.id != interaction.channel_id:
            try:
                _, vault_view = await StudioControlPanelView._clone_ideas_view(
                    bot, channel_id, view
                )
                await ideas_ch.send(
                    content=f"🕵️ **4 ý tưởng phản công vượt trội từ Đối thủ #{self.rank} (`{counter_en[:95]}`):**",
                    embed=embed,
                    view=vault_view,
                )
                vault_note = f"💾 _Đã lưu bản sao sẵn nút dựng vào {ideas_ch.mention}!_\n"
            except Exception:
                pass

        await interaction.followup.send(
            content=f"{vault_note}✨ **Đã sinh 4 ý tưởng gốc vượt trội từ Đối thủ #{self.rank}** — bấm **`🎬/📱 Tạo #X`** để dựng ngay:",
            embed=embed,
            view=view,
        )


class CompetitorRescanDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"comp:rescan",
):
    """Persistent `🔄 Quét 5 vid mới ngay` button on Competitor Tag-Radar reports (Row 1)."""

    def __init__(self) -> None:
        super().__init__(
            discord.ui.Button(
                label="🔄 Quét 5 vid mới ngay",
                style=discord.ButtonStyle.success,
                custom_id="comp:rescan",
                row=1,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "CompetitorRescanDynamicButton":
        return cls()

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return
        await bot.handle_interactive_competitor_scan(interaction)


def build_competitor_report_view(
    rows: Sequence[dict[str, Any]] = (),
) -> discord.ui.View:
    """Build persistent `CompetitorReportView` (Row 0: `✨ Ý tưởng #1..#5`; Row 1: `🔄 Quét 5 vid mới ngay`)."""
    view = discord.ui.View(timeout=None)
    for idx, r in enumerate(list(rows)[:5], start=1):
        vid_id = str(r.get("video_id") or "").strip()
        if re.fullmatch(r"[A-Za-z0-9_-]{6,20}", vid_id):
            view.add_item(CompetitorIdeaDynamicButton(rank=idx, video_id=vid_id))
    view.add_item(CompetitorRescanDynamicButton())
    return view


class WatchlistCounterIdeaDynamicButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"wlist:idea:(?P<video_id>[A-Za-z0-9_-]{6,20})",
):
    """Persistent `✨ Tạo ý tưởng đối trọng` button on Watchlist RSS new-upload alerts."""

    def __init__(self, video_id: str) -> None:
        self.video_id = video_id
        super().__init__(
            discord.ui.Button(
                label="✨ Tạo ý tưởng đối trọng",
                style=discord.ButtonStyle.primary,
                custom_id=f"wlist:idea:{self.video_id}",
                row=0,
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Item[Any],
        match: re.Match[str],
    ) -> "WatchlistCounterIdeaDynamicButton":
        return cls(video_id=match.group("video_id"))

    async def callback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = interaction.client
        if not isinstance(bot, YTAgentBot):
            return

        w_row = await bot.db.get_watchlist_video(self.video_id)
        if w_row is None:
            await interaction.followup.send(
                "⚠️ Không tìm thấy dữ liệu video Watchlist này trong SQLite. Hãy bấm **`🔄 Quét RSS Watchlist`** trước."
            )
            return

        ch = await bot._resolve_active_channel()
        if ch is None:
            await interaction.followup.send(
                "❌ Chưa có kênh YouTube nào được liên kết (`/channel-add`)."
            )
            return

        channel_id = int(ch["id"])
        an = w_row.get("analysis_vi") if isinstance(w_row.get("analysis_vi"), dict) else {}
        comp_title = str(w_row.get("title") or "").strip()
        counter_en = str(an.get("counter_angle_en") or comp_title or "Jesus's Promise of Peace").strip()
        sug_fmt_raw = str(an.get("suggested_format") or "LONG_FORM").upper()
        fmt_mode: IdeaFormatMode = "SHORTS" if sug_fmt_raw == "SHORTS" else "LONG_FORM"

        focus_seed = (
            f"100% Original Christ-centered Counter-Angle: {counter_en} "
            f"(NEVER copy competitor video '{comp_title}' verbatim; craft deeper Biblical truth & prayer warmth)"
        )
        try:
            embed, view = await generate_ideas_embed_and_view(
                interaction,
                channel_id,
                excluded_ideas=[comp_title] if comp_title else [],
                count=4,
                format_mode=fmt_mode,
                focus=focus_seed,
                is_regenerate=False,
            )
        except Exception as exc:
            logger.exception("Watchlist counter-angle idea generation failed for %s", self.video_id)
            diag = capture_api_exception(
                exc,
                stage="WATCHLIST -> COUNTER IDEAS",
                default_api_name=f"{bot.settings.llm_provider.upper()} LLM",
            )
            await interaction.followup.send(embed=format_api_error_embed(diag.stage, diag))
            return

        ideas_ch = await bot.resolve_studio_channel("ideas", guild_id=interaction.guild_id)
        vault_note = ""
        if ideas_ch is not None and ideas_ch.id != interaction.channel_id:
            try:
                _, vault_view = await StudioControlPanelView._clone_ideas_view(
                    bot, channel_id, view
                )
                await ideas_ch.send(
                    content=f"👁️ **4 ý tưởng đối trọng 100% nguyên bản từ Watchlist (`{counter_en[:95]}`):**",
                    embed=embed,
                    view=vault_view,
                )
                vault_note = f"💾 _Đã gửi bản sao sẵn nút dựng sang {ideas_ch.mention}!_\n"
            except Exception:
                pass

        await interaction.followup.send(
            content=f"{vault_note}✨ **Đã sinh 4 ý tưởng đối trọng nguyên bản** — bấm **`🎬/📱 Tạo #X`** để dựng ngay:",
            embed=embed,
            view=view,
        )


def build_watchlist_alert_view(video_id: str) -> discord.ui.View:
    """Build persistent 1-button `WatchlistAlertView` (`✨ Tạo ý tưởng đối trọng`)."""
    view = discord.ui.View(timeout=None)
    if re.fullmatch(r"[A-Za-z0-9_-]{6,20}", str(video_id or "").strip()):
        view.add_item(WatchlistCounterIdeaDynamicButton(str(video_id).strip()))
    return view


def build_scheduled_confirmation_embed(
    *,
    job_id: str,
    youtube_video_id: str,
    video_format: str,
    duration_sec: int,
    resolution: str,
    title_en: str,
    title_vi: Optional[str],
    overview_vi: str,
    outline_vi: list[str],
    publish_at_iso: str,
    schedule_source: str,
    qa_summary: str,
    drive_url: str = "",
    youtube_studio_url: str = "",
    watch_url: str = "",
    cc_note: str = "",
    rolled_note: str = "",
    thumbnail_filename: Optional[str] = None,
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> discord.Embed:
    """Build full-detail scheduled card shared across `#🗓️│lich-cong-chieu`, `/schedule-vid` & Autopilot."""
    is_auto = str(schedule_source or "MANUAL").upper() == "AUTO"
    src_badge = "🤖 AUTO" if is_auto else "✋ TAY"
    heading = (
        "🤖 [AUTO] Đã Lên Lịch Công Chiếu YouTube"
        if is_auto
        else "✋ [TAY] Đã Lên Lịch Công Chiếu YouTube"
    )
    bilingual = format_bilingual_title(title_en, title_vi, max_len=215)
    vn_bold_countdown = format_vn_schedule_bold_countdown(
        publish_at_iso, tz_name=tz_name
    )

    desc_lines = [
        f"**{bilingual}**",
        f"🗓️ **Giờ lên sóng:** {vn_bold_countdown}",
    ]
    if rolled_note:
        desc_lines.append(rolled_note)
    desc_lines.append(
        "🌐 _Bản đăng YouTube: **100% Tiếng Anh** (không kèm chữ tiếng Việt trong tiêu đề/mô tả/phụ đề)._"
    )

    embed = discord.Embed(
        title=heading,
        description="\n".join(desc_lines)[:3950],
        color=discord.Color(STUDIO_COLOR_EMERALD),
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name="🌐 Tiêu đề xuất bản YouTube (100% English)",
        value=f"`{title_en}`"[:1020],
        inline=False,
    )
    fmt_upper = str(video_format or "SHORTS").upper()
    fmt_icon = "🎬" if "LONG" in fmt_upper else "📱"
    res_clean = resolution or ("1920x1080" if "LONG" in fmt_upper else "1080x1920")
    embed.add_field(
        name="Định dạng & Chất lượng",
        value=f"`{src_badge}` • `{fmt_icon} {fmt_upper}` • `{_format_mmss(float(duration_sec))}` • `{res_clean} (1080p)`",
        inline=False,
    )
    embed.add_field(
        name="Job ID / YouTube ID",
        value=f"`{job_id}` ➔ `{youtube_video_id}`",
        inline=True,
    )
    embed.add_field(
        name="Auto-QA",
        value=f"**`{qa_summary or '✅ PASS'}`**",
        inline=True,
    )

    vi_chunks = _format_vi_summary_embed_chunks(
        overview_vi, outline_vi, max_field_chars=960
    )
    for c_idx, chunk_txt in enumerate(vi_chunks[:2]):
        f_name = (
            "🇻🇳 Tóm tắt nội dung video (Discord)"
            if c_idx == 0
            else "🇻🇳 Dàn ý chi tiết (tiếp)"
        )
        embed.add_field(name=f_name, value=chunk_txt[:1020], inline=False)

    eff_studio = youtube_studio_url or f"https://studio.youtube.com/video/{youtube_video_id}/edit"
    eff_watch = watch_url or f"https://youtu.be/{youtube_video_id}"
    link_parts = [
        f"🎛️ [Mở YouTube Studio]({eff_studio})",
        f"▶️ [Xem trên YouTube]({eff_watch})",
    ]
    if drive_url:
        link_parts.append(f"📂 [Thư mục Google Drive]({drive_url})")
    links_txt = " • ".join(link_parts)
    if cc_note:
        links_txt += f"\n{cc_note}"
    embed.add_field(
        name="🔗 Liên Kết Quản Lý Trực Tiếp",
        value=links_txt[:1020],
        inline=False,
    )
    if thumbnail_filename:
        embed.set_image(url=f"attachment://{thumbnail_filename}")
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • UTC: {publish_at_iso}")
    return embed


_IDEA_MODE_BADGES: dict[str, str] = {
    "MIXED": "🔀 Kết hợp (Shorts + Long-form)",
    "SHORTS": "📱 Chỉ Shorts (9:16)",
    "LONG_FORM": "🎬 Chỉ Long-form (16:9)",
}


def _normalize_target_minutes_for_notes(
    raw_target: str,
    *,
    strict_english: bool = True,
    default_minutes: int = 10,
) -> str:
    """Ensure ranges like '8–10 minutes' expose an explicit midpoint ('9 minutes') for Stage 1 parser."""
    cleaned = raw_target.strip().lstrip("~").strip()
    default_unit = "minutes" if strict_english else "phút"
    if not cleaned:
        return f"{int(default_minutes)} {default_unit}"
    if strict_english:
        cleaned = re.sub(r"\b(?:phút|phut)\b", "minutes", cleaned, flags=re.IGNORECASE)
    range_match = re.search(r"(\d+(?:\.\d+)?)\s*[-–~to]+\s*(\d+(?:\.\d+)?)", cleaned)
    if range_match:
        low = float(range_match.group(1))
        high = float(range_match.group(2))
        mid = round((low + high) / 2.0, 1)
        mid_str = str(int(mid)) if mid.is_integer() else f"{mid:.1f}"
        unit = (
            "minutes"
            if (strict_english or "min" in cleaned.lower())
            else "phút"
        )
        return f"{mid_str} {unit} ({cleaned})"
    if not re.search(r"(?:phút|phut|minutes?|mins?)\b", cleaned, re.IGNORECASE):
        return f"{cleaned} {default_unit}"
    return cleaned


async def generate_ideas_embed_and_view(
    interaction: discord.Interaction,
    channel_id: int,
    excluded_ideas: Optional[list[str]] = None,
    *,
    count: int = 4,
    format_mode: IdeaFormatMode = "MIXED",
    focus: Optional[str] = None,
    is_regenerate: bool = False,
) -> tuple[discord.Embed, discord.ui.View]:
    """Query youtube_videos history, prompt LLM for format-aware ideas, and build Embed + IdeasView."""
    target_count = max(1, min(int(count), 4))
    resolved_mode = normalize_idea_format_mode(format_mode)
    bot = interaction.client
    if not isinstance(bot, YTAgentBot):
        raise RuntimeError("Bot client is not initialized.")

    ch = await bot.db.get_channel(channel_id)
    if ch is None:
        raise RuntimeError(f"Channel #{channel_id} not found in SQLite.")

    anchor_data = await bot.db.get_channel_niche_anchor_videos(
        channel_id, top_limit=15, recent_limit=10
    )
    if int(anchor_data.get("total_count") or 0) < 3:
        logger.warning(
            "youtube_videos has only %d row(s) (< 3) for channel #%d; attempting lightweight /sync-yt refresh...",
            int(anchor_data.get("total_count") or 0),
            channel_id,
        )
        try:
            yt = YouTubeClient(
                channel_id=channel_id, settings=bot.settings, db=bot.db
            )
            await yt.sync_recent_videos_to_db(max_results=30)
            anchor_data = await bot.db.get_channel_niche_anchor_videos(
                channel_id, top_limit=15, recent_limit=10
            )
        except Exception as exc:
            logger.warning(
                "Automatic /sync-yt refresh during /suggest-ideas skipped (non-fatal): %s",
                exc,
            )

    history_rows = await bot.db.list_channel_video_history(channel_id, limit=50)

    # Combine youtube_videos (title + tags) + recent video_jobs titles
    existing_entries: list[str] = []
    seen_lower: set[str] = set()
    for row in history_rows:
        t = str(row["title"]).strip()
        if not t or t.lower() in seen_lower:
            continue
        seen_lower.add(t.lower())
        tags = row.get("tags") or []
        tag_suffix = f" [tags: {', '.join(str(x) for x in tags[:6])}]" if tags else ""
        existing_entries.append(f"- {t}{tag_suffix}")

    for job_title in await bot.db.list_recent_video_titles(channel_id, limit=25):
        jt = job_title.strip()
        if jt and jt.lower() not in seen_lower:
            seen_lower.add(jt.lower())
            existing_entries.append(f"- {jt}")

    accumulated_excluded: list[str] = []
    for item in (excluded_ideas or []) + bot.get_recent_suggestions(channel_id):
        clean_item = item.strip()
        if clean_item and clean_item not in accumulated_excluded:
            accumulated_excluded.append(clean_item)

    ch_name = ch["name"]
    ch_handle = ch.get("channel_handle") or "@divinewisdom258"
    preset = ch.get("media_preset") or {}
    ch_default_lang = str(preset.get("default_language") or "en").lower()
    ch_niche = str(preset.get("niche") or bot.settings.channel_core_niche).strip()
    ch_persona = str(preset.get("persona") or "").strip()
    winning_anchors = list(anchor_data.get("formatted_anchor_lines") or [])

    llm = LLMClient(settings=bot.settings)
    ideas = await llm.generate_video_ideas(
        channel_name=ch_name,
        channel_handle=ch_handle,
        existing_entries=existing_entries,
        winning_past_videos=winning_anchors,
        channel_niche=ch_niche,
        channel_persona=ch_persona,
        excluded_ideas=accumulated_excluded,
        count=target_count,
        format_mode=resolved_mode,
        focus=focus,
        channel_language=ch_default_lang,
        is_regenerate=is_regenerate,
    )

    new_titles = [str(i["title"]).strip() for i in ideas]
    bot.record_recent_suggestions(channel_id, new_titles)
    next_excluded = list(accumulated_excluded)
    for nt in new_titles:
        if nt not in next_excluded:
            next_excluded.append(nt)

    regen_badge = " • Đã làm mới 🔄" if is_regenerate else ""
    mode_label = _IDEA_MODE_BADGES.get(resolved_mode, resolved_mode)
    focus_note = f"\n🎯 **Chủ đề ưu tiên:** _{focus}_" if focus else ""
    embed = discord.Embed(
        title=f"💡 Ý Tưởng Đề Xuất — {ch_name}{regen_badge}",
        description=(
            f"**Chế độ:** `{mode_label}`{focus_note}\n"
            "Bấm **`📱/🎬 Tạo #1`–`#4`** để dựng đúng định dạng ngay, "
            "hoặc đổi nhanh chế độ bên dưới chỉ với 1 chạm:"
        ),
        color=discord.Color(STUDIO_COLOR_GOLD),
        timestamp=datetime.now(timezone.utc),
    )
    for idx, idea in enumerate(ideas, start=1):
        fmt_raw = str(idea.get("format") or "SHORTS").upper()
        is_long = "LONG" in fmt_raw
        target_min = str(idea.get("target_minutes") or "").strip()
        if is_long:
            min_display = re.sub(
                r"\bminutes?\b",
                "min",
                target_min.lstrip("~").strip()
                or f"{bot.settings.long_form_default_minutes} min",
                flags=re.IGNORECASE,
            )
            fmt_tag = f"[🎬 LONG-FORM • ~{min_display}]"
        else:
            fmt_tag = "[📱 SHORTS]"

        en_idea_title = str(idea.get("title") or "Untitled Idea").strip()
        idea_title_vi = str(idea.get("title_vi") or "").strip() or None
        idea_summary_vi = str(idea.get("summary_vi") or "").strip()
        angle = str(idea.get("angle") or "").strip()
        hook = truncate_clean(
            str(idea.get("hook") or "Create video automatically").strip(), 190
        )

        field_lines: list[str] = []
        if idea_summary_vi:
            field_lines.append(
                f"🇻🇳 **Tóm tắt:** {truncate_clean(idea_summary_vi, 215)}"
            )
        if angle:
            field_lines.append(f"🏷️ _{truncate_clean(angle, 130)}_")
        field_lines.append(f"💬 {hook}")

        if is_long:
            outline_items = idea.get("chapter_outline") or []
            if isinstance(outline_items, list) and outline_items:
                valid_bullets = [
                    str(ch_line).strip()
                    for ch_line in outline_items[:8]
                    if str(ch_line).strip()
                ]
                if valid_bullets:
                    used_chars = len("\n".join(field_lines)) + 34
                    avail_for_outline = max(260, 1005 - used_chars)
                    per_bullet_max = max(
                        52,
                        min(108, (avail_for_outline // len(valid_bullets)) - 6),
                    )
                    compact_chapters = "\n".join(
                        f"  • {truncate_clean(b_txt, per_bullet_max)}"
                        for b_txt in valid_bullets
                    )
                    field_lines.append(
                        f"📑 **Chapter Outline (EN):**\n{compact_chapters}"
                    )

        header_prefix = f"#{idx} {fmt_tag} "
        bilingual_idea_title = format_bilingual_title(
            en_idea_title,
            idea_title_vi,
            max_len=max(32, 255 - len(header_prefix)),
        )
        raw_field_value = "\n".join(field_lines)
        safe_field_value = (
            raw_field_value
            if len(raw_field_value) <= 1020
            else truncate_clean(raw_field_value, 1020)
        )
        embed.add_field(
            name=f"{header_prefix}{bilingual_idea_title}"[:256],
            value=safe_field_value,
            inline=False,
        )
    embed.set_footer(
        text=(
            f"{STUDIO_FOOTER_TEXT} • Đối chiếu {len(existing_entries)} video kênh "
            f"& {len(accumulated_excluded)} ý tưởng trước"
        )
    )

    view = IdeasView(
        bot=bot,
        channel_id=channel_id,
        ideas=ideas,
        excluded_ideas=next_excluded[-32:],
        count=target_count,
        format_mode=resolved_mode,
        focus=focus,
    )
    return embed, view


class IdeasView(discord.ui.View):
    """Interactive view with format-aware Tạo #1..#4 buttons, Regenerate & 1-tap format switcher."""

    def __init__(
        self,
        *,
        bot: "YTAgentBot",
        channel_id: int,
        ideas: list[dict[str, Any]],
        excluded_ideas: Optional[list[str]] = None,
        count: int = 4,
        format_mode: IdeaFormatMode = "MIXED",
        focus: Optional[str] = None,
    ) -> None:
        super().__init__(timeout=900.0)
        self.bot = bot
        self.channel_id = channel_id
        self.count = max(1, min(int(count), 4))
        self.ideas = ideas[: self.count]
        self.excluded_ideas = list(excluded_ideas or [])
        self.format_mode: IdeaFormatMode = normalize_idea_format_mode(format_mode)
        self.focus = focus

        # Row 0: Format-aware [📱 Tạo #X] / [🎬 Tạo #X] launch buttons
        for idx, idea in enumerate(self.ideas, start=1):
            is_long = "LONG" in str(idea.get("format") or "SHORTS").upper()
            icon = "🎬" if is_long else "📱"
            btn = discord.ui.Button(
                label=f"{icon} Tạo #{idx}",
                style=discord.ButtonStyle.primary,
                custom_id=f"create_idea_{idx}_{uuid.uuid4().hex[:6]}",
                row=0,
            )
            btn.callback = self._make_create_callback(idea)  # type: ignore[method-assign]
            self.add_item(btn)

        # Row 1: [🔄 Tạo lại] (preserves format_mode & focus) + 1-tap format quick-switchers
        regen_btn = discord.ui.Button(
            label="🔄 Tạo lại",
            style=discord.ButtonStyle.secondary,
            custom_id=f"regenerate_ideas_{uuid.uuid4().hex[:6]}",
            row=1,
        )
        regen_btn.callback = self._on_regenerate  # type: ignore[method-assign]
        self.add_item(regen_btn)

        switch_specs: tuple[tuple[IdeaFormatMode, str], ...] = (
            ("MIXED", "🔀 Kết hợp"),
            ("SHORTS", "📱 Shorts"),
            ("LONG_FORM", "🎬 Long-form"),
        )
        for mode_code, mode_btn_label in switch_specs:
            is_active = mode_code == self.format_mode
            mode_btn = discord.ui.Button(
                label=mode_btn_label,
                style=(
                    discord.ButtonStyle.success
                    if is_active
                    else discord.ButtonStyle.secondary
                ),
                disabled=is_active,
                custom_id=f"switch_fmt_{mode_code}_{uuid.uuid4().hex[:6]}",
                row=1,
            )
            mode_btn.callback = self._make_switch_format_callback(mode_code)  # type: ignore[method-assign]
            self.add_item(mode_btn)

    def _make_create_callback(self, idea: dict[str, Any]):
        async def _cb(interaction: discord.Interaction) -> None:
            topic = str(idea.get("title") or idea.get("topic") or "New Video").strip()
            fmt_raw = str(idea.get("format") or "SHORTS").strip().upper()
            fmt: VideoFormat = "LONG_FORM" if "LONG" in fmt_raw else "SHORTS"

            angle = str(idea.get("angle") or "").strip()
            hook = str(idea.get("hook") or "").strip()
            strict_en = bool(self.bot.settings.strict_english_only)
            notes_parts: list[str] = []

            if fmt == "LONG_FORM":
                def_mins = int(self.bot.settings.long_form_default_minutes)
                target_min = _normalize_target_minutes_for_notes(
                    str(idea.get("target_minutes") or f"{def_mins} minutes"),
                    strict_english=strict_en,
                    default_minutes=def_mins,
                )
                notes_parts.append(f"Target duration: {target_min}")

            if angle:
                notes_parts.append(f"Thematic angle: {angle}")
            if hook:
                # Label clearly as conceptual hook reference (never verbatim script text!)
                notes_parts.append(
                    f"Opening hook concept (express in 100% original English, never copy non-English text): {hook}"
                    if strict_en
                    else f"Hook concept: {hook}"
                )

            if fmt == "LONG_FORM":
                outline = idea.get("chapter_outline") or []
                if isinstance(outline, list) and outline:
                    outline_joined = " ; ".join(
                        str(b).strip() for b in outline[:8] if str(b).strip()
                    )
                    if outline_joined:
                        notes_parts.append(
                            f"Suggested chapter structure (adapt in 100% English): {outline_joined}"
                            if strict_en
                            else f"Suggested chapter outline: {outline_joined}"
                        )

            # Pass ONLY pure English fields (`topic`, `notes`) into the video pipeline;
            # `display_title_vi` is used strictly for Discord Thread UI display!
            display_title_vi = str(idea.get("title_vi") or "").strip() or None
            await self.bot.start_make_vid_interaction(
                interaction=interaction,
                topic=topic,
                video_format=fmt,
                notes=" | ".join(notes_parts) or None,
                channel_id=self.channel_id,
                display_title_vi=display_title_vi,
            )

        return _cb

    async def _refresh_ideas_for_mode(
        self,
        interaction: discord.Interaction,
        target_mode: IdeaFormatMode,
    ) -> None:
        await interaction.response.defer()
        try:
            new_embed, new_view = await generate_ideas_embed_and_view(
                interaction,
                self.channel_id,
                excluded_ideas=self.excluded_ideas,
                count=self.count,
                format_mode=target_mode,
                focus=self.focus,
                is_regenerate=True,
            )
            if interaction.message is not None:
                await interaction.message.edit(embed=new_embed, view=new_view)
            else:
                await interaction.edit_original_response(
                    embed=new_embed, view=new_view
                )
        except Exception as exc:
            logger.exception("Failed to regenerate/switch ideas")
            diag = capture_api_exception(
                exc,
                stage="REGENERATE IDEAS (LLM)",
                default_api_name=f"{self.bot.settings.llm_provider.upper()} LLM",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                view=DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    settings=self.bot.settings,
                    db=self.bot.db,
                ),
                ephemeral=True,
            )

    async def _on_regenerate(self, interaction: discord.Interaction) -> None:
        await self._refresh_ideas_for_mode(interaction, self.format_mode)

    def _make_switch_format_callback(self, target_mode: IdeaFormatMode):
        async def _cb(interaction: discord.Interaction) -> None:
            await self._refresh_ideas_for_mode(interaction, target_mode)

        return _cb


class CheckApisRefreshView(discord.ui.View):
    """Refresh button on /check-apis status card."""

    def __init__(self, bot: "YTAgentBot") -> None:
        super().__init__(timeout=600.0)
        self.bot = bot

        btn = discord.ui.Button(
            label="🔄 Kiểm tra lại (/check-apis)",
            style=discord.ButtonStyle.secondary,
        )
        btn.callback = self._on_refresh  # type: ignore[method-assign]
        self.add_item(btn)

    async def _on_refresh(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        results = await run_full_api_diagnostics(
            settings=self.bot.settings, db=self.bot.db
        )
        embed = format_diagnostics_report_embed(results)
        if interaction.message is not None:
            await interaction.message.edit(embed=embed, view=CheckApisRefreshView(self.bot))
        else:
            await interaction.edit_original_response(
                embed=embed, view=CheckApisRefreshView(self.bot)
            )


class StudioControlPanelView(discord.ui.View):
    """Persistent 1-tap Mission Control buttons in #📌│bang-dieu-khien (survives Termux restarts)."""

    def __init__(
        self,
        bot: Optional["YTAgentBot"] = None,
        *,
        autopilot_enabled: bool = False,
        autopilot_paused: bool = False,
    ) -> None:
        super().__init__(timeout=None)
        self.bot = bot
        if autopilot_paused:
            self.on_autopilot_toggle.label = "🛑 Autopilot: TẠM DỪNG"
            self.on_autopilot_toggle.style = discord.ButtonStyle.danger
        elif autopilot_enabled:
            self.on_autopilot_toggle.label = "🤖 Autopilot: ĐANG BẬT"
            self.on_autopilot_toggle.style = discord.ButtonStyle.success
        else:
            self.on_autopilot_toggle.label = "🤖 Autopilot: TẮT"
            self.on_autopilot_toggle.style = discord.ButtonStyle.secondary

    def _resolve_bot(self, interaction: discord.Interaction) -> Optional["YTAgentBot"]:
        if self.bot is not None:
            return self.bot
        if isinstance(interaction.client, YTAgentBot):
            return interaction.client
        return None

    async def _trigger_ideas_mode(
        self,
        interaction: discord.Interaction,
        format_mode: IdeaFormatMode,
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return

        ch = await bot._resolve_active_channel()
        if ch is None:
            await interaction.followup.send(
                "❌ Chưa có kênh YouTube nào được liên kết. Hãy chạy `/channel-add` trước.",
                ephemeral=True,
            )
            return

        channel_id = int(ch["id"])
        try:
            embed, view = await generate_ideas_embed_and_view(
                interaction,
                channel_id,
                excluded_ideas=[],
                count=4,
                format_mode=format_mode,
                is_regenerate=False,
            )
        except Exception as exc:
            logger.exception("Control Panel suggest-ideas error (%s)", format_mode)
            diag = capture_api_exception(
                exc,
                stage=f"CONTROL PANEL IDEAS ({format_mode})",
                default_api_name=f"{bot.settings.llm_provider.upper()} LLM",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                view=DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    settings=bot.settings,
                    db=bot.db,
                ),
                ephemeral=True,
            )
            return

        # Archive a persistent interactive copy into #💡│y-tuong-moi if configured
        ideas_ch = await bot.resolve_studio_channel("ideas", guild_id=interaction.guild_id)
        vault_note = ""
        if ideas_ch is not None:
            try:
                _, vault_view = await self._clone_ideas_view(bot, channel_id, view)
                await ideas_ch.send(embed=embed, view=vault_view)
                vault_note = f"💾 _Đã lưu vào {ideas_ch.mention} — bạn có thể bấm dựng ngay bên dưới:_"
            except Exception as exc:
                logger.debug("Idea vault mirror skipped: %s", exc)

        await interaction.followup.send(
            content=vault_note or None,
            embed=embed,
            view=view,
            ephemeral=True,
        )

    @discord.ui.button(
        label="💡 Gợi ý Kết hợp",
        style=discord.ButtonStyle.primary,
        custom_id="studio:panel:suggest_ideas",
        row=0,
    )
    async def on_suggest_ideas(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await self._trigger_ideas_mode(interaction, "MIXED")

    @discord.ui.button(
        label="📱 Ý tưởng Shorts",
        style=discord.ButtonStyle.primary,
        custom_id="studio:panel:suggest_shorts",
        row=0,
    )
    async def on_suggest_shorts(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await self._trigger_ideas_mode(interaction, "SHORTS")

    @discord.ui.button(
        label="🎬 Ý tưởng Long-form",
        style=discord.ButtonStyle.primary,
        custom_id="studio:panel:suggest_long",
        row=0,
    )
    async def on_suggest_long(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await self._trigger_ideas_mode(interaction, "LONG_FORM")

    @discord.ui.button(
        label="🔥 Ngách Trending",
        style=discord.ButtonStyle.danger,
        custom_id="studio:panel:trending_niches",
        row=0,
    )
    async def on_trending_niches(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        cached = await bot.trend_watcher.get_cached_report("BOTH")
        embeds = build_trending_niches_embeds(
            in_niche_rows=cached["in_niche_rows"],
            global_rows=cached["global_rows"],
            quota_spent=0,
            mode_used=cached["mode_used"],
            is_cached_view=bool(cached["has_cache"]),
            scan_timestamp_iso=cached["scanned_at"],
            tz_name=bot.settings.timezone,
        )
        view = build_trending_action_view(
            in_niche_rows=cached["in_niche_rows"],
            scope="BOTH",
            is_cached_view=True,
        )
        await interaction.followup.send(
            embeds=embeds[:2],
            view=view,
            ephemeral=True,
        )

    @staticmethod
    async def _clone_ideas_view(
        bot: "YTAgentBot", channel_id: int, src_view: discord.ui.View
    ) -> tuple[bool, discord.ui.View]:
        if isinstance(src_view, IdeasView):
            return True, IdeasView(
                bot=bot,
                channel_id=channel_id,
                ideas=src_view.ideas,
                excluded_ideas=src_view.excluded_ideas,
                count=src_view.count,
                format_mode=src_view.format_mode,
                focus=src_view.focus,
            )
        return False, discord.ui.View()

    @discord.ui.button(
        label="🩺 Check APIs",
        style=discord.ButtonStyle.secondary,
        custom_id="studio:panel:check_apis",
        row=1,
    )
    async def on_check_apis(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        results = await run_full_api_diagnostics(settings=bot.settings, db=bot.db)
        embed = format_diagnostics_report_embed(results)
        await bot.post_to_studio_channel(
            "diagnostics",
            embed=embed,
            guild_id=interaction.guild_id,
        )
        await interaction.followup.send(
            embed=embed,
            view=CheckApisRefreshView(bot),
            ephemeral=True,
        )

    @discord.ui.button(
        label="📊 Quota hôm nay",
        style=discord.ButtonStyle.secondary,
        custom_id="studio:panel:quota_status",
        row=1,
    )
    async def on_quota_status(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        embed = await bot.build_quota_status_embed()
        await interaction.followup.send(embed=embed, ephemeral=True)

    @discord.ui.button(
        label="📅 Lịch đăng",
        style=discord.ButtonStyle.success,
        custom_id="studio:panel:schedule_list",
        row=1,
    )
    async def on_schedule_list(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        embeds = await bot.build_schedule_list_embeds()
        await interaction.followup.send(embeds=embeds[:2], ephemeral=True)

    @discord.ui.button(
        label="🤖 Autopilot: TẮT",
        style=discord.ButtonStyle.secondary,
        custom_id="studio:panel:autopilot_toggle",
        row=2,
    )
    async def on_autopilot_toggle(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        new_st = await bot.autopilot.toggle()
        if interaction.message is not None and interaction.guild is not None:
            try:
                new_view = await bot.build_studio_control_panel_view()
                await interaction.message.edit(view=new_view)
            except Exception:
                pass
        status_word = "🟢 ĐANG BẬT" if new_st["enabled"] else "⚪ ĐÃ TẮT"
        embed = await bot.build_autopilot_status_embed(
            heading_override=f"🤖 Autopilot: {status_word}"
        )
        await interaction.followup.send(
            embed=embed,
            view=build_autopilot_progress_view(),
            ephemeral=True,
        )

    @discord.ui.button(
        label="📡 Tiến độ Auto",
        style=discord.ButtonStyle.primary,
        custom_id="studio:panel:autopilot_progress",
        row=2,
    )
    async def on_autopilot_progress(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        snap = await bot.get_live_autopilot_progress_snapshot()
        embed = build_autopilot_progress_embed(snap, tz_name=bot.settings.timezone)
        await interaction.followup.send(
            embed=embed,
            view=build_autopilot_progress_view(),
            ephemeral=True,
        )

    @discord.ui.button(
        label="💰 Tiến độ YPP",
        style=discord.ButtonStyle.success,
        custom_id="studio:panel:ypp_progress",
        row=2,
    )
    async def on_ypp_progress(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        try:
            embed, view = await bot.build_live_ypp_embed_and_view(
                notes="control_panel_tap"
            )
            await interaction.followup.send(
                embed=embed,
                view=view,
                ephemeral=True,
            )
        except Exception as exc:
            logger.exception("Control Panel YPP progress error")
            diag = capture_api_exception(
                exc,
                stage="CONTROL PANEL YPP PROGRESS",
                default_api_name="YouTube Data API v3",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                ephemeral=True,
            )

    @discord.ui.button(
        label="📜 Tin Chính sách YT",
        style=discord.ButtonStyle.secondary,
        custom_id="studio:panel:yt_policy_check",
        row=2,
    )
    async def on_yt_policy_check(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        summary_embed = await bot.run_policy_check_and_build_summary(
            guild_id=interaction.guild_id
        )
        await interaction.followup.send(embed=summary_embed, ephemeral=True)


# ======================================================================
# CENTRAL CHANNEL-COMMAND REGISTRY, SCOPE GUARD & PER-CHANNEL PANELS
# ======================================================================
CHANNEL_COMMAND_MAP: dict[str, dict[str, Any]] = {
    "control": {
        "layout_key": "dashboard",
        "channel_name": "📌│bang-dieu-khien",
        "purpose_vi": "Bảng điều khiển trung tâm 1 chạm, bật/tắt Autopilot và quản lý liên kết kênh YouTube.",
        "allowed_commands": [
            ("setup-studio", "Thiết lập/đồng bộ toàn bộ kênh Studio, vai trò & bảng nút ghim"),
            ("autopilot-toggle", "Bật hoặc tắt chế độ Autopilot tự động lấp vùng đệm 24–48h"),
            ("autopilot-status", "Xem tổng quan trạng thái Autopilot, vùng đệm 24–48h, pin & quota"),
            ("autopilot-progress", "Xem trực tiếp giai đoạn, cảnh đang xử lý và thanh % của Autopilot"),
            ("autopilot-run-now", "Kích hoạt chạy ngay 1 chu kỳ quét & dựng slot Autopilot còn thiếu"),
            ("channel-add", "Liên kết kênh YouTube + Google Drive qua OAuth 2.0"),
            ("channel-list", "Xem danh sách các kênh YouTube đã liên kết và chính sách lịch"),
            ("lenh", "Xem danh sách lệnh dành riêng cho kênh hiện tại hoặc toàn bộ Studio"),
        ],
    },
    "ideas": {
        "layout_key": "ideas",
        "channel_name": "💡│y-tuong-moi",
        "purpose_vi": "Kho sáng tạo ý tưởng video mới & quản lý chuỗi nhiều tập (Multi-Episode Series) giữ chân khán giả.",
        "allowed_commands": [
            ("suggest-ideas", "AI phân tích lịch sử kênh và đề xuất 1–4 ý tưởng song ngữ sẵn nút dựng"),
            ("series-create", "Thiết kế chuỗi video nhiều tập (2–14 tập) có mạch nối Kinh Thánh & Autopilot"),
            ("series-status", "Xem tiến độ các chuỗi nhiều tập đang chạy, tạm dừng hoặc đã hoàn thành"),
            ("series-next", "Dựng ngay tập kế tiếp (PLANNED) của chuỗi kèm recap & link tập trước"),
            ("series-toggle", "Bật/tắt chuỗi (ACTIVE/PAUSED) hoặc bật/tắt ưu tiên Autopilot cho chuỗi"),
        ],
    },
    "production": {
        "layout_key": "production",
        "channel_name": "🎞️│san-xuat-video",
        "purpose_vi": "Xưởng dựng video Full HD 1080p — mỗi video mở 1 Thread riêng để xem trước & phê duyệt.",
        "allowed_commands": [
            ("make-vid", "Tạo bản nháp video Full HD 1080p trong Thread riêng để xem & phê duyệt"),
            ("job-status", "Xem chi tiết trạng thái, thông số Auto QA và tệp nháp của video job"),
            ("cancel-job", "Hủy một video job đang chạy/nháp và dọn tệp tạm"),
        ],
    },
    "approved": {
        "layout_key": "approved",
        "channel_name": "✅│kho-da-duyet",
        "purpose_vi": "Lưu lịch sử các video đã phê duyệt kèm link Google Drive và bảng hẹn giờ nhanh 1 chạm.",
        "allowed_commands": [
            ("schedule-vid", "Hẹn giờ xuất bản video ĐÃ PHÊ DUYỆT lên YouTube (9 tag giờ VN)"),
            ("job-status", "Tra cứu chi tiết thông số QA và tệp Google Drive của video đã duyệt"),
        ],
    },
    "schedule": {
        "layout_key": "schedule",
        "channel_name": "🗓️│lich-cong-chieu",
        "purpose_vi": "Quản lý lịch hẹn giờ công chiếu YouTube (hợp nhất cả video AUTO & đặt TAY theo Giờ VN).",
        "allowed_commands": [
            ("schedule-vid", "Hẹn giờ xuất bản video ĐÃ PHÊ DUYỆT lên YouTube (9 tag giờ VN)"),
            ("schedule-list", "Xem danh sách đầy đủ các video sắp lên sóng theo Giờ VN"),
            ("schedule-setup", "Cấu hình khung ngày/giờ đăng ưu tiên và khoảng cách tối thiểu"),
        ],
    },
    "stats": {
        "layout_key": "stats",
        "channel_name": "📊│thong-ke-kenh",
        "purpose_vi": "Theo dõi thống kê kênh, biểu đồ tăng trưởng, cảnh báo video cắn đề xuất và tiến độ bật kiếm tiền YPP.",
        "allowed_commands": [
            ("sync-yt", "Đồng bộ thông tin kênh, danh sách video, lượt xem từ YouTube"),
            ("ypp-progress", "Kiểm tra tiến độ bật kiếm tiền YPP (500 Sub / 1,000 Sub) & đà tăng trưởng"),
            ("ypp-set-hours", "Cập nhật số giờ xem công khai 365 ngày từ thẻ Earn trong YouTube Studio"),
            ("growth-chart", "Vẽ biểu đồ tăng trưởng Subscribers & Views 7 ngày / 30 ngày bằng Pillow"),
            ("check-spikes", "Kiểm tra ngay các video mới đăng (<=72h) có đang cắn đề xuất YouTube"),
        ],
    },
    "trending": {
        "layout_key": "trending",
        "channel_name": "🔥│ngach-trending",
        "purpose_vi": "Radar săn ngách con Chúa Jesus đang kéo view mạnh (Outlier) & ngách Faceless/AI quốc tế.",
        "allowed_commands": [
            ("trending-niches", "Quét Radar ngách con Chúa Jesus bứt phá view & ngách Faceless/AI đang hot"),
        ],
    },
    "competitor": {
        "layout_key": "competitor",
        "channel_name": "🕵️│soi-doi-thu",
        "purpose_vi": "Radar tự động soi 5 video đối thủ cùng tag & theo dõi RSS Watchlist (tối đa 5 kênh, 0 quota).",
        "allowed_commands": [
            ("competitor-scan", "Tự động dò & bóc tách 5 video đối thủ mới đăng cùng bộ tag kênh (không cần dán link)"),
            ("watchlist-add", "Ghim kênh đối thủ (tối đa 5 kênh) để theo dõi video mới qua RSS (0 quota)"),
            ("watchlist-list", "Xem danh sách các kênh đang ghim trong Watchlist & video mới nhất"),
            ("watchlist-remove", "Gỡ một kênh khỏi danh sách theo dõi Watchlist"),
            ("watchlist-check", "Quét ngay RSS của toàn bộ kênh trong Watchlist (0 YouTube API quota)"),
        ],
    },
    "policy": {
        "layout_key": "policy",
        "channel_name": "📜│chinh-sach-yt",
        "purpose_vi": "Theo dõi tự động tin chính sách kiếm tiền YouTube (YPP) & kiểm duyệt kịch bản chống vàng tiền.",
        "allowed_commands": [
            ("yt-policy-check", "Quét nguồn chính thức YouTube và tóm tắt chính sách kiếm tiền/AI tiếng Việt"),
            ("policy-check", "Kiểm thử Cổng Kiểm Duyệt YPP & Chống Vàng Tiền (🟢/🟡/🔴 + viết lại an toàn)"),
        ],
    },
    "health": {
        "layout_key": "diagnostics",
        "channel_name": "🩺│trang-thai-api",
        "purpose_vi": "Giám sát sức khỏe kết nối API, hạn mức YouTube Quota hằng ngày và cảnh báo Autopilot.",
        "allowed_commands": [
            ("quota-status", "Kiểm tra hạn mức YouTube Data API v3 đã dùng theo kỳ PT (Quota Guard 9,500u)"),
            ("check-apis", "Chẩn đoán trực tiếp toàn bộ kết nối API (SQLite, Gemini, Image AI, TTS, Drive, YT)"),
            ("ping", "Kiểm tra độ trễ Discord Bot, SQLite và cấu hình hệ thống"),
            ("autopilot-progress", "Xem trực tiếp tiến độ 7 giai đoạn & cảnh đang xử lý của Autopilot"),
            ("autopilot-status", "Xem trạng thái cầu dao an toàn, pin điện thoại và lịch sử chạy Autopilot"),
        ],
    },
}

GLOBAL_ALLOWED_COMMANDS: frozenset[str] = frozenset({"lenh", "setup-studio"})


def build_command_to_channel_keys() -> dict[str, list[str]]:
    """Invert `CHANNEL_COMMAND_MAP` into `{command_name: [channel_key, ...]}`."""
    index: dict[str, list[str]] = {}
    for ch_key, spec in CHANNEL_COMMAND_MAP.items():
        for cmd_name, _ in spec["allowed_commands"]:
            norm_cmd = cmd_name.lstrip("/").strip().lower()
            bucket = index.setdefault(norm_cmd, [])
            if ch_key not in bucket:
                bucket.append(ch_key)
    return index


COMMAND_TO_CHANNEL_KEYS: dict[str, list[str]] = build_command_to_channel_keys()


def _resolve_base_text_channel(
    channel: Any,
    guild: Optional[discord.Guild] = None,
) -> Any:
    """If `channel` is a Thread (or thread-like object), return its parent TextChannel."""
    if channel is None:
        return None
    parent_obj = getattr(channel, "parent", None)
    if parent_obj is not None:
        return parent_obj
    parent_id = getattr(channel, "parent_id", None)
    if parent_id and guild is not None:
        resolved = guild.get_channel(int(parent_id))
        if resolved is not None:
            return resolved
    return channel


def identify_studio_channel_key(
    channel: Any,
    *,
    guild: Optional[discord.Guild] = None,
    layout_store: Optional[StudioLayoutStore] = None,
) -> Optional[str]:
    """Identify which `CHANNEL_COMMAND_MAP` key (`control`, `ideas`, `production`, ...) `channel` belongs to."""
    base_ch = _resolve_base_text_channel(channel, guild=guild)
    if base_ch is None:
        return None

    base_id = getattr(base_ch, "id", None)
    guild_id = getattr(guild, "id", None)
    if base_id and layout_store is not None:
        for ch_key, spec in CHANNEL_COMMAND_MAP.items():
            layout_k = str(spec["layout_key"])
            mapped_id = layout_store.get_channel_id(layout_k, guild_id=guild_id)
            if mapped_id and int(mapped_id) == int(base_id):
                return ch_key

    ch_name = str(getattr(base_ch, "name", "") or "").strip()
    if not ch_name:
        return None
    norm_name = strip_variation_selectors(ch_name)
    slug = channel_slug_tail(ch_name)

    for ch_key, spec in CHANNEL_COMMAND_MAP.items():
        spec_name = str(spec["channel_name"])
        if (
            strip_variation_selectors(spec_name) == norm_name
            or channel_slug_tail(spec_name) == slug
        ):
            return ch_key
    return None


def _find_guild_channel_for_key(
    ch_key: str,
    *,
    guild: Optional[discord.Guild],
    layout_store: Optional[StudioLayoutStore],
) -> Optional[Any]:
    """Locate the Guild TextChannel corresponding to `ch_key` in `CHANNEL_COMMAND_MAP`."""
    if guild is None or ch_key not in CHANNEL_COMMAND_MAP:
        return None
    spec = CHANNEL_COMMAND_MAP[ch_key]
    layout_k = str(spec["layout_key"])
    if layout_store is not None:
        mapped_id = layout_store.get_channel_id(layout_k, guild_id=guild.id)
        if mapped_id:
            by_id = guild.get_channel(int(mapped_id))
            if by_id is not None:
                return by_id

    spec_name = str(spec["channel_name"])
    target_norm = strip_variation_selectors(spec_name)
    target_slug = channel_slug_tail(spec_name)
    for tc in getattr(guild, "text_channels", []) or []:
        t_name = str(getattr(tc, "name", "") or "")
        if (
            strip_variation_selectors(t_name) == target_norm
            or channel_slug_tail(t_name) == target_slug
        ):
            return tc
    return None


async def enforce_channel_scope(
    interaction: discord.Interaction,
    command_name: str,
    *,
    bot: Optional["YTAgentBot"] = None,
) -> bool:
    """Verify `command_name` is allowed in `interaction.channel` (or its Thread parent).

    If invoked in the wrong channel, sends a polite ephemeral Vietnamese redirect with
    clickable `<#channel_id>` mentions and returns `False`.
    """
    norm_cmd = command_name.lstrip("/").strip().lower()
    if norm_cmd in GLOBAL_ALLOWED_COMMANDS:
        return True

    allowed_keys = COMMAND_TO_CHANNEL_KEYS.get(norm_cmd)
    if not allowed_keys:
        return True

    resolved_bot = bot or (
        interaction.client if isinstance(getattr(interaction, "client", None), YTAgentBot) else None
    )
    layout_store = resolved_bot.studio_layout if resolved_bot is not None else None
    guild = getattr(interaction, "guild", None)

    current_key = identify_studio_channel_key(
        getattr(interaction, "channel", None),
        guild=guild,
        layout_store=layout_store,
    )
    if current_key in allowed_keys:
        return True

    if guild is None:
        return True

    # Locate existing Studio channels in this guild; if the guild hasn't run /setup-studio yet
    # (0 Studio channels exist at all), do not lock out commands on an uninitialized server.
    any_studio_channel_exists = any(
        _find_guild_channel_for_key(k, guild=guild, layout_store=layout_store) is not None
        for k in CHANNEL_COMMAND_MAP
    )
    if not any_studio_channel_exists:
        return True

    target_mentions: list[str] = []
    for k in allowed_keys:
        tc = _find_guild_channel_for_key(k, guild=guild, layout_store=layout_store)
        if tc is not None and getattr(tc, "id", None):
            mention = f"<#{tc.id}>"
        else:
            mention = f"`#{CHANNEL_COMMAND_MAP[k]['channel_name']}`"
        if mention not in target_mentions:
            target_mentions.append(mention)

    mentions_joined = " hoặc ".join(target_mentions)
    redirect_msg = (
        f"🚫 Lệnh `/{norm_cmd}` chỉ dùng trong kênh {mentions_joined} để tránh loãng kênh.\n"
        "👉 Bấm vào tên kênh ở trên để chuyển sang đúng chỗ, hoặc gõ `/lenh` để xem các lệnh của kênh hiện tại."
    )

    resp = getattr(interaction, "response", None)
    if resp is not None and not resp.is_done():
        await resp.send_message(redirect_msg, ephemeral=True)
    else:
        followup = getattr(interaction, "followup", None)
        if followup is not None:
            await followup.send(redirect_msg, ephemeral=True)
    return False


class MakeVidModal(discord.ui.Modal, title="🎬 Tạo Video Mới (Full HD 1080p)"):
    """1-tap video creation Modal launched from `#🎞️│san-xuat-video` (`ProductionChannelView`)."""

    topic_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="Chủ đề (Topic)",
        placeholder="Ví dụ: Psalm 91 Nighttime Prayer for God's Protection",
        required=True,
        min_length=4,
        max_length=220,
    )
    format_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="Định dạng (SHORTS hoặc LONG_FORM)",
        placeholder="Nhập SHORTS hoặc LONG_FORM",
        default="SHORTS",
        required=True,
        min_length=4,
        max_length=20,
    )
    minutes_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="Thời lượng phút (nếu Long: 7-15)",
        placeholder="Ví dụ: 10 (bỏ trống nếu chọn SHORTS)",
        required=False,
        max_length=6,
    )
    notes_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="Ghi chú thêm (tùy chọn)",
        style=discord.TextStyle.paragraph,
        placeholder="Góc nhìn Kinh Thánh, cảm xúc, bố cục chương mong muốn...",
        required=False,
        max_length=500,
    )

    def __init__(self, bot: Optional["YTAgentBot"] = None) -> None:
        super().__init__()
        self._bot = bot

    async def on_submit(self, interaction: discord.Interaction) -> None:
        bot = self._bot or (
            interaction.client if isinstance(interaction.client, YTAgentBot) else None
        )
        if bot is None:
            return

        raw_fmt = (self.format_input.value or "SHORTS").strip().upper()
        fmt: VideoFormat = "LONG_FORM" if "LONG" in raw_fmt else "SHORTS"

        parsed_minutes: Optional[int] = None
        raw_min = (self.minutes_input.value or "").strip()
        if fmt == "LONG_FORM" and raw_min:
            m_num = re.search(r"\d+", raw_min)
            if not m_num:
                await interaction.response.send_message(
                    "❌ Thời lượng phút không hợp lệ (hãy nhập số từ `7` đến `15`, ví dụ `10`).",
                    ephemeral=True,
                )
                return
            val_min = int(m_num.group(0))
            min_cfg = int(bot.settings.long_form_min_minutes)
            max_cfg = int(bot.settings.long_form_max_minutes)
            if val_min < min_cfg or val_min > max_cfg:
                await interaction.response.send_message(
                    f"⚠️ Thời lượng `LONG_FORM` phải nằm trong khoảng **`{min_cfg}`–`{max_cfg}` phút** (bạn nhập `{val_min}`).",
                    ephemeral=True,
                )
                return
            parsed_minutes = val_min

        clean_notes = (self.notes_input.value or "").strip() or None
        await bot.start_make_vid_interaction(
            interaction=interaction,
            topic=self.topic_input.value.strip(),
            video_format=fmt,
            notes=clean_notes,
            target_minutes=parsed_minutes,
        )


class SetWatchHoursModal(
    discord.ui.Modal, title="⏱️ Cập Nhật Giờ Xem YouTube Studio"
):
    """1-field Modal in `#📊│thong-ke-kenh` (`StatsChannelView`) invoking `/ypp-set-hours` logic."""

    hours_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="Giờ xem công khai 365 ngày (YT Studio)",
        placeholder="Nhập số giờ trên thẻ Kiếm tiền / Earn (ví dụ: 145.5)",
        required=True,
        min_length=1,
        max_length=16,
    )

    def __init__(self, bot: Optional["YTAgentBot"] = None) -> None:
        super().__init__()
        self._bot = bot

    async def on_submit(self, interaction: discord.Interaction) -> None:
        bot = self._bot or (
            interaction.client if isinstance(interaction.client, YTAgentBot) else None
        )
        if bot is None:
            return

        raw_h = (self.hours_input.value or "").strip().replace(",", ".")
        raw_h = re.sub(r"[^0-9.]", "", raw_h)
        try:
            hours_val = float(raw_h)
        except ValueError:
            await interaction.response.send_message(
                "❌ Số giờ xem không hợp lệ. Hãy nhập số dương, ví dụ: `145.5`.",
                ephemeral=True,
            )
            return

        if hours_val < 0.0 or hours_val > 5_000_000.0:
            await interaction.response.send_message(
                "❌ Số giờ xem phải nằm trong khoảng hợp lệ (`>= 0`).",
                ephemeral=True,
            )
            return

        await interaction.response.defer(ephemeral=False)
        saved_h, _ = await bot.db.set_manual_watch_hours(hours_val)
        try:
            embed, view = await bot.build_live_ypp_embed_and_view(
                notes=f"modal_set_hours={saved_h:.2f}"
            )
            await interaction.followup.send(
                content=f"✅ **Đã cập nhật giờ xem công khai 365 ngày: `{saved_h:,.2f} giờ`** — bảng tiến độ YPP mới nhất:",
                embed=embed,
                view=view,
            )
        except Exception as exc:
            logger.exception("SetWatchHoursModal refresh failed")
            await interaction.followup.send(
                f"✅ Đã lưu giờ xem công khai 365 ngày = **`{saved_h:,.2f}h`** vào SQLite (`{exc}`)."
            )


class SeriesCreateModal(
    discord.ui.Modal, title="📚 Tạo Chuỗi Video Nhiều Tập (2–14 Tập)"
):
    """1-tap Multi-Episode Series creation Modal launched from `#💡│y-tuong-moi` (`IdeasChannelView`)."""

    theme_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="Chủ đề chuỗi (Tiếng Anh hoặc Tiếng Việt)",
        placeholder="Ví dụ: 7 Days of Psalms for Unshakable Peace in Christ",
        required=True,
        min_length=4,
        max_length=200,
    )
    episodes_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="Số tập (2–14, mặc định 7)",
        placeholder="Nhập số tập từ 2 đến 14 (ví dụ: 7)",
        default="7",
        required=True,
        min_length=1,
        max_length=4,
    )
    format_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="Định dạng (LONG_FORM hoặc SHORTS)",
        placeholder="LONG_FORM hoặc SHORTS",
        default="LONG_FORM",
        required=True,
        min_length=4,
        max_length=16,
    )
    autopilot_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="Tự động chạy cùng Autopilot? (CO / KHONG)",
        placeholder="Nhập CO để Autopilot tự dựng từng tập đúng lịch",
        default="CO",
        required=True,
        min_length=1,
        max_length=10,
    )

    def __init__(self, bot: Optional["YTAgentBot"] = None) -> None:
        super().__init__()
        self._bot = bot

    async def on_submit(self, interaction: discord.Interaction) -> None:
        bot = self._bot or (
            interaction.client if isinstance(interaction.client, YTAgentBot) else None
        )
        if bot is None:
            return

        m_ep = re.search(r"\d+", (self.episodes_input.value or "7").strip())
        ep_cnt = int(m_ep.group(0)) if m_ep else 7
        if ep_cnt < 2 or ep_cnt > 14:
            await interaction.response.send_message(
                "⚠️ Số tập của chuỗi phải nằm trong khoảng **`2` đến `14` tập**.",
                ephemeral=True,
            )
            return

        raw_fmt = (self.format_input.value or "LONG_FORM").strip().upper()
        fmt = "SHORTS" if "SHORT" in raw_fmt else "LONG_FORM"
        raw_auto = (self.autopilot_input.value or "CO").strip().lower()
        auto_on = raw_auto not in ("khong", "không", "no", "false", "0", "off", "tat", "tắt")

        await interaction.response.defer(ephemeral=False)
        try:
            series = await bot.series_engine.create_series(
                theme_input=self.theme_input.value.strip(),
                total_episodes=ep_cnt,
                fmt=fmt,
                autopilot_enabled=auto_on,
            )
            await interaction.followup.send(embed=build_series_created_embed(series))
        except Exception as exc:
            logger.exception("SeriesCreateModal failed")
            diag = capture_api_exception(
                exc,
                stage="SERIES CREATE MODAL",
                default_api_name=f"{bot.settings.llm_provider.upper()} LLM",
            )
            await interaction.followup.send(embed=format_api_error_embed(diag.stage, diag))


class _BaseChannelQuickView(discord.ui.View):
    """Shared persistent (`timeout=None`) base View resolving `YTAgentBot` from `interaction.client`."""

    def __init__(self, bot: Optional["YTAgentBot"] = None) -> None:
        super().__init__(timeout=None)
        self.bot = bot

    def _resolve_bot(self, interaction: discord.Interaction) -> Optional["YTAgentBot"]:
        if self.bot is not None:
            return self.bot
        if isinstance(interaction.client, YTAgentBot):
            return interaction.client
        return None


class IdeasChannelView(_BaseChannelQuickView):
    """Pinned quick-action panel in `#💡│y-tuong-moi`."""

    async def _run_ideas(
        self, interaction: discord.Interaction, mode: IdeaFormatMode
    ) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        ch = await bot._resolve_active_channel()
        if ch is None:
            await interaction.followup.send(
                "❌ Chưa có kênh YouTube nào được liên kết. Hãy chạy `/channel-add` tại `#📌│bang-dieu-khien` trước."
            )
            return
        try:
            embed, view = await generate_ideas_embed_and_view(
                interaction,
                int(ch["id"]),
                excluded_ideas=[],
                count=4,
                format_mode=mode,
                is_regenerate=False,
            )
            await interaction.followup.send(embed=embed, view=view)
        except Exception as exc:
            logger.exception("IdeasChannelView error (%s)", mode)
            diag = capture_api_exception(
                exc,
                stage=f"IDEAS PANEL ({mode})",
                default_api_name=f"{bot.settings.llm_provider.upper()} LLM",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                view=DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    settings=bot.settings,
                    db=bot.db,
                ),
            )

    @discord.ui.button(
        label="💡 Gợi ý Hỗn hợp",
        style=discord.ButtonStyle.primary,
        custom_id="chpanel:ideas:mixed",
        row=0,
    )
    async def on_ideas_mixed(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await self._run_ideas(interaction, "MIXED")

    @discord.ui.button(
        label="📱 Gợi ý Shorts",
        style=discord.ButtonStyle.primary,
        custom_id="chpanel:ideas:shorts",
        row=0,
    )
    async def on_ideas_shorts(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await self._run_ideas(interaction, "SHORTS")

    @discord.ui.button(
        label="🎬 Gợi ý Long-form",
        style=discord.ButtonStyle.primary,
        custom_id="chpanel:ideas:long",
        row=0,
    )
    async def on_ideas_long(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await self._run_ideas(interaction, "LONG_FORM")

    @discord.ui.button(
        label="📚 Chuỗi nhiều tập",
        style=discord.ButtonStyle.secondary,
        custom_id="chpanel:ideas:series_create",
        row=1,
    )
    async def on_ideas_series_create(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        bot = self._resolve_bot(interaction)
        await interaction.response.send_modal(SeriesCreateModal(bot))

    @discord.ui.button(
        label="🎬 Tạo Tập tiếp theo",
        style=discord.ButtonStyle.success,
        custom_id="chpanel:ideas:series_next",
        row=1,
    )
    async def on_ideas_series_next(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        await bot.launch_next_series_episode(interaction, series_id=None)


class ProductionChannelView(_BaseChannelQuickView):
    """Pinned quick-action panel in `#🎞️│san-xuat-video`."""

    @discord.ui.button(
        label="🎬 Tạo video mới",
        style=discord.ButtonStyle.success,
        custom_id="chpanel:production:make_vid",
        row=0,
    )
    async def on_open_make_vid_modal(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        bot = self._resolve_bot(interaction)
        await interaction.response.send_modal(MakeVidModal(bot))


class ScheduleChannelView(_BaseChannelQuickView):
    """Pinned quick-action panel in `#🗓️│lich-cong-chieu`."""

    @discord.ui.button(
        label="📅 Xem lịch đã hẹn",
        style=discord.ButtonStyle.success,
        custom_id="chpanel:schedule:list",
        row=0,
    )
    async def on_view_schedule_list(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        embeds = await bot.build_schedule_list_embeds()
        await interaction.followup.send(embeds=embeds[:2], ephemeral=True)

    @discord.ui.button(
        label="🤖 Xem lịch đệm Auto",
        style=discord.ButtonStyle.primary,
        custom_id="chpanel:schedule:auto_buffer",
        row=0,
    )
    async def on_view_auto_buffer(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        embed = await bot.build_autopilot_status_embed(
            heading_override="🤖 Vùng Đệm Lịch Đăng Autopilot (24–48h)"
        )
        await interaction.followup.send(
            embed=embed,
            view=build_autopilot_progress_view(),
            ephemeral=True,
        )


class StatsChannelView(_BaseChannelQuickView):
    """Pinned quick-action panel in `#📊│thong-ke-kenh`."""

    @discord.ui.button(
        label="💰 Tiến độ YPP",
        style=discord.ButtonStyle.success,
        custom_id="chpanel:stats:ypp_progress",
        row=0,
    )
    async def on_stats_ypp(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        try:
            embed, view = await bot.build_live_ypp_embed_and_view(
                notes="stats_channel_panel"
            )
            await interaction.followup.send(embed=embed, view=view)
        except Exception as exc:
            logger.exception("StatsChannelView YPP error")
            diag = capture_api_exception(
                exc,
                stage="STATS PANEL YPP PROGRESS",
                default_api_name="YouTube Data API v3",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag)
            )

    @discord.ui.button(
        label="📈 Biểu đồ 7 ngày",
        style=discord.ButtonStyle.primary,
        custom_id="chpanel:stats:chart_7d",
        row=0,
    )
    async def on_stats_chart_7d(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        try:
            chart_path, embed, view = await bot.build_growth_chart_response(days=7)
            await interaction.followup.send(
                embed=embed,
                file=discord.File(str(chart_path), filename=chart_path.name),
                view=view,
            )
        except Exception as exc:
            logger.exception("StatsChannelView 7d chart error")
            diag = capture_api_exception(
                exc,
                stage="STATS PANEL GROWTH CHART",
                default_api_name="GrowthChartRenderer",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag)
            )

    @discord.ui.button(
        label="🔥 Kiểm tra Cắn Đề Xuất",
        style=discord.ButtonStyle.danger,
        custom_id="chpanel:stats:check_spikes",
        row=0,
    )
    async def on_stats_check_spikes(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        await bot.handle_interactive_check_spikes(interaction)

    @discord.ui.button(
        label="🔄 Đồng bộ YT",
        style=discord.ButtonStyle.secondary,
        custom_id="chpanel:stats:sync_yt",
        row=0,
    )
    async def on_stats_sync_yt(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        ch = await bot._resolve_active_channel()
        if ch is None:
            await interaction.followup.send(
                "❌ Chưa có kênh YouTube nào được liên kết. Hãy chạy `/channel-add` trước."
            )
            return
        try:
            yt = YouTubeClient(
                channel_id=int(ch["id"]), settings=bot.settings, db=bot.db
            )
            sync_res = await yt.full_channel_sync(max_results=30)
            embed = bot.build_sync_report_embed(sync_res, is_periodic=False)
            await interaction.followup.send(embed=embed)
        except Exception as exc:
            logger.exception("StatsChannelView /sync-yt error")
            diag = capture_api_exception(
                exc,
                stage="STATS PANEL SYNC YOUTUBE",
                default_api_name="YouTube Data API v3",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag)
            )

    @discord.ui.button(
        label="⏱️ Nhập giờ xem",
        style=discord.ButtonStyle.secondary,
        custom_id="chpanel:stats:set_hours",
        row=0,
    )
    async def on_stats_set_hours(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        bot = self._resolve_bot(interaction)
        await interaction.response.send_modal(SetWatchHoursModal(bot))


class CompetitorChannelView(_BaseChannelQuickView):
    """Pinned quick-action panel in `#🕵️│soi-doi-thu` (Row 0: 4 buttons <= 5)."""

    @discord.ui.button(
        label="🕵️ Quét 5 vid cùng tag",
        style=discord.ButtonStyle.primary,
        custom_id="chpanel:competitor:scan",
        row=0,
    )
    async def on_competitor_scan_now(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        await bot.handle_interactive_competitor_scan(interaction)

    @discord.ui.button(
        label="📋 5 vid vừa soi",
        style=discord.ButtonStyle.secondary,
        custom_id="chpanel:competitor:cached",
        row=0,
    )
    async def on_competitor_view_cached(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        cached = await bot.competitor_spy.get_cached_scan()
        embeds = build_competitor_report_embeds(
            cached["rows"],
            quota_spent=0,
            search_query=cached["search_query"],
            is_cached_view=True,
            scanned_at_iso=cached["scanned_at"],
            tz_name=bot.settings.timezone,
        )
        view = build_competitor_report_view(cached["rows"])
        await interaction.followup.send(
            embeds=embeds[:2],
            view=view,
            ephemeral=True,
        )

    @discord.ui.button(
        label="👁️ Danh sách Watchlist",
        style=discord.ButtonStyle.secondary,
        custom_id="chpanel:competitor:wlist_list",
        row=0,
    )
    async def on_watchlist_list_btn(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        rows = await bot.watchlist.list_channels_with_latest()
        embed = build_watchlist_list_embed(
            rows,
            max_channels=int(bot.settings.watchlist_max_channels),
            poll_hours=int(bot.settings.watchlist_poll_interval_hours),
            tz_name=bot.settings.timezone,
        )
        await interaction.followup.send(embed=embed, ephemeral=True)

    @discord.ui.button(
        label="🔄 Quét RSS Watchlist",
        style=discord.ButtonStyle.success,
        custom_id="chpanel:competitor:wlist_check",
        row=0,
    )
    async def on_watchlist_check_btn(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        await bot.handle_interactive_watchlist_check(interaction)


class TrendingChannelView(_BaseChannelQuickView):
    """Pinned quick-action panel in `#🔥│ngach-trending`."""

    async def _run_trend_scope(
        self, interaction: discord.Interaction, scope: TrendScope
    ) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        try:
            embeds, view, _ = await bot.execute_trending_scan_and_post(
                scope=scope,
                guild_id=interaction.guild_id,
                exclude_channel_id=interaction.channel_id,
            )
            await interaction.followup.send(embeds=embeds[:2], view=view)
        except Exception as exc:
            logger.exception("TrendingChannelView scan error (%s)", scope)
            diag = capture_api_exception(
                exc,
                stage=f"TRENDING PANEL ({scope})",
                default_api_name="YouTube Trend Watcher",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag)
            )

    @discord.ui.button(
        label="✝️ Quét Ngách Chúa",
        style=discord.ButtonStyle.primary,
        custom_id="chpanel:trending:in_niche",
        row=0,
    )
    async def on_trend_in_niche(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await self._run_trend_scope(interaction, "IN_NICHE")

    @discord.ui.button(
        label="🌍 Quét Ngách Global",
        style=discord.ButtonStyle.secondary,
        custom_id="chpanel:trending:global",
        row=0,
    )
    async def on_trend_global(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await self._run_trend_scope(interaction, "GLOBAL")

    @discord.ui.button(
        label="🔄 Quét cả 2",
        style=discord.ButtonStyle.success,
        custom_id="chpanel:trending:both",
        row=0,
    )
    async def on_trend_both(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await self._run_trend_scope(interaction, "BOTH")


class PolicyChannelView(_BaseChannelQuickView):
    """Pinned quick-action panel in `#📜│chinh-sach-yt`."""

    @discord.ui.button(
        label="📜 Kiểm tra tin chính sách mới",
        style=discord.ButtonStyle.primary,
        custom_id="chpanel:policy:check",
        row=0,
    )
    async def on_policy_check(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=False)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        summary_embed = await bot.run_policy_check_and_build_summary(
            guild_id=interaction.guild_id
        )
        await interaction.followup.send(embed=summary_embed)


class HealthChannelView(_BaseChannelQuickView):
    """Pinned quick-action panel in `#🩺│trang-thai-api`."""

    @discord.ui.button(
        label="📊 Quota hôm nay",
        style=discord.ButtonStyle.secondary,
        custom_id="chpanel:health:quota",
        row=0,
    )
    async def on_health_quota(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        embed = await bot.build_quota_status_embed()
        await interaction.followup.send(embed=embed, ephemeral=True)

    @discord.ui.button(
        label="📡 Tiến độ Auto",
        style=discord.ButtonStyle.primary,
        custom_id="chpanel:health:auto_progress",
        row=0,
    )
    async def on_health_auto_progress(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        snap = await bot.get_live_autopilot_progress_snapshot()
        embed = build_autopilot_progress_embed(snap, tz_name=bot.settings.timezone)
        await interaction.followup.send(
            embed=embed,
            view=build_autopilot_progress_view(),
            ephemeral=True,
        )

    @discord.ui.button(
        label="🤖 Trạng thái Autopilot",
        style=discord.ButtonStyle.secondary,
        custom_id="chpanel:health:auto_status",
        row=0,
    )
    async def on_health_auto_status(
        self, interaction: discord.Interaction, _button: discord.ui.Button[Any]
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        bot = self._resolve_bot(interaction)
        if bot is None:
            return
        embed = await bot.build_autopilot_status_embed()
        await interaction.followup.send(
            embed=embed,
            view=build_autopilot_progress_view(),
            ephemeral=True,
        )


def build_specialized_channel_view(
    ch_key: str, bot: Optional["YTAgentBot"] = None
) -> Optional[discord.ui.View]:
    """Instantiate the persistent quick-action View for a specialized Studio channel key."""
    mapping: dict[str, type[_BaseChannelQuickView]] = {
        "ideas": IdeasChannelView,
        "production": ProductionChannelView,
        "schedule": ScheduleChannelView,
        "stats": StatsChannelView,
        "trending": TrendingChannelView,
        "competitor": CompetitorChannelView,
        "policy": PolicyChannelView,
        "health": HealthChannelView,
    }
    cls = mapping.get(ch_key)
    return cls(bot) if cls is not None else None


def build_channel_quick_panel_embed(ch_key: str) -> discord.Embed:
    """Build the clean per-channel pinned command & quick-button guide Embed (`ChannelMenu::<ch_key>`)."""
    spec = CHANNEL_COMMAND_MAP[ch_key]
    ch_name = str(spec["channel_name"])
    purpose = str(spec["purpose_vi"])
    cmd_lines = [
        f"• **`/{cmd}`** — {desc}"
        for cmd, desc in spec["allowed_commands"]
    ]
    has_buttons = build_specialized_channel_view(ch_key) is not None
    tip_line = (
        "\n\n⚡ **Thao tác 1 chạm:** Bấm trực tiếp các nút bên dưới để chạy ngay không cần nhớ tên lệnh!"
        if has_buttons
        else "\n\n⚡ **Thao tác 1 chạm:** Bấm trực tiếp các nút giờ nhanh `07h..23h` ngay dưới mỗi thẻ video được duyệt!"
    )

    embed = discord.Embed(
        title=f"📌 Bảng Thao Tác Nhanh — #{ch_name}",
        description=f"{purpose}{tip_line}",
        color=discord.Color(STUDIO_COLOR_GOLD if ch_key in ("ideas", "trending") else STUDIO_COLOR_BLUE),
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name="⌨️ Lệnh Slash Dùng Tại Kênh Này",
        value="\n".join(cmd_lines)[:1020] + "\n• **`/lenh`** — Xem trợ giúp nhanh của kênh",
        inline=False,
    )
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • ChannelMenu::{ch_key}")
    return embed


class YTAgentBot(commands.Bot):
    """Single-process Discord Bot controller for YouTube Video Automation Agent."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
        scheduler: Optional["AgentBackgroundScheduler"] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or get_db()
        self.bg_scheduler = scheduler
        self.pipeline = VideoPipeline(settings=self.settings, db=self.db)
        self.autopilot = AutopilotEngine(
            settings=self.settings,
            db=self.db,
            pipeline=self.pipeline,
        )
        self.autopilot.set_discord_callbacks(
            on_slot_scheduled=self._handle_autopilot_slot_scheduled,
            on_alert=self._handle_autopilot_alert,
            on_state_changed=self.refresh_existing_studio_panels,
            on_series_completed=self._handle_series_completed,
        )
        self.policy_watcher = YouTubePolicyWatcher(
            settings=self.settings, db=self.db
        )
        self.ypp_tracker = YPPProgressTracker(
            settings=self.settings, db=self.db
        )
        self.trend_watcher = TrendWatcher(
            settings=self.settings, db=self.db
        )
        self.competitor_spy = CompetitorSpy(
            settings=self.settings, db=self.db
        )
        self.watchlist = ChannelWatchlistManager(
            settings=self.settings, db=self.db
        )
        self.policy_guard = PrePublishPolicyGuard(
            settings=self.settings, db=self.db
        )
        self.series_engine = SeriesEngine(
            settings=self.settings, db=self.db
        )
        self._ops_scheduler = AsyncIOScheduler(timezone=self.settings.resolved_tz)
        self._ops_scheduler_started = False
        self.studio_layout = StudioLayoutStore()
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._recent_suggested_titles: dict[int, list[str]] = {}

        if self.bg_scheduler is not None:
            self.bg_scheduler.set_studio_callbacks(
                on_publication_verified=self._handle_scheduled_publication_verified,
                on_channel_synced=self._handle_periodic_channel_sync,
            )

        intents = discord.Intents.default()
        super().__init__(
            command_prefix=commands.when_mentioned,
            intents=intents,
            help_command=None,
        )
        self._register_slash_commands()

    async def setup_hook(self) -> None:
        """Initialize SQLite schema, register persistent Views & DynamicItems, start Autopilot, and sync commands."""
        self.settings.ensure_data_dir()
        self.settings.ensure_scratch_dir()
        await self.db.init_db()
        self.add_dynamic_items(
            JobActionDynamicButton,
            QuickScheduleDayDynamicButton,
            QuickScheduleHourDynamicButton,
            AutopilotProgressRefreshDynamicButton,
            YppProgressRefreshDynamicButton,
            TrendCreateIdeasDynamicButton,
            TrendRescanDynamicButton,
            GrowthChartPeriodDynamicButton,
            ViralSpikeActionDynamicButton,
            CompetitorIdeaDynamicButton,
            CompetitorRescanDynamicButton,
            WatchlistCounterIdeaDynamicButton,
        )
        self.add_view(await self.build_studio_control_panel_view())
        for persistent_ch_view in (
            IdeasChannelView(self),
            ProductionChannelView(self),
            ScheduleChannelView(self),
            StatsChannelView(self),
            TrendingChannelView(self),
            CompetitorChannelView(self),
            PolicyChannelView(self),
            HealthChannelView(self),
        ):
            self.add_view(persistent_ch_view)
        await self.autopilot.start()
        self._start_creator_ops_scheduler()

        if self.settings.discord_guild_id:
            guild = discord.Object(id=self.settings.discord_guild_id)
            self.tree.copy_global_to(guild=guild)
            synced = await self.tree.sync(guild=guild)
            logger.info(
                "Synced %d slash command(s) instantaneously to guild_id=%s",
                len(synced),
                self.settings.discord_guild_id,
            )
        else:
            synced = await self.tree.sync()
            logger.info("Synced %d global slash command(s)", len(synced))

    async def close(self) -> None:
        if self._ops_scheduler_started and self._ops_scheduler.running:
            self._ops_scheduler.shutdown(wait=False)
            self._ops_scheduler_started = False
        self.autopilot.shutdown()
        await super().close()

    def _start_creator_ops_scheduler(self) -> None:
        """Register daily YouTube Policy Watcher (08:00 VN) and optional Daily YPP Report (20:00 VN)."""
        if self._ops_scheduler_started:
            return
        self._ops_scheduler.add_job(
            self._scheduled_daily_policy_check,
            trigger=CronTrigger(
                hour=int(self.settings.policy_check_hour_vn),
                minute=0,
                timezone=self.settings.resolved_tz,
            ),
            id="daily_yt_policy_check",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=3600,
        )
        if self.settings.ypp_daily_report_enabled:
            self._ops_scheduler.add_job(
                self._scheduled_daily_ypp_report,
                trigger=CronTrigger(
                    hour=int(self.settings.ypp_auto_report_hour_vn),
                    minute=0,
                    timezone=self.settings.resolved_tz,
                ),
                id="daily_ypp_auto_report",
                replace_existing=True,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=3600,
            )
        trend_days = (self.settings.trend_schedule_days or "mon,thu").strip() or "mon,thu"
        self._ops_scheduler.add_job(
            self._scheduled_twice_weekly_trend_scan,
            trigger=CronTrigger(
                day_of_week=trend_days,
                hour=int(self.settings.trend_schedule_hour_vn),
                minute=0,
                timezone=self.settings.resolved_tz,
            ),
            id="twice_weekly_trend_radar",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=7200,
        )
        self._ops_scheduler.add_job(
            self._scheduled_6h_ypp_snapshot,
            trigger=IntervalTrigger(hours=6, timezone=self.settings.resolved_tz),
            id="six_hour_ypp_snapshot",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=3600,
        )
        self._ops_scheduler.add_job(
            self._scheduled_viral_spike_check,
            trigger=IntervalTrigger(
                hours=max(1, int(self.settings.spike_check_interval_hours)),
                timezone=self.settings.resolved_tz,
            ),
            id="periodic_viral_spike_check",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=3600,
        )
        self._ops_scheduler.add_job(
            self._scheduled_daily_competitor_scan,
            trigger=CronTrigger(
                hour=int(self.settings.competitor_scan_hour_vn),
                minute=int(self.settings.competitor_scan_minute_vn),
                timezone=self.settings.resolved_tz,
            ),
            id="daily_competitor_tag_radar",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=7200,
        )
        self._ops_scheduler.add_job(
            self._scheduled_watchlist_rss_poll,
            trigger=IntervalTrigger(
                hours=max(1, int(self.settings.watchlist_poll_interval_hours)),
                timezone=self.settings.resolved_tz,
            ),
            id="periodic_watchlist_rss_poll",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=3600,
        )
        self._ops_scheduler.start()
        self._ops_scheduler_started = True
        logger.info(
            "Creator-Ops scheduler active (policy=%02d:00 VN, ypp_daily=%s @ %02d:00 VN, trends=%s @ %02d:00 VN, competitor=%02d:%02d VN, watchlist=%dh, spike=%dh, snap=6h)",
            self.settings.policy_check_hour_vn,
            self.settings.ypp_daily_report_enabled,
            self.settings.ypp_auto_report_hour_vn,
            trend_days,
            self.settings.trend_schedule_hour_vn,
            self.settings.competitor_scan_hour_vn,
            self.settings.competitor_scan_minute_vn,
            self.settings.watchlist_poll_interval_hours,
            self.settings.spike_check_interval_hours,
        )

    async def _scheduled_daily_policy_check(self) -> None:
        """Automatic daily YouTube policy/monetization check posting new items to `#📜│chinh-sach-yt`."""
        try:
            await self.run_policy_check_and_build_summary()
        except Exception as exc:
            logger.warning("Scheduled daily YouTube policy check notice: %s", exc)

    async def _scheduled_daily_ypp_report(self) -> None:
        """Automatic daily YPP snapshot check-in posted to `#📊│thong-ke-kenh`."""
        if not self.settings.ypp_daily_report_enabled:
            return
        try:
            embed, view = await self.build_live_ypp_embed_and_view(
                notes="daily_scheduled_report",
                is_daily_auto_report=True,
            )
            await self.post_to_studio_channel("stats", embed=embed, view=view)
        except Exception as exc:
            logger.warning("Scheduled daily YPP report notice: %s", exc)

    async def _scheduled_twice_weekly_trend_scan(self) -> None:
        """Automatic Mon/Thu 09:00 VN `BOTH` Trend Radar scan posted to `#🔥│ngach-trending`."""
        try:
            await self.execute_trending_scan_and_post(scope="BOTH")
        except Exception as exc:
            logger.warning("Scheduled twice-weekly trend scan notice: %s", exc)

    async def _scheduled_6h_ypp_snapshot(self) -> None:
        """Silent 6-hour `ypp_snapshots` capture so 7d/30d Pillow growth charts build smooth daily curves."""
        try:
            await self.ypp_tracker.capture_and_evaluate(notes="auto_6h_chart_snapshot")
        except Exception as exc:
            logger.debug("Scheduled 6h YPP snapshot notice: %s", exc)

    async def _scheduled_viral_spike_check(self) -> None:
        """Periodic 3-hour Viral Spike check posting breakout alerts + buttons to `#📊│thong-ke-kenh`."""
        try:
            report = await check_viral_spikes(
                db=self.db, settings=self.settings, refresh_from_youtube=True
            )
            for spike in report.get("spikes") or []:
                alert_embed = build_viral_spike_alert_embed(spike)
                action_view = build_viral_spike_action_view(str(spike["video_id"]))
                await self.post_to_studio_channel(
                    "stats", embed=alert_embed, view=action_view
                )
        except Exception as exc:
            logger.debug("Scheduled viral spike check notice: %s", exc)

    async def _scheduled_daily_competitor_scan(self) -> None:
        """Daily 10:30 VN automated 5-video tag-matched Competitor Radar scan posted to `#🕵️│soi-doi-thu`."""
        try:
            res = await self.competitor_spy.scan_newest_competitors()
            if res.get("status") == "OK" and res.get("rows"):
                embeds = build_competitor_report_embeds(
                    res["rows"],
                    quota_spent=int(res["quota_spent"]),
                    remaining_quota=int(res["remaining_quota"]),
                    search_query=str(res["search_query"]),
                    scanned_at_iso=str(res["scanned_at"]),
                    tz_name=self.settings.timezone,
                )
                view = build_competitor_report_view(res["rows"])
                await self.post_to_studio_channel(
                    "competitor", embeds=embeds[:2], view=view
                )
        except Exception as exc:
            logger.warning("Scheduled daily competitor scan notice: %s", exc)

    async def _scheduled_watchlist_rss_poll(self) -> None:
        """Periodic 2-hour 0-quota Watchlist RSS poll posting new-upload alerts to `#🕵️│soi-doi-thu`."""
        try:
            alerts = await self.watchlist.poll_watchlist_updates(manual=False)
            for item in alerts:
                embed = build_watchlist_alert_embed(item, tz_name=self.settings.timezone)
                view = build_watchlist_alert_view(str(item["video_id"]))
                await self.post_to_studio_channel(
                    "competitor", embed=embed, view=view
                )
        except Exception as exc:
            logger.warning("Scheduled Watchlist RSS poll notice: %s", exc)

    async def _handle_series_completed(self, embed: discord.Embed) -> None:
        """Post Multi-Episode Series completion summary Embed into `#💡│y-tuong-moi`."""
        await self.post_to_studio_channel("ideas", embed=embed)

    async def handle_interactive_watchlist_check(
        self, interaction: discord.Interaction
    ) -> None:
        """Force-poll all pinned Watchlist RSS feeds immediately (`0` API quota) and report alerts."""
        channels = await self.db.list_watchlist_channels(active_only=True)
        if not channels:
            await interaction.followup.send(
                "📭 Danh sách Watchlist đang trống (`0/5` kênh). Hãy dùng `/watchlist-add kenh:@handle` để ghim kênh đối thủ trước!"
            )
            return

        alerts = await self.watchlist.poll_watchlist_updates(manual=True)
        if not alerts:
            rows = await self.watchlist.list_channels_with_latest()
            list_embed = build_watchlist_list_embed(
                rows,
                max_channels=int(self.settings.watchlist_max_channels),
                poll_hours=int(self.settings.watchlist_poll_interval_hours),
                tz_name=self.settings.timezone,
            )
            await interaction.followup.send(
                content=(
                    f"✅ **Đã quét RSS của `{len(channels)}` kênh Watchlist (`0` YouTube API Quota)** — "
                    "chưa có video mới nào kể từ lần kiểm tra trước:"
                ),
                embed=list_embed,
            )
            return

        comp_ch = await self.resolve_studio_channel(
            "competitor", guild_id=interaction.guild_id
        )
        for item in alerts:
            al_embed = build_watchlist_alert_embed(item, tz_name=self.settings.timezone)
            al_view = build_watchlist_alert_view(str(item["video_id"]))
            await interaction.followup.send(embed=al_embed, view=al_view)
            if comp_ch is not None and comp_ch.id != interaction.channel_id:
                await self.post_to_studio_channel(
                    "competitor",
                    embed=al_embed,
                    view=build_watchlist_alert_view(str(item["video_id"])),
                    guild_id=interaction.guild_id,
                    exclude_channel_id=interaction.channel_id,
                )

    async def launch_next_series_episode(
        self,
        interaction: discord.Interaction,
        *,
        series_id: Optional[str] = None,
    ) -> None:
        """Resolve the next `PLANNED` series episode and launch `start_make_vid_interaction` with full continuity."""
        if not interaction.response.is_done():
            await interaction.response.defer(ephemeral=False)

        ep_ctx = await self.series_engine.get_next_episode_context(
            series_id=series_id,
            fmt=None,
            autopilot_only=False,
        )
        if ep_ctx is None:
            hint = (
                f"của chuỗi `{series_id}`"
                if series_id
                else "trong các chuỗi đang hoạt động (`ACTIVE`)"
            )
            await interaction.followup.send(
                f"📭 Không tìm thấy tập `PLANNED` nào {hint}. "
                "Hãy dùng `/series-status` để kiểm tra hoặc `/series-create` để tạo chuỗi mới!"
            )
            return

        fmt: VideoFormat = (
            "SHORTS" if str(ep_ctx["format"]).upper() == "SHORTS" else "LONG_FORM"
        )
        target_min = (
            int(self.settings.long_form_default_minutes)
            if fmt == "LONG_FORM"
            else None
        )
        await self.start_make_vid_interaction(
            interaction=interaction,
            topic=str(ep_ctx["standardized_title_en"]),
            video_format=fmt,
            notes=str(ep_ctx["prompt_injection_notes"]),
            target_minutes=target_min,
            display_title_vi=str(ep_ctx["standardized_title_vi"]),
            series_context=ep_ctx,
        )

    async def ensure_competitor_channel_in_guild(
        self, guild: discord.Guild
    ) -> Optional[discord.TextChannel]:
        """Idempotently locate or create `#🕵️│soi-doi-thu` under the Studio Mission Control category."""
        desired_name = (
            self.settings.competitor_channel_name.strip() or "🕵️│soi-doi-thu"
        )
        desired_topic = (
            "Tự động soi 5 video đối thủ mới đăng cùng bộ tag ngách Chúa Jesus & gợi ý góc làm tốt hơn (/competitor-scan)"
        )
        target_slug = channel_slug_tail(desired_name)
        norm_target = strip_variation_selectors(desired_name)

        saved_cid = self.studio_layout.get_channel_id("competitor", guild_id=guild.id)
        if saved_cid:
            existing_by_id = guild.get_channel(saved_cid)
            if isinstance(existing_by_id, discord.TextChannel):
                return existing_by_id

        found = next(
            (
                tc
                for tc in guild.text_channels
                if strip_variation_selectors(tc.name) == norm_target
                or channel_slug_tail(tc.name) == target_slug
            ),
            None,
        )
        if found is not None:
            self.studio_layout.upsert_guild_channel(
                guild_id=guild.id,
                guild_name=guild.name,
                key="competitor",
                channel_id=found.id,
            )
            return found

        me = guild.me
        if me is None or not me.guild_permissions.manage_channels:
            return None

        ctrl_cat_norm = strip_variation_selectors("🎛️ ── ĐIỀU KHIỂN ──")
        target_cat = next(
            (
                cat
                for cat in guild.categories
                if strip_variation_selectors(cat.name) == ctrl_cat_norm
                or "điều khiển" in strip_variation_selectors(cat.name)
            ),
            None,
        )
        try:
            created = await guild.create_text_channel(
                name=desired_name,
                category=target_cat,
                topic=desired_topic,
                reason="Auto-provision #🕵️│soi-doi-thu Competitor Tag-Radar channel",
            )
            self.studio_layout.upsert_guild_channel(
                guild_id=guild.id,
                guild_name=guild.name,
                key="competitor",
                channel_id=created.id,
            )
            logger.info(
                "Created Studio competitor channel #%s in guild=%s",
                created.name,
                guild.name,
            )
            return created
        except discord.HTTPException as exc:
            logger.warning("Could not auto-create #%s: %s", desired_name, exc)
            return None

    async def build_growth_chart_response(
        self, days: int = 7
    ) -> tuple[Path, discord.Embed, discord.ui.View]:
        """Render `growth_chart_{days}d.png` via pure Pillow and build `(path, embed, view)`."""
        clean_days = 30 if int(days) >= 15 else 7
        chart_path, meta = await render_growth_chart_with_meta(
            days=clean_days,
            db=self.db,
            settings=self.settings,
        )
        embed = build_growth_chart_embed(
            clean_days, meta, image_filename=chart_path.name
        )
        view = build_growth_chart_view(active_days=clean_days)
        return chart_path, embed, view

    async def handle_interactive_check_spikes(
        self, interaction: discord.Interaction
    ) -> None:
        """Run `check_viral_spikes()`, reply with traction report, and post breakout alerts if any."""
        try:
            report = await check_viral_spikes(
                db=self.db, settings=self.settings, refresh_from_youtube=True
            )
            status_embed = build_check_spikes_status_embed(report)
            await interaction.followup.send(embed=status_embed)
            for spike in report.get("spikes") or []:
                alert_em = build_viral_spike_alert_embed(spike)
                act_view = build_viral_spike_action_view(str(spike["video_id"]))
                await interaction.followup.send(embed=alert_em, view=act_view)
        except Exception as exc:
            logger.exception("check_viral_spikes interactive error")
            diag = capture_api_exception(
                exc,
                stage="VIRAL SPIKE CHECK (/check-spikes)",
                default_api_name="YouTube Data API v3",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                view=DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    settings=self.settings,
                    db=self.db,
                ),
            )

    async def handle_interactive_competitor_scan(
        self, interaction: discord.Interaction
    ) -> None:
        """Run automated 5-video tag-matched competitor scan and post interactive report."""
        try:
            res = await self.competitor_spy.scan_newest_competitors()
            status = str(res.get("status") or "OK")
            if status == "QUOTA_PROTECTED":
                q_embed = discord.Embed(
                    title="🛡️ Tạm Hoãn Soi Đối Thủ Để Bảo Vệ Quota",
                    description=str(res.get("message_vi") or ""),
                    color=discord.Color(STUDIO_COLOR_GOLD),
                    timestamp=datetime.now(timezone.utc),
                )
                q_embed.set_footer(text=STUDIO_FOOTER_TEXT)
                await interaction.followup.send(embed=q_embed)
                return

            if status != "OK" or not res.get("rows"):
                info_embed = discord.Embed(
                    title="🕵️ Kết Quả Quét Đối Thủ Cùng Tag",
                    description=str(
                        res.get("message_vi")
                        or "Chưa có video đối thủ mới nào chưa từng soi trong 72h qua."
                    ),
                    color=discord.Color(STUDIO_COLOR_BLUE),
                    timestamp=datetime.now(timezone.utc),
                )
                info_embed.set_footer(
                    text=f"{STUDIO_FOOTER_TEXT} • Tiêu tốn {res.get('quota_spent', 0)} units"
                )
                await interaction.followup.send(
                    embed=info_embed,
                    view=build_competitor_report_view([]),
                )
                return

            embeds = build_competitor_report_embeds(
                res["rows"],
                quota_spent=int(res["quota_spent"]),
                remaining_quota=int(res["remaining_quota"]),
                search_query=str(res["search_query"]),
                scanned_at_iso=str(res["scanned_at"]),
                tz_name=self.settings.timezone,
            )
            view = build_competitor_report_view(res["rows"])
            comp_ch = await self.resolve_studio_channel(
                "competitor", guild_id=interaction.guild_id
            )
            if comp_ch is not None and comp_ch.id != interaction.channel_id:
                await self.post_to_studio_channel(
                    "competitor",
                    embeds=embeds[:2],
                    view=build_competitor_report_view(res["rows"]),
                    guild_id=interaction.guild_id,
                    exclude_channel_id=interaction.channel_id,
                )
            await interaction.followup.send(embeds=embeds[:2], view=view)
        except Exception as exc:
            logger.exception("Competitor scan failed")
            diag = capture_api_exception(
                exc,
                stage="COMPETITOR TAG-RADAR (/competitor-scan)",
                default_api_name="YouTube Data API v3 / LLM",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                view=DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    settings=self.settings,
                    db=self.db,
                ),
            )

    async def ensure_trending_channel_in_guild(
        self, guild: discord.Guild
    ) -> Optional[discord.TextChannel]:
        """Idempotently locate or create `#🔥│ngach-trending` under the Studio Mission Control category."""
        desired_name = (
            self.settings.trend_channel_name.strip() or "🔥│ngach-trending"
        )
        desired_topic = (
            "Radar ngách Trending & ngách con Chúa Jesus đang kéo view mạnh (/trending-niches)"
        )
        target_slug = channel_slug_tail(desired_name)
        norm_target = strip_variation_selectors(desired_name)

        saved_cid = self.studio_layout.get_channel_id("trending", guild_id=guild.id)
        if saved_cid:
            existing_by_id = guild.get_channel(saved_cid)
            if isinstance(existing_by_id, discord.TextChannel):
                return existing_by_id

        found = next(
            (
                tc
                for tc in guild.text_channels
                if strip_variation_selectors(tc.name) == norm_target
                or channel_slug_tail(tc.name) == target_slug
            ),
            None,
        )
        if found is not None:
            self.studio_layout.upsert_guild_channel(
                guild_id=guild.id,
                guild_name=guild.name,
                key="trending",
                channel_id=found.id,
            )
            return found

        me = guild.me
        if me is None or not me.guild_permissions.manage_channels:
            return None

        ctrl_cat_norm = strip_variation_selectors("🎛️ ── ĐIỀU KHIỂN ──")
        target_cat = next(
            (
                cat
                for cat in guild.categories
                if strip_variation_selectors(cat.name) == ctrl_cat_norm
                or "điều khiển" in strip_variation_selectors(cat.name)
            ),
            None,
        )
        try:
            created = await guild.create_text_channel(
                name=desired_name,
                category=target_cat,
                topic=desired_topic,
                reason="Auto-provision #🔥│ngach-trending YouTube Trend Radar channel",
            )
            self.studio_layout.upsert_guild_channel(
                guild_id=guild.id,
                guild_name=guild.name,
                key="trending",
                channel_id=created.id,
            )
            logger.info(
                "Created Studio trending channel #%s in guild=%s",
                created.name,
                guild.name,
            )
            return created
        except discord.HTTPException as exc:
            logger.warning("Could not auto-create #%s: %s", desired_name, exc)
            return None

    async def execute_trending_scan_and_post(
        self,
        *,
        scope: TrendScope = "BOTH",
        guild_id: Optional[int] = None,
        exclude_channel_id: Optional[int] = None,
    ) -> tuple[list[discord.Embed], discord.ui.View, Optional[discord.TextChannel]]:
        """Run `TrendWatcher.run_scan(scope)`, post report to `#🔥│ngach-trending`, and return `(embeds, view, channel)`."""
        norm_scope = normalize_trend_scope(scope)
        scan_res = await self.trend_watcher.run_scan(scope=norm_scope)
        embeds = build_trending_niches_embeds(
            in_niche_rows=scan_res["in_niche_rows"],
            global_rows=scan_res["global_rows"],
            quota_spent=int(scan_res["quota_spent"]),
            remaining_quota=int(scan_res["remaining_quota"]),
            mode_used=str(scan_res["mode_used"]),
            is_cached_view=False,
            scan_timestamp_iso=str(scan_res["scanned_at"]),
            tz_name=self.settings.timezone,
        )
        view_for_channel = build_trending_action_view(
            in_niche_rows=scan_res["in_niche_rows"],
            scope=norm_scope,
            is_cached_view=False,
        )
        trend_ch = await self.resolve_studio_channel("trending", guild_id=guild_id)
        if trend_ch is not None and trend_ch.id != exclude_channel_id:
            await self.post_to_studio_channel(
                "trending",
                embeds=embeds[:2],
                view=view_for_channel,
                guild_id=guild_id,
                exclude_channel_id=exclude_channel_id,
            )
        view_for_caller = build_trending_action_view(
            in_niche_rows=scan_res["in_niche_rows"],
            scope=norm_scope,
            is_cached_view=False,
        )
        return embeds, view_for_caller, trend_ch

    async def ensure_policy_channel_in_guild(
        self, guild: discord.Guild
    ) -> Optional[discord.TextChannel]:
        """Idempotently locate or create `#📜│chinh-sach-yt` under the Studio publishing category."""
        desired_name = (
            self.settings.policy_channel_name.strip() or "📜│chinh-sach-yt"
        )
        desired_topic = (
            "Tự động theo dõi chính sách kiếm tiền YouTube (YPP), quy định AI/Synthetic Content & đánh giá tác động cho kênh"
        )
        target_slug = channel_slug_tail(desired_name)
        norm_target = strip_variation_selectors(desired_name)

        saved_cid = self.studio_layout.get_channel_id("policy", guild_id=guild.id)
        if saved_cid:
            existing_by_id = guild.get_channel(saved_cid)
            if isinstance(existing_by_id, discord.TextChannel):
                return existing_by_id

        found = next(
            (
                tc
                for tc in guild.text_channels
                if strip_variation_selectors(tc.name) == norm_target
                or channel_slug_tail(tc.name) == target_slug
            ),
            None,
        )
        if found is not None:
            self.studio_layout.upsert_guild_channel(
                guild_id=guild.id,
                guild_name=guild.name,
                key="policy",
                channel_id=found.id,
            )
            return found

        me = guild.me
        if me is None or not me.guild_permissions.manage_channels:
            return None

        # Place inside '📅 ── XUẤT BẢN YOUTUBE ──' category if it exists
        pub_cat_norm = strip_variation_selectors("📅 ── XUẤT BẢN YOUTUBE ──")
        target_cat = next(
            (
                cat
                for cat in guild.categories
                if strip_variation_selectors(cat.name) == pub_cat_norm
                or "xuất bản youtube" in strip_variation_selectors(cat.name)
            ),
            None,
        )
        try:
            created = await guild.create_text_channel(
                name=desired_name,
                category=target_cat,
                topic=desired_topic,
                reason="Auto-provision #📜│chinh-sach-yt YouTube Policy & YPP channel",
            )
            self.studio_layout.upsert_guild_channel(
                guild_id=guild.id,
                guild_name=guild.name,
                key="policy",
                channel_id=created.id,
            )
            logger.info(
                "Created Studio policy channel #%s in guild=%s",
                created.name,
                guild.name,
            )
            return created
        except discord.HTTPException as exc:
            logger.warning("Could not auto-create #%s: %s", desired_name, exc)
            return None

    async def build_live_ypp_embed_and_view(
        self,
        *,
        channel_id: Optional[int] = None,
        notes: str = "",
        is_daily_auto_report: bool = False,
    ) -> tuple[discord.Embed, discord.ui.View]:
        """Collect live YPP stats, save snapshot, and build `(ypp_embed, refresh_view)`."""
        report = await self.ypp_tracker.capture_and_evaluate(
            channel_id=channel_id,
            notes=notes,
        )
        ch_meta = report.get("channel") or {}
        embed = build_ypp_progress_embed(
            report,
            channel_title=str(ch_meta.get("title") or "YouTube Channel"),
            channel_handle=str(ch_meta.get("handle") or ""),
            tz_name=self.settings.timezone,
            is_daily_auto_report=is_daily_auto_report,
        )
        return embed, build_ypp_progress_view()

    async def run_policy_check_and_build_summary(
        self,
        *,
        guild_id: Optional[int] = None,
    ) -> discord.Embed:
        """Poll official YouTube policy sources, post any new updates to `#📜│chinh-sach-yt`, and return status Embed."""
        policy_ch = await self.resolve_studio_channel("policy", guild_id=guild_id)

        async def _deliver_to_policy_ch(embed_card: discord.Embed) -> bool:
            msg = await self.post_to_studio_channel(
                "policy", embed=embed_card, guild_id=guild_id
            )
            return msg is not None

        res = await self.policy_watcher.check_and_publish(
            post_embed_callback=_deliver_to_policy_ch if policy_ch is not None else None
        )
        recent = await self.db.list_recent_policy_updates(
            limit=3, summarized_only=True
        )
        mention = (
            policy_ch.mention
            if policy_ch is not None
            else f"`#{self.settings.policy_channel_name}`"
        )
        return build_policy_check_summary_embed(
            res,
            recent,
            policy_channel_mention=mention,
            tz_name=self.settings.timezone,
        )

    async def build_studio_control_panel_view(self) -> StudioControlPanelView:
        st = await self.db.get_autopilot_state()
        return StudioControlPanelView(
            self,
            autopilot_enabled=bool(st["enabled"]),
            autopilot_paused=bool(st["paused_reason"]),
        )

    async def get_live_autopilot_progress_snapshot(self) -> dict[str, Any]:
        """Read Autopilot live progress snapshot immediately WITHOUT ever blocking on `pipeline_semaphore`."""
        if self.autopilot.tracker.state == "RUNNING":
            return self.autopilot.tracker.snapshot()
        return await self.autopilot.sync_tracker_from_db()

    async def enforce_channel_scope(
        self, interaction: discord.Interaction, command_name: str
    ) -> bool:
        """Instance wrapper delegating to `enforce_channel_scope(..., bot=self)`."""
        return await enforce_channel_scope(interaction, command_name, bot=self)

    async def deploy_or_update_channel_quick_panels(
        self,
        channel_objects: dict[str, discord.TextChannel],
        *,
        create_if_missing: bool = True,
    ) -> int:
        """Idempotently create or update pinned `ChannelMenu::<channel_key>` quick-action panels."""
        updated_count = 0
        target_keys: tuple[str, ...] = (
            "ideas",
            "production",
            "approved",
            "schedule",
            "stats",
            "trending",
            "competitor",
            "policy",
            "health",
        )
        for ch_key in target_keys:
            layout_k = str(CHANNEL_COMMAND_MAP[ch_key]["layout_key"])
            ch_obj = channel_objects.get(layout_k) or channel_objects.get(ch_key)
            if ch_obj is None:
                continue

            marker = f"ChannelMenu::{ch_key}"
            embed = build_channel_quick_panel_embed(ch_key)
            view = build_specialized_channel_view(ch_key, self)

            existing_pin: Optional[discord.Message] = None
            try:
                for p_msg in await ch_obj.pins():
                    if (
                        self.user is not None
                        and p_msg.author.id == self.user.id
                        and any(
                            marker in ((e.footer.text or "") if e.footer else "")
                            for e in p_msg.embeds
                        )
                    ):
                        existing_pin = p_msg
                        break
            except discord.HTTPException as exc:
                logger.debug("Could not inspect pins in #%s: %s", ch_obj.name, exc)

            try:
                if existing_pin is not None:
                    await existing_pin.edit(embed=embed, view=view)
                    if not existing_pin.pinned:
                        try:
                            await existing_pin.pin(reason=f"/setup-studio pin {marker}")
                        except discord.HTTPException:
                            pass
                else:
                    if not create_if_missing:
                        continue
                    sent = await ch_obj.send(embed=embed, view=view)
                    try:
                        await sent.pin(reason=f"/setup-studio pin {marker}")
                    except discord.HTTPException as pin_exc:
                        logger.debug("Pin notice in #%s: %s", ch_obj.name, pin_exc)
                updated_count += 1
            except discord.HTTPException as send_exc:
                logger.warning(
                    "Could not deploy/update quick panel in #%s: %s",
                    ch_obj.name,
                    send_exc,
                )
        return updated_count

    def build_lenh_embed(
        self,
        interaction: discord.Interaction,
        *,
        xem_tat_ca: bool = False,
    ) -> discord.Embed:
        """Build context-aware `/lenh` help Embed (current channel only or full Studio directory)."""
        guild = interaction.guild
        if not xem_tat_ca:
            ch_key = identify_studio_channel_key(
                interaction.channel,
                guild=guild,
                layout_store=self.studio_layout,
            )
            if ch_key and ch_key in CHANNEL_COMMAND_MAP:
                spec = CHANNEL_COMMAND_MAP[ch_key]
                tc = _find_guild_channel_for_key(
                    ch_key, guild=guild, layout_store=self.studio_layout
                )
                ch_ref = f"<#{tc.id}>" if (tc is not None and getattr(tc, "id", None)) else f"`#{spec['channel_name']}`"
                cmd_lines = [
                    f"• **`/{cmd}`** — {desc}"
                    for cmd, desc in spec["allowed_commands"]
                ]
                if not any(cmd == "lenh" for cmd, _ in spec["allowed_commands"]):
                    cmd_lines.append("• **`/lenh`** — Xem hướng dẫn nhanh của kênh hiện tại")

                embed = discord.Embed(
                    title=f"📖 Lệnh Dành Riêng Cho Kênh #{spec['channel_name']}",
                    description=(
                        f"📍 **Kênh hiện tại:** {ch_ref}\n"
                        f"🎯 **Chức năng:** {spec['purpose_vi']}\n\n"
                        + "\n".join(cmd_lines)
                        + "\n\n📌 **Mẹo không cần nhớ lệnh:** Mở **Tin nhắn đã ghim (Pinned Messages)** ở đầu kênh để bấm trực tiếp các nút thao tác 1 chạm!\n"
                        "🗺️ _Muốn xem danh bạ lệnh của toàn bộ các kênh? Gõ `/lenh xem_tat_ca:True`._"
                    ),
                    color=discord.Color(STUDIO_COLOR_GOLD),
                    timestamp=datetime.now(timezone.utc),
                )
                embed.set_footer(text=STUDIO_FOOTER_TEXT)
                return embed

            # Invoked in a general channel (e.g. #chung) -> show concise hint + link to dashboard & directory
            dash_tc = _find_guild_channel_for_key(
                "control", guild=guild, layout_store=self.studio_layout
            )
            dash_ref = (
                f"<#{dash_tc.id}>"
                if (dash_tc is not None and getattr(dash_tc, "id", None))
                else "`#📌│bang-dieu-khien`"
            )
            embed = discord.Embed(
                title="📖 Trợ Giúp Kênh Hiện Tại — Kênh Chung",
                description=(
                    "Kênh này là kênh trò chuyện chung nên chỉ mở 2 lệnh quản trị/trợ giúp toàn cục để tránh loãng tin nhắn:\n"
                    "• **`/lenh [xem_tat_ca:True]`** — Xem bản đồ toàn bộ 9 kênh chuyên biệt & lệnh tương ứng\n"
                    "• **`/setup-studio`** — Thiết lập hoặc cập nhật bảng nút ghim cho toàn bộ Studio\n\n"
                    f"👉 Chuyển ngay tới bảng điều khiển trung tâm tại {dash_ref} hoặc gõ `/lenh xem_tat_ca:True`!"
                ),
                color=discord.Color(STUDIO_COLOR_BLUE),
                timestamp=datetime.now(timezone.utc),
            )
            embed.set_footer(text=STUDIO_FOOTER_TEXT)
            return embed

        # xem_tat_ca=True -> Full Studio Directory with clickable <#channel_id> links
        embed = discord.Embed(
            title="🗺️ Danh Bạ Toàn Bộ Kênh & Lệnh YT_Agent Studio",
            description=(
                "Mỗi kênh trong Studio chỉ phụ trách đúng nhóm lệnh riêng và đều có **Bảng nút bấm ghim sẵn ở đầu kênh** để bạn thao tác 1 chạm trên điện thoại:"
            ),
            color=discord.Color(STUDIO_COLOR_EMERALD),
            timestamp=datetime.now(timezone.utc),
        )
        for ch_key, spec in CHANNEL_COMMAND_MAP.items():
            tc = _find_guild_channel_for_key(
                ch_key, guild=guild, layout_store=self.studio_layout
            )
            ch_link = (
                f"<#{tc.id}>"
                if (tc is not None and getattr(tc, "id", None))
                else f"`#{spec['channel_name']}`"
            )
            cmds_short = " • ".join(f"`/{c}`" for c, _ in spec["allowed_commands"])
            val = f"{ch_link} — _{spec['purpose_vi']}_\n⌨️ Lệnh: {cmds_short}"[:1020]
            embed.add_field(
                name=f"#{spec['channel_name']}",
                value=val,
                inline=False,
            )
        embed.set_footer(
            text=f"{STUDIO_FOOTER_TEXT} • Gõ /setup-studio để ghim/cập nhật bảng nút nhanh cho mọi kênh"
        )
        return embed

    async def on_ready(self) -> None:
        if self.user is not None:
            logger.info("Discord Bot online as %s (id=%s)", self.user, self.user.id)
        self._spawn_background_task(self.refresh_existing_studio_panels())

    async def refresh_existing_studio_panels(self) -> None:
        """Auto-update any existing pinned Control Panel in #📌│bang-dieu-khien on startup."""
        try:
            raw_data = self.studio_layout._read_raw()
            guilds_map = raw_data.get("guilds") or {}
            for g_id_str, layout in guilds_map.items():
                if not str(g_id_str).isdigit():
                    continue
                guild = self.get_guild(int(g_id_str))
                if guild is None:
                    continue

                ch_ids = layout.get("channels") or {}
                channel_objects: dict[str, discord.TextChannel] = {}
                for key, raw_cid in ch_ids.items():
                    if raw_cid and str(raw_cid).isdigit():
                        c_obj = guild.get_channel(int(raw_cid))
                        if isinstance(c_obj, discord.TextChannel):
                            channel_objects[key] = c_obj

                if "policy" not in channel_objects:
                    ensured_policy = await self.ensure_policy_channel_in_guild(guild)
                    if ensured_policy is not None:
                        channel_objects["policy"] = ensured_policy

                if "trending" not in channel_objects:
                    ensured_trending = await self.ensure_trending_channel_in_guild(guild)
                    if ensured_trending is not None:
                        channel_objects["trending"] = ensured_trending

                if "competitor" not in channel_objects:
                    ensured_comp = await self.ensure_competitor_channel_in_guild(guild)
                    if ensured_comp is not None:
                        channel_objects["competitor"] = ensured_comp

                dashboard_ch = channel_objects.get("dashboard")
                if dashboard_ch is None:
                    continue

                panel_msg: Optional[discord.Message] = None
                saved_msg_id = layout.get("dashboard_message_id")
                if saved_msg_id and str(saved_msg_id).isdigit():
                    try:
                        cand = await dashboard_ch.fetch_message(int(saved_msg_id))
                        if self.user and cand.author.id == self.user.id:
                            panel_msg = cand
                    except discord.HTTPException:
                        panel_msg = None

                if panel_msg is None:
                    try:
                        for p_msg in await dashboard_ch.pins():
                            if (
                                self.user
                                and p_msg.author.id == self.user.id
                                and any(
                                    "BẢNG ĐIỀU KHIỂN TRUNG TÂM" in (e.title or "")
                                    for e in p_msg.embeds
                                )
                            ):
                                panel_msg = p_msg
                                break
                    except discord.HTTPException:
                        pass

                if panel_msg is not None:
                    panel_embed = await self.build_control_panel_embed(
                        guild, channel_objects
                    )
                    panel_view = await self.build_studio_control_panel_view()
                    await panel_msg.edit(
                        embed=panel_embed,
                        view=panel_view,
                    )
                    logger.info(
                        "Refreshed pinned Studio Control Panel in #%s (guild=%s)",
                        dashboard_ch.name,
                        guild.name,
                    )
                await self.deploy_or_update_channel_quick_panels(
                    channel_objects,
                    create_if_missing=False,
                )
        except Exception as exc:
            logger.debug("refresh_existing_studio_panels notice: %s", exc)

    def _spawn_background_task(self, coro: Any) -> None:
        task: asyncio.Task[None] = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def get_recent_suggestions(self, channel_id: int) -> list[str]:
        return list(self._recent_suggested_titles.get(channel_id) or [])

    def record_recent_suggestions(
        self, channel_id: int, titles: list[str]
    ) -> None:
        buf = self._recent_suggested_titles.setdefault(channel_id, [])
        for t in titles:
            if t and t not in buf:
                buf.append(t)
        if len(buf) > 28:
            del buf[:-28]

    async def get_next_channel_slots(
        self, channel_id: int, count: int = 3
    ) -> list[datetime]:
        ch = await self.db.get_channel(channel_id)
        policy = (ch or {}).get("schedule_policy") or {}
        raw_slots = await self.db.list_booked_publish_slots(channel_id)
        booked_utc = [dt for dt in (parse_iso_utc(s) for s in raw_slots) if dt is not None]
        return calculate_next_slots(policy, booked_utc, count=count)

    async def _resolve_active_channel(
        self, channel_query: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        channels = await self.db.list_channels(active_only=True)
        if not channels:
            return None
        if not channel_query or channel_query.strip().lower() in ("default", "first", "auto"):
            return channels[0]

        q = channel_query.strip()
        if q.isdigit():
            by_id = await self.db.get_channel(int(q))
            if by_id:
                return by_id
        for ch in channels:
            if (
                q.lower() == str(ch["youtube_channel_id"]).lower()
                or q.lower() in str(ch["name"]).lower()
            ):
                return ch
        return channels[0]

    async def resolve_studio_channel(
        self, key: str, guild_id: Optional[int] = None
    ) -> Optional[discord.TextChannel]:
        """Resolve a mapped Studio TextChannel (`dashboard`, `ideas`, `approved`, `schedule`, `stats`, `policy`, etc.)."""
        ch_id = self.studio_layout.get_channel_id(key, guild_id=guild_id)
        if ch_id:
            ch_obj = self.get_channel(ch_id)
            if ch_obj is None:
                try:
                    ch_obj = await self.fetch_channel(ch_id)
                except Exception:
                    ch_obj = None
            if isinstance(ch_obj, discord.TextChannel):
                return ch_obj

        if key in ("policy", "trending", "competitor"):
            target_guild: Optional[discord.Guild] = None
            if guild_id:
                target_guild = self.get_guild(guild_id)
            if target_guild is None and self.settings.discord_guild_id:
                target_guild = self.get_guild(int(self.settings.discord_guild_id))
            if target_guild is None and self.guilds:
                target_guild = self.guilds[0]
            if target_guild is not None:
                if key == "policy":
                    return await self.ensure_policy_channel_in_guild(target_guild)
                if key == "competitor":
                    return await self.ensure_competitor_channel_in_guild(target_guild)
                return await self.ensure_trending_channel_in_guild(target_guild)
        return None

    async def post_to_studio_channel(
        self,
        key: str,
        *,
        content: Optional[str] = None,
        embed: Optional[discord.Embed] = None,
        embeds: Optional[list[discord.Embed]] = None,
        view: Optional[discord.ui.View] = None,
        file_path: Optional[Union[str, Path]] = None,
        filename: Optional[str] = None,
        guild_id: Optional[int] = None,
        exclude_channel_id: Optional[int] = None,
    ) -> Optional[discord.Message]:
        """Send a status card (with optional attachment) to a mapped Studio channel if configured."""
        target = await self.resolve_studio_channel(key, guild_id=guild_id)
        if target is None:
            return None
        if exclude_channel_id is not None and target.id == exclude_channel_id:
            return None
        try:
            kwargs: dict[str, Any] = {}
            if content:
                kwargs["content"] = content
            if embeds is not None:
                kwargs["embeds"] = embeds[:10]
            elif embed is not None:
                kwargs["embed"] = embed
            if view is not None:
                kwargs["view"] = view
            if file_path is not None and Path(file_path).is_file():
                p_obj = Path(file_path)
                kwargs["file"] = discord.File(
                    str(p_obj), filename=filename or p_obj.name
                )
            return await target.send(**kwargs)
        except Exception as exc:
            logger.debug("Could not post to studio channel '%s': %s", key, exc)
            return None

    def build_sync_report_embed(
        self, sync_res: dict[str, Any], *, is_periodic: bool = False
    ) -> discord.Embed:
        c_info = sync_res["channel"]
        prefix = "📊 Báo cáo Đồng bộ Định kỳ — " if is_periodic else "🔄 Đã đồng bộ kênh — "
        embed = discord.Embed(
            title=f"{prefix}{c_info['title']}",
            color=discord.Color(STUDIO_COLOR_EMERALD),
            timestamp=datetime.now(timezone.utc),
        )
        embed.add_field(
            name="Subscribers / Tổng Video",
            value=f"`{c_info['subscriber_count']:,}` / `{c_info['video_count']:,}`",
            inline=True,
        )
        embed.add_field(
            name="Kho SQLite (youtube_videos)",
            value=f"`{sync_res['videos_synced']}` video (`{sync_res['scheduled_videos']}` hẹn giờ)",
            inline=True,
        )
        recent = sync_res.get("recent_videos") or []
        if recent:
            lines = [
                f"• `{v['youtube_video_id']}` [`{v['privacy_status']}` • `{v['views']:,} views`]\n  _{v['title'][:58]}_"
                for v in recent
            ]
            embed.add_field(
                name="5 Video Gần Nhất",
                value="\n".join(lines)[:1000],
                inline=False,
            )
        embed.set_footer(text=STUDIO_FOOTER_TEXT)
        return embed

    async def build_quota_status_embed(self) -> discord.Embed:
        q = await self.db.get_daily_quota()
        used = int(q["units_used"])
        guard = int(q["guard_limit"])
        remaining = int(q["remaining_guard"])
        pct = min(100.0, (used / guard) * 100.0) if guard else 0.0
        filled = int(round((pct / 100.0) * 16))
        bar = "█" * filled + "░" * (16 - filled)
        est_uploads_left = remaining // 1650

        color = (
            discord.Color(STUDIO_COLOR_EMERALD)
            if pct < 70
            else (
                discord.Color(STUDIO_COLOR_GOLD)
                if pct < 90
                else discord.Color(STUDIO_COLOR_RED)
            )
        )
        reset_unix = int(q.get("next_reset_unix") or 0)
        embed = discord.Embed(
            title=f"🛡️ YouTube API Quota Guard ({q['date']} PT (Los Angeles))",
            description=f"`[{bar}] {pct:.1f}%`",
            color=color,
            timestamp=datetime.now(timezone.utc),
        )
        embed.add_field(
            name="Đã dùng trong kỳ hiện tại",
            value=f"**`{used:,}`** / `{guard:,}` units _(Trần Google: 10,000)_",
            inline=True,
        )
        embed.add_field(
            name="Còn lại an toàn",
            value=f"`{remaining:,} units` (~**{est_uploads_left}** video)",
            inline=True,
        )
        if reset_unix > 0:
            embed.add_field(
                name="🔄 Mốc Reset 10,000u kế tiếp (00:00 America/Los_Angeles)",
                value=f"<t:{reset_unix}:F> (<t:{reset_unix}:R>)",
                inline=False,
            )
        embed.set_footer(
            text=f"{STUDIO_FOOTER_TEXT} • videos.insert=1600 | thumbnail=50 | list=1"
        )
        return embed

    async def build_schedule_list_embeds(self) -> list[discord.Embed]:
        """Build unified chronological schedule Embeds (`🤖 AUTO` + `✋ TAY`) under Discord's 6,000-char limit."""
        all_rows = await self.db.list_publish_schedules(limit=30)
        now_cutoff = datetime.now(timezone.utc) - timedelta(hours=1)
        upcoming: list[dict[str, Any]] = []
        recent_published: list[dict[str, Any]] = []
        for r in all_rows:
            dt_pub = parse_iso_utc(str(r.get("publish_at") or ""))
            st_up = str(r.get("status") or r.get("upload_status") or "").upper()
            if st_up == "PUBLISHED" or (dt_pub is not None and dt_pub < now_cutoff):
                recent_published.append(r)
            else:
                upcoming.append(r)

        display_rows = upcoming if upcoming else recent_published[-8:]
        ch = await self._resolve_active_channel()
        ap_st = await self.db.get_autopilot_state()
        ap_badge = (
            "🛑 TẠM DỪNG"
            if ap_st["paused_reason"]
            else ("🟢 ĐANG BẬT" if ap_st["enabled"] else "⚪ TẮT")
        )
        preset_str = ", ".join(
            f"{h:02d}:00" for h in self.settings.parsed_manual_preset_hours
        )

        header_desc = (
            f"• **Kênh:** **{ch['name'] if ch else 'Chưa liên kết'}** • **Autopilot:** `{ap_badge}`\n"
            f"• **Tag giờ nhanh (VN):** `{preset_str}`\n"
            f"• **Nhịp Autopilot (24–48h):** `2 Shorts/ngày (07:00, 19:00)` + `1 Long-form/2 ngày (21:00)`"
        )

        if not display_rows:
            empty_embed = discord.Embed(
                title="📅 Lịch Xuất Bản YouTube Sắp Tới (0 video)",
                description=f"{header_desc}\n\n📭 **Chưa có video nào trong hàng đợi hẹn giờ.**\nBấm chọn giờ nhanh trên thẻ `APPROVED` hoặc bật `🤖 Autopilot` để tự lấp vùng đệm 24–48h!",
                color=discord.Color(STUDIO_COLOR_BLUE),
                timestamp=datetime.now(timezone.utc),
            )
            empty_embed.set_footer(text=STUDIO_FOOTER_TEXT)
            return [empty_embed]

        embeds: list[discord.Embed] = []
        cur_embed = discord.Embed(
            title=f"📅 Lịch Xuất Bản YouTube Sắp Tới ({len(upcoming)} sắp lên sóng)",
            description=header_desc,
            color=discord.Color(STUDIO_COLOR_EMERALD),
            timestamp=datetime.now(timezone.utc),
        )
        cur_chars = len(cur_embed.title or "") + len(cur_embed.description or "") + 80
        cur_fields = 0

        for idx, s in enumerate(display_rows, start=1):
            pub_iso = str(s.get("scheduled_publish_at") or s["publish_at"])
            try:
                vn_str = format_vn_schedule_time(pub_iso, tz_name=self.settings.timezone)
                _, unix_ts = parse_to_vn_datetime(pub_iso, tz_name=self.settings.timezone)
                field_name = f"#{idx} • {vn_str}"[:256]
                countdown_txt = f"<t:{unix_ts}:R>"
            except ValueError:
                field_name = f"#{idx} • {pub_iso}"[:256]
                countdown_txt = f"`{pub_iso}`"

            src = str(s.get("schedule_source") or "MANUAL").upper()
            src_badge = "🤖 AUTO" if src == "AUTO" else "✋ TAY"
            fmt = str(s.get("format") or "SHORTS").upper()
            fmt_icon = "🎬" if "LONG" in fmt else "📱"
            dur_s = int(s.get("duration_sec") or 0)
            dur_lbl = _format_mmss(float(dur_s)) if dur_s > 0 else "--:--"
            res = str(s.get("resolution") or "1080p")
            qa_sum = str(s.get("qa_summary") or "✅ PASS")

            en_t = str(s.get("title_en") or s.get("title") or s["job_id"]).strip()
            vi_t = str(s.get("title_vi") or "").strip() or None
            bilingual_t = format_bilingual_title(en_t, vi_t, max_len=150)

            overview_vi = str(s.get("overview_vi") or "").strip()
            summary_line = (
                f"\n🇻🇳 _{truncate_clean(overview_vi, 155)}_"
                if overview_vi
                else ""
            )

            vid_id = str(s.get("youtube_video_id") or "").strip()
            studio_url = str(
                s.get("youtube_studio_url")
                or (f"https://studio.youtube.com/video/{vid_id}/edit" if vid_id else "")
            ).strip()
            drive_url = str(s.get("drive_url") or "").strip()
            link_bits: list[str] = [f"Job `{s['job_id']}`"]
            if studio_url:
                link_bits.append(f"[🎛️ YT Studio]({studio_url})")
            if vid_id:
                link_bits.append(f"[▶️ Xem](https://youtu.be/{vid_id})")
            if drive_url:
                link_bits.append(f"[📂 Drive]({drive_url})")

            val = (
                f"⏱️ {countdown_txt} • `{src_badge}` • `{fmt_icon} {fmt} ({dur_lbl} • {res})` • `{qa_sum}`\n"
                f"**{bilingual_t}**"
                f"{summary_line}\n"
                f"🔗 {' • '.join(link_bits)}"
            )[:1020]

            added_chars = len(field_name) + len(val)
            if (cur_fields >= 10 or (cur_chars + added_chars) > 5300) and len(embeds) < 2:
                cur_embed.set_footer(text=STUDIO_FOOTER_TEXT)
                embeds.append(cur_embed)
                cur_embed = discord.Embed(
                    title="📅 Lịch Xuất Bản YouTube Sắp Tới (tiếp theo)",
                    color=discord.Color(STUDIO_COLOR_EMERALD),
                    timestamp=datetime.now(timezone.utc),
                )
                cur_chars = len(cur_embed.title or "") + 80
                cur_fields = 0

            if len(embeds) < 2:
                cur_embed.add_field(name=field_name, value=val, inline=False)
                cur_chars += added_chars
                cur_fields += 1

        cur_embed.set_footer(text=STUDIO_FOOTER_TEXT)
        embeds.append(cur_embed)
        return embeds

    async def build_schedule_list_embed(self) -> discord.Embed:
        embeds = await self.build_schedule_list_embeds()
        return embeds[0]

    async def build_autopilot_status_embed(
        self, *, heading_override: Optional[str] = None
    ) -> discord.Embed:
        """Build detailed `/autopilot-status` overview Embed (buffer slots, battery, quota, recent runs)."""
        info = await self.autopilot.get_status_overview()
        st = info["state_db"]
        snap = info["snapshot"]
        quota = info["quota"]
        bat = info["battery"]
        missing = info["missing_slots"]
        win_slots = info["window_slots"]
        recent_runs = info["recent_runs"]

        if st["paused_reason"]:
            status_txt = "🛑 TẠM DỪNG (Circuit Breaker)"
            color_hex = STUDIO_COLOR_RED
        elif st["enabled"]:
            status_txt = f"🟢 ĐANG BẬT (`{snap['state']}`)"
            color_hex = STUDIO_COLOR_EMERALD
        else:
            status_txt = "⚪ ĐANG TẮT (Mặc định an toàn)"
            color_hex = STUDIO_COLOR_GREY

        embed = discord.Embed(
            title=heading_override or "🤖 Trạng Thái Hệ Thống Autopilot (24–48h Buffer)",
            description=(
                f"• **Trạng thái:** **{status_txt}**\n"
                f"• **Chi tiết hiện tại:** _{snap.get('current_detail', '')}_\n"
                f"• **Nhịp phát sóng (Giờ VN):** `07:00 & 19:00 SHORTS mỗi ngày` + `21:00 LONG_FORM mỗi 2 ngày`"
            ),
            color=discord.Color(color_hex),
            timestamp=datetime.now(timezone.utc),
        )
        bat_txt = (
            f"`{bat['percentage']}%` ({'⚡ Đang sạc' if bat['charging'] else '🔋 Pin'})"
            if bat.get("available")
            else "`An toàn (PRoot/AC)`"
        )
        embed.add_field(
            name="🛡️ An Toàn Thiết Bị & Quota",
            value=(
                f"• **Pin:** {bat_txt} (ngưỡng `{self.settings.autopilot_min_battery_pct}%`)\n"
                f"• **YouTube Quota còn:** `{quota['remaining_guard']:,}` units\n"
                f"• **Lỗi liên tiếp:** `{st['consecutive_failures']}/{self.settings.autopilot_max_consecutive_fails}` • Nghỉ làm mát: `{self.settings.autopilot_cooldown_minutes}m`"
            ),
            inline=False,
        )

        filled_cnt = max(0, len(win_slots) - len(missing))
        missing_set = {m.slot_iso_utc for m in missing}
        slot_lines: list[str] = []
        for sl in win_slots[:8]:
            icon = "⏳ Cần dựng" if sl.slot_iso_utc in missing_set else "✅ Đã có lịch"
            vn_t = format_vn_schedule_time(sl.slot_iso_utc, tz_name=self.settings.timezone)
            slot_lines.append(f"• {icon} — **`{sl.video_format}`** • `{vn_t}`")
        embed.add_field(
            name=f"🗓️ Vùng Đệm 24–48h ({filled_cnt}/{len(win_slots)} slot đã lấp)",
            value="\n".join(slot_lines)[:1020] if slot_lines else "`Chưa có dữ liệu kênh`",
            inline=False,
        )

        if recent_runs:
            run_lines = [
                f"• `#{r['id']}` `{r.get('job_id') or '-'}` [`{r['format']}`] ➔ **`{r['status']}`** "
                f"(`{format_vn_schedule_time(r['slot_iso'], tz_name=self.settings.timezone)[:19]}`)"
                for r in recent_runs[:5]
            ]
            embed.add_field(
                name="📜 Nhật Ký Autopilot Gần Nhất",
                value="\n".join(run_lines)[:1020],
                inline=False,
            )

        embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Gõ /autopilot-progress để xem tiến độ từng cảnh")
        return embed

    async def build_control_panel_embed(
        self,
        guild: discord.Guild,
        channel_map: dict[str, discord.TextChannel],
    ) -> discord.Embed:
        ch = await self._resolve_active_channel()
        quota = await self.db.get_daily_quota()
        ap_st = await self.db.get_autopilot_state()

        if ch:
            handle = f" ({ch['channel_handle']})" if ch.get("channel_handle") else ""
            yt_summary = (
                f"**{ch['name']}**{handle}\n"
                f"`{ch.get('subscriber_count', 0):,} subs` • `{ch.get('video_count', 0):,} videos` • "
                f"Quota: `{quota['units_used']:,}/{quota['guard_limit']:,}`"
            )
        else:
            yt_summary = "_Chưa liên kết kênh — gõ `/channel-add` để kết nối Google OAuth 2.0_"

        prod_mention = (
            channel_map["production"].mention
            if "production" in channel_map
            else "`#🎞️│san-xuat-video`"
        )
        app_mention = (
            channel_map["approved"].mention
            if "approved" in channel_map
            else "`#✅│kho-da-duyet`"
        )
        sched_mention = (
            channel_map["schedule"].mention
            if "schedule" in channel_map
            else "`#🗓️│lich-cong-chieu`"
        )
        policy_mention = (
            channel_map["policy"].mention
            if "policy" in channel_map
            else f"`#{self.settings.policy_channel_name}`"
        )
        trending_mention = (
            channel_map["trending"].mention
            if "trending" in channel_map
            else f"`#{self.settings.trend_channel_name}`"
        )
        ap_status = (
            f"🛑 **TẠM DỪNG** ({ap_st['paused_reason'][:70]})"
            if ap_st["paused_reason"]
            else ("🟢 **ĐANG BẬT** (tự lấp vùng đệm 24–48h)" if ap_st["enabled"] else "⚪ **TẮT** (chế độ duyệt thủ công)")
        )

        embed = discord.Embed(
            title="🎛️ YT_AGENT STUDIO — BẢNG ĐIỀU KHIỂN TRUNG TÂM",
            description=(
                f"Chào mừng đến trung tâm điều hành sản xuất video AI tự động trên **{guild.name}**.\n"
                "Sử dụng 11 nút bấm 1 chạm bên dưới để săn **Ngách Trending**, tạo ý tưởng, xem lịch đăng, bật/tắt **Autopilot**, theo dõi **Tiến độ YPP** và **Chính sách YouTube**."
            ),
            color=discord.Color(STUDIO_COLOR_GOLD),
            timestamp=datetime.now(timezone.utc),
        )
        embed.add_field(name="📺 Kênh YouTube Đang Hoạt Động", value=yt_summary, inline=False)
        embed.add_field(
            name="🎬 Quy Trình Thủ Công & 9 Tag Giờ Nhanh",
            value=(
                f"**1.** Bấm **`🔥 Ngách Trending`** ({trending_mention}) hoặc **`💡 Gợi ý ý tưởng`** / `/make-vid` tại {prod_mention} "
                f"(`SHORTS` 9:16 hoặc `LONG_FORM` 16:9 {self.settings.long_form_min_minutes}–{self.settings.long_form_max_minutes} phút).\n"
                f"**2.** Xem bản nháp Full HD 1080p & bấm **`✓ Phê duyệt & Tải lên Drive`** ➔ lưu vào {app_mention}.\n"
                f"**3.** Chọn nhanh 1 trong 9 mốc giờ VN (`07h`..`23h`) hoặc `/schedule-vid` ➔ theo dõi tại {sched_mention}."
            ),
            inline=False,
        )
        chain_txt = " ➔ ".join(self.settings.parsed_image_provider_order)
        embed.add_field(
            name="🤖 Autopilot, Radar Trending, YPP & Chính Sách",
            value=(
                f"• **Autopilot:** {ap_status} _(bấm `📡 Tiến độ Auto` để xem trực tiếp)_\n"
                f"• **Radar & YPP:** Quét tự động tại {trending_mention} (`Thứ 2 & Thứ 5`) • Chính sách tại {policy_mention} • Bấm **`💰 Tiến độ YPP`**\n"
                f"• **LLM / Visual / HD Stream:** `{self.settings.gemini_model}` • `{chain_txt}` • `http://127.0.0.1:{self.settings.local_preview_port}`"
            ),
            inline=False,
        )
        embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Bảng điều khiển cố định (Persistent View)")
        return embed

    async def _handle_autopilot_slot_scheduled(
        self, payload: dict[str, Any]
    ) -> None:
        """Post rich `[AUTO] Đã Lên Lịch Công Chiếu` card (with thumbnail.jpg) to `#🗓️│lich-cong-chieu`."""
        thumb_raw = str(payload.get("thumbnail_path") or "").strip()
        has_thumb = bool(thumb_raw and Path(thumb_raw).is_file())
        thumb_fname = f"{payload['job_id']}_thumb.jpg" if has_thumb else None

        embed = build_scheduled_confirmation_embed(
            job_id=str(payload["job_id"]),
            youtube_video_id=str(payload["youtube_video_id"]),
            video_format=str(payload.get("format") or "SHORTS"),
            duration_sec=int(payload.get("duration_sec") or 0),
            resolution=str(payload.get("resolution") or "1080p"),
            title_en=str(payload.get("title_en") or payload["job_id"]),
            title_vi=str(payload.get("title_vi") or "") or None,
            overview_vi=str(payload.get("overview_vi") or ""),
            outline_vi=list(payload.get("outline_vi") or []),
            publish_at_iso=str(payload["publish_at_iso"]),
            schedule_source="AUTO",
            qa_summary=str(payload.get("qa_summary") or "✅ 6/6 PASS"),
            drive_url=str(payload.get("drive_url") or ""),
            youtube_studio_url=str(payload.get("youtube_studio_url") or ""),
            watch_url=str(payload.get("watch_url") or ""),
            thumbnail_filename=thumb_fname,
            tz_name=self.settings.timezone,
        )
        await self.post_to_studio_channel(
            "schedule",
            embed=embed,
            file_path=thumb_raw if has_thumb else None,
            filename=thumb_fname,
        )

    async def _handle_autopilot_alert(self, alert_embed: discord.Embed) -> None:
        """Post Autopilot QA block or circuit-breaker alert to `#🩺│trang-thai-api`."""
        await self.post_to_studio_channel("diagnostics", embed=alert_embed)

    async def execute_manual_job_schedule(
        self,
        *,
        interaction: discord.Interaction,
        job: dict[str, Any],
        publish_dt_utc: datetime,
        publish_iso_utc: str,
        custom_title: Optional[str] = None,
        custom_description: Optional[str] = None,
        rolled_note: str = "",
    ) -> bool:
        """Upload an APPROVED manual job to YouTube, write unified SQLite ledger, and post rich cards."""
        clean_job_id = str(job["id"])
        channel_id_int = int(job["channel_id"])
        local_paths = job["local_paths"]
        video_file = local_paths.get("video")
        thumb_file = local_paths.get("thumbnail")
        subs_file = local_paths.get("subtitles")
        if not video_file or not Path(video_file).is_file():
            await interaction.followup.send(
                f"❌ Không tìm thấy tệp video cục bộ tại `{video_file}`."
            )
            return False

        req = job["request"]
        sb = req.get("storyboard") or {}
        qa = req.get("qa_report") or {}
        final_title = (
            custom_title or sb.get("title") or req.get("topic") or clean_job_id
        ).strip()
        final_desc = (
            custom_description or sb.get("description") or final_title
        ).strip()
        tags = sb.get("tags") if isinstance(sb.get("tags"), list) else []
        dur_sec = int(round(float(qa.get("duration_sec") or 0)))
        res_str = (
            f"{qa['width']}x{qa['height']}"
            if (qa.get("width") and qa.get("height"))
            else ("1920x1080" if str(job["format"]).upper() == "LONG_FORM" else "1080x1920")
        )
        sched_title_vi, sched_overview_vi, sched_outline_vi = _extract_vi_review_fields(
            sb, req
        )
        drive_url = str((job.get("gdrive_links") or {}).get("folder_link") or "")
        qa_sum = (
            f"✅ PASS ({qa.get('integrated_lufs', -14.0)} LUFS)"
            if qa.get("passed", True)
            else "⚠️ WARN"
        )

        await self.db.upsert_publish_schedule(
            job_id=clean_job_id,
            channel_id=channel_id_int,
            publish_at=publish_iso_utc,
            upload_status="UPLOADING",
            verify_status="PENDING",
            video_format=str(job["format"]),
            duration_sec=dur_sec,
            resolution=res_str,
            title_en=final_title,
            title_vi=sched_title_vi if not custom_title else "",
            overview_vi=sched_overview_vi,
            outline_vi=sched_outline_vi,
            schedule_source="MANUAL",
            qa_summary=qa_sum,
            drive_url=drive_url,
            status="UPLOADING",
        )

        try:
            yt_client = YouTubeClient(
                channel_id=channel_id_int,
                settings=self.settings,
                db=self.db,
            )
            upload_res = await yt_client.upload_scheduled_video(
                video_path=video_file,
                title=final_title,
                description=final_desc,
                publish_at_iso=publish_iso_utc,
                tags=tags,
                thumbnail_path=thumb_file,
                subtitles_path=subs_file,
                language=str(sb.get("language") or "en"),
                video_format=str(job["format"]),
                duration_sec=dur_sec,
                job_id=clean_job_id,
            )
        except Exception as exc:
            logger.exception("YouTube scheduled upload failed for %s", clean_job_id)
            diag = capture_api_exception(
                exc,
                stage="YOUTUBE SCHEDULE UPLOAD",
                default_api_name="YouTube Data API v3",
            )
            await self.db.upsert_publish_schedule(
                job_id=clean_job_id,
                channel_id=channel_id_int,
                publish_at=publish_iso_utc,
                upload_status="FAILED",
                verify_status="FAILED",
                last_error=str(diag),
                schedule_source="MANUAL",
                status="FAILED",
            )
            await interaction.followup.send(
                embed=format_api_error_embed(diag.stage, diag),
                view=DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    settings=self.settings,
                    db=self.db,
                ),
            )
            return False

        yt_vid_id = str(upload_res["youtube_video_id"])
        studio_url = str(
            upload_res.get("studio_url")
            or f"https://studio.youtube.com/video/{yt_vid_id}/edit"
        )
        watch_url = str(upload_res.get("watch_url") or f"https://youtu.be/{yt_vid_id}")

        await self.db.upsert_publish_schedule(
            job_id=clean_job_id,
            channel_id=channel_id_int,
            publish_at=publish_iso_utc,
            youtube_video_id=yt_vid_id,
            upload_status="SCHEDULED",
            verify_status="VERIFIED",
            last_error=None,
            video_format=str(job["format"]),
            duration_sec=dur_sec,
            resolution=res_str,
            title_en=final_title,
            title_vi=sched_title_vi if not custom_title else "",
            overview_vi=sched_overview_vi,
            outline_vi=sched_outline_vi,
            schedule_source="MANUAL",
            qa_summary=qa_sum,
            drive_url=drive_url,
            youtube_studio_url=studio_url,
            status="SCHEDULED",
        )
        await self.db.update_video_job(
            clean_job_id,
            state="SCHEDULED",
            audit_event=f"Scheduled manually on YouTube ({yt_vid_id}) for {publish_iso_utc}",
        )

        try:
            series_done = await self.series_engine.mark_episode_uploaded(
                job_id=clean_job_id,
                youtube_video_id=yt_vid_id,
                new_status="SCHEDULED",
            )
            if series_done and series_done.get("series_completed") and series_done.get("series"):
                await self.post_to_studio_channel(
                    "ideas",
                    embed=build_series_completed_embed(series_done["series"]),
                    guild_id=interaction.guild_id,
                )
        except Exception as ser_exc:
            logger.debug("Manual schedule series hook skipped: %s", ser_exc)

        cc_note = ""
        srt_drive_link = (
            ((job.get("gdrive_links") or {}).get("files") or {})
            .get("subtitles", {})
            .get("link")
        )
        if upload_res.get("captions_status") == "uploaded":
            cc_note = "📝 Phụ đề YouTube CC (`.srt`): `uploaded` ✅"
        elif str(job["format"]).upper() == "LONG_FORM" or srt_drive_link:
            if srt_drive_link:
                cc_note = f"📝 Phụ đề CC: [subtitles.srt trên Google Drive]({srt_drive_link})"
            elif subs_file:
                cc_note = "📝 Phụ đề CC: Đã xuất `subtitles.srt` trên Google Drive"

        has_thumb = bool(thumb_file and Path(thumb_file).is_file())
        thumb_fname = f"{clean_job_id}_thumb.jpg" if has_thumb else None

        def _make_card(with_thumb: bool) -> discord.Embed:
            return build_scheduled_confirmation_embed(
                job_id=clean_job_id,
                youtube_video_id=yt_vid_id,
                video_format=str(job["format"]),
                duration_sec=dur_sec,
                resolution=res_str,
                title_en=final_title,
                title_vi=(sched_title_vi if not custom_title else "") or None,
                overview_vi=sched_overview_vi,
                outline_vi=sched_outline_vi,
                publish_at_iso=publish_iso_utc,
                schedule_source="MANUAL",
                qa_summary=qa_sum,
                drive_url=drive_url,
                youtube_studio_url=studio_url,
                watch_url=watch_url,
                cc_note=cc_note,
                rolled_note=rolled_note,
                thumbnail_filename=thumb_fname if with_thumb else None,
                tz_name=self.settings.timezone,
            )

        if has_thumb and thumb_fname:
            await interaction.followup.send(
                embed=_make_card(True),
                file=discord.File(str(thumb_file), filename=thumb_fname),
            )
        else:
            await interaction.followup.send(embed=_make_card(False))

        thread_id = job.get("discord_thread_id")
        if thread_id and str(interaction.channel_id) != str(thread_id):
            try:
                ch_obj = self.get_channel(int(thread_id)) or await self.fetch_channel(
                    int(thread_id)
                )
                if isinstance(ch_obj, (discord.Thread, discord.TextChannel)):
                    await ch_obj.send(embed=_make_card(False))
            except Exception as exc:
                logger.debug("Could not cross-post schedule notice to thread: %s", exc)

        await self.post_to_studio_channel(
            "schedule",
            embed=_make_card(has_thumb),
            file_path=thumb_file if has_thumb else None,
            filename=thumb_fname,
            guild_id=interaction.guild_id,
            exclude_channel_id=interaction.channel_id,
        )
        return True

    async def _handle_scheduled_publication_verified(
        self, payload: dict[str, Any]
    ) -> None:
        vid_id = payload["youtube_video_id"]
        job_id = payload["job_id"]
        job = await self.db.get_video_job(job_id)
        req_pub = (job or {}).get("request") or {}
        sb_pub = req_pub.get("storyboard") or {}
        en_pub_title = str(sb_pub.get("title") or job_id).strip()
        pub_title_vi, _, _ = _extract_vi_review_fields(sb_pub, req_pub)
        bilingual_pub = format_bilingual_title(
            en_pub_title, pub_title_vi, max_len=200
        )
        embed = discord.Embed(
            title="🟢 VIDEO ĐÃ LÊN SÓNG PUBLIC TRÊN YOUTUBE",
            description=(
                f"**{bilingual_pub}**\n"
                f"• **YouTube Title (100% EN):** `{en_pub_title}`\n"
                f"• **Job ID:** `{job_id}`\n"
                f"• **Lượt xem hiện tại:** `{payload.get('views', 0):,}`\n"
                f"• **Xem ngay:** https://youtu.be/{vid_id}"
            ),
            color=discord.Color(STUDIO_COLOR_EMERALD),
            timestamp=datetime.now(timezone.utc),
        )
        embed.set_footer(text=STUDIO_FOOTER_TEXT)
        await self.post_to_studio_channel("schedule", embed=embed)

    async def _handle_periodic_channel_sync(
        self, sync_res: dict[str, Any]
    ) -> None:
        embed = self.build_sync_report_embed(sync_res, is_periodic=True)
        await self.post_to_studio_channel("stats", embed=embed)

    async def start_make_vid_interaction(
        self,
        *,
        interaction: discord.Interaction,
        topic: str,
        video_format: VideoFormat,
        notes: Optional[str],
        target_minutes: Optional[int] = None,
        channel_id: Optional[int] = None,
        display_title_vi: Optional[str] = None,
        series_context: Optional[dict[str, Any]] = None,
    ) -> None:
        if not interaction.response.is_done():
            await interaction.response.defer(ephemeral=False)

        min_lf_min = int(self.settings.long_form_min_minutes)
        max_lf_min = int(self.settings.long_form_max_minutes)
        effective_notes = notes

        if video_format == "LONG_FORM" and target_minutes is not None:
            if target_minutes < min_lf_min or target_minutes > max_lf_min:
                await interaction.followup.send(
                    f"⚠️ **`target_minutes` cho `LONG_FORM` phải nằm trong khoảng `{min_lf_min}`–`{max_lf_min}` phút** "
                    f"(nhận được: `{target_minutes}`).",
                    ephemeral=True,
                )
                return
            dur_prefix = f"Target duration: {int(target_minutes)} minutes"
            effective_notes = (
                f"{dur_prefix} | {notes.strip()}" if (notes and notes.strip()) else dur_prefix
            )

        if channel_id is not None:
            ch = await self.db.get_channel(channel_id)
        else:
            ch = await self._resolve_active_channel()

        if ch is None:
            await interaction.followup.send(
                "❌ **Chưa có kênh YouTube nào được liên kết!** Hãy chạy `/channel-add` trước.",
                ephemeral=True,
            )
            return

        resolved_channel_id = int(ch["id"])
        job_id = f"vid_{uuid.uuid4().hex[:6]}"
        thread_prefix = f"🎬 [{job_id}] "
        thread_title_part = format_bilingual_title(
            topic.strip(),
            display_title_vi,
            max_len=max(24, 95 - len(thread_prefix)),
        )
        thread_name = f"{thread_prefix}{thread_title_part}"
        bilingual_starter_topic = format_bilingual_title(
            topic.strip(), display_title_vi, max_len=210
        )

        starter_embed = discord.Embed(
            title=f"🎬 Khởi Tạo Dựng Phim — {job_id}",
            description=(
                f"• **Kênh:** **{ch['name']}**\n"
                f"• **Chủ đề:** **{bilingual_starter_topic}**\n"
                + (
                    f"• **Gốc tiếng Anh (Pipeline/YouTube):** `{topic.strip()}`\n"
                    if display_title_vi
                    else ""
                )
                + f"• **Định dạng:** `{video_format}`"
                + (
                    f" (`~{int(target_minutes)} phút`)"
                    if (video_format == "LONG_FORM" and target_minutes is not None)
                    else ""
                )
                + (f"\n• **Ghi chú:** _{effective_notes[:180]}_" if effective_notes else "")
            ),
            color=discord.Color(STUDIO_COLOR_BLUE),
            timestamp=datetime.now(timezone.utc),
        )
        starter_embed.set_footer(text=STUDIO_FOOTER_TEXT)

        # Route new production Threads into #🎞️│san-xuat-video if configured
        prod_channel = await self.resolve_studio_channel(
            "production", guild_id=interaction.guild_id
        )
        routed_to_prod = (
            prod_channel is not None
            and not isinstance(interaction.channel, discord.Thread)
            and getattr(interaction.channel, "id", None) != prod_channel.id
        )

        host_text_channel: Optional[discord.TextChannel] = None
        starter_msg: Optional[discord.Message] = None

        if routed_to_prod and prod_channel is not None:
            host_text_channel = prod_channel
            starter_msg = await prod_channel.send(embed=starter_embed)
        elif isinstance(interaction.channel, discord.TextChannel):
            host_text_channel = interaction.channel
            starter_msg = await interaction.followup.send(embed=starter_embed, wait=True)
        else:
            starter_msg = await interaction.followup.send(embed=starter_embed, wait=True)

        target_thread: discord.abc.Messageable = starter_msg.channel
        thread_id_str: Optional[str] = None

        if host_text_channel is not None and starter_msg is not None:
            try:
                created_thread = await host_text_channel.create_thread(
                    name=thread_name[:98],
                    message=discord.Object(id=starter_msg.id),
                    auto_archive_duration=1440,
                )
                target_thread = created_thread
                thread_id_str = str(created_thread.id)
            except Exception:
                try:
                    created_thread = await host_text_channel.create_thread(
                        name=thread_name[:98],
                        type=discord.ChannelType.public_thread,
                        auto_archive_duration=1440,
                    )
                    target_thread = created_thread
                    thread_id_str = str(created_thread.id)
                except Exception as exc2:
                    logger.warning(
                        "Fallback to host channel (thread creation error: %s)", exc2
                    )
                    thread_id_str = str(host_text_channel.id)
        elif isinstance(interaction.channel, discord.Thread):
            target_thread = interaction.channel
            thread_id_str = str(interaction.channel.id)

        if routed_to_prod and prod_channel is not None:
            jump_ref = f"<#{thread_id_str}>" if thread_id_str else prod_channel.mention
            redirect_embed = discord.Embed(
                title=f"🎬 Đã Mở Xưởng Dựng Phim `{job_id}`",
                description=(
                    f"Tiến trình dựng **`{video_format}`** đang chạy trực tiếp tại {jump_ref}.\n"
                    f"👉 Bấm vào {jump_ref} để theo dõi tiến độ 5 bước và duyệt bản nháp HD!"
                ),
                color=discord.Color(STUDIO_COLOR_BLUE),
                timestamp=datetime.now(timezone.utc),
            )
            redirect_embed.set_footer(text=STUDIO_FOOTER_TEXT)
            await interaction.followup.send(embed=redirect_embed)

        init_req_data: dict[str, Any] = {
            "topic": topic,
            "notes": effective_notes,
            "requested_by": str(interaction.user),
        }
        if video_format == "LONG_FORM" and target_minutes is not None:
            init_req_data["target_minutes"] = int(target_minutes)
        if display_title_vi:
            init_req_data["initial_title_vi"] = display_title_vi
        if series_context:
            init_req_data["series_id"] = series_context.get("series_id")
            init_req_data["episode_number"] = series_context.get("episode_number")

        await self.db.create_video_job(
            job_id=job_id,
            channel_id=resolved_channel_id,
            discord_thread_id=thread_id_str,
            video_format=video_format,
            request_data=init_req_data,
            state="RUNNING",
        )

        self.spawn_job_pipeline(
            thread=target_thread,
            job_id=job_id,
            channel_id=resolved_channel_id,
            topic=topic,
            video_format=video_format,
            notes=effective_notes,
            revision_feedback=None,
            version=1,
            series_context=series_context,
        )

    def spawn_job_pipeline(
        self,
        *,
        thread: discord.abc.Messageable,
        job_id: str,
        channel_id: int,
        topic: str,
        video_format: VideoFormat,
        notes: Optional[str],
        revision_feedback: Optional[str],
        version: int,
        series_context: Optional[dict[str, Any]] = None,
    ) -> None:
        async def _runner() -> None:
            progress_msg = await thread.send(
                f"⏳ **Tiến độ `{job_id}` (v{version}):**\n{format_pipeline_progress(0)}"
            )

            async def _on_stage(progress_text: str) -> None:
                try:
                    await progress_msg.edit(
                        content=f"⏳ **Tiến độ `{job_id}` (v{version}):**\n{progress_text}"
                    )
                except Exception:
                    pass

            try:
                auto_rev = 0
                result = await self.pipeline.run(
                    job_id=job_id,
                    channel_id=channel_id,
                    topic=topic,
                    video_format=video_format,
                    notes=notes,
                    revision_feedback=revision_feedback,
                    version=version,
                    on_progress=_on_stage,
                    series_context=series_context,
                )

                # Optional single automatic QA self-heal for SHORTS duration overrun or broken streams
                qa_checks = result.qa_report.get("checks") or {}
                needs_self_heal = (
                    not result.qa_report.get("passed")
                    and auto_rev == 0
                    and (
                        video_format == "SHORTS"
                        or not qa_checks.get("streams_valid", True)
                        or not qa_checks.get("duration_ok", True)
                    )
                )
                if needs_self_heal:
                    issues_txt = "; ".join(result.qa_report.get("issues") or [])
                    logger.info("Auto QA triggered 1 self-heal pass for %s: %s", job_id, issues_txt)
                    auto_rev = 1
                    await progress_msg.edit(
                        content=f"🔁 **Auto QA phát hiện cần tối ưu ({issues_txt}) — đang tự động chỉnh sửa lần 1...**"
                    )
                    result = await self.pipeline.run(
                        job_id=job_id,
                        channel_id=channel_id,
                        topic=topic,
                        video_format=video_format,
                        notes=notes,
                        revision_feedback=(
                            f"{revision_feedback or ''}\n"
                            f"Fix Auto QA issue: {issues_txt}. Keep narration concise and natural."
                        ).strip(),
                        version=version,
                        on_progress=_on_stage,
                        series_context=series_context,
                    )

                video_size_bytes = (
                    result.video_path.stat().st_size
                    if result.video_path.is_file()
                    else 0
                )
                use_local_range_preview = (
                    video_format == "LONG_FORM"
                    or video_size_bytes > MAX_DIRECT_DISCORD_VIDEO_BYTES
                )
                preview_url = (
                    f"http://127.0.0.1:{self.settings.local_preview_port}/preview/{job_id}.mp4"
                    if use_local_range_preview
                    else None
                )

                existing_job = await self.db.get_video_job(job_id)
                prev_req = dict((existing_job or {}).get("request") or {})
                vis_sum = result.visual_summary or result.stock_summary
                res_title_vi, res_overview_vi, res_outline_vi = _extract_vi_review_fields(
                    result.storyboard, prev_req
                )
                prev_req.update(
                    {
                        "topic": topic,
                        "notes": notes,
                        "storyboard": result.storyboard,
                        "title_vi": res_title_vi,
                        "overview_vi": res_overview_vi,
                        "outline_vi": res_outline_vi,
                        "discord_review_vi": {
                            "title_vi": res_title_vi,
                            "overview_vi": res_overview_vi,
                            "outline_vi": res_outline_vi,
                        },
                        "qa_report": result.qa_report,
                        "scene_diagnostics": result.scene_diagnostics,
                        "visual_summary": vis_sum,
                        "stock_summary": vis_sum,
                        "preview_url": preview_url,
                    }
                )
                total_auto_rev = int((existing_job or {}).get("auto_rev_count") or 0) + auto_rev
                human_rev = int((existing_job or {}).get("human_rev_count") or 0)

                await self.db.update_video_job(
                    job_id,
                    state="AWAITING_APPROVAL",
                    request_data=prev_req,
                    local_paths=result.to_local_paths_dict(),
                    current_version=version,
                    auto_rev_count=total_auto_rev,
                    audit_event=(
                        f"Rendered v{version} ({result.qa_report.get('duration_sec')}s, "
                        f"QA={'PASS' if result.qa_report.get('passed') else 'WARN'}, {vis_sum})"
                    ),
                )

                en_done_title = str(result.storyboard.get("title") or topic).strip()
                bilingual_done_title = format_bilingual_title(
                    en_done_title, res_title_vi, max_len=180
                )
                if isinstance(thread, discord.Thread) and res_title_vi:
                    try:
                        t_prefix = f"🎬 [{job_id}] "
                        new_t_name = f"{t_prefix}{format_bilingual_title(en_done_title, res_title_vi, max_len=max(24, 95 - len(t_prefix)))}"
                        if thread.name != new_t_name:
                            await thread.edit(name=new_t_name)
                    except Exception:
                        pass

                try:
                    await progress_msg.edit(
                        content=(
                            f"✅ **Hoàn tất dựng video `{job_id}` (v{version}):** **{bilingual_done_title}**\n"
                            "📝 ~~Viết kịch bản~~ ➔ 🎙️ ~~Thu giọng AI~~ ➔ 🎨 ~~Sinh ảnh AI / Ken Burns~~ ➔ ⚡ ~~FFmpeg Render~~ ➔ 🔍 **Auto QA hoàn tất**"
                        )
                    )
                except Exception:
                    pass

                # Approval Delivery (NO Google Drive upload yet!)
                if not use_local_range_preview:
                    await thread.send(
                        content=(
                            "🎞️ **BẢN NHÁP VIDEO ĐÃ HOÀN THÀNH — CHỜ BẠN DUYỆT**\n"
                            "*Xem trực tiếp trên điện thoại, chưa tốn dung lượng Drive.*"
                        ),
                        file=discord.File(
                            str(result.video_path),
                            filename=f"{job_id}_v{version}.mp4",
                        ),
                    )
                else:
                    preview_attachments: list[discord.File] = []
                    if (
                        result.contact_sheet_path is not None
                        and result.contact_sheet_path.is_file()
                    ):
                        preview_attachments.append(
                            discord.File(
                                str(result.contact_sheet_path),
                                filename=f"{job_id}_v{version}_contact_sheet.jpg",
                            )
                        )
                    if result.thumbnail_path.is_file():
                        preview_attachments.append(
                            discord.File(
                                str(result.thumbnail_path),
                                filename=f"{job_id}_v{version}_thumbnail.jpg",
                            )
                        )

                    dur_sec = float(result.qa_report.get("duration_sec") or 0.0)
                    size_mb = float(result.qa_report.get("file_size_mb") or 0.0)
                    vid_w = int(result.qa_report.get("width") or 0)
                    vid_h = int(result.qa_report.get("height") or 0)
                    res_tag = f"{vid_w}x{vid_h}" if (vid_w and vid_h) else "1080p"
                    chapters = (
                        result.storyboard.get("chapters")
                        or result.storyboard.get("chapter_timestamps")
                        or []
                    )
                    scenes_cnt = len(result.storyboard.get("scenes") or [])
                    structure_label = (
                        f"{len(chapters)} chương / {scenes_cnt} cảnh"
                        if (isinstance(chapters, list) and chapters)
                        else f"{scenes_cnt} cảnh"
                    )

                    await thread.send(
                        content=(
                            f"🎬 **BẢN NHÁP `{video_format}` FULL HD (`{res_tag}`) ĐÃ HOÀN THÀNH — CHỜ BẠN DUYỆT**\n"
                            f"📺 **Link xem HD trực tiếp:** {preview_url}\n"
                            f"*(\"Bấm mở trực tiếp trên trình duyệt điện thoại — xem nét HD không tốn dung lượng Drive/4G\")*\n"
                            f"📊 **Tổng quan:** `{res_tag}` • `{_format_mmss(dur_sec)}` (`{size_mb:.1f} MB`) • "
                            f"`{structure_label}` • `🎨 {vis_sum}`"
                        ),
                        files=preview_attachments if preview_attachments else None,  # type: ignore[arg-type]
                    )

                embed = _build_approval_embed(
                    job_id=job_id,
                    version=version,
                    video_format=video_format,
                    storyboard=result.storyboard,
                    qa_report=result.qa_report,
                    stock_summary=vis_sum,
                    human_rev_count=human_rev,
                    auto_rev_count=total_auto_rev,
                    state_label="AWAITING_APPROVAL",
                    scene_diagnostics=result.scene_diagnostics,
                    preview_url=preview_url,
                    burn_subs=bool(self.settings.long_form_burn_subs),
                    request_data=prev_req,
                )
                await thread.send(embed=embed, view=build_approval_view(job_id))

            except PolicyGuardBlockedError as pg_exc:
                logger.warning("Policy Guard blocked job %s before render: %s", job_id, pg_exc)
                await self.db.update_video_job(
                    job_id,
                    state="FAILED",
                    audit_event=f"[POLICY_GUARD_BLOCKED] {pg_exc}",
                )
                flag_bullets = "\n".join(
                    f"• {str(f)}" for f in (pg_exc.verdict.get("flags") or [])
                )
                pg_embed = discord.Embed(
                    title="🔴 Đã Chặn Kịch Bản Trước Khi Render (Bảo Vệ YPP)",
                    description=(
                        f"Cổng Kiểm Duyệt YPP đã dừng sớm job `{job_id}` **trước khi chạy TTS & sinh ảnh AI** "
                        "để tránh tốn CPU/4G cho nội dung vi phạm chính sách YouTube.\n\n"
                        f"**Chi tiết cảnh báo:**\n{flag_bullets or str(pg_exc)}"
                    )[:3900],
                    color=discord.Color(STUDIO_COLOR_RED),
                    timestamp=datetime.now(timezone.utc),
                )
                pg_embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Pre-Publish YPP Policy Guard")
                await thread.send(embed=pg_embed)

            except Exception as exc:
                logger.exception("Pipeline failed for job %s", job_id)
                diag = (
                    exc
                    if isinstance(exc, APIDiagnosticError)
                    else capture_api_exception(
                        exc,
                        stage="VIDEO PIPELINE",
                        default_api_name="VideoPipeline",
                    )
                )
                await self.db.update_video_job(
                    job_id,
                    state="FAILED",
                    audit_event=f"[{diag.stage}] {diag}",
                )

                async def _retry_pipeline(retry_inter: discord.Interaction) -> None:
                    await self.db.update_video_job(
                        job_id,
                        state="RUNNING",
                        audit_event=f"Manual retry triggered by {retry_inter.user}",
                    )
                    await retry_inter.followup.send(
                        f"🔄 **Đang thử dựng lại job `{job_id}` (v{version})...**"
                    )
                    self.spawn_job_pipeline(
                        thread=thread,
                        job_id=job_id,
                        channel_id=channel_id,
                        topic=topic,
                        video_format=video_format,
                        notes=notes,
                        revision_feedback=revision_feedback,
                        version=version,
                    )

                err_embed = format_api_error_embed(diag.stage, diag)
                err_view = DiagnosticActionView(
                    traceback_text=diag.traceback_text,
                    retry_callback=_retry_pipeline,
                    settings=self.settings,
                    db=self.db,
                )
                await thread.send(embed=err_embed, view=err_view)

        self._spawn_background_task(_runner())

    # ------------------------------------------------------------------
    # Slash Commands Registration
    # ------------------------------------------------------------------
    def _register_slash_commands(self) -> None:
        @self.tree.command(
            name="ping",
            description="Kiểm tra độ trễ Discord Bot, SQLite và cấu hình hệ thống.",
        )
        async def ping_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "ping"):
                return
            await interaction.response.defer(ephemeral=True)
            latency_ms = round(self.latency * 1000)
            db_health = await self.db.health_check()
            scratch_dir = self.settings.ensure_scratch_dir()

            embed = discord.Embed(
                title="⚡ YT_Agent Studio (Mobile-Lite v1.2)",
                color=(
                    discord.Color(STUDIO_COLOR_EMERALD)
                    if db_health["ok"]
                    else discord.Color(STUDIO_COLOR_RED)
                ),
                timestamp=datetime.now(timezone.utc),
            )
            embed.add_field(
                name="Discord Latency", value=f"`{latency_ms} ms`", inline=True
            )
            embed.add_field(
                name="Runtime",
                value=f"`Python {platform.python_version()} ({platform.machine()})`",
                inline=True,
            )
            chain_txt = " ➔ ".join(self.settings.parsed_image_provider_order)
            embed.add_field(
                name="Providers",
                value=(
                    f"LLM: `{self.settings.llm_provider}` (`{self.settings.gemini_model}`)\n"
                    f"Visual: `{self.settings.visual_mode}` (`{chain_txt}`)\n"
                    f"TTS: `{self.settings.tts_provider}` | Preview: `127.0.0.1:{self.settings.local_preview_port}`"
                ),
                inline=False,
            )
            embed.add_field(
                name="SQLite & Checkpoints",
                value=f"`{db_health['detail']}`",
                inline=False,
            )
            sched_txt = (
                f"`Running ({self.bg_scheduler.job_count} background jobs)`"
                if self.bg_scheduler and self.bg_scheduler.is_running
                else "`Standby`"
            )
            embed.add_field(
                name="Scheduler & Scratch",
                value=f"Scheduler: {sched_txt} | Tmp: `{scratch_dir}`",
                inline=False,
            )
            embed.set_footer(text=STUDIO_FOOTER_TEXT)
            await interaction.followup.send(embed=embed, ephemeral=True)

        @self.tree.command(
            name="check-apis",
            description="Kiểm tra trực tiếp toàn bộ kết nối API (SQLite, Gemini, Pixabay, Edge-TTS, Drive, YouTube).",
        )
        async def check_apis_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "check-apis"):
                return
            await interaction.response.defer(ephemeral=False)
            results = await run_full_api_diagnostics(
                settings=self.settings, db=self.db
            )
            embed = format_diagnostics_report_embed(results)
            await interaction.followup.send(
                embed=embed, view=CheckApisRefreshView(self)
            )

        @self.tree.command(
            name="sync-yt",
            description="Đồng bộ thông tin kênh, danh sách video, lượt xem và trạng thái hẹn giờ từ YouTube.",
        )
        @app_commands.describe(
            channel="ID kênh trong DB (ví dụ: '1'), tên kênh, hoặc bỏ trống để dùng kênh mặc định"
        )
        async def sync_yt_cmd(
            interaction: discord.Interaction,
            channel: Optional[str] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "sync-yt"):
                return
            await interaction.response.defer(ephemeral=False)
            ch = await self._resolve_active_channel(channel)
            if ch is None:
                await interaction.followup.send(
                    "❌ Chưa có kênh YouTube nào được liên kết. Hãy chạy `/channel-add` trước."
                )
                return

            try:
                yt = YouTubeClient(
                    channel_id=int(ch["id"]), settings=self.settings, db=self.db
                )
                sync_res = await yt.full_channel_sync(max_results=30)
            except Exception as exc:
                logger.exception("Failed /sync-yt")
                diag = capture_api_exception(
                    exc,
                    stage="SYNC YOUTUBE (/sync-yt)",
                    default_api_name="YouTube Data API v3",
                )
                await interaction.followup.send(
                    embed=format_api_error_embed(diag.stage, diag),
                    view=DiagnosticActionView(
                        traceback_text=diag.traceback_text,
                        settings=self.settings,
                        db=self.db,
                    ),
                )
                return

            embed = self.build_sync_report_embed(sync_res, is_periodic=False)
            await interaction.followup.send(embed=embed)
            await self.post_to_studio_channel(
                "stats",
                embed=embed,
                guild_id=interaction.guild_id,
                exclude_channel_id=interaction.channel_id,
            )

        @self.tree.command(
            name="channel-list",
            description="Xem danh sách các kênh YouTube đã liên kết, thư mục Drive và chính sách lịch đăng.",
        )
        async def channel_list_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "channel-list"):
                return
            await interaction.response.defer(ephemeral=True)
            channels = await self.db.list_channels(active_only=False)
            if not channels:
                await interaction.followup.send(
                    "📭 Chưa có kênh YouTube nào được liên kết. Hãy chạy `/channel-add` để thêm kênh đầu tiên!",
                    ephemeral=True,
                )
                return

            embed = discord.Embed(
                title=f"📺 Danh sách Kênh YouTube ({len(channels)} kênh)",
                color=discord.Color(STUDIO_COLOR_BLUE),
                timestamp=datetime.now(timezone.utc),
            )
            for ch in channels:
                pol = ch.get("schedule_policy") or {}
                pol_str = (
                    f"{pol.get('preferred_days')} @ {pol.get('preferred_hours')} (gap {pol.get('min_gap_hours')}h)"
                    if pol
                    else "Mặc định"
                )
                handle = f" ({ch['channel_handle']})" if ch.get("channel_handle") else ""
                status_icon = "🟢" if ch.get("is_active", 1) == 1 else "⚪"
                embed.add_field(
                    name=f"{status_icon} #{ch['id']} — {ch['name']}{handle}",
                    value=(
                        f"• **YouTube ID:** `{ch['youtube_channel_id']}`\n"
                        f"• **Subs / Videos:** `{ch.get('subscriber_count', 0):,}` / `{ch.get('video_count', 0):,}`\n"
                        f"• **Drive Folder ID:** `{ch.get('gdrive_folder_id') or 'Chưa tạo'}`\n"
                        f"• **Lịch ưu tiên:** `{pol_str}`\n"
                        f"• **Sync gần nhất:** `{ch.get('last_synced_at') or 'N/A'}`"
                    ),
                    inline=False,
                )
            embed.set_footer(text=STUDIO_FOOTER_TEXT)
            await interaction.followup.send(embed=embed, ephemeral=True)

        @self.tree.command(
            name="channel-add",
            description="Liên kết kênh YouTube + Google Drive qua OAuth 2.0.",
        )
        @app_commands.describe(
            niche="Chủ đề kênh (ví dụ: 'Divine Wisdom', 'AI Tech')",
            default_format="Định dạng video mặc định của kênh",
        )
        async def channel_add_cmd(
            interaction: discord.Interaction,
            niche: Optional[str] = None,
            default_format: Literal["shorts", "landscape"] = "shorts",
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "channel-add"):
                return
            await interaction.response.defer(ephemeral=True)
            oauth_mgr = GoogleOAuthManager(settings=self.settings, db=self.db)

            try:
                session = await oauth_mgr.start_local_oauth_session(
                    niche=niche,
                    default_format=default_format,
                )
            except (OAuthFlowError, SecurityConfigError) as exc:
                await interaction.followup.send(
                    f"**Không thể mở phiên Google OAuth:**\n```\n{exc}\n```",
                    ephemeral=True,
                )
                return
            except Exception as exc:
                logger.exception("Unexpected error starting OAuth session")
                await interaction.followup.send(
                    f"**Lỗi không xác định:** `{exc}`",
                    ephemeral=True,
                )
                return

            await interaction.followup.send(
                "**Cấp quyền YouTube + Google Drive (hiệu lực 5 phút)**\n"
                "Mở đường link bên dưới trên **trình duyệt của điện thoại đang chạy Termux** "
                "(để `http://localhost:8080/oauth/callback` nhận mã xác thực):\n\n"
                f"[Bấm vào đây để đăng nhập Google]({session.authorization_url})\n\n"
                "_Scopes: `youtube.upload`, `youtube.readonly`, `drive.file`_",
                ephemeral=True,
            )

            async def _await_oauth_completion() -> None:
                try:
                    result = await session.wait(timeout=300.0)
                    handle_str = (
                        f" ({result.channel_handle})" if result.channel_handle else ""
                    )
                    drive_str = (
                        f"`{result.gdrive_folder_id}`"
                        if result.gdrive_folder_id
                        else "`pending`"
                    )
                    await interaction.followup.send(
                        f"✅ **Liên kết kênh YouTube thành công!**\n"
                        f"- **Kênh:** {result.channel_title}{handle_str}\n"
                        f"- **YouTube ID:** `{result.youtube_channel_id}` (DB #{result.channel_db_id})\n"
                        f"- **Subscribers / Videos:** `{result.subscriber_count}` / `{result.video_count}`\n"
                        f"- **Thư mục Drive `{self.settings.gdrive_root_folder_name}`:** {drive_str}",
                        ephemeral=True,
                    )
                except asyncio.TimeoutError:
                    await interaction.followup.send(
                        "⏱️ **Phiên OAuth đã hết hạn 5 phút.** Hãy gõ lại `/channel-add` khi sẵn sàng.",
                        ephemeral=True,
                    )
                except Exception as exc:
                    await interaction.followup.send(
                        f"❌ **Google OAuth thất bại:** `{exc}`",
                        ephemeral=True,
                    )

            self._spawn_background_task(_await_oauth_completion())

        # 1. /make-vid
        @self.tree.command(
            name="make-vid",
            description="Bước 1: Tạo video nháp Full HD 1080p và gửi lên Thread Discord để xem & duyệt.",
        )
        @app_commands.describe(
            topic="Chủ đề hoặc ý tưởng video cần tạo",
            format="SHORTS (9:16 <= 59s) hoặc LONG_FORM (16:9, 7–15 phút)",
            target_minutes="Độ dài mục tiêu cho LONG_FORM (7 đến 15 phút; bỏ trống sẽ lấy từ notes hoặc mặc định 10 phút)",
            notes="Ghi chú phong cách, góc nhìn Kinh Thánh, hoặc độ dài mong muốn (ví dụ: '12 phút', '10 minutes')",
        )
        async def make_vid_cmd(
            interaction: discord.Interaction,
            topic: str,
            format: Literal["SHORTS", "LONG_FORM"] = "SHORTS",
            target_minutes: Optional[app_commands.Range[int, 7, 15]] = None,
            notes: Optional[str] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "make-vid"):
                return
            await self.start_make_vid_interaction(
                interaction=interaction,
                topic=topic,
                video_format=format,
                notes=notes,
                target_minutes=target_minutes,
            )

        # 2. /schedule-vid
        @self.tree.command(
            name="schedule-vid",
            description="Bước 2: Hẹn giờ xuất bản video ĐÃ PHÊ DUYỆT (chọn 1 trong 9 tag giờ VN hoặc nhập giờ tùy chỉnh).",
        )
        @app_commands.choices(
            preset_hour=[
                app_commands.Choice(name="07:00 (Giờ VN)", value=7),
                app_commands.Choice(name="09:00 (Giờ VN)", value=9),
                app_commands.Choice(name="11:00 (Giờ VN)", value=11),
                app_commands.Choice(name="13:00 (Giờ VN)", value=13),
                app_commands.Choice(name="15:00 (Giờ VN)", value=15),
                app_commands.Choice(name="17:00 (Giờ VN)", value=17),
                app_commands.Choice(name="19:00 (Giờ VN)", value=19),
                app_commands.Choice(name="21:00 (Giờ VN)", value=21),
                app_commands.Choice(name="23:00 (Giờ VN)", value=23),
            ],
            day_offset=[
                app_commands.Choice(
                    name="Tự động (khung gần nhất còn trống)", value="auto"
                ),
                app_commands.Choice(name="Hôm nay", value="0"),
                app_commands.Choice(name="Ngày mai (+1 ngày)", value="1"),
                app_commands.Choice(name="Ngày kia (+2 ngày)", value="2"),
            ],
        )
        @app_commands.describe(
            job_id="Mã job đã APPROVED (ví dụ: vid_a1b2c3)",
            preset_hour="Chọn nhanh 1 trong 9 mốc giờ Việt Nam (07:00 .. 23:00)",
            day_offset="Chọn ngày áp dụng cho preset_hour (mặc định: Tự động tìm ngày trống gần nhất)",
            publish_at="Hoặc nhập giờ tùy chỉnh: 'YYYY-MM-DD HH:MM' (Giờ VN), ISO-8601, hoặc 'auto'",
            title="Tiêu đề YouTube tùy chỉnh (bỏ trống để dùng tiêu đề kịch bản)",
            description="Mô tả YouTube tùy chỉnh (bỏ trống để dùng mô tả kịch bản)",
        )
        async def schedule_vid_cmd(
            interaction: discord.Interaction,
            job_id: str,
            preset_hour: Optional[int] = None,
            day_offset: str = "auto",
            publish_at: Optional[str] = None,
            title: Optional[str] = None,
            description: Optional[str] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "schedule-vid"):
                return
            await interaction.response.defer(ephemeral=False)
            clean_job_id = job_id.strip()
            job = await self.db.get_video_job(clean_job_id)

            if job is None:
                await interaction.followup.send(
                    f"❌ Không tìm thấy job `{clean_job_id}` trong cơ sở dữ liệu."
                )
                return

            if job["state"] != "APPROVED":
                await interaction.followup.send(
                    f"⚠️ Job `{clean_job_id}` hiện đang ở trạng thái **`{job['state']}`** (cần trạng thái **`APPROVED`**).\n"
                    "👉 Hãy bấm nút **`[ ✓ Phê duyệt & Tải lên Drive ]`** trong Thread của video trước khi lên lịch YouTube!"
                )
                return

            channel_id_int = int(job["channel_id"])
            ch = await self.db.get_channel(channel_id_int)
            policy = (ch or {}).get("schedule_policy") or {}
            min_gap_hours = int(policy.get("min_gap_hours") or 0)
            raw_booked = await self.db.list_booked_publish_slots(channel_id_int)
            booked_utc = [
                dt for dt in (parse_iso_utc(s) for s in raw_booked) if dt is not None
            ]

            rolled_note = ""
            clean_pub = (publish_at or "").strip()

            if not clean_pub and preset_hour is not None:
                try:
                    publish_dt_utc, publish_iso_utc, rolled = resolve_manual_preset_slot(
                        preset_hour=int(preset_hour),
                        day_offset=day_offset,
                        occupied_isos=raw_booked,
                        tz_name=self.settings.timezone,
                    )
                    if rolled:
                        rolled_note = (
                            f"_(Khung `{int(preset_hour):02d}:00` ngày đã chọn đã qua hoặc đã có video — tự chuyển sang ngày trống gần nhất)_"
                        )
                except ValueError as exc:
                    await interaction.followup.send(f"❌ {exc}")
                    return
            elif not clean_pub or clean_pub.lower() in ("auto", "next"):
                auto_slots = calculate_next_slots(policy, booked_utc, count=1)
                if not auto_slots:
                    await interaction.followup.send(
                        "❌ Không tìm được khung giờ trống tự động. Hãy chọn `preset_hour` hoặc nhập `YYYY-MM-DD HH:MM`."
                    )
                    return
                publish_dt_utc = auto_slots[0].astimezone(timezone.utc)
                publish_iso_utc = publish_dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            else:
                try:
                    publish_dt_utc, publish_iso_utc = parse_publish_at_to_utc(
                        clean_pub, tz_name=self.settings.timezone
                    )
                except ValueError as exc:
                    await interaction.followup.send(f"❌ {exc}")
                    return

                if min_gap_hours > 0:
                    gap_ok, gap_err = validate_slot_gap(
                        publish_dt_utc, booked_utc, min_gap_hours=min_gap_hours
                    )
                    if not gap_ok:
                        suggested = calculate_next_slots(policy, booked_utc, count=1)
                        sug_txt = (
                            f"\n💡 Khung giờ hợp lệ gần nhất: `{suggested[0].strftime('%Y-%m-%d %H:%M')}` (hoặc chọn `preset_hour` / `publish_at:auto`)."
                            if suggested
                            else ""
                        )
                        await interaction.followup.send(f"⚠️ {gap_err}{sug_txt}")
                        return

            await self.execute_manual_job_schedule(
                interaction=interaction,
                job=job,
                publish_dt_utc=publish_dt_utc,
                publish_iso_utc=publish_iso_utc,
                custom_title=title,
                custom_description=description,
                rolled_note=rolled_note,
            )

        # 3. /schedule-setup
        @self.tree.command(
            name="schedule-setup",
            description="Cấu hình khung ngày/giờ đăng ưu tiên và khoảng cách tối thiểu giữa các video.",
        )
        @app_commands.describe(
            channel="ID kênh trong DB (ví dụ: '1'), tên kênh, hoặc gõ 'default'",
            preferred_days='Các ngày trong tuần, ví dụ: MON,WED,FRI hoặc ["MON","WED","FRI"]',
            preferred_hours='Khung giờ ưu tiên (24h), ví dụ: 19:00,20:30 hoặc ["19:00","20:30"]',
            min_gap="Khoảng cách tối thiểu giữa 2 video (số giờ, ví dụ: 18)",
        )
        async def schedule_setup_cmd(
            interaction: discord.Interaction,
            channel: str,
            preferred_days: str,
            preferred_hours: str,
            min_gap: int,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "schedule-setup"):
                return
            await interaction.response.defer(ephemeral=False)
            ch = await self._resolve_active_channel(channel)
            if ch is None:
                await interaction.followup.send(
                    "❌ Chưa có kênh YouTube nào trong DB. Hãy chạy `/channel-add` trước.",
                    ephemeral=True,
                )
                return

            try:
                days = [d.upper() for d in _parse_list_input(preferred_days)]
                invalid_days = [d for d in days if d not in VALID_DAYS]
                if not days or invalid_days:
                    raise ValueError(
                        f"Ngày không hợp lệ: {invalid_days}. Chỉ dùng: MON, TUE, WED, THU, FRI, SAT, SUN."
                    )

                hours = _parse_list_input(preferred_hours)
                invalid_hours = [h for h in hours if not TIME_HHMM_RE.match(h)]
                if not hours or invalid_hours:
                    raise ValueError(
                        f"Giờ không hợp lệ: {invalid_hours}. Định dạng chuẩn HH:MM (ví dụ: 19:00, 20:30)."
                    )
                if min_gap < 1 or min_gap > 168:
                    raise ValueError("min_gap phải nằm trong khoảng 1 đến 168 giờ.")
            except Exception as exc:
                await interaction.followup.send(
                    f"❌ **Dữ liệu cấu hình không hợp lệ:** {exc}",
                    ephemeral=True,
                )
                return

            policy = {
                "preferred_days": days,
                "preferred_hours": hours,
                "min_gap_hours": min_gap,
            }
            await self.db.update_channel_schedule_policy(
                int(ch["id"]),
                policy,
                discord_channel_id=str(interaction.channel_id),
            )
            preview_slots = await self.get_next_channel_slots(int(ch["id"]), count=3)
            slots_str = (
                ", ".join(f"`{s.strftime('%Y-%m-%d %H:%M')}`" for s in preview_slots)
                if preview_slots
                else "`N/A`"
            )

            await interaction.followup.send(
                f"✅ **Đã lưu cấu hình lịch đăng cho kênh `{ch['name']}` (ID #{ch['id']})**\n"
                f"- **Ngày ưu tiên:** `{json.dumps(days)}`\n"
                f"- **Giờ ưu tiên:** `{json.dumps(hours)}`\n"
                f"- **Khoảng cách tối thiểu (`min_gap`):** `{min_gap} giờ`\n"
                f"- **3 khung giờ trống tiếp theo:** {slots_str}"
            )

        # 4. /job-status
        @self.tree.command(
            name="job-status",
            description="Xem chi tiết trạng thái, Auto QA, số lần sửa và link Drive của video job.",
        )
        @app_commands.describe(
            job_id="Mã job (ví dụ: vid_a1b2c3). Bỏ trống để xem danh sách các job gần nhất."
        )
        async def job_status_cmd(
            interaction: discord.Interaction,
            job_id: Optional[str] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "job-status"):
                return
            await interaction.response.defer(ephemeral=True)
            if not job_id:
                jobs = await self.db.list_video_jobs(limit=8)
                if not jobs:
                    await interaction.followup.send(
                        "📭 Chưa có video job nào. Hãy gõ `/make-vid` để tạo video đầu tiên!",
                        ephemeral=True,
                    )
                    return

                lines: list[str] = []
                for j in jobs:
                    req = j["request"]
                    qa = req.get("qa_report") or {}
                    sb_j = req.get("storyboard") or {}
                    en_j_title = str(sb_j.get("title") or req.get("topic") or j["id"]).strip()
                    j_title_vi, _, _ = _extract_vi_review_fields(sb_j, req)
                    bilingual_j = format_bilingual_title(
                        en_j_title, j_title_vi, max_len=68
                    )
                    dur = qa.get("duration_sec", "-")
                    lines.append(
                        f"• `{j['id']}` | **`{j['state']}`** | `{j['format']}` | `{dur}s` | "
                        f"v{j['current_version']} (rev {j['human_rev_count']}) — _{bilingual_j}_"
                    )

                embed = discord.Embed(
                    title="📋 Danh sách Video Jobs gần nhất",
                    description="\n".join(lines),
                    color=discord.Color(STUDIO_COLOR_BLUE),
                    timestamp=datetime.now(timezone.utc),
                )
                embed.set_footer(text=STUDIO_FOOTER_TEXT)
                await interaction.followup.send(embed=embed, ephemeral=True)
                return

            job = await self.db.get_video_job(job_id.strip())
            if job is None:
                await interaction.followup.send(
                    f"❌ Không tìm thấy job `{job_id}`.", ephemeral=True
                )
                return

            req = job["request"]
            sb = req.get("storyboard") or {}
            qa = req.get("qa_report") or {}
            glinks = job["gdrive_links"] or {}

            embed = _build_approval_embed(
                job_id=job["id"],
                version=int(job["current_version"]),
                video_format=job["format"],
                storyboard=sb or {"title": req.get("topic", job["id"])},
                qa_report=qa,
                stock_summary=req.get("visual_summary") or req.get("stock_summary", "N/A"),
                human_rev_count=int(job["human_rev_count"]),
                auto_rev_count=int(job["auto_rev_count"]),
                state_label=job["state"],
                scene_diagnostics=req.get("scene_diagnostics"),
                preview_url=req.get("preview_url"),
                burn_subs=bool(self.settings.long_form_burn_subs),
                request_data=req,
            )
            if glinks.get("folder_link"):
                files_map = glinks.get("files") or {}
                file_links = [
                    f"[{k}]({v['link']})"
                    for k, v in files_map.items()
                    if isinstance(v, dict) and v.get("link")
                ]
                drive_val = f"📂 [Thư mục Job]({glinks['folder_link']})"
                if file_links:
                    drive_val += "\n" + " • ".join(file_links)
                embed.add_field(name="Google Drive Links", value=drive_val, inline=False)

            audits = (job["audit_logs"] or [])[-4:]
            if audits:
                audit_txt = "\n".join(
                    f"`{a.get('ts', '')[11:19]}` {a.get('event', '')}" for a in audits
                )
                embed.add_field(name="Audit Logs gần nhất", value=audit_txt[:950], inline=False)

            await interaction.followup.send(embed=embed, ephemeral=True)

        # 5. /schedule-list
        @self.tree.command(
            name="schedule-list",
            description="Xem danh sách đầy đủ các video đã lên lịch xuất bản YouTube (cả AUTO & TAY, theo Giờ VN).",
        )
        async def schedule_list_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "schedule-list"):
                return
            await interaction.response.defer(ephemeral=False)
            embeds = await self.build_schedule_list_embeds()
            await interaction.followup.send(embeds=embeds[:2])

        # 6. /quota-status
        @self.tree.command(
            name="quota-status",
            description="Kiểm tra hạn mức YouTube Data API v3 sử dụng theo kỳ PT Los Angeles (Quota Guard 9,500 units).",
        )
        async def quota_status_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "quota-status"):
                return
            await interaction.response.defer(ephemeral=True)
            embed = await self.build_quota_status_embed()
            await interaction.followup.send(embed=embed, ephemeral=True)

        # 7. /suggest-ideas
        @self.tree.command(
            name="suggest-ideas",
            description="AI phân tích lịch sử kênh YouTube và đề xuất ý tưởng Shorts, Long-form hoặc Kết hợp.",
        )
        @app_commands.choices(
            format=[
                app_commands.Choice(
                    name="Kết hợp (2 Shorts + 2 Long-form)", value="MIXED"
                ),
                app_commands.Choice(
                    name="Chỉ Shorts (dọc 9:16, < 59s)", value="SHORTS"
                ),
                app_commands.Choice(
                    name="Chỉ Long-form (ngang 16:9, 7–15 phút)", value="LONG_FORM"
                ),
            ]
        )
        @app_commands.describe(
            format="Định dạng ý tưởng muốn đề xuất (mặc định: Kết hợp 2 Shorts + 2 Long-form)",
            count="Số lượng ý tưởng muốn đề xuất (1 đến 4, mặc định 4)",
            focus="Hướng chủ đề muốn ưu tiên gợi ý (tùy chọn)",
        )
        async def suggest_ideas_cmd(
            interaction: discord.Interaction,
            format: str = "MIXED",
            count: app_commands.Range[int, 1, 4] = 4,
            focus: Optional[str] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "suggest-ideas"):
                return
            await interaction.response.defer(ephemeral=False)
            ch = await self._resolve_active_channel()
            if ch is None:
                await interaction.followup.send(
                    "❌ Chưa có kênh YouTube nào được liên kết. Hãy chạy `/channel-add` trước."
                )
                return

            channel_id = int(ch["id"])
            resolved_mode = normalize_idea_format_mode(format)
            try:
                embed, view = await generate_ideas_embed_and_view(
                    interaction,
                    channel_id,
                    excluded_ideas=[],
                    count=count,
                    format_mode=resolved_mode,
                    focus=focus,
                    is_regenerate=False,
                )
            except Exception as exc:
                logger.exception("Error in /suggest-ideas")
                diag = capture_api_exception(
                    exc,
                    stage="SUGGEST IDEAS (/suggest-ideas)",
                    default_api_name=f"{self.settings.llm_provider.upper()} LLM",
                )
                await interaction.followup.send(
                    embed=format_api_error_embed(diag.stage, diag),
                    view=DiagnosticActionView(
                        traceback_text=diag.traceback_text,
                        settings=self.settings,
                        db=self.db,
                    ),
                )
                return

            await interaction.followup.send(embed=embed, view=view)

        # 8. /cancel-job
        @self.tree.command(
            name="cancel-job",
            description="Hủy một video job và dọn dẹp tệp nháp cục bộ trong /sdcard/YT_Agent/tmp.",
        )
        @app_commands.describe(
            job_id="Mã job cần hủy và dọn tệp (ví dụ: vid_a1b2c3)"
        )
        async def cancel_job_cmd(
            interaction: discord.Interaction,
            job_id: str,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "cancel-job"):
                return
            await interaction.response.defer(ephemeral=False)
            clean_id = job_id.strip()
            job = await self.db.get_video_job(clean_id)
            if job is None:
                await interaction.followup.send(
                    f"❌ Không tìm thấy job `{clean_id}`.", ephemeral=True
                )
                return

            if job["state"] == "SCHEDULED":
                await interaction.followup.send(
                    f"⚠️ Job `{clean_id}` đã được tải lên & hẹn giờ trên YouTube (`SCHEDULED`). "
                    "Nếu muốn gỡ lịch, hãy xóa trực tiếp trong YouTube Studio.",
                    ephemeral=True,
                )
                return

            # Remove local scratch folders for all versions of this job_id
            removed_dirs = 0
            scratch_dir = self.settings.ensure_scratch_dir()
            for entry in scratch_dir.glob(f"{clean_id}_v*"):
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                    removed_dirs += 1

            await self.db.delete_publish_schedule(clean_id)
            await self.db.update_video_job(
                clean_id,
                state="CANCELLED",
                local_paths={},
                audit_event=(
                    f"Cancelled via /cancel-job by {interaction.user} "
                    f"(cleaned {removed_dirs} local folder(s))"
                ),
            )

            msg = (
                f"🗑️ **Đã hủy job `{clean_id}` (`CANCELLED`)** và dọn dẹp "
                f"`{removed_dirs}` thư mục nháp cục bộ."
            )
            await interaction.followup.send(msg)

            thread_id = job.get("discord_thread_id")
            if thread_id and str(interaction.channel_id) != str(thread_id):
                try:
                    ch_obj = self.get_channel(int(thread_id)) or await self.fetch_channel(
                        int(thread_id)
                    )
                    if isinstance(ch_obj, (discord.Thread, discord.TextChannel)):
                        await ch_obj.send(msg)
                except Exception:
                    pass

        # 9. /setup-studio (Administrator-only Idempotent Mission Control Builder)
        @self.tree.command(
            name="setup-studio",
            description="Thiết lập tự động Studio điều khiển YT_Agent (Categories, Kênh, Roles, Icon & Bảng 1 chạm).",
        )
        @app_commands.default_permissions(administrator=True)
        @app_commands.describe(
            apply_icons="Tự động tạo & áp dụng biểu tượng Studio 512x512 cho Server và Bot (mặc định: True)"
        )
        async def setup_studio_cmd(
            interaction: discord.Interaction,
            apply_icons: bool = True,
        ) -> None:
            await interaction.response.defer(ephemeral=False)

            guild = interaction.guild
            if guild is None:
                await interaction.followup.send(
                    "❌ Lệnh `/setup-studio` chỉ có thể chạy bên trong máy chủ Discord."
                )
                return

            caller_perms = getattr(interaction.user, "guild_permissions", None)
            if (
                interaction.user.id != guild.owner_id
                and caller_perms is not None
                and not caller_perms.administrator
            ):
                await interaction.followup.send(
                    "❌ Bạn cần quyền **Administrator (Quản trị viên)** để chạy `/setup-studio`."
                )
                return

            me = guild.me
            if me is None and self.user is not None:
                try:
                    me = await guild.fetch_member(self.user.id)
                except Exception:
                    me = None

            missing_perms: list[str] = []
            if me is None or not me.guild_permissions.manage_channels:
                missing_perms.append("manage_channels (Quản lý Kênh)")
            if me is None or not me.guild_permissions.manage_roles:
                missing_perms.append("manage_roles (Quản lý Vai trò)")
            if me is None or not me.guild_permissions.manage_guild:
                missing_perms.append("manage_guild (Quản lý Máy chủ)")

            if missing_perms:
                perm_embed = discord.Embed(
                    title="⚠️ Thiếu Quyền Quản Trị Để Dựng Studio",
                    description=(
                        f"Bot **`{self.user.name if self.user else 'Yt_agent'}`** hiện đang thiếu quyền:\n"
                        + "\n".join(f"• `{p}`" for p in missing_perms)
                        + "\n\n**👉 Cách cấp quyền ngay trên điện thoại (30 giây):**\n"
                        "1. Mở **Cài đặt Máy chủ (Server Settings)** ➔ **Vai trò (Roles)**.\n"
                        "2. Chọn vai trò **`Yt_agent`**.\n"
                        "3. Bật công tắc **Quản trị viên (Administrator)** ➔ bấm **Lưu (Save)**.\n"
                        "4. Quay lại kênh này và gõ lại `/setup-studio`."
                    ),
                    color=discord.Color(STUDIO_COLOR_RED),
                    timestamp=datetime.now(timezone.utc),
                )
                perm_embed.set_footer(text=STUDIO_FOOTER_TEXT)
                await interaction.followup.send(embed=perm_embed)
                return

            existing_layout = self.studio_layout.get_guild_layout(guild_id=guild.id) or {}
            saved_ch_ids = existing_layout.get("channels") or {}

            created_channels_count = 0
            reused_channels_count = 0
            channel_objects: dict[str, discord.TextChannel] = {}

            # 1. Idempotent Categories & Text Channels Creation
            for cat_name, channel_specs in STUDIO_STRUCTURE_SPEC:
                norm_cat_target = strip_variation_selectors(cat_name)
                category = next(
                    (
                        c
                        for c in guild.categories
                        if strip_variation_selectors(c.name) == norm_cat_target
                    ),
                    None,
                )
                if category is None:
                    category = await guild.create_category(
                        name=cat_name,
                        reason="/setup-studio Mission Control structure",
                    )

                for route_key, ch_name, ch_topic in channel_specs:
                    if route_key == "policy" and self.settings.policy_channel_name.strip():
                        ch_name = self.settings.policy_channel_name.strip()
                    elif route_key == "trending" and self.settings.trend_channel_name.strip():
                        ch_name = self.settings.trend_channel_name.strip()
                    elif route_key == "competitor" and self.settings.competitor_channel_name.strip():
                        ch_name = self.settings.competitor_channel_name.strip()
                    target_slug = channel_slug_tail(ch_name)
                    norm_ch_target = strip_variation_selectors(ch_name)
                    found_ch: Optional[discord.TextChannel] = None

                    # Match by previously stored ID first, then normalized name / slug tail
                    raw_saved_id = saved_ch_ids.get(route_key)
                    if raw_saved_id and str(raw_saved_id).isdigit():
                        cand = guild.get_channel(int(raw_saved_id))
                        if isinstance(cand, discord.TextChannel):
                            found_ch = cand

                    if found_ch is None:
                        found_ch = next(
                            (
                                tc
                                for tc in guild.text_channels
                                if strip_variation_selectors(tc.name) == norm_ch_target
                                or channel_slug_tail(tc.name) == target_slug
                            ),
                            None,
                        )

                    if found_ch is None:
                        found_ch = await guild.create_text_channel(
                            name=ch_name,
                            category=category,
                            topic=ch_topic,
                            reason="/setup-studio Mission Control channel",
                        )
                        created_channels_count += 1
                    else:
                        reused_channels_count += 1
                        edit_kwargs: dict[str, Any] = {}
                        if found_ch.category_id != category.id:
                            edit_kwargs["category"] = category
                        if (found_ch.topic or "").strip() != ch_topic.strip():
                            edit_kwargs["topic"] = ch_topic
                        if edit_kwargs:
                            try:
                                await found_ch.edit(
                                    **edit_kwargs,
                                    reason="/setup-studio sync category/topic",
                                )
                            except discord.HTTPException as edit_exc:
                                logger.debug(
                                    "Skipped channel edit on %s: %s",
                                    found_ch.name,
                                    edit_exc,
                                )

                    channel_objects[route_key] = found_ch

            # 2. Safely cleanup empty default Voice Channel 'Chung' & empty category 'Kênh đàm thoại'
            #    NEVER delete interaction.channel or any TextChannel!
            protected_id = interaction.channel_id
            cleaned_items: list[str] = []

            for vc in list(guild.voice_channels):
                if (
                    vc.id != protected_id
                    and vc.name.strip().lower() == "chung"
                    and len(vc.members) == 0
                ):
                    try:
                        await vc.delete(reason="/setup-studio cleanup unused default voice channel")
                        cleaned_items.append("Kênh thoại `Chung`")
                    except discord.HTTPException as exc:
                        logger.debug("Voice channel cleanup skipped: %s", exc)

            for cat in list(guild.categories):
                cat_norm = strip_variation_selectors(cat.name)
                if cat_norm in ("kênh đàm thoại", "kenh dam thoai") and len(cat.channels) == 0:
                    try:
                        await cat.delete(reason="/setup-studio cleanup empty voice category")
                        cleaned_items.append("Danh mục trống `Kênh đàm thoại`")
                    except discord.HTTPException as exc:
                        logger.debug("Empty voice category cleanup skipped: %s", exc)

            # 3. Create & Assign Colored Roles (Idempotent)
            async def _ensure_role(
                role_name: str, hex_color: int
            ) -> discord.Role:
                norm_target = strip_variation_selectors(role_name)
                existing_role = next(
                    (
                        r
                        for r in guild.roles
                        if strip_variation_selectors(r.name) == norm_target
                    ),
                    None,
                )
                if existing_role is not None:
                    return existing_role
                return await guild.create_role(
                    name=role_name,
                    colour=discord.Colour(hex_color),
                    hoist=True,
                    mentionable=True,
                    reason="/setup-studio role setup",
                )

            owner_role = await _ensure_role("👑 Studio Owner", 0xF59E0B)
            producer_role = await _ensure_role("🤖 AI Producer", 0x06B6D4)

            role_notes: list[str] = []
            guild_owner = guild.owner
            if guild_owner is None and guild.owner_id:
                try:
                    guild_owner = await guild.fetch_member(guild.owner_id)
                except discord.HTTPException:
                    guild_owner = None

            if guild_owner is not None:
                try:
                    if owner_role not in guild_owner.roles:
                        await guild_owner.add_roles(
                            owner_role, reason="/setup-studio assign Studio Owner"
                        )
                    role_notes.append(f"{owner_role.mention} ➔ {guild_owner.mention}")
                except (discord.Forbidden, discord.HTTPException):
                    role_notes.append(f"{owner_role.mention} _(cần kéo role Yt_agent lên cao hơn)_")

            if me is not None:
                try:
                    if producer_role not in me.roles:
                        await me.add_roles(
                            producer_role, reason="/setup-studio assign AI Producer"
                        )
                    role_notes.append(f"{producer_role.mention} ➔ {me.mention}")
                except (discord.Forbidden, discord.HTTPException):
                    role_notes.append(f"{producer_role.mention} _(cần kéo role Yt_agent lên cao hơn)_")

            # 4. Deploy & Pin Persistent 1-Tap Control Panel in #📌│bang-dieu-khien (Idempotent)
            dashboard_ch = channel_objects["dashboard"]
            panel_embed = await self.build_control_panel_embed(guild, channel_objects)
            panel_view = await self.build_studio_control_panel_view()

            panel_msg: Optional[discord.Message] = None
            saved_panel_msg_id = existing_layout.get("dashboard_message_id")
            if saved_panel_msg_id and str(saved_panel_msg_id).isdigit():
                try:
                    cand_msg = await dashboard_ch.fetch_message(int(saved_panel_msg_id))
                    if self.user and cand_msg.author.id == self.user.id:
                        panel_msg = cand_msg
                except discord.HTTPException:
                    panel_msg = None

            if panel_msg is None:
                try:
                    pinned_list = await dashboard_ch.pins()
                    for p_msg in pinned_list:
                        if (
                            self.user is not None
                            and p_msg.author.id == self.user.id
                            and any(
                                "BẢNG ĐIỀU KHIỂN TRUNG TÂM" in (e.title or "")
                                for e in p_msg.embeds
                            )
                        ):
                            panel_msg = p_msg
                            break
                except discord.HTTPException:
                    pass

            if panel_msg is not None:
                await panel_msg.edit(embed=panel_embed, view=panel_view)
                if not panel_msg.pinned:
                    try:
                        await panel_msg.pin(reason="/setup-studio pin Control Panel")
                    except discord.HTTPException:
                        pass
            else:
                panel_msg = await dashboard_ch.send(embed=panel_embed, view=panel_view)
                try:
                    await panel_msg.pin(reason="/setup-studio pin Control Panel")
                except discord.HTTPException as pin_exc:
                    logger.debug("Pin control panel notice: %s", pin_exc)

            # 5. Save Studio Channel Routing Map to data/studio_layout.json
            self.studio_layout.save_guild_layout(
                guild_id=guild.id,
                guild_name=guild.name,
                channels={k: v.id for k, v in channel_objects.items()},
                roles={
                    "studio_owner": owner_role.id,
                    "ai_producer": producer_role.id,
                },
                dashboard_message_id=panel_msg.id if panel_msg else None,
            )

            # 5b. Deploy / Update Idempotent Per-Channel Pinned Quick-Action Panels (`ChannelMenu::<key>`)
            pinned_menus_count = await self.deploy_or_update_channel_quick_panels(
                channel_objects
            )

            # 6. Optional Minimalist 512x512 Studio Icon Generation & Application
            icon_status_txt = "Bỏ qua (`apply_icons=False`)"
            if apply_icons:
                try:
                    icon_file = await asyncio.to_thread(ensure_studio_icon)
                    icon_bytes = icon_file.read_bytes()
                    srv_ok = "Server Icon ✅"
                    bot_ok = "Bot Avatar ✅"
                    try:
                        await guild.edit(
                            icon=icon_bytes,
                            reason="/setup-studio apply Studio icon",
                        )
                    except discord.HTTPException as g_exc:
                        srv_ok = f"Server Icon giữ nguyên (HTTP {g_exc.status})"

                    if self.user is not None:
                        try:
                            await self.user.edit(avatar=icon_bytes)
                        except discord.HTTPException as u_exc:
                            bot_ok = f"Bot Avatar giữ nguyên (rate-limit HTTP {u_exc.status})"

                    icon_status_txt = f"{srv_ok} • {bot_ok}\n`{icon_file}`"
                except Exception as icon_exc:
                    icon_status_txt = f"Không thể tạo/áp dụng icon: `{icon_exc}`"

            done_embed = discord.Embed(
                title="🏛️ ĐÃ THIẾT LẬP HOÀN TẤT YT_AGENT STUDIO!",
                description=(
                    f"Máy chủ **{guild.name}** đã được nâng cấp thành trung tâm điều hành sản xuất tự động.\n"
                    f"👉 Mở ngay bảng điều khiển 1 chạm tại: {dashboard_ch.mention}"
                ),
                color=discord.Color(STUDIO_COLOR_EMERALD),
                timestamp=datetime.now(timezone.utc),
            )
            done_embed.add_field(
                name=f"📂 Cấu Trúc Kênh ({created_channels_count} tạo mới • {reused_channels_count} đồng bộ • {pinned_menus_count + 1} bảng ghim)",
                value=(
                    f"• **Điều khiển & Radar:** {channel_objects['dashboard'].mention} • "
                    f"{channel_objects['ideas'].mention} • {channel_objects['trending'].mention} • "
                    f"{channel_objects['competitor'].mention} • {channel_objects['diagnostics'].mention}\n"
                    f"• **Xưởng phim:** {channel_objects['production'].mention} • "
                    f"{channel_objects['approved'].mention}\n"
                    f"• **Xuất bản & Chính sách:** {channel_objects['schedule'].mention} • "
                    f"{channel_objects['stats'].mention} • {channel_objects['policy'].mention}\n"
                    "• 📌 _Mỗi kênh đã được ghim Bảng thao tác nhanh 1 chạm riêng biệt & bật bảo vệ chống gõ nhầm kênh (`/lenh`)._"
                ),
                inline=False,
            )
            done_embed.add_field(
                name="🎭 Phân Quyền & Dọn Dẹp",
                value=(
                    (" • ".join(role_notes) if role_notes else "Đã tạo Roles")
                    + "\n"
                    + (
                        f"🧹 Đã dọn: {', '.join(cleaned_items)}"
                        if cleaned_items
                        else "🧹 Kênh mặc định đã gọn gàng (giữ nguyên kênh hiện tại)"
                    )
                ),
                inline=False,
            )
            done_embed.add_field(
                name="🎨 Biểu Tượng Studio (512x512)",
                value=icon_status_txt,
                inline=False,
            )
            done_embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Saved to data/studio_layout.json")
            await interaction.followup.send(embed=done_embed)

        # 10. /autopilot-toggle
        @self.tree.command(
            name="autopilot-toggle",
            description="Bật hoặc tắt chế độ Autopilot tự động lấp vùng đệm lịch đăng 24–48h trên YouTube.",
        )
        @app_commands.describe(
            enabled="Chọn True để BẬT, False để TẮT, hoặc bỏ trống để đảo trạng thái hiện tại"
        )
        async def autopilot_toggle_cmd(
            interaction: discord.Interaction,
            enabled: Optional[bool] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "autopilot-toggle"):
                return
            await interaction.response.defer(ephemeral=False)
            new_st = await self.autopilot.toggle(enabled=enabled)
            word = "🟢 ĐANG BẬT" if new_st["enabled"] else "⚪ ĐÃ TẮT"
            embed = await self.build_autopilot_status_embed(
                heading_override=f"🤖 Đã Cập Nhật Autopilot: {word}"
            )
            await interaction.followup.send(
                embed=embed,
                view=build_autopilot_progress_view(),
            )

        # 11. /autopilot-status
        @self.tree.command(
            name="autopilot-status",
            description="Xem tổng quan trạng thái Autopilot, các slot vùng đệm 24–48h, pin, quota và lịch sử chạy.",
        )
        async def autopilot_status_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "autopilot-status"):
                return
            await interaction.response.defer(ephemeral=False)
            embed = await self.build_autopilot_status_embed()
            await interaction.followup.send(
                embed=embed,
                view=build_autopilot_progress_view(),
            )

        # 12. /autopilot-run-now
        @self.tree.command(
            name="autopilot-run-now",
            description="Kích hoạt ngay 1 chu kỳ kiểm tra vùng đệm 24–48h và tự dựng slot còn thiếu đầu tiên.",
        )
        async def autopilot_run_now_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "autopilot-run-now"):
                return
            await interaction.response.defer(ephemeral=False)
            res = await self.autopilot.trigger_run_now()
            await asyncio.sleep(0.15)
            snap = await self.get_live_autopilot_progress_snapshot()
            embed = build_autopilot_progress_embed(
                snap, tz_name=self.settings.timezone
            )
            prefix = "🚀" if res["started"] else "ℹ️"
            await interaction.followup.send(
                content=f"{prefix} **{res['reason']}**",
                embed=embed,
                view=build_autopilot_progress_view(),
            )

        # 13. /autopilot-progress
        @self.tree.command(
            name="autopilot-progress",
            description="Xem trực tiếp giai đoạn, cảnh đang xử lý và thanh tiến độ 0–100% của Autopilot.",
        )
        async def autopilot_progress_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "autopilot-progress"):
                return
            await interaction.response.defer(ephemeral=False)
            snap = await self.get_live_autopilot_progress_snapshot()
            embed = build_autopilot_progress_embed(
                snap, tz_name=self.settings.timezone
            )
            await interaction.followup.send(
                embed=embed,
                view=build_autopilot_progress_view(),
            )

        # 14. /yt-policy-check
        @self.tree.command(
            name="yt-policy-check",
            description="Quét nguồn chính thức YouTube, tóm tắt chính sách kiếm tiền/AI bằng tiếng Việt vào #chinh-sach-yt.",
        )
        async def yt_policy_check_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "yt-policy-check"):
                return
            await interaction.response.defer(ephemeral=False)
            try:
                summary_embed = await self.run_policy_check_and_build_summary(
                    guild_id=interaction.guild_id
                )
                await interaction.followup.send(embed=summary_embed)
            except Exception as exc:
                logger.exception("/yt-policy-check command failed")
                diag = capture_api_exception(
                    exc,
                    stage="YOUTUBE POLICY WATCHER",
                    default_api_name="YouTube Policy RSS / LLM",
                )
                await interaction.followup.send(
                    embed=format_api_error_embed(diag.stage, diag),
                    view=DiagnosticActionView(
                        traceback_text=diag.traceback_text,
                        settings=self.settings,
                        db=self.db,
                    ),
                )

        # 15. /ypp-progress
        @self.tree.command(
            name="ypp-progress",
            description="Kiểm tra tiến độ bật kiếm tiền YouTube (YPP Mốc 1 & Mốc 2), thanh % và tốc độ tăng trưởng.",
        )
        async def ypp_progress_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "ypp-progress"):
                return
            await interaction.response.defer(ephemeral=False)
            try:
                embed, view = await self.build_live_ypp_embed_and_view(
                    notes="slash_ypp_progress"
                )
                await interaction.followup.send(embed=embed, view=view)
            except Exception as exc:
                logger.exception("/ypp-progress command failed")
                diag = capture_api_exception(
                    exc,
                    stage="YPP MONETIZATION PROGRESS",
                    default_api_name="YouTube Data API v3",
                )
                await interaction.followup.send(
                    embed=format_api_error_embed(diag.stage, diag),
                    view=DiagnosticActionView(
                        traceback_text=diag.traceback_text,
                        settings=self.settings,
                        db=self.db,
                    ),
                )

        # 16. /ypp-set-hours
        @self.tree.command(
            name="ypp-set-hours",
            description="Cập nhật số giờ xem công khai 365 ngày từ thẻ Kiếm tiền (Earn) trong YouTube Studio.",
        )
        @app_commands.describe(
            hours="Số giờ xem công khai 365 ngày hiển thị trong YouTube Studio (ví dụ: 145.5)"
        )
        async def ypp_set_hours_cmd(
            interaction: discord.Interaction,
            hours: float,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "ypp-set-hours"):
                return
            await interaction.response.defer(ephemeral=False)
            if hours < 0.0 or hours > 5_000_000.0:
                await interaction.followup.send(
                    "❌ Số giờ xem không hợp lệ (`hours` phải `>= 0`). Ví dụ: `/ypp-set-hours hours:145.5`."
                )
                return
            saved_h, _ = await self.db.set_manual_watch_hours(hours)
            try:
                embed, view = await self.build_live_ypp_embed_and_view(
                    notes=f"manual_set_hours={saved_h:.2f}"
                )
                await interaction.followup.send(
                    content=f"✅ **Đã lưu giờ xem công khai 365 ngày từ YouTube Studio: `{saved_h:,.2f} giờ`** — bảng tiến độ YPP mới nhất:",
                    embed=embed,
                    view=view,
                )
            except Exception as exc:
                logger.exception("/ypp-set-hours live refresh failed")
                await interaction.followup.send(
                    f"✅ Đã lưu giờ xem công khai 365 ngày = **`{saved_h:,.2f}h`** vào SQLite (tạm thời chưa làm mới được API YouTube: `{exc}`)."
                )

        # 17. /trending-niches
        @self.tree.command(
            name="trending-niches",
            description="Quét Radar ngách con Chúa Jesus bứt phá view (Outlier) & ngách YouTube Faceless/AI đang hot.",
        )
        @app_commands.describe(
            scope="Chọn phạm vi quét: Ngách con Chúa Jesus, Ngách Faceless/AI quốc tế, hoặc Cả 2"
        )
        @app_commands.choices(
            scope=[
                app_commands.Choice(
                    name="✝️ Ngách con Chúa Jesus (Đang kéo view)",
                    value="IN_NICHE",
                ),
                app_commands.Choice(
                    name="🌍 Ngách YouTube Faceless/AI đang hot",
                    value="GLOBAL",
                ),
                app_commands.Choice(
                    name="🔄 Quét tổng hợp cả 2",
                    value="BOTH",
                ),
            ]
        )
        async def trending_niches_cmd(
            interaction: discord.Interaction,
            scope: Optional[app_commands.Choice[str]] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "trending-niches"):
                return
            await interaction.response.defer(ephemeral=False)
            chosen_scope = normalize_trend_scope(scope.value if scope else "BOTH")
            try:
                embeds, view, trend_ch = await self.execute_trending_scan_and_post(
                    scope=chosen_scope,
                    guild_id=interaction.guild_id,
                    exclude_channel_id=interaction.channel_id,
                )
                header_note = (
                    f"📡 _Đã lưu báo cáo vào {trend_ch.mention} — bấm **`💡 Tạo ý tưởng: Trend #X`** bên dưới để tạo video ngay:_"
                    if (trend_ch is not None and trend_ch.id != interaction.channel_id)
                    else None
                )
                await interaction.followup.send(
                    content=header_note,
                    embeds=embeds[:2],
                    view=view,
                )
            except Exception as exc:
                logger.exception("/trending-niches command failed")
                diag = capture_api_exception(
                    exc,
                    stage="TRENDING NICHES RADAR",
                    default_api_name="YouTube Trend Watcher",
                )
                await interaction.followup.send(
                    embed=format_api_error_embed(diag.stage, diag),
                    view=DiagnosticActionView(
                        traceback_text=diag.traceback_text,
                        settings=self.settings,
                        db=self.db,
                    ),
                )

        # 18. /lenh (Context-aware per-channel or full-Studio command guide — Global exception)
        @self.tree.command(
            name="lenh",
            description="Xem danh sách lệnh dành riêng cho kênh hiện tại (hoặc toàn bộ danh bạ lệnh Studio).",
        )
        @app_commands.describe(
            xem_tat_ca="Chọn True để xem toàn bộ danh bạ các kênh và lệnh trong Studio (mặc định: chỉ kênh hiện tại)"
        )
        async def lenh_cmd(
            interaction: discord.Interaction,
            xem_tat_ca: bool = False,
        ) -> None:
            await interaction.response.defer(ephemeral=True)
            embed = self.build_lenh_embed(interaction, xem_tat_ca=xem_tat_ca)
            await interaction.followup.send(embed=embed, ephemeral=True)

        # 19. /growth-chart (Scoped to #📊│thong-ke-kenh)
        @self.tree.command(
            name="growth-chart",
            description="Vẽ biểu đồ PNG tăng trưởng Subscribers & Lượt xem kênh trong 7 ngày hoặc 30 ngày qua.",
        )
        @app_commands.describe(
            khoang_thoi_gian="Chọn khung thời gian biểu đồ (7 ngày hoặc 30 ngày)"
        )
        @app_commands.choices(
            khoang_thoi_gian=[
                app_commands.Choice(name="7 ngày qua", value=7),
                app_commands.Choice(name="30 ngày qua", value=30),
            ]
        )
        async def growth_chart_cmd(
            interaction: discord.Interaction,
            khoang_thoi_gian: Optional[app_commands.Choice[int]] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "growth-chart"):
                return
            await interaction.response.defer(ephemeral=False)
            chosen_days = int(khoang_thoi_gian.value) if khoang_thoi_gian else 7
            try:
                chart_path, embed, view = await self.build_growth_chart_response(
                    days=chosen_days
                )
                await interaction.followup.send(
                    embed=embed,
                    file=discord.File(str(chart_path), filename=chart_path.name),
                    view=view,
                )
            except Exception as exc:
                logger.exception("/growth-chart command failed")
                diag = capture_api_exception(
                    exc,
                    stage="GROWTH CHART (/growth-chart)",
                    default_api_name="GrowthChartRenderer",
                )
                await interaction.followup.send(
                    embed=format_api_error_embed(diag.stage, diag),
                    view=DiagnosticActionView(
                        traceback_text=diag.traceback_text,
                        settings=self.settings,
                        db=self.db,
                    ),
                )

        # 20. /check-spikes (Scoped to #📊│thong-ke-kenh)
        @self.tree.command(
            name="check-spikes",
            description="Kiểm tra ngay các video mới đăng (<=72h) có đang cắn đề xuất vượt >=2.5x trung bình kênh.",
        )
        async def check_spikes_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "check-spikes"):
                return
            await interaction.response.defer(ephemeral=False)
            await self.handle_interactive_check_spikes(interaction)

        # 21. /competitor-scan (Scoped to #🕵️│soi-doi-thu)
        @self.tree.command(
            name="competitor-scan",
            description="Tự động soi 5 video đối thủ mới đăng cùng bộ tag ngách Chúa Jesus & gợi ý góc làm tốt hơn.",
        )
        async def competitor_scan_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "competitor-scan"):
                return
            await interaction.response.defer(ephemeral=False)
            await self.handle_interactive_competitor_scan(interaction)

        # 22. /watchlist-add (Scoped to #🕵️│soi-doi-thu)
        @self.tree.command(
            name="watchlist-add",
            description="Ghim kênh đối thủ (tối đa 5 kênh) để tự động theo dõi video mới qua RSS (0 quota).",
        )
        @app_commands.describe(
            kenh="Link kênh YouTube, @handle hoặc mã UC... (ví dụ: @GraceForPurpose)"
        )
        async def watchlist_add_cmd(
            interaction: discord.Interaction,
            kenh: str,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "watchlist-add"):
                return
            await interaction.response.defer(ephemeral=False)
            try:
                res = await self.watchlist.add_channel_to_watchlist(kenh)
                embed = build_watchlist_added_embed(res, tz_name=self.settings.timezone)
                await interaction.followup.send(embed=embed)
            except (WatchlistLimitError, WatchlistError) as w_exc:
                await interaction.followup.send(f"⚠️ {w_exc}")
            except Exception as exc:
                logger.exception("/watchlist-add failed")
                diag = capture_api_exception(
                    exc,
                    stage="WATCHLIST ADD (/watchlist-add)",
                    default_api_name="YouTube RSS Watchlist",
                )
                await interaction.followup.send(embed=format_api_error_embed(diag.stage, diag))

        # 23. /watchlist-list (Scoped to #🕵️│soi-doi-thu)
        @self.tree.command(
            name="watchlist-list",
            description="Xem danh sách các kênh đang ghim trong Watchlist, giờ quét gần nhất & video mới nhất.",
        )
        async def watchlist_list_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "watchlist-list"):
                return
            await interaction.response.defer(ephemeral=False)
            rows = await self.watchlist.list_channels_with_latest()
            embed = build_watchlist_list_embed(
                rows,
                max_channels=int(self.settings.watchlist_max_channels),
                poll_hours=int(self.settings.watchlist_poll_interval_hours),
                tz_name=self.settings.timezone,
            )
            await interaction.followup.send(embed=embed)

        # 24. /watchlist-remove (Scoped to #🕵️│soi-doi-thu)
        @self.tree.command(
            name="watchlist-remove",
            description="Gỡ một kênh khỏi danh sách theo dõi Watchlist.",
        )
        @app_commands.describe(
            kenh="Nhập @handle, tên kênh hoặc mã UC... cần gỡ khỏi Watchlist"
        )
        async def watchlist_remove_cmd(
            interaction: discord.Interaction,
            kenh: str,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "watchlist-remove"):
                return
            await interaction.response.defer(ephemeral=False)
            removed = await self.db.remove_watchlist_channel(kenh)
            if removed is None:
                await interaction.followup.send(
                    f"⚠️ Không tìm thấy kênh nào khớp với `{kenh}` trong Watchlist. Dùng `/watchlist-list` để xem danh sách."
                )
                return
            rem_list = await self.db.list_watchlist_channels(active_only=True)
            await interaction.followup.send(
                f"🗑️ Đã gỡ kênh **{removed.get('channel_title') or removed['channel_id']}** (`{removed['channel_id']}`) khỏi Watchlist. "
                f"Hiện còn **`{len(rem_list)}/{self.settings.watchlist_max_channels}`** kênh đang theo dõi."
            )

        # 25. /watchlist-check (Scoped to #🕵️│soi-doi-thu)
        @self.tree.command(
            name="watchlist-check",
            description="Quét ngay RSS feed của toàn bộ kênh trong Watchlist (0 YouTube Data API quota).",
        )
        async def watchlist_check_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "watchlist-check"):
                return
            await interaction.response.defer(ephemeral=False)
            await self.handle_interactive_watchlist_check(interaction)

        # 26. /series-create (Scoped to #💡│y-tuong-moi)
        @self.tree.command(
            name="series-create",
            description="Tạo chuỗi video nhiều tập (2–14 tập) có mạch nối Kinh Thánh, recap tập trước & Autopilot.",
        )
        @app_commands.describe(
            chu_de="Chủ đề chuỗi (tiếng Anh hoặc tiếng Việt, ví dụ: 7 Days of Psalms for Peace)",
            so_tap="Tổng số tập của chuỗi (từ 2 đến 14 tập, mặc định 7)",
            dinh_dang="Định dạng video của cả chuỗi (LONG_FORM 16:9 hoặc SHORTS 9:16)",
            auto_autopilot="Cho phép Autopilot tự động sản xuất lần lượt từng tập đúng lịch (mặc định: True)",
        )
        @app_commands.choices(
            dinh_dang=[
                app_commands.Choice(name="🎬 LONG_FORM (16:9, 7–15 phút)", value="LONG_FORM"),
                app_commands.Choice(name="📱 SHORTS (9:16, < 59 giây)", value="SHORTS"),
            ]
        )
        async def series_create_cmd(
            interaction: discord.Interaction,
            chu_de: str,
            so_tap: app_commands.Range[int, 2, 14] = 7,
            dinh_dang: Optional[app_commands.Choice[str]] = None,
            auto_autopilot: bool = True,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "series-create"):
                return
            await interaction.response.defer(ephemeral=False)
            chosen_fmt = dinh_dang.value if dinh_dang else "LONG_FORM"
            try:
                series = await self.series_engine.create_series(
                    theme_input=chu_de,
                    total_episodes=int(so_tap),
                    fmt=chosen_fmt,
                    autopilot_enabled=bool(auto_autopilot),
                )
                await interaction.followup.send(embed=build_series_created_embed(series))
            except Exception as exc:
                logger.exception("/series-create failed")
                diag = capture_api_exception(
                    exc,
                    stage="SERIES CREATE (/series-create)",
                    default_api_name=f"{self.settings.llm_provider.upper()} LLM",
                )
                await interaction.followup.send(embed=format_api_error_embed(diag.stage, diag))

        # 27. /series-status (Scoped to #💡│y-tuong-moi)
        @self.tree.command(
            name="series-status",
            description="Xem tiến độ các chuỗi video nhiều tập đang chạy, tạm dừng hoặc đã hoàn thành.",
        )
        async def series_status_cmd(interaction: discord.Interaction) -> None:
            if not await self.enforce_channel_scope(interaction, "series-status"):
                return
            await interaction.response.defer(ephemeral=False)
            series_rows = await self.db.list_content_series(limit=10)
            await interaction.followup.send(embed=build_series_status_embed(series_rows))

        # 28. /series-next (Scoped to #💡│y-tuong-moi)
        @self.tree.command(
            name="series-next",
            description="Dựng ngay tập tiếp theo (PLANNED) của chuỗi kèm recap nối mạch từ tập trước.",
        )
        @app_commands.describe(
            series_id="Mã chuỗi ser_... (bỏ trống để tự chọn chuỗi ACTIVE ưu tiên nhất)"
        )
        async def series_next_cmd(
            interaction: discord.Interaction,
            series_id: Optional[str] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "series-next"):
                return
            await interaction.response.defer(ephemeral=False)
            await self.launch_next_series_episode(interaction, series_id=series_id)

        # 29. /series-toggle (Scoped to #💡│y-tuong-moi)
        @self.tree.command(
            name="series-toggle",
            description="Bật/tắt chuỗi nhiều tập (ACTIVE / PAUSED) hoặc bật/tắt tự động chạy cùng Autopilot.",
        )
        @app_commands.describe(
            series_id="Mã chuỗi ser_... (xem trong /series-status)",
            trang_thai="Chọn trạng thái áp dụng cho chuỗi",
        )
        @app_commands.choices(
            trang_thai=[
                app_commands.Choice(name="🟢 ACTIVE (Tiếp tục chạy chuỗi)", value="ACTIVE"),
                app_commands.Choice(name="⏸️ PAUSED (Tạm dừng chuỗi)", value="PAUSED"),
                app_commands.Choice(name="🤖 AUTOPILOT_ON (Bật tự chạy cùng Autopilot)", value="AUTOPILOT_ON"),
                app_commands.Choice(name="✋ AUTOPILOT_OFF (Chỉ dựng tay qua /series-next)", value="AUTOPILOT_OFF"),
            ]
        )
        async def series_toggle_cmd(
            interaction: discord.Interaction,
            series_id: str,
            trang_thai: app_commands.Choice[str],
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "series-toggle"):
                return
            await interaction.response.defer(ephemeral=False)
            try:
                updated = await self.series_engine.toggle_series(
                    series_id=series_id,
                    action=trang_thai.value,
                )
                auto_lbl = "BẬT" if int(updated.get("autopilot_enabled") or 0) else "TẮT"
                await interaction.followup.send(
                    content=(
                        f"✅ Đã cập nhật chuỗi **`{updated['series_id']}`** — **{updated['title_en']}**:\n"
                        f"• Trạng thái: **`{updated['status']}`** • Autopilot: **`{auto_lbl}`**"
                    ),
                    embed=build_series_status_embed([updated]),
                )
            except SeriesEngineError as s_exc:
                await interaction.followup.send(f"⚠️ {s_exc}")

        # 30. /policy-check (Scoped to #📜│chinh-sach-yt)
        @self.tree.command(
            name="policy-check",
            description="Kiểm thử Cổng Kiểm Duyệt YPP & Chống Vàng Tiền (🟢/🟡/🔴 + gợi ý viết lại an toàn).",
        )
        @app_commands.describe(
            tieu_de="Tiêu đề video tiếng Anh cần kiểm tra YPP / trùng lặp",
            noi_dung="Đoạn lời bình (narration) hoặc mô tả ảnh (image prompt) cần kiểm tra (tùy chọn)",
        )
        async def policy_check_cmd(
            interaction: discord.Interaction,
            tieu_de: str,
            noi_dung: Optional[str] = None,
        ) -> None:
            if not await self.enforce_channel_scope(interaction, "policy-check"):
                return
            await interaction.response.defer(ephemeral=False)
            ch = await self._resolve_active_channel()
            ch_id = int(ch["id"]) if ch else None
            body_txt = (noi_dung or "").strip()
            draft_payload: dict[str, Any] = {
                "title": tieu_de.strip(),
                "description": body_txt,
                "scenes": (
                    [{"text": body_txt, "image_prompt": body_txt}] if body_txt else []
                ),
            }
            verdict = await self.policy_guard.audit_and_sanitize_draft(
                draft_payload,
                job_id="manual_check",
                stage="manual_check",
                channel_id=ch_id,
                use_llm=True,
                persist_log=True,
            )
            embed = build_policy_check_embed(
                verdict,
                original_title=tieu_de.strip(),
                original_content=body_txt,
            )
            await interaction.followup.send(embed=embed)


def create_bot(
    *,
    settings: Optional[Settings] = None,
    db: Optional[Database] = None,
    scheduler: Optional["AgentBackgroundScheduler"] = None,
) -> YTAgentBot:
    """Instantiate configured YTAgentBot."""
    return YTAgentBot(settings=settings, db=db, scheduler=scheduler)

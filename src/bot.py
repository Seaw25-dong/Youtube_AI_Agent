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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

import discord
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
from src.config import Settings, get_settings
from src.db import DAILY_QUOTA_GUARD_LIMIT, Database, get_db
from src.integrations.gdrive_client import GDriveClient
from src.integrations.google_oauth import GoogleOAuthManager, OAuthFlowError
from src.integrations.llm_client import LLMClient
from src.integrations.youtube_client import YouTubeClient
from src.security import SecurityConfigError
from src.slot_calculator import calculate_next_slots, parse_iso_utc, validate_slot_gap
from src.video_pipeline import VideoFormat, VideoPipeline, format_pipeline_progress

if TYPE_CHECKING:
    from src.scheduler import AgentBackgroundScheduler

logger = logging.getLogger(__name__)

VALID_DAYS = {"MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"}
TIME_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def _parse_list_input(raw: str) -> list[str]:
    """Parse either JSON array '["MON", "WED"]' or comma-separated 'MON, WED'."""
    stripped = raw.strip()
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON list.")
        return [str(x).strip() for x in parsed if str(x).strip()]
    return [part.strip().strip("\"'") for part in stripped.split(",") if part.strip()]


def parse_publish_at_to_utc(raw: str) -> tuple[datetime, str]:
    """Parse 'YYYY-MM-DD HH:MM' (local tz) or ISO-8601 into UTC datetime + ISO Z string."""
    cleaned = raw.strip()
    local_tz = datetime.now().astimezone().tzinfo or timezone.utc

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
) -> discord.Embed:
    qa_passed = bool(qa_report.get("passed"))
    color = discord.Color.gold()
    if state_label == "APPROVED":
        color = discord.Color.green()
    elif state_label == "CANCELLED":
        color = discord.Color.red()
    elif not qa_passed:
        color = discord.Color.orange()

    embed = discord.Embed(
        title=f"🎬 {storyboard.get('title', job_id)}",
        description=(storyboard.get("description") or "")[:350],
        color=color,
    )
    embed.add_field(name="Job ID", value=f"`{job_id}` (v{version})", inline=True)
    embed.add_field(name="Định dạng", value=f"`{video_format}`", inline=True)
    embed.add_field(name="Trạng thái", value=f"`{state_label}`", inline=True)

    dur = qa_report.get("duration_sec", 0)
    size_mb = qa_report.get("file_size_mb", 0)
    res = f"{qa_report.get('width', 0)}x{qa_report.get('height', 0)}"
    embed.add_field(
        name="Thông số Video",
        value=f"`{dur}s` | `{res}` | `{size_mb} MB`",
        inline=True,
    )

    lufs = qa_report.get("integrated_lufs", -14.0)
    qa_badge = "✅ PASS" if qa_passed else "⚠️ CẢNH BÁO"
    issues = qa_report.get("issues") or []
    qa_text = f"**{qa_badge}** (`{lufs} LUFS`)"
    if issues:
        qa_text += f"\n_{'; '.join(issues)}_"
    embed.add_field(name="Auto QA", value=qa_text, inline=True)

    embed.add_field(
        name="Sửa đổi (Auto / Human)",
        value=f"`{auto_rev_count}` / `{human_rev_count}`",
        inline=True,
    )
    embed.add_field(name="🎨 Hình ảnh", value=f"`{stock_summary}`", inline=False)
    embed.set_footer(
        text="Bước 1: Xem video trực tiếp ở trên -> Bấm Phê duyệt để tải lên Google Drive."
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
    template=r"ytjob:(?P<action>approve|revise|cancel):(?P<job_id>vid_[0-9a-f]+)",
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
                    stock_summary=req.get("stock_summary", "N/A"),
                    human_rev_count=int(job["human_rev_count"]),
                    auto_rev_count=int(job["auto_rev_count"]),
                    state_label="CANCELLED",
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
                        stock_summary=req.get("stock_summary", "N/A"),
                        human_rev_count=int(job["human_rev_count"]),
                        auto_rev_count=int(job["auto_rev_count"]),
                        state_label="APPROVED",
                    )
                    try:
                        await interaction.message.edit(embed=approved_embed, view=None)
                    except Exception:
                        pass

                folder_link = drive_info["folder_link"]
                next_slots = await bot.get_next_channel_slots(
                    int(job["channel_id"]), count=1
                )
                slot_hint = (
                    f"\n💡 _Khung giờ trống gợi ý tiếp theo: `{next_slots[0].strftime('%Y-%m-%d %H:%M')}` (hoặc dùng `publish_at:auto`)_"
                    if next_slots
                    else ""
                )
                await status_msg.edit(
                    content=(
                        f"✅ **Đã phê duyệt & tải lên Google Drive thành công!**\n"
                        f"📂 Link Drive: [Xem thư mục]({folder_link})\n"
                        f"👉 Để lên lịch đăng YouTube, hãy gõ:\n"
                        f"`/schedule-vid job_id:{self.job_id} publish_at:YYYY-MM-DD HH:MM`"
                        f"{slot_hint}"
                    )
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


async def generate_ideas_embed_and_view(
    interaction: discord.Interaction,
    channel_id: int,
    excluded_ideas: Optional[list[str]] = None,
    *,
    count: int = 4,
    focus: Optional[str] = None,
    is_regenerate: bool = False,
) -> tuple[discord.Embed, discord.ui.View]:
    """Query youtube_videos history, prompt LLM for distinct ideas, and build Embed + IdeasView."""
    target_count = max(1, min(int(count), 4))
    bot = interaction.client
    if not isinstance(bot, YTAgentBot):
        raise RuntimeError("Bot client is not initialized.")

    ch = await bot.db.get_channel(channel_id)
    if ch is None:
        raise RuntimeError(f"Channel #{channel_id} not found in SQLite.")

    history_rows = await bot.db.list_channel_video_history(channel_id, limit=50)
    if not history_rows:
        try:
            yt = YouTubeClient(
                channel_id=channel_id, settings=bot.settings, db=bot.db
            )
            await yt.sync_recent_videos_to_db(max_results=25)
            history_rows = await bot.db.list_channel_video_history(
                channel_id, limit=50
            )
        except Exception as exc:
            logger.debug("Channel video sync during suggest-ideas skipped: %s", exc)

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
    existing_titles_str = (
        "\n".join(existing_entries) if existing_entries else "(No uploaded videos cached yet)"
    )
    focus_block = f"\nOptional user focus/theme hint: {focus}" if focus else ""

    regenerate_block = ""
    if is_regenerate or accumulated_excluded:
        prev_str = (
            "\n".join(f"- {p}" for p in accumulated_excluded[-24:])
            if accumulated_excluded
            else "(previous batch)"
        )
        regenerate_block = (
            f"\n\nUser clicked REGENERATE. Generate {target_count} ENTIRELY NEW, completely different ideas "
            "from previous suggestions:\n"
            f"{prev_str}"
        )

    variation_seed = uuid.uuid4().hex[:8]
    prompt = f"""You are an expert YouTube content strategist for the channel '{ch_name}' ({ch_handle}).
EXISTING_VIDEOS_DO_NOT_REPEAT — Here are the videos already on this channel:
{existing_titles_str}

CRITICAL: DO NOT repeat any existing topics, titles, or exact themes. Each idea must explore a distinct spiritual, wisdom, or biblical angle (e.g., 1 morning blessing, 1 life crisis/encouragement, 1 deep biblical wisdom, 1 prayer/faith breakthrough).
Ensure diverse emotional hooks, varying audio/visual prompts, and fresh script concepts.{focus_block}{regenerate_block}

Creative variation seed: {variation_seed}
Propose EXACTLY {target_count} distinct ideas. Return ONLY a valid JSON object matching this schema:
{{
  "ideas": [
    {{
      "angle": "Morning Blessing | Life Encouragement | Biblical Wisdom | Prayer Breakthrough",
      "title": "Fresh, high-retention video title",
      "format": "SHORTS",
      "hook": "Compelling 1-sentence emotional opening hook + atmospheric visual & audio cue"
    }}
  ]
}}"""

    llm = LLMClient(settings=bot.settings)
    data = await llm.generate_json(
        prompt,
        temperature=0.88 if is_regenerate else 0.82,
        max_tokens=1400,
    )
    ideas = [
        i
        for i in (data.get("ideas") or [])
        if isinstance(i, dict) and str(i.get("title") or "").strip()
    ][:target_count]
    if not ideas:
        raise RuntimeError("LLM did not return valid video ideas.")

    new_titles = [str(i["title"]).strip() for i in ideas]
    bot.record_recent_suggestions(channel_id, new_titles)
    next_excluded = list(accumulated_excluded)
    for nt in new_titles:
        if nt not in next_excluded:
            next_excluded.append(nt)

    regen_badge = " (Đã tạo mới 🔄)" if is_regenerate else ""
    embed = discord.Embed(
        title=f"💡 Gợi ý ý tưởng mới cho kênh {ch_name}{regen_badge}",
        description=(
            "Bấm **`🎬 Tạo #1`–`#4`** để dựng video ngay vào Thread riêng, "
            "hoặc bấm **`🔄 Tạo lại (Regenerate)`** để đổi 4 góc nhìn hoàn toàn mới:"
        ),
        color=discord.Color.purple(),
    )
    for idx, idea in enumerate(ideas, start=1):
        fmt = str(idea.get("format") or "SHORTS").upper()
        angle = str(idea.get("angle") or "").strip()
        angle_prefix = f"_{angle}_ — " if angle else ""
        embed.add_field(
            name=f"#{idx} [{fmt}] {idea['title']}",
            value=f"{angle_prefix}{str(idea.get('hook') or 'Tạo video tự động')}"[:340],
            inline=False,
        )
    embed.set_footer(
        text=f"Đã đối chiếu chống trùng với {len(existing_entries)} video trên kênh & {len(accumulated_excluded)} ý tưởng trước đó."
    )

    view = IdeasView(
        bot=bot,
        channel_id=channel_id,
        ideas=ideas,
        excluded_ideas=next_excluded[-32:],
        count=target_count,
        focus=focus,
    )
    return embed, view


class IdeasView(discord.ui.View):
    """Interactive view with 🎬 Tạo #1..#4 buttons and 🔄 Tạo lại (Regenerate)."""

    def __init__(
        self,
        *,
        bot: "YTAgentBot",
        channel_id: int,
        ideas: list[dict[str, Any]],
        excluded_ideas: Optional[list[str]] = None,
        count: int = 4,
        focus: Optional[str] = None,
    ) -> None:
        super().__init__(timeout=900.0)
        self.bot = bot
        self.channel_id = channel_id
        self.count = max(1, min(int(count), 4))
        self.ideas = ideas[: self.count]
        self.excluded_ideas = list(excluded_ideas or [])
        self.focus = focus

        for idx, idea in enumerate(self.ideas, start=1):
            btn = discord.ui.Button(
                label=f"🎬 Tạo #{idx}",
                style=discord.ButtonStyle.primary,
                custom_id=f"create_idea_{idx}_{uuid.uuid4().hex[:6]}",
                row=0,
            )
            btn.callback = self._make_create_callback(idea)  # type: ignore[method-assign]
            self.add_item(btn)

        regen_btn = discord.ui.Button(
            label="🔄 Tạo lại (Regenerate)",
            style=discord.ButtonStyle.secondary,
            custom_id="regenerate_ideas",
            row=1,
        )
        regen_btn.callback = self._on_regenerate  # type: ignore[method-assign]
        self.add_item(regen_btn)

    def _make_create_callback(self, idea: dict[str, Any]):
        async def _cb(interaction: discord.Interaction) -> None:
            topic = str(idea.get("title") or idea.get("topic") or "New Video").strip()
            fmt_raw = str(idea.get("format") or "SHORTS").upper()
            fmt: VideoFormat = "LONG_FORM" if "LONG" in fmt_raw else "SHORTS"
            angle = str(idea.get("angle") or "").strip()
            hook = str(idea.get("hook") or "").strip()
            notes_parts = [p for p in (f"Angle: {angle}" if angle else "", hook) if p]
            await self.bot.start_make_vid_interaction(
                interaction=interaction,
                topic=topic,
                video_format=fmt,
                notes=" | ".join(notes_parts) or None,
                channel_id=self.channel_id,
            )

        return _cb

    async def _on_regenerate(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        try:
            new_embed, new_view = await generate_ideas_embed_and_view(
                interaction,
                self.channel_id,
                excluded_ideas=self.excluded_ideas,
                count=self.count,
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
            logger.exception("Failed to regenerate ideas")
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
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._recent_suggested_titles: dict[int, list[str]] = {}

        intents = discord.Intents.default()
        super().__init__(
            command_prefix=commands.when_mentioned,
            intents=intents,
            help_command=None,
        )
        self._register_slash_commands()

    async def setup_hook(self) -> None:
        """Initialize SQLite schema, register persistent DynamicItems, and sync commands."""
        self.settings.ensure_data_dir()
        self.settings.ensure_scratch_dir()
        await self.db.init_db()
        self.add_dynamic_items(JobActionDynamicButton)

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

    async def on_ready(self) -> None:
        if self.user is not None:
            logger.info("Discord Bot online as %s (id=%s)", self.user, self.user.id)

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

    async def start_make_vid_interaction(
        self,
        *,
        interaction: discord.Interaction,
        topic: str,
        video_format: VideoFormat,
        notes: Optional[str],
        channel_id: Optional[int] = None,
    ) -> None:
        await interaction.response.defer(ephemeral=False)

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
        topic_preview = topic.strip()[:42]
        thread_name = f"🎬 [{job_id}] {topic_preview}..."

        starter_msg = await interaction.followup.send(
            f"🎬 **Khởi tạo tiến trình tạo video `{job_id}`** cho kênh **{ch['name']}**\n"
            f"- **Chủ đề:** {topic}\n"
            f"- **Định dạng:** `{video_format}`",
            wait=True,
        )

        target_thread: discord.abc.Messageable = starter_msg.channel
        thread_id_str: Optional[str] = None

        if isinstance(interaction.channel, discord.TextChannel):
            try:
                created_thread = await interaction.channel.create_thread(
                    name=thread_name[:98],
                    message=discord.Object(id=starter_msg.id),
                    auto_archive_duration=1440,
                )
                target_thread = created_thread
                thread_id_str = str(created_thread.id)
            except Exception:
                try:
                    created_thread = await interaction.channel.create_thread(
                        name=thread_name[:98],
                        type=discord.ChannelType.public_thread,
                        auto_archive_duration=1440,
                    )
                    target_thread = created_thread
                    thread_id_str = str(created_thread.id)
                except Exception as exc2:
                    logger.warning("Fallback to current channel (thread creation error: %s)", exc2)
                    thread_id_str = str(interaction.channel.id)
        elif isinstance(interaction.channel, discord.Thread):
            target_thread = interaction.channel
            thread_id_str = str(interaction.channel.id)

        await self.db.create_video_job(
            job_id=job_id,
            channel_id=resolved_channel_id,
            discord_thread_id=thread_id_str,
            video_format=video_format,
            request_data={
                "topic": topic,
                "notes": notes,
                "requested_by": str(interaction.user),
            },
            state="RUNNING",
        )

        self.spawn_job_pipeline(
            thread=target_thread,
            job_id=job_id,
            channel_id=resolved_channel_id,
            topic=topic,
            video_format=video_format,
            notes=notes,
            revision_feedback=None,
            version=1,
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
                )

                # Optional single automatic QA self-heal if Shorts exceeded 59s
                if not result.qa_report.get("passed") and auto_rev == 0:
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
                    )

                existing_job = await self.db.get_video_job(job_id)
                prev_req = dict((existing_job or {}).get("request") or {})
                vis_sum = result.visual_summary or result.stock_summary
                prev_req.update(
                    {
                        "topic": topic,
                        "notes": notes,
                        "storyboard": result.storyboard,
                        "qa_report": result.qa_report,
                        "visual_summary": vis_sum,
                        "stock_summary": vis_sum,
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

                try:
                    await progress_msg.edit(
                        content=(
                            f"✅ **Hoàn tất dựng video `{job_id}` (v{version})!**\n"
                            "📝 ~~Viết kịch bản~~ ➔ 🎙️ ~~Thu giọng AI~~ ➔ 🎨 ~~Sinh ảnh AI / Ken Burns~~ ➔ ⚡ ~~FFmpeg Render~~ ➔ 🔍 **Auto QA hoàn tất**"
                        )
                    )
                except Exception:
                    pass

                # Direct Discord Upload (NO Google Drive upload yet!)
                await thread.send(
                    content=(
                        "🎞️ **BẢN NHÁP VIDEO ĐÃ HOÀN THÀNH — CHỜ BẠN DUYỆT**\n"
                        "*Xem trực tiếp trên điện thoại, chưa tốn dung lượng Drive.*"
                    ),
                    file=discord.File(
                        str(result.discord_video_path),
                        filename=f"{job_id}_v{version}.mp4",
                    ),
                )

                embed = _build_approval_embed(
                    job_id=job_id,
                    version=version,
                    video_format=video_format,
                    storyboard=result.storyboard,
                    qa_report=result.qa_report,
                    stock_summary=result.stock_summary,
                    human_rev_count=human_rev,
                    auto_rev_count=total_auto_rev,
                    state_label="AWAITING_APPROVAL",
                )
                await thread.send(embed=embed, view=build_approval_view(job_id))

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
            await interaction.response.defer(ephemeral=True)
            latency_ms = round(self.latency * 1000)
            db_health = await self.db.health_check()
            scratch_dir = self.settings.ensure_scratch_dir()

            embed = discord.Embed(
                title="YouTube Automation Agent (Mobile-Lite v1.1)",
                color=discord.Color.green() if db_health["ok"] else discord.Color.red(),
            )
            embed.add_field(
                name="Discord Latency", value=f"`{latency_ms} ms`", inline=True
            )
            embed.add_field(
                name="Runtime",
                value=f"`Python {platform.python_version()} ({platform.machine()})`",
                inline=True,
            )
            embed.add_field(
                name="Providers",
                value=(
                    f"LLM: `{self.settings.llm_provider}`\n"
                    f"Visual: `{self.settings.visual_mode}` (`{self.settings.gemini_image_model}`)\n"
                    f"TTS: `{self.settings.tts_provider}`"
                ),
                inline=True,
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
            await interaction.followup.send(embed=embed, ephemeral=True)

        @self.tree.command(
            name="check-apis",
            description="Kiểm tra trực tiếp toàn bộ kết nối API (SQLite, Gemini, Pixabay, Edge-TTS, Drive, YouTube).",
        )
        async def check_apis_cmd(interaction: discord.Interaction) -> None:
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

            c_info = sync_res["channel"]
            embed = discord.Embed(
                title=f"🔄 Đã đồng bộ kênh {c_info['title']}",
                color=discord.Color.green(),
            )
            embed.add_field(
                name="Subscribers / Tổng Video",
                value=f"`{c_info['subscriber_count']:,}` / `{c_info['video_count']:,}`",
                inline=True,
            )
            embed.add_field(
                name="Đã lưu vào youtube_videos",
                value=f"`{sync_res['videos_synced']}` video (`{sync_res['scheduled_videos']}` hẹn giờ)",
                inline=True,
            )
            recent = sync_res.get("recent_videos") or []
            if recent:
                lines = [
                    f"• `{v['youtube_video_id']}` [`{v['privacy_status']}` | `{v['views']:,} views`] _{v['title'][:46]}_"
                    for v in recent
                ]
                embed.add_field(
                    name="5 Video mới nhất",
                    value="\n".join(lines)[:1000],
                    inline=False,
                )
            await interaction.followup.send(embed=embed)

        @self.tree.command(
            name="channel-list",
            description="Xem danh sách các kênh YouTube đã liên kết, thư mục Drive và chính sách lịch đăng.",
        )
        async def channel_list_cmd(interaction: discord.Interaction) -> None:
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
                color=discord.Color.blue(),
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
            description="Bước 1: Tạo video nháp và gửi trực tiếp lên Thread Discord để xem & duyệt.",
        )
        @app_commands.describe(
            topic="Chủ đề hoặc ý tưởng video cần tạo",
            format="SHORTS (9:16 <= 59s) hoặc LONG_FORM (16:9)",
            notes="Ghi chú thêm về phong cách, ngôn ngữ, giọng điệu (tùy chọn)",
        )
        async def make_vid_cmd(
            interaction: discord.Interaction,
            topic: str,
            format: Literal["SHORTS", "LONG_FORM"] = "SHORTS",
            notes: Optional[str] = None,
        ) -> None:
            await self.start_make_vid_interaction(
                interaction=interaction,
                topic=topic,
                video_format=format,
                notes=notes,
            )

        # 2. /schedule-vid
        @self.tree.command(
            name="schedule-vid",
            description="Bước 2: Tải video ĐÃ PHÊ DUYỆT lên YouTube ở chế độ hẹn giờ phát hành.",
        )
        @app_commands.describe(
            job_id="Mã job đã APPROVED (ví dụ: vid_a1b2c3)",
            publish_at="Thời điểm phát hành: 'YYYY-MM-DD HH:MM', ISO-8601, hoặc gõ 'auto' để tự chọn khung giờ trống",
            title="Tiêu đề YouTube tùy chỉnh (bỏ trống để dùng tiêu đề kịch bản)",
            description="Mô tả YouTube tùy chỉnh (bỏ trống để dùng mô tả kịch bản)",
        )
        async def schedule_vid_cmd(
            interaction: discord.Interaction,
            job_id: str,
            publish_at: str,
            title: Optional[str] = None,
            description: Optional[str] = None,
        ) -> None:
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

            if publish_at.strip().lower() in ("auto", "next"):
                auto_slots = calculate_next_slots(policy, booked_utc, count=1)
                if not auto_slots:
                    await interaction.followup.send(
                        "❌ Không tìm được khung giờ trống tự động. Hãy nhập cụ thể `YYYY-MM-DD HH:MM`."
                    )
                    return
                publish_dt_utc = auto_slots[0].astimezone(timezone.utc)
                publish_iso_utc = publish_dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            else:
                try:
                    publish_dt_utc, publish_iso_utc = parse_publish_at_to_utc(publish_at)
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
                            f"\n💡 Khung giờ hợp lệ gần nhất: `{suggested[0].strftime('%Y-%m-%d %H:%M')}` (hoặc dùng `publish_at:auto`)."
                            if suggested
                            else ""
                        )
                        await interaction.followup.send(f"⚠️ {gap_err}{sug_txt}")
                        return

            local_paths = job["local_paths"]
            video_file = local_paths.get("video")
            thumb_file = local_paths.get("thumbnail")
            if not video_file or not Path(video_file).is_file():
                await interaction.followup.send(
                    f"❌ Không tìm thấy tệp video cục bộ tại `{video_file}`."
                )
                return

            req = job["request"]
            sb = req.get("storyboard") or {}
            qa = req.get("qa_report") or {}
            final_title = (title or sb.get("title") or req.get("topic") or clean_job_id).strip()
            final_desc = (description or sb.get("description") or final_title).strip()
            tags = sb.get("tags") if isinstance(sb.get("tags"), list) else []
            dur_sec = int(round(float(qa.get("duration_sec") or 0)))

            await self.db.upsert_publish_schedule(
                job_id=clean_job_id,
                channel_id=int(job["channel_id"]),
                publish_at=publish_iso_utc,
                upload_status="UPLOADING",
                verify_status="PENDING",
            )

            try:
                yt_client = YouTubeClient(
                    channel_id=int(job["channel_id"]),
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
                    duration_sec=dur_sec,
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
                    channel_id=int(job["channel_id"]),
                    publish_at=publish_iso_utc,
                    upload_status="FAILED",
                    verify_status="FAILED",
                    last_error=str(diag),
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

            yt_vid_id = upload_res["youtube_video_id"]
            await self.db.upsert_publish_schedule(
                job_id=clean_job_id,
                channel_id=int(job["channel_id"]),
                publish_at=publish_iso_utc,
                youtube_video_id=yt_vid_id,
                upload_status="SCHEDULED",
                verify_status="VERIFIED",
                last_error=None,
            )
            await self.db.update_video_job(
                clean_job_id,
                state="SCHEDULED",
                audit_event=f"Scheduled on YouTube ({yt_vid_id}) for {publish_iso_utc}",
            )

            unix_ts = int(publish_dt_utc.timestamp())
            msg_text = (
                f"🚀 **Đã tải lên & lên lịch xuất bản YouTube thành công!**\n"
                f"- **Job ID:** `{clean_job_id}` ➔ Trạng thái: **`SCHEDULED`**\n"
                f"- **Tiêu đề:** {final_title}\n"
                f"- **Lịch công chiếu:** <t:{unix_ts}:F> (`{publish_iso_utc}`)\n"
                f"- **Thumbnail:** `{upload_res['thumbnail_status']}`\n"
                f"- **YouTube Studio:** [Mở trong YouTube Studio]({upload_res['studio_url']})\n"
                f"- **Link Video:** {upload_res['watch_url']}"
            )
            await interaction.followup.send(msg_text)

            # Notify inside the dedicated job Thread if schedule command was called elsewhere
            thread_id = job.get("discord_thread_id")
            if thread_id and str(interaction.channel_id) != str(thread_id):
                try:
                    ch_obj = self.get_channel(int(thread_id)) or await self.fetch_channel(
                        int(thread_id)
                    )
                    if isinstance(ch_obj, (discord.Thread, discord.TextChannel)):
                        await ch_obj.send(msg_text)
                except Exception as exc:
                    logger.debug("Could not cross-post schedule notice to thread: %s", exc)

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
                    title = (req.get("storyboard") or {}).get("title") or req.get("topic") or j["id"]
                    dur = qa.get("duration_sec", "-")
                    lines.append(
                        f"• `{j['id']}` | **`{j['state']}`** | `{j['format']}` | `{dur}s` | "
                        f"v{j['current_version']} (rev {j['human_rev_count']}) — _{str(title)[:45]}_"
                    )

                embed = discord.Embed(
                    title="📋 Danh sách Video Jobs gần nhất",
                    description="\n".join(lines),
                    color=discord.Color.blurple(),
                )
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
                stock_summary=req.get("stock_summary", "N/A"),
                human_rev_count=int(job["human_rev_count"]),
                auto_rev_count=int(job["auto_rev_count"]),
                state_label=job["state"],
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
            description="Xem danh sách các video đã lên lịch xuất bản lên YouTube.",
        )
        async def schedule_list_cmd(interaction: discord.Interaction) -> None:
            await interaction.response.defer(ephemeral=True)
            schedules = await self.db.list_publish_schedules(limit=15)
            ch = await self._resolve_active_channel()

            embed = discord.Embed(
                title="📅 Lịch xuất bản YouTube sắp tới",
                color=discord.Color.teal(),
            )
            if ch:
                pol = ch.get("schedule_policy") or {}
                next_slots = await self.get_next_channel_slots(int(ch["id"]), count=3)
                next_str = (
                    " • ".join(f"`{s.strftime('%Y-%m-%d %H:%M')}`" for s in next_slots)
                    if next_slots
                    else "`Chưa cấu hình`"
                )
                embed.add_field(
                    name=f"Chính sách kênh ({ch['name']})",
                    value=(
                        f"Ngày: `{pol.get('preferred_days', 'mặc định')}` | "
                        f"Giờ: `{pol.get('preferred_hours', 'mặc định')}` | "
                        f"Min gap: `{pol.get('min_gap_hours', 18)}h`\n"
                        f"Khung giờ trống tiếp theo: {next_str}"
                    ),
                    inline=False,
                )

            if not schedules:
                embed.description = "Chưa có video nào trong danh sách hẹn giờ (`/schedule-vid`)."
            else:
                lines: list[str] = []
                for s in schedules:
                    vid_id = s.get("youtube_video_id")
                    yt_part = (
                        f"[`{vid_id}`](https://studio.youtube.com/video/{vid_id}/edit)"
                        if vid_id
                        else "`chờ tải`"
                    )
                    lines.append(
                        f"• **`{s['publish_at']}`** — `{s['job_id']}` ({yt_part}) "
                        f"[`{s['upload_status']}`] _{str(s.get('title', ''))[:42]}_"
                    )
                embed.description = "\n".join(lines)

            await interaction.followup.send(embed=embed, ephemeral=True)

        # 6. /quota-status
        @self.tree.command(
            name="quota-status",
            description="Kiểm tra hạn mức YouTube Data API v3 sử dụng trong ngày (Quota Guard 9,000 units).",
        )
        async def quota_status_cmd(interaction: discord.Interaction) -> None:
            await interaction.response.defer(ephemeral=True)
            q = await self.db.get_daily_quota()
            used = int(q["units_used"])
            guard = int(q["guard_limit"])
            remaining = int(q["remaining_guard"])
            pct = min(100.0, (used / guard) * 100.0) if guard else 0.0
            filled = int(round((pct / 100.0) * 16))
            bar = "█" * filled + "░" * (16 - filled)
            est_uploads_left = remaining // 1650

            color = (
                discord.Color.green()
                if pct < 70
                else (discord.Color.orange() if pct < 90 else discord.Color.red())
            )
            embed = discord.Embed(
                title=f"🛡️ YouTube API Quota Guard ({q['date']} UTC)",
                description=f"`[{bar}] {pct:.1f}%`",
                color=color,
            )
            embed.add_field(
                name="Đã dùng hôm nay",
                value=f"**`{used:,}`** / `{guard:,}` units _(Trần Google: 10,000)_",
                inline=False,
            )
            embed.add_field(
                name="Hạn mức an toàn còn lại",
                value=f"`{remaining:,} units` (~**{est_uploads_left}** lượt tải video + thumbnail)",
                inline=False,
            )
            embed.set_footer(
                text="Chi phí tham khảo: videos.insert = 1,600 units | thumbnails.set = 50 units | channels.list = 1 unit"
            )
            await interaction.followup.send(embed=embed, ephemeral=True)

        # 7. /suggest-ideas
        @self.tree.command(
            name="suggest-ideas",
            description="AI phân tích lịch sử kênh YouTube và đề xuất ý tưởng mới kèm nút Tạo & Tạo lại.",
        )
        @app_commands.describe(
            count="Số lượng ý tưởng muốn đề xuất (1 đến 4, mặc định 4)",
            focus="Hướng chủ đề muốn ưu tiên gợi ý (tùy chọn)",
        )
        async def suggest_ideas_cmd(
            interaction: discord.Interaction,
            count: app_commands.Range[int, 1, 4] = 4,
            focus: Optional[str] = None,
        ) -> None:
            await interaction.response.defer(ephemeral=False)
            ch = await self._resolve_active_channel()
            if ch is None:
                await interaction.followup.send(
                    "❌ Chưa có kênh YouTube nào được liên kết. Hãy chạy `/channel-add` trước."
                )
                return

            channel_id = int(ch["id"])
            try:
                embed, view = await generate_ideas_embed_and_view(
                    interaction,
                    channel_id,
                    excluded_ideas=[],
                    count=count,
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


def create_bot(
    *,
    settings: Optional[Settings] = None,
    db: Optional[Database] = None,
    scheduler: Optional["AgentBackgroundScheduler"] = None,
) -> YTAgentBot:
    """Instantiate configured YTAgentBot."""
    return YTAgentBot(settings=settings, db=db, scheduler=scheduler)

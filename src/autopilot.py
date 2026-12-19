"""Autonomous Autopilot Showrunner, 24-48h Buffer Planner, 6-Point Auto-QA & Live Progress Tracker.

Features:
  - `format_vn_schedule_time()` & `resolve_manual_preset_slot()` in `Asia/Ho_Chi_Minh`.
  - `compute_missing_buffer_slots()` maintaining a 24–48h rolling YouTube buffer:
      * 2 SHORTS daily at 07:00 and 19:00 VN time.
      * 1 LONG_FORM (7–15 min) every 2 days at 21:00 VN time.
  - `AutopilotProgressTracker`: 100% lock-free in-memory live progress tracker (7 weighted stages,
    never touches `pipeline_semaphore`) mirrored asynchronously to `autopilot_state["live_progress_json"]`.
  - Mobile safety guards: strict Manual `/make-vid` priority over shared `Semaphore(1)`,
    `termux-battery-status` guard (<25% unplugged -> `DEFERRED_BATTERY`), 6-minute thermal cooldown,
    and 2-failure circuit breaker (`PAUSED`) alerting `#🩺│trang-thai-api`.
  - AI Showrunner + AI Critic (scores 4 Christ-centered ideas, selects #1) + 6-Point Auto-QA gate.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import random
import shutil
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional, Union
from zoneinfo import ZoneInfo

import discord
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

from src.config import Settings, get_settings
from src.db import Database, get_db, utc_now_iso
from src.integrations.gdrive_client import GDriveAPIError, GDriveClient
from src.integrations.llm_client import LLMClient, is_sacred_christian_visual
from src.integrations.youtube_client import YouTubeClient
from src.series_engine import SeriesEngine, build_series_completed_embed
from src.slot_calculator import parse_iso_utc
from src.studio_utils import (
    STUDIO_COLOR_BLUE,
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_COLOR_RED,
    STUDIO_FOOTER_TEXT,
)
from src.trend_watcher import format_trending_signals_for_autopilot
from src.video_pipeline import (
    VideoFormat,
    VideoPipeline,
    _run_cmd,
    contains_vietnamese_text,
    find_storyboard_vietnamese_violations,
    get_active_manual_job_id,
    is_pipeline_busy,
)

logger = logging.getLogger(__name__)

AutopilotTopState = Literal[
    "OFF",
    "PAUSED",
    "IDLE",
    "WAITING_MANUAL",
    "DEFERRED_BATTERY",
    "COOLDOWN",
    "RUNNING",
]

StageStatus = Literal["PENDING", "ACTIVE", "DONE", "FAILED"]

STUDIO_COLOR_ORANGE = 0xF97316
STUDIO_COLOR_GREY = 0x64748B

VN_WEEKDAY_NAMES: tuple[str, ...] = (
    "Thứ Hai",
    "Thứ Ba",
    "Thứ Tư",
    "Thứ Năm",
    "Thứ Sáu",
    "Thứ Bảy",
    "Chủ Nhật",
)

# 7 weighted stages totaling 100%
AUTOPILOT_STAGE_SPECS: tuple[tuple[str, str, int], ...] = (
    ("stage_1_idea", "Ý tưởng & AI Critic", 5),
    ("stage_2_script", "Kịch bản & Tóm tắt VI", 15),
    ("stage_3_tts", "Giọng Edge-TTS & Phụ đề", 20),
    ("stage_4_images", "Tạo ảnh AI & Kiểm tra nét", 25),
    ("stage_5_render", "Render Full HD 1080p", 20),
    ("stage_6_qa", "Cổng Auto-QA (6 tiêu chí)", 5),
    ("stage_7_publish", "Google Drive & Hẹn giờ YouTube", 10),
)

SLOT_OCCUPIED_TOLERANCE_SEC = 45 * 60  # ±45 minutes


def get_vn_zone(tz_name: str = "Asia/Ho_Chi_Minh") -> ZoneInfo:
    """Resolve configured IANA timezone (default Asia/Ho_Chi_Minh)."""
    try:
        return ZoneInfo((tz_name or "Asia/Ho_Chi_Minh").strip())
    except Exception:
        return ZoneInfo("Asia/Ho_Chi_Minh")


def parse_to_vn_datetime(
    dt_or_iso: Union[str, datetime],
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> tuple[datetime, int]:
    """Convert an ISO-8601 string or datetime into `(vn_datetime, unix_timestamp)`."""
    vn_tz = get_vn_zone(tz_name)
    if isinstance(dt_or_iso, datetime):
        dt_obj = (
            dt_or_iso.replace(tzinfo=timezone.utc)
            if dt_or_iso.tzinfo is None
            else dt_or_iso
        )
    else:
        parsed = parse_iso_utc(str(dt_or_iso or ""))
        if parsed is None:
            raise ValueError(f"Invalid ISO datetime: {dt_or_iso!r}")
        dt_obj = parsed
    vn_dt = dt_obj.astimezone(vn_tz)
    return vn_dt, int(dt_obj.timestamp())


def format_vn_schedule_time(
    dt_or_iso: Union[str, datetime],
    tz_name: str = "Asia/Ho_Chi_Minh",
    *,
    include_countdown: bool = False,
) -> str:
    """Format strictly in Asia/Ho_Chi_Minh as `'07:00 — Thứ Hai, 21/12/2026 (Giờ VN)'`."""
    vn_dt, unix_ts = parse_to_vn_datetime(dt_or_iso, tz_name=tz_name)
    weekday_vn = VN_WEEKDAY_NAMES[vn_dt.weekday()]
    base = f"{vn_dt.strftime('%H:%M')} — {weekday_vn}, {vn_dt.strftime('%d/%m/%Y')} (Giờ VN)"
    if include_countdown:
        return f"{base} (<t:{unix_ts}:R>)"
    return base


def format_vn_schedule_bold_countdown(
    dt_or_iso: Union[str, datetime],
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> str:
    """Return `**07:00 — Thứ Hai, 21/12/2026 (Giờ VN)** • <t:unix:R>`."""
    vn_dt, unix_ts = parse_to_vn_datetime(dt_or_iso, tz_name=tz_name)
    weekday_vn = VN_WEEKDAY_NAMES[vn_dt.weekday()]
    label = f"{vn_dt.strftime('%H:%M')} — {weekday_vn}, {vn_dt.strftime('%d/%m/%Y')} (Giờ VN)"
    return f"**{label}** • <t:{unix_ts}:R>"


def _format_elapsed_vn(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    if mins >= 60:
        hrs, rem_m = divmod(mins, 60)
        return f"{hrs} giờ {rem_m:02d} phút {secs:02d} giây"
    return f"{mins:02d} phút {secs:02d} giây"


def _build_ascii_bar(pct: float, width: int = 20) -> str:
    clamped = max(0.0, min(100.0, float(pct)))
    filled = int(round((clamped / 100.0) * width))
    filled = max(0, min(width, filled))
    return f"[{'█' * filled}{'░' * (width - filled)}] {int(round(clamped))}%"


def _bilingual_heading_short(
    title_en: str, title_vi: Optional[str], max_len: int = 190
) -> str:
    en = (title_en or "").strip()
    vi = (title_vi or "").strip().strip("()").strip()
    if not en:
        return "Đang chọn ý tưởng..."
    if not vi or vi.lower() == en.lower():
        return en if len(en) <= max_len else en[: max_len - 1].rstrip() + "…"
    combined = f"{en} ({vi})"
    if len(combined) <= max_len:
        return combined
    avail = max(16, max_len - 3)
    en_b = max(8, int(avail * 0.56))
    vi_b = max(6, avail - en_b)
    ep = en if len(en) <= en_b else en[: en_b - 1].rstrip() + "…"
    vp = vi if len(vi) <= vi_b else vi[: vi_b - 1].rstrip() + "…"
    return f"{ep} ({vp})"


def resolve_manual_preset_slot(
    *,
    preset_hour: int,
    day_offset: str = "auto",
    occupied_isos: Sequence[str] = (),
    now_dt: Optional[datetime] = None,
    tz_name: str = "Asia/Ho_Chi_Minh",
    min_lead_minutes: int = 20,
    conflict_tolerance_minutes: int = 45,
) -> tuple[datetime, str, bool]:
    """Resolve one of the 9 manual VN preset hours (`7..23`) into `(publish_dt_utc, publish_iso_utc, rolled_over)`.

    If `day_offset` is `'auto'` (or if the requested day's hour is already past, `<20m` away, or occupied
    within `±45m`), picks the earliest future day where `preset_hour:00` in `Asia/Ho_Chi_Minh` is free.
    """
    if not (0 <= int(preset_hour) <= 23):
        raise ValueError(f"Giờ preset không hợp lệ: {preset_hour} (phải từ 0 đến 23).")

    vn_tz = get_vn_zone(tz_name)
    ref_now = (now_dt or datetime.now(timezone.utc)).astimezone(vn_tz)
    earliest_utc = ref_now.astimezone(timezone.utc) + timedelta(minutes=min_lead_minutes)
    tol_sec = max(60, conflict_tolerance_minutes * 60)

    occupied_utc: list[datetime] = []
    for raw in occupied_isos:
        dt_occ = parse_iso_utc(raw)
        if dt_occ is not None:
            occupied_utc.append(dt_occ)

    raw_mode = str(day_offset or "auto").strip().lower()
    if raw_mode in ("0", "today", "hom_nay", "hôm nay"):
        start_day = 0
        explicit_day = True
    elif raw_mode in ("1", "+1", "tomorrow", "ngay_mai", "ngày mai"):
        start_day = 1
        explicit_day = True
    elif raw_mode in ("2", "+2", "day_after", "ngay_kia", "ngày kia"):
        start_day = 2
        explicit_day = True
    else:
        start_day = 0
        explicit_day = False

    base_date = ref_now.date()
    for d_off in range(start_day, start_day + 45):
        cand_date = base_date + timedelta(days=d_off)
        cand_vn = datetime(
            cand_date.year,
            cand_date.month,
            cand_date.day,
            int(preset_hour),
            0,
            0,
            tzinfo=vn_tz,
        )
        cand_utc = cand_vn.astimezone(timezone.utc)
        if cand_utc < earliest_utc:
            continue
        is_conflict = any(
            abs((cand_utc - occ).total_seconds()) <= tol_sec for occ in occupied_utc
        )
        if is_conflict:
            continue
        rolled = explicit_day and (d_off != start_day)
        return cand_utc, cand_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), rolled

    raise ValueError(
        f"Không tìm được khung `{int(preset_hour):02d}:00` còn trống trong 45 ngày tới."
    )


@dataclass(frozen=True)
class AutopilotSlot:
    """A single target publish slot inside the 24–48h rolling YouTube buffer."""

    slot_vn: datetime
    slot_utc: datetime
    slot_iso_utc: str
    video_format: VideoFormat
    slot_date_vn: str  # YYYY-MM-DD in Asia/Ho_Chi_Minh


def compute_missing_buffer_slots(
    *,
    now_dt: Optional[datetime] = None,
    occupied_isos: Sequence[str] = (),
    anchor_long_date_str: Optional[str] = None,
    buffer_min_hours: int = 24,
    buffer_max_hours: int = 48,
    short_hours: Sequence[int] = (7, 19),
    long_hour: int = 21,
    long_interval_days: int = 2,
    tz_name: str = "Asia/Ho_Chi_Minh",
    conflict_tolerance_sec: int = SLOT_OCCUPIED_TOLERANCE_SEC,
) -> tuple[list[AutopilotSlot], str, list[AutopilotSlot]]:
    """Inspect `[now + 24h, now + 48h]` in `Asia/Ho_Chi_Minh` and return `(missing_slots, resolved_anchor_date, all_window_slots)`.

    Cadence:
      - Every date `D` requires 2 SHORTS at `short_hours` (`07:00`, `19:00` VN).
      - 1 LONG_FORM at `long_hour` (`21:00` VN) is required iff `(D - anchor_long_date).days % 2 == 0`
        (initializes `anchor_long_date` to the first date in the window if unset).
      - Skips any slot occupied within `±45 min` by a manual or autopilot video.
    """
    vn_tz = get_vn_zone(tz_name)
    now_vn = (now_dt or datetime.now(timezone.utc)).astimezone(vn_tz)
    win_start = now_vn + timedelta(hours=int(buffer_min_hours))
    win_end = now_vn + timedelta(hours=int(buffer_max_hours))

    anchor_date: Optional[date] = None
    if anchor_long_date_str and str(anchor_long_date_str).strip():
        try:
            anchor_date = date.fromisoformat(str(anchor_long_date_str).strip()[:10])
        except ValueError:
            anchor_date = None
    if anchor_date is None:
        anchor_date = win_start.date()

    occupied_utc: list[datetime] = []
    for raw in occupied_isos:
        parsed = parse_iso_utc(raw)
        if parsed is not None:
            occupied_utc.append(parsed)

    clean_short_hours = sorted({int(h) for h in short_hours if 0 <= int(h) <= 23})
    interval_d = max(1, int(long_interval_days))

    candidates: list[AutopilotSlot] = []
    cur_date = win_start.date()
    end_date = win_end.date()
    while cur_date <= end_date:
        for sh in clean_short_hours:
            dt_vn = datetime(
                cur_date.year, cur_date.month, cur_date.day, sh, 0, 0, tzinfo=vn_tz
            )
            if win_start <= dt_vn <= win_end:
                dt_utc = dt_vn.astimezone(timezone.utc)
                candidates.append(
                    AutopilotSlot(
                        slot_vn=dt_vn,
                        slot_utc=dt_utc,
                        slot_iso_utc=dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        video_format="SHORTS",
                        slot_date_vn=cur_date.isoformat(),
                    )
                )

        if 0 <= int(long_hour) <= 23 and ((cur_date - anchor_date).days % interval_d == 0):
            dt_vn = datetime(
                cur_date.year,
                cur_date.month,
                cur_date.day,
                int(long_hour),
                0,
                0,
                tzinfo=vn_tz,
            )
            if win_start <= dt_vn <= win_end:
                dt_utc = dt_vn.astimezone(timezone.utc)
                candidates.append(
                    AutopilotSlot(
                        slot_vn=dt_vn,
                        slot_utc=dt_utc,
                        slot_iso_utc=dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        video_format="LONG_FORM",
                        slot_date_vn=cur_date.isoformat(),
                    )
                )
        cur_date += timedelta(days=1)

    candidates.sort(key=lambda s: s.slot_utc)

    missing: list[AutopilotSlot] = []
    for slot in candidates:
        is_occupied = any(
            abs((slot.slot_utc - occ).total_seconds()) <= conflict_tolerance_sec
            for occ in occupied_utc
        )
        if not is_occupied:
            missing.append(slot)

    return missing, anchor_date.isoformat(), candidates


# ----------------------------------------------------------------------
# TASK 1: Live Non-Blocking Progress Tracker
# ----------------------------------------------------------------------
@dataclass
class TrackedStage:
    """In-memory progress state for one of the 7 weighted Autopilot stages."""

    key: str
    label: str
    weight: int
    status: StageStatus = "PENDING"
    note: str = ""
    current: int = 0
    total: int = 0


class AutopilotProgressTracker:
    """Lock-free in-memory Autopilot state & 7-stage sub-step tracker.

    `snapshot()` NEVER acquires `pipeline_semaphore` or awaits SQLite I/O,
    guaranteeing instant `<1ms` responses to `/autopilot-progress` and `🔄 Làm mới`.
    """

    def __init__(self, *, db: Optional[Database] = None) -> None:
        self._db = db
        self.state: AutopilotTopState = "OFF"
        self.job_id: str = ""
        self.video_format: str = ""
        self.target_slot_iso: str = ""
        self.title_en: str = ""
        self.title_vi: str = ""
        self.started_at_iso: str = ""
        self._started_mono: float = 0.0
        self.updated_at_iso: str = utc_now_iso()
        self.updated_unix_ts: int = int(time.time())
        self.current_detail: str = "Autopilot đang tắt (mặc định an toàn)."
        self.last_completed_summary: str = ""
        self.paused_reason: str = ""
        self.active_manual_job_id: str = ""
        self.battery_pct: Optional[int] = None
        self.battery_charging: Optional[bool] = None
        self.cooldown_until_iso: str = ""
        self.next_tick_iso: str = ""
        self.next_upcoming_slot_iso: str = ""
        self.next_upcoming_slot_format: str = ""
        self.stages: dict[str, TrackedStage] = self._fresh_stages()
        self._last_db_mirror_mono: float = 0.0
        self._mirror_tasks: set[asyncio.Task[None]] = set()

    @staticmethod
    def _fresh_stages() -> dict[str, TrackedStage]:
        return {
            key: TrackedStage(key=key, label=label, weight=weight)
            for key, label, weight in AUTOPILOT_STAGE_SPECS
        }

    def attach_db(self, db: Database) -> None:
        self._db = db

    def _touch(self) -> None:
        self.updated_at_iso = utc_now_iso()
        self.updated_unix_ts = int(time.time())

    def compute_weighted_percentage(self) -> float:
        if self.state != "RUNNING":
            return 0.0
        pct = 0.0
        for st in self.stages.values():
            if st.status == "DONE":
                pct += float(st.weight)
            elif st.status in ("ACTIVE", "FAILED"):
                if st.total > 0:
                    ratio = max(0.0, min(1.0, float(st.current) / float(st.total)))
                    pct += float(st.weight) * ratio
                elif st.status == "ACTIVE":
                    pct += float(st.weight) * 0.15
        return round(max(0.0, min(100.0, pct)), 1)

    def set_non_running_state(
        self,
        state: AutopilotTopState,
        *,
        detail: str,
        paused_reason: str = "",
        active_manual_job_id: str = "",
        battery_pct: Optional[int] = None,
        battery_charging: Optional[bool] = None,
        cooldown_until_iso: str = "",
        next_tick_iso: Optional[str] = None,
        next_upcoming_slot_iso: Optional[str] = None,
        next_upcoming_slot_format: Optional[str] = None,
        force_mirror: bool = True,
    ) -> None:
        self.state = state
        self.current_detail = detail
        self.paused_reason = paused_reason
        self.active_manual_job_id = active_manual_job_id
        self.battery_pct = battery_pct
        self.battery_charging = battery_charging
        self.cooldown_until_iso = cooldown_until_iso
        if next_tick_iso is not None:
            self.next_tick_iso = next_tick_iso
        if next_upcoming_slot_iso is not None:
            self.next_upcoming_slot_iso = next_upcoming_slot_iso
        if next_upcoming_slot_format is not None:
            self.next_upcoming_slot_format = next_upcoming_slot_format
        self._touch()
        self._schedule_db_mirror(force=force_mirror)

    def start_run(
        self,
        *,
        job_id: str,
        video_format: str,
        target_slot_iso: str,
        next_tick_iso: str = "",
    ) -> None:
        self.state = "RUNNING"
        self.job_id = job_id
        self.video_format = video_format
        self.target_slot_iso = target_slot_iso
        self.title_en = ""
        self.title_vi = ""
        self.started_at_iso = utc_now_iso()
        self._started_mono = time.monotonic()
        self.paused_reason = ""
        self.active_manual_job_id = ""
        self.cooldown_until_iso = ""
        if next_tick_iso:
            self.next_tick_iso = next_tick_iso
        self.stages = self._fresh_stages()
        self.current_detail = "Khởi động AI Showrunner — đang phân tích kênh & đề xuất 4 ý tưởng..."
        self.update_stage(
            "stage_1_idea",
            status="ACTIVE",
            note="Đang sinh 4 ý tưởng...",
            current=0,
            total=2,
            detail=self.current_detail,
            force_mirror=True,
        )

    def update_stage(
        self,
        stage_key: str,
        *,
        status: Optional[StageStatus] = None,
        note: Optional[str] = None,
        current: Optional[int] = None,
        total: Optional[int] = None,
        detail: Optional[str] = None,
        title_en: Optional[str] = None,
        title_vi: Optional[str] = None,
        force_mirror: bool = False,
    ) -> None:
        st = self.stages.get(stage_key)
        if st is not None:
            if status is not None:
                st.status = status
            if note is not None:
                st.note = note
            if current is not None:
                st.current = max(0, int(current))
            if total is not None:
                st.total = max(0, int(total))
            if st.status == "DONE" and st.total > 0:
                st.current = st.total
        if detail:
            self.current_detail = detail
        if title_en:
            self.title_en = title_en.strip()
        if title_vi:
            self.title_vi = title_vi.strip()
        self._touch()
        self._schedule_db_mirror(force=force_mirror or (status in ("DONE", "FAILED")))

    async def handle_pipeline_event(self, payload: dict[str, Any]) -> None:
        """Consume structured live milestones emitted by `src/video_pipeline.py`."""
        phase = str(payload.get("phase") or "").strip()
        detail = str(payload.get("detail") or "").strip()
        is_done = bool(payload.get("done"))
        is_retry_wait = bool(payload.get("is_retry_wait"))
        cur = payload.get("current")
        tot = payload.get("total")
        t_en = payload.get("title_en")
        t_vi = payload.get("title_vi")

        if is_retry_wait:
            if phase in self.stages and self.stages[phase].status == "PENDING":
                self.stages[phase].status = "ACTIVE"
            if detail:
                self.current_detail = detail
            self._touch()
            self._schedule_db_mirror(force=False)
            return

        if phase not in self.stages:
            if detail:
                self.current_detail = detail
                self._touch()
            return

        # Mark earlier stages DONE automatically if pipeline moved forward cleanly
        ordered_keys = [k for k, _, _ in AUTOPILOT_STAGE_SPECS]
        target_pos = ordered_keys.index(phase)
        for prev_k in ordered_keys[:target_pos]:
            # Note: stage_4_images and stage_5_render interleave per scene in Stage 3!
            if prev_k == "stage_4_images" and phase == "stage_5_render":
                continue
            prev_st = self.stages[prev_k]
            if prev_st.status == "ACTIVE":
                prev_st.status = "DONE"
                if prev_st.total > 0:
                    prev_st.current = prev_st.total

        new_status: StageStatus = "DONE" if is_done else "ACTIVE"
        self.update_stage(
            phase,
            status=new_status,
            note=detail or None,
            current=int(cur) if isinstance(cur, (int, float)) else None,
            total=int(tot) if isinstance(tot, (int, float)) else None,
            detail=detail or None,
            title_en=str(t_en) if t_en else None,
            title_vi=str(t_vi) if t_vi else None,
            force_mirror=is_done,
        )

    def record_completed_summary(self, summary_line: str) -> None:
        self.last_completed_summary = summary_line.strip()
        self._touch()
        self._schedule_db_mirror(force=True)

    def snapshot(self) -> dict[str, Any]:
        """Return an atomic, lock-free snapshot dict ready for Discord Embed or SQLite JSON."""
        pct = self.compute_weighted_percentage()
        elapsed_sec = (
            max(0.0, time.monotonic() - self._started_mono)
            if (self.state == "RUNNING" and self._started_mono > 0.0)
            else 0.0
        )
        stages_list = [
            {
                "key": st.key,
                "label": st.label,
                "weight": st.weight,
                "status": st.status,
                "note": st.note,
                "current": st.current,
                "total": st.total,
            }
            for st in (self.stages[k] for k, _, _ in AUTOPILOT_STAGE_SPECS)
        ]
        return copy.deepcopy(
            {
                "state": self.state,
                "job_id": self.job_id,
                "format": self.video_format,
                "target_slot_iso": self.target_slot_iso,
                "title_en": self.title_en,
                "title_vi": self.title_vi,
                "started_at": self.started_at_iso,
                "updated_at": self.updated_at_iso,
                "updated_unix_ts": self.updated_unix_ts,
                "elapsed_sec": round(elapsed_sec, 1),
                "elapsed_display": _format_elapsed_vn(elapsed_sec),
                "progress_pct": pct,
                "ascii_bar": _build_ascii_bar(pct),
                "current_detail": self.current_detail,
                "last_completed_summary": self.last_completed_summary,
                "paused_reason": self.paused_reason,
                "active_manual_job_id": self.active_manual_job_id,
                "battery_pct": self.battery_pct,
                "battery_charging": self.battery_charging,
                "cooldown_until_iso": self.cooldown_until_iso,
                "next_tick_iso": self.next_tick_iso,
                "next_upcoming_slot_iso": self.next_upcoming_slot_iso,
                "next_upcoming_slot_format": self.next_upcoming_slot_format,
                "stages": stages_list,
            }
        )

    def _schedule_db_mirror(self, *, force: bool = False) -> None:
        if self._db is None:
            return
        now_m = time.monotonic()
        if not force and (now_m - self._last_db_mirror_mono) < 1.5:
            return
        self._last_db_mirror_mono = now_m
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        snap = self.snapshot()

        async def _persist() -> None:
            try:
                assert self._db is not None
                await self._db.set_autopilot_state_values(
                    {"live_progress_json": json.dumps(snap, ensure_ascii=False)}
                )
            except Exception as exc:
                logger.debug("Autopilot live_progress_json mirror notice: %s", exc)

        t = loop.create_task(_persist())
        self._mirror_tasks.add(t)
        t.add_done_callback(self._mirror_tasks.discard)


def build_autopilot_progress_embed(
    snapshot: dict[str, Any],
    *,
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> discord.Embed:
    """Render the live Vietnamese `/autopilot-progress` Discord Embed for all 7 states."""
    state = str(snapshot.get("state") or "OFF").upper()
    updated_unix = int(snapshot.get("updated_unix_ts") or int(time.time()))
    current_detail = str(snapshot.get("current_detail") or "").strip()

    state_meta: dict[str, tuple[str, int]] = {
        "RUNNING": ("🚀 ĐANG CHẠY SẢN XUẤT TỰ ĐỘNG", STUDIO_COLOR_BLUE),
        "IDLE": ("🟢 ĐANG BẬT — CHỜ PHIÊN QUÉT KẾ TIẾP", STUDIO_COLOR_EMERALD),
        "COOLDOWN": ("🧊 ĐANG NGHỈ LÀM MÁT ĐIỆN THOẠI (COOLDOWN)", STUDIO_COLOR_ORANGE),
        "WAITING_MANUAL": ("✋ ĐANG NHƯỜNG HÀNG ĐỢI CHO JOB THỦ CÔNG", STUDIO_COLOR_ORANGE),
        "DEFERRED_BATTERY": ("🔋 TẠM HOÃN DO PIN THẤP (CHƯA CẮM SẠC)", STUDIO_COLOR_ORANGE),
        "PAUSED": ("🛑 TẠM DỪNG DO CẦU DAO AN TOÀN", STUDIO_COLOR_RED),
        "OFF": ("⚪ AUTOPILOT ĐANG TẮT", STUDIO_COLOR_GREY),
    }
    badge_label, color_hex = state_meta.get(state, ("⚪ AUTOPILOT", STUDIO_COLOR_GREY))

    embed = discord.Embed(
        title=f"📡 Tiến Độ Autopilot — {badge_label}",
        color=discord.Color(color_hex),
        timestamp=datetime.now(timezone.utc),
    )

    if state == "RUNNING":
        fmt = str(snapshot.get("format") or "SHORTS").upper()
        fmt_badge = "🎬 LONG_FORM (16:9 • 1080p)" if "LONG" in fmt else "📱 SHORTS (9:16 • 1080p)"
        slot_iso = str(snapshot.get("target_slot_iso") or "").strip()
        slot_line = (
            format_vn_schedule_bold_countdown(slot_iso, tz_name=tz_name)
            if slot_iso
            else "`Đang xác định slot`"
        )
        bilingual = _bilingual_heading_short(
            str(snapshot.get("title_en") or ""),
            str(snapshot.get("title_vi") or "") or None,
            max_len=195,
        )
        job_id = str(snapshot.get("job_id") or "pending")
        bar = str(snapshot.get("ascii_bar") or _build_ascii_bar(0))
        elapsed_txt = str(snapshot.get("elapsed_display") or "00 phút 00 giây")

        embed.description = (
            f"• **Video đang dựng:** **{bilingual}**\n"
            f"• **Job ID / Định dạng:** `{job_id}` • `{fmt_badge}`\n"
            f"• **Khung giờ đích:** {slot_line}\n"
            f"• **Tiến độ tổng:** `{bar}`\n"
            f"• **Thời gian chạy:** `{elapsed_txt}` • Cập nhật: <t:{updated_unix}:R>"
        )
        embed.add_field(
            name="⚡ Đang xử lý trực tiếp",
            value=f"**{current_detail or 'Đang xử lý pipeline...'}**"[:1020],
            inline=False,
        )

        icon_map = {
            "DONE": "✅",
            "ACTIVE": "⏳",
            "PENDING": "⬜",
            "FAILED": "❌",
        }
        stage_lines: list[str] = []
        for idx, st in enumerate(snapshot.get("stages") or [], start=1):
            st_status = str(st.get("status") or "PENDING").upper()
            icon = icon_map.get(st_status, "⬜")
            label = str(st.get("label") or f"Bước {idx}")
            note = str(st.get("note") or "").strip()
            cur_n = int(st.get("current") or 0)
            tot_n = int(st.get("total") or 0)
            sub_cnt = (
                f" `[{cur_n}/{tot_n}]`"
                if (tot_n > 0 and st_status in ("ACTIVE", "FAILED"))
                else ""
            )
            note_suffix = f" — _{note[:76]}_" if note else ""
            bold_lbl = f"**{idx}. {label}**" if st_status == "ACTIVE" else f"{idx}. {label}"
            stage_lines.append(f"{icon} {bold_lbl}{sub_cnt}{note_suffix}")

        embed.add_field(
            name="📋 Checklist 7 Giai Đoạn Tự Động",
            value="\n".join(stage_lines)[:1020] or "`Đang khởi tạo...`",
            inline=False,
        )
    else:
        reason_lines: list[str] = []
        if state == "OFF":
            reason_lines.append(
                "Autopilot hiện đang ở chế độ **TẮT** (mặc định an toàn). "
                "Bạn có thể bấm nút **`🤖 Autopilot: TẮT`** trên `#📌│bang-dieu-khien` hoặc gõ `/autopilot-toggle` khi muốn bật."
            )
        elif state == "PAUSED":
            p_reason = str(snapshot.get("paused_reason") or current_detail or "Lỗi liên tiếp vượt ngưỡng cầu dao.")
            reason_lines.append(
                f"Cầu dao an toàn đã tạm dừng Autopilot sau lỗi liên tiếp:\n> ⚠️ **{p_reason[:320]}**\n"
                "👉 Kiểm tra chi tiết tại `#🩺│trang-thai-api`, sau đó gõ `/autopilot-toggle` hoặc `/autopilot-run-now` để mở lại."
            )
        elif state == "WAITING_MANUAL":
            m_job = str(snapshot.get("active_manual_job_id") or "manual_job")
            reason_lines.append(
                f"Đang nhường 100% tài nguyên `Semaphore(1)` cho job dựng thủ công **`{m_job}`** của bạn.\n"
                "Autopilot sẽ tự động tiếp tục ở nhịp quét kế tiếp sau khi job thủ công hoàn tất."
            )
        elif state == "DEFERRED_BATTERY":
            bp = snapshot.get("battery_pct")
            bp_txt = f"{bp}%" if bp is not None else "dưới ngưỡng"
            reason_lines.append(
                f"Điện thoại đang còn **`{bp_txt}` pin** và **chưa cắm sạc** (ngưỡng an toàn `>= 25%`).\n"
                "Autopilot tạm hoãn render để bảo vệ thiết bị và sẽ tự chạy lại khi cắm sạc / đủ pin."
            )
        elif state == "COOLDOWN":
            cd_iso = str(snapshot.get("cooldown_until_iso") or "").strip()
            cd_line = ""
            if cd_iso:
                try:
                    _, cd_unix = parse_to_vn_datetime(cd_iso, tz_name=tz_name)
                    cd_line = f"\n⏱️ **Hết thời gian nghỉ & chạy slot tiếp theo:** <t:{cd_unix}:R> (`{format_vn_schedule_time(cd_iso, tz_name=tz_name)}`)"
                except ValueError:
                    pass
            reason_lines.append(
                f"Vừa hoàn thành 1 video tự động — đang nghỉ làm mát CPU/4G trước khi dựng slot kế tiếp.{cd_line}"
            )
        else:  # IDLE
            reason_lines.append(
                current_detail
                or "Autopilot đang **BẬT** và sẵn sàng. Vùng đệm lịch đăng 24–48h hiện đã lấp đầy hoặc đang chờ phiên quét định kỳ."
            )

        embed.description = "\n".join(reason_lines)[:3800]

        sched_info_lines: list[str] = []
        next_tick = str(snapshot.get("next_tick_iso") or "").strip()
        if next_tick and state in ("IDLE", "COOLDOWN", "WAITING_MANUAL", "DEFERRED_BATTERY"):
            try:
                _, tick_unix = parse_to_vn_datetime(next_tick, tz_name=tz_name)
                sched_info_lines.append(
                    f"• **Phiên quét kế tiếp:** <t:{tick_unix}:R> (`{format_vn_schedule_time(next_tick, tz_name=tz_name)}`)"
                )
            except ValueError:
                pass

        up_slot = str(snapshot.get("next_upcoming_slot_iso") or "").strip()
        up_fmt = str(snapshot.get("next_upcoming_slot_format") or "").strip()
        if up_slot:
            try:
                fmt_part = f" (`{up_fmt}`)" if up_fmt else ""
                sched_info_lines.append(
                    f"• **Slot sắp tới gần nhất:** {format_vn_schedule_bold_countdown(up_slot, tz_name=tz_name)}{fmt_part}"
                )
            except ValueError:
                pass
        else:
            sched_info_lines.append(
                "• **Lịch 24–48h:** `2 Shorts/ngày (07:00, 19:00)` + `1 Long-form/2 ngày (21:00)`"
            )
        sched_info_lines.append(f"• **Cập nhật trạng thái:** <t:{updated_unix}:R>")

        embed.add_field(
            name="🗓️ Lịch Quét & Vùng Đệm 24–48h",
            value="\n".join(sched_info_lines)[:1020],
            inline=False,
        )

        last_sum = str(snapshot.get("last_completed_summary") or "").strip()
        if last_sum:
            embed.add_field(
                name="✅ Video Autopilot Hoàn Tất Gần Nhất",
                value=last_sum[:1020],
                inline=False,
            )

    embed.set_footer(
        text=f"{STUDIO_FOOTER_TEXT} • Bấm 🔄 Làm mới để cập nhật trực tiếp không chặn Render"
    )
    return embed


# ----------------------------------------------------------------------
# Mobile Battery Guard & 6-Point Auto-QA Gate
# ----------------------------------------------------------------------
async def check_device_battery(min_battery_pct: int = 25) -> dict[str, Any]:
    """Query `termux-battery-status` (3s timeout) with safe fallback when termux-api is unavailable."""
    bin_path = shutil.which("termux-battery-status")
    if not bin_path:
        return {
            "available": False,
            "percentage": 100,
            "status": "UNKNOWN_NO_TERMUX_API",
            "charging": True,
            "ok": True,
        }
    try:
        proc = await asyncio.create_subprocess_exec(
            bin_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=3.0)
        if (proc.returncode or 0) != 0 or not out_b.strip():
            return {
                "available": False,
                "percentage": 100,
                "status": "UNAVAILABLE",
                "charging": True,
                "ok": True,
            }
        payload = json.loads(out_b.decode("utf-8", errors="replace"))
        pct = int(payload.get("percentage", 100))
        status = str(payload.get("status") or "").upper()
        plugged = str(payload.get("plugged") or "").upper()
        charging = status in ("CHARGING", "FULL") or (
            plugged not in ("", "UNPLUGGED", "NONE")
        )
        ok = charging or (pct >= int(min_battery_pct))
        return {
            "available": True,
            "percentage": pct,
            "status": status or "UNKNOWN",
            "charging": charging,
            "ok": ok,
        }
    except Exception as exc:
        logger.debug("termux-battery-status fallback (non-fatal): %s", exc)
        return {
            "available": False,
            "percentage": 100,
            "status": "FALLBACK",
            "charging": True,
            "ok": True,
        }


async def run_auto_qa(
    *,
    video_path: Path,
    subtitles_path: Optional[Path],
    storyboard: dict[str, Any],
    scene_diagnostics: Sequence[dict[str, Any]],
    video_format: VideoFormat,
    target_minutes: Optional[float] = None,
    min_sharpness_threshold: float = 12.0,
    probe_override: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run strict 6-Point Auto-QA before Autopilot is allowed to upload to YouTube.

    Criteria:
      1. 0 Vietnamese diacritics in YouTube `title`, `description`, `tags`, and `subtitles.srt`.
      2. >= 45% Christ-centered sacred visuals (Jesus / Cross / Bible / Biblical scenes).
      3. 0 solid-color/gradient fallback frames & sharpness validation passed.
      4. `ffprobe` confirms Full HD 1080p (`1080x1920` SHORTS / `1920x1080` LONG_FORM) + valid audio.
      5. `ffprobe` A/V sync `abs(video_dur - audio_dur) <= 0.15s`.
      6. Duration compliance (`SHORTS` 22s–59.5s; `LONG_FORM` >= 92% of target_minutes & within 6.5–16.5 min).
    """
    failed_reasons: list[str] = []

    # 1. Pure-English YouTube & SRT Check (0 Vietnamese diacritics)
    sb_violations = find_storyboard_vietnamese_violations(storyboard)
    srt_has_vi = False
    srt_vi_reason = ""
    if subtitles_path is not None and subtitles_path.is_file():
        srt_text = subtitles_path.read_text(encoding="utf-8", errors="replace")
        srt_has_vi, srt_vi_reason = contains_vietnamese_text(srt_text)
    c1_english_ok = (not sb_violations["has_violations"]) and (not srt_has_vi)
    if not c1_english_ok:
        detail_v = "; ".join(sb_violations["details"][:2]) or f"subtitles.srt ({srt_vi_reason})"
        failed_reasons.append(f"[1] Phát hiện tiếng Việt trong metadata/SRT ({detail_v})")

    # 2. >= 45% Sacred Christ-Centered Visuals
    scenes = [s for s in (storyboard.get("scenes") or []) if isinstance(s, dict)]
    total_scenes = len(scenes)
    sacred_cnt = sum(
        1 for s in scenes if is_sacred_christian_visual(str(s.get("image_prompt") or ""))
    )
    sacred_ratio = (sacred_cnt / total_scenes) if total_scenes > 0 else 0.0
    c2_sacred_ok = total_scenes > 0 and sacred_ratio >= 0.45
    if not c2_sacred_ok:
        failed_reasons.append(
            f"[2] Tỷ lệ ảnh Chúa/Kinh Thánh {sacred_cnt}/{total_scenes} ({sacred_ratio * 100:.0f}% < 45%)"
        )

    # 3. 0 Solid-Color / Gradient Fallback Frames & Sharpness Passed
    gradient_cnt = sum(
        1
        for d in scene_diagnostics
        if str(d.get("provider") or "").lower() in ("gradient", "solid", "placeholder")
    )
    sharp_scores = [
        float(d["sharpness_score"])
        for d in scene_diagnostics
        if d.get("sharpness_score") is not None
    ]
    # Note: image_client already retries blurry images once and keeps the sharper image;
    # reject only severely blank/corrupt (< 4.0) or missing scene diagnostics
    severely_blurry = [s for s in sharp_scores if s < max(3.5, min_sharpness_threshold * 0.35)]
    c3_visual_integrity_ok = (
        len(scene_diagnostics) > 0
        and gradient_cnt == 0
        and len(severely_blurry) == 0
    )
    if not c3_visual_integrity_ok:
        failed_reasons.append(
            f"[3] Lỗi chất lượng ảnh cảnh (gradient={gradient_cnt}, ảnh mờ nặng={len(severely_blurry)})"
        )

    # 4 & 5. Probe MP4 Streams, 1080p Resolution & A/V Sync (<= 0.15s)
    if probe_override is not None:
        probe = probe_override
    else:
        if not video_path.is_file():
            probe = {}
        else:
            code, out, _ = await _run_cmd(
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
                timeout=30.0,
            )
            probe = json.loads(out) if (code == 0 and out.strip()) else {}

    streams = probe.get("streams") or []
    fmt_info = probe.get("format") or {}
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int((v_stream or {}).get("width") or 0)
    height = int((v_stream or {}).get("height") or 0)
    fmt_dur = float(fmt_info.get("duration") or 0.0)
    v_dur = float((v_stream or {}).get("duration") or fmt_dur)
    a_dur = float((a_stream or {}).get("duration") or fmt_dur)
    duration_sec = max(fmt_dur, v_dur)
    av_delta = abs(v_dur - a_dur) if (v_stream and a_stream) else 999.0

    exp_w, exp_h = (1080, 1920) if video_format == "SHORTS" else (1920, 1080)
    c4_1080p_ok = (
        v_stream is not None
        and a_stream is not None
        and width == exp_w
        and height == exp_h
    )
    if not c4_1080p_ok:
        failed_reasons.append(
            f"[4] Độ phân giải/luồng không đạt chuẩn Full HD {exp_w}x{exp_h} (nhận {width}x{height}, audio={a_stream is not None})"
        )

    c5_av_sync_ok = v_stream is not None and a_stream is not None and av_delta <= 0.15
    if not c5_av_sync_ok:
        failed_reasons.append(
            f"[5] Độ lệch A/V {av_delta:.3f}s vượt ngưỡng cho phép (<= 0.150s)"
        )

    # 6. Duration Compliance
    if video_format == "SHORTS":
        c6_duration_ok = 22.0 <= duration_sec <= 59.5
        if not c6_duration_ok:
            failed_reasons.append(
                f"[6] Thời lượng SHORTS {duration_sec:.1f}s nằm ngoài chuẩn 22.0s–59.5s"
            )
    else:
        eff_target_min = float(
            target_minutes
            if target_minutes is not None
            else (storyboard.get("slot_target_minutes") or storyboard.get("target_minutes") or 10.0)
        )
        min_req_sec = max(6.5 * 60.0, eff_target_min * 60.0 * 0.92)
        max_req_sec = 16.5 * 60.0
        c6_duration_ok = min_req_sec <= duration_sec <= max_req_sec
        if not c6_duration_ok:
            failed_reasons.append(
                f"[6] Thời lượng LONG_FORM {duration_sec / 60.0:.2f} phút không đạt ngưỡng >=92% mục tiêu {eff_target_min:.1f} phút (6.5–16.5 phút)"
            )

    checks = {
        "english_purity": c1_english_ok,
        "sacred_visual_ratio": c2_sacred_ok,
        "zero_solid_and_sharp": c3_visual_integrity_ok,
        "full_hd_1080p_streams": c4_1080p_ok,
        "av_sync_le_150ms": c5_av_sync_ok,
        "duration_compliance": c6_duration_ok,
    }
    passed_cnt = sum(1 for ok in checks.values() if ok)
    passed_all = passed_cnt == 6
    summary_badge = "✅ 6/6 PASS" if passed_all else f"❌ {passed_cnt}/6 PASS"

    return {
        "passed": passed_all,
        "passed_count": passed_cnt,
        "total_checks": 6,
        "summary": summary_badge,
        "checks": checks,
        "failed_reasons": failed_reasons,
        "duration_sec": round(duration_sec, 2),
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}" if (width and height) else f"{exp_w}x{exp_h}",
        "av_delta_sec": round(av_delta, 4),
        "sacred_scene_count": sacred_cnt,
        "total_scenes": total_scenes,
        "sacred_ratio": round(sacred_ratio, 3),
        "gradient_count": gradient_cnt,
    }


# ----------------------------------------------------------------------
# Autopilot Showrunner Engine
# ----------------------------------------------------------------------
class AutopilotEngine:
    """Autonomous 24–48h YouTube buffer manager running on APScheduler (Asia/Ho_Chi_Minh)."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
        pipeline: Optional[VideoPipeline] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or get_db()
        self.pipeline = pipeline or VideoPipeline(settings=self.settings, db=self.db)
        self.tracker = AutopilotProgressTracker(db=self.db)
        self._scheduler = AsyncIOScheduler(timezone=self.settings.resolved_tz)
        self._started = False
        self._cycle_lock = asyncio.Lock()
        self._cooldown_until_utc: Optional[datetime] = None
        self._bg_tasks: set[asyncio.Task[None]] = set()

        # Discord Studio notification callbacks registered by YTAgentBot
        self._on_slot_scheduled: Optional[
            Callable[[dict[str, Any]], Awaitable[None]]
        ] = None
        self._on_alert: Optional[
            Callable[[discord.Embed], Awaitable[None]]
        ] = None
        self._on_state_changed: Optional[Callable[[], Awaitable[None]]] = None
        self._on_series_completed: Optional[
            Callable[[discord.Embed], Awaitable[None]]
        ] = None

    def set_discord_callbacks(
        self,
        *,
        on_slot_scheduled: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
        on_alert: Optional[Callable[[discord.Embed], Awaitable[None]]] = None,
        on_state_changed: Optional[Callable[[], Awaitable[None]]] = None,
        on_series_completed: Optional[Callable[[discord.Embed], Awaitable[None]]] = None,
    ) -> None:
        self._on_slot_scheduled = on_slot_scheduled
        self._on_alert = on_alert
        self._on_state_changed = on_state_changed
        self._on_series_completed = on_series_completed

    def _spawn(self, coro: Awaitable[Any]) -> None:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _next_tick_iso(self) -> str:
        job = self._scheduler.get_job("autopilot_buffer_tick") if self._started else None
        nxt = getattr(job, "next_run_time", None)
        if isinstance(nxt, datetime):
            return nxt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        fallback = datetime.now(timezone.utc) + timedelta(
            minutes=int(self.settings.autopilot_tick_minutes)
        )
        return fallback.strftime("%Y-%m-%dT%H:%M:%SZ")

    async def start(self) -> None:
        """Start APScheduler 30-min Autopilot tick (respects default OFF state cleanly)."""
        if self._started:
            return
        self._scheduler.add_job(
            self._scheduled_tick,
            trigger=IntervalTrigger(
                minutes=int(self.settings.autopilot_tick_minutes),
                timezone=self.settings.resolved_tz,
            ),
            id="autopilot_buffer_tick",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=900,
        )
        self._scheduler.start()
        self._started = True
        await self.sync_tracker_from_db()
        st = await self.db.get_autopilot_state()
        logger.info(
            "AutopilotEngine scheduler active (tz=%s, tick=%dm, enabled=%s)",
            self.settings.timezone,
            self.settings.autopilot_tick_minutes,
            st["enabled"],
        )

    def shutdown(self) -> None:
        if self._started and self._scheduler.running:
            self._scheduler.shutdown(wait=False)
        self._started = False

    async def _resolve_default_channel(self) -> Optional[dict[str, Any]]:
        channels = await self.db.list_channels(active_only=True)
        return channels[0] if channels else None

    async def _compute_channel_buffer_info(
        self, channel_id: int, state_row: dict[str, Any]
    ) -> tuple[list[AutopilotSlot], str, list[AutopilotSlot]]:
        occupied = await self.db.list_booked_publish_slots(channel_id)
        return compute_missing_buffer_slots(
            occupied_isos=occupied,
            anchor_long_date_str=state_row.get("last_long_slot_date") or None,
            buffer_min_hours=self.settings.autopilot_buffer_min_hours,
            buffer_max_hours=self.settings.autopilot_buffer_max_hours,
            short_hours=self.settings.parsed_autopilot_short_hours,
            long_hour=self.settings.autopilot_long_hour,
            long_interval_days=self.settings.autopilot_long_interval_days,
            tz_name=self.settings.timezone,
        )

    async def sync_tracker_from_db(self) -> dict[str, Any]:
        """Synchronize non-running `AutopilotProgressTracker` state with SQLite."""
        st = await self.db.get_autopilot_state()
        ch = await self._resolve_default_channel()
        up_iso = ""
        up_fmt = ""
        missing_cnt = 0
        if ch is not None:
            missing, _, all_win = await self._compute_channel_buffer_info(int(ch["id"]), st)
            missing_cnt = len(missing)
            ref_slot = missing[0] if missing else (all_win[0] if all_win else None)
            if ref_slot is not None:
                up_iso = ref_slot.slot_iso_utc
                up_fmt = ref_slot.video_format

        if self.tracker.state == "RUNNING":
            return self.tracker.snapshot()

        nxt_tick = self._next_tick_iso()
        if st["paused_reason"]:
            self.tracker.set_non_running_state(
                "PAUSED",
                detail=f"Tạm dừng do cầu dao lỗi liên tiếp: {st['paused_reason']}",
                paused_reason=st["paused_reason"],
                next_tick_iso=nxt_tick,
                next_upcoming_slot_iso=up_iso,
                next_upcoming_slot_format=up_fmt,
            )
        elif not st["enabled"]:
            self.tracker.set_non_running_state(
                "OFF",
                detail="Autopilot đang TẮT (mặc định an toàn).",
                next_tick_iso=nxt_tick,
                next_upcoming_slot_iso=up_iso,
                next_upcoming_slot_format=up_fmt,
            )
        elif (
            self._cooldown_until_utc is not None
            and self._cooldown_until_utc > datetime.now(timezone.utc)
        ):
            self.tracker.set_non_running_state(
                "COOLDOWN",
                detail=f"Đang nghỉ làm mát điện thoại (còn {missing_cnt} slot cần lấp trong vùng đệm 24–48h).",
                cooldown_until_iso=self._cooldown_until_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                next_tick_iso=nxt_tick,
                next_upcoming_slot_iso=up_iso,
                next_upcoming_slot_format=up_fmt,
            )
        else:
            buf_msg = (
                "Vùng đệm 24–48h đã được lấp đầy 100% — đang chờ phiên quét kế tiếp."
                if missing_cnt == 0
                else f"Đang bật — phát hiện {missing_cnt} slot cần lấp trong vùng đệm 24–48h."
            )
            self.tracker.set_non_running_state(
                "IDLE",
                detail=buf_msg,
                next_tick_iso=nxt_tick,
                next_upcoming_slot_iso=up_iso,
                next_upcoming_slot_format=up_fmt,
            )
        return self.tracker.snapshot()

    async def toggle(self, enabled: Optional[bool] = None) -> dict[str, Any]:
        """Toggle or explicitly set Autopilot `enabled` state (clearing circuit-breaker pause when enabling)."""
        st = await self.db.get_autopilot_state()
        new_enabled = (not st["enabled"]) if enabled is None else bool(enabled)
        updates: dict[str, Any] = {"enabled": new_enabled}
        if new_enabled:
            updates["paused_reason"] = ""
            updates["consecutive_failures"] = 0
        else:
            self._cooldown_until_utc = None
        new_st = await self.db.set_autopilot_state_values(updates)
        await self.sync_tracker_from_db()
        if self._on_state_changed is not None:
            try:
                await self._on_state_changed()
            except Exception:
                pass
        if new_enabled and not self._cycle_lock.locked():
            self._spawn(self.run_cycle(manual_trigger=False))
        return new_st

    async def trigger_run_now(self) -> dict[str, Any]:
        """Manually trigger 1 immediate Autopilot buffer check/production cycle (`/autopilot-run-now`)."""
        st = await self.db.get_autopilot_state()
        if st["paused_reason"]:
            await self.db.set_autopilot_state_values(
                {"paused_reason": "", "consecutive_failures": 0}
            )
        self._cooldown_until_utc = None
        if self._cycle_lock.locked():
            return {
                "started": False,
                "reason": "Autopilot đang chạy một tiến trình khác — xem trực tiếp tại `/autopilot-progress`.",
                "snapshot": self.tracker.snapshot(),
            }
        self._spawn(self.run_cycle(manual_trigger=True))
        return {
            "started": True,
            "reason": "Đã kích hoạt phiên quét & sản xuất Autopilot ngay lập tức.",
            "snapshot": self.tracker.snapshot(),
        }

    async def get_status_overview(self) -> dict[str, Any]:
        """Return full Autopilot status, 24–48h buffer slots, quota, battery & recent runs."""
        st = await self.db.get_autopilot_state()
        quota = await self.db.get_daily_quota()
        battery = await check_device_battery(self.settings.autopilot_min_battery_pct)
        recent_runs = await self.db.list_autopilot_runs(limit=6)
        ch = await self._resolve_default_channel()
        missing: list[AutopilotSlot] = []
        all_win: list[AutopilotSlot] = []
        anchor_iso = st.get("last_long_slot_date") or ""
        if ch is not None:
            missing, anchor_iso, all_win = await self._compute_channel_buffer_info(
                int(ch["id"]), st
            )
        if self.tracker.state != "RUNNING":
            await self.sync_tracker_from_db()
        return {
            "state_db": st,
            "snapshot": self.tracker.snapshot(),
            "quota": quota,
            "battery": battery,
            "channel": ch,
            "missing_slots": missing,
            "window_slots": all_win,
            "anchor_long_date": anchor_iso,
            "recent_runs": recent_runs,
        }

    async def _scheduled_tick(self) -> None:
        await self.run_cycle(manual_trigger=False)

    def _schedule_post_cooldown_wakeup(self, wakeup_utc: datetime) -> None:
        if not self._started or not self._scheduler.running:
            return
        self._scheduler.add_job(
            self._scheduled_tick,
            trigger=DateTrigger(
                run_date=wakeup_utc.astimezone(self.settings.resolved_tz),
                timezone=self.settings.resolved_tz,
            ),
            id="autopilot_cooldown_wakeup",
            replace_existing=True,
            max_instances=1,
            misfire_grace_time=300,
        )

    async def run_cycle(self, *, manual_trigger: bool = False) -> None:
        """Execute at most ONE missing 24–48h buffer slot safely without blocking manual `/make-vid`."""
        if self._cycle_lock.locked():
            return

        async with self._cycle_lock:
            st = await self.db.get_autopilot_state()
            if not manual_trigger:
                if st["paused_reason"]:
                    await self.sync_tracker_from_db()
                    return
                if not st["enabled"]:
                    await self.sync_tracker_from_db()
                    return
                if (
                    self._cooldown_until_utc is not None
                    and datetime.now(timezone.utc) < self._cooldown_until_utc
                ):
                    await self.sync_tracker_from_db()
                    return

            ch = await self._resolve_default_channel()
            if ch is None:
                self.tracker.set_non_running_state(
                    "IDLE" if st["enabled"] else "OFF",
                    detail="Chưa có kênh YouTube liên kết (`/channel-add`).",
                    next_tick_iso=self._next_tick_iso(),
                )
                return

            channel_id = int(ch["id"])
            missing_slots, resolved_anchor, all_win = await self._compute_channel_buffer_info(
                channel_id, st
            )
            if not st.get("last_long_slot_date") and resolved_anchor:
                await self.db.set_autopilot_state_values(
                    {"last_long_slot_date": resolved_anchor}
                )

            if not missing_slots:
                up_slot = all_win[0] if all_win else None
                self.tracker.set_non_running_state(
                    "IDLE" if (st["enabled"] or manual_trigger) else "OFF",
                    detail="Vùng đệm lịch đăng 24–48h đã đủ 100% — không có slot trống cần dựng.",
                    next_tick_iso=self._next_tick_iso(),
                    next_upcoming_slot_iso=up_slot.slot_iso_utc if up_slot else "",
                    next_upcoming_slot_format=up_slot.video_format if up_slot else "",
                )
                return

            target_slot = missing_slots[0]

            # Guard 1: Non-blocking Manual Priority over shared Semaphore(1)
            if is_pipeline_busy():
                manual_id = get_active_manual_job_id() or "manual_render"
                logger.info(
                    "Autopilot yielding Semaphore(1) to active manual job %s", manual_id
                )
                self.tracker.set_non_running_state(
                    "WAITING_MANUAL",
                    detail=f"Đang nhường hàng đợi Semaphore(1) cho job thủ công {manual_id}.",
                    active_manual_job_id=manual_id,
                    next_tick_iso=self._next_tick_iso(),
                    next_upcoming_slot_iso=target_slot.slot_iso_utc,
                    next_upcoming_slot_format=target_slot.video_format,
                )
                return

            # Guard 2: Android Battery Check
            bat = await check_device_battery(self.settings.autopilot_min_battery_pct)
            if not bat["ok"]:
                logger.warning(
                    "Autopilot deferred due to low battery (%s%%, charging=%s)",
                    bat["percentage"],
                    bat["charging"],
                )
                await self.db.create_autopilot_run(
                    job_id=None,
                    slot_iso=target_slot.slot_iso_utc,
                    video_format=target_slot.video_format,
                    status="DEFERRED_BATTERY",
                    error_message=f"Battery {bat['percentage']}% (< {self.settings.autopilot_min_battery_pct}%, unplugged)",
                )
                self.tracker.set_non_running_state(
                    "DEFERRED_BATTERY",
                    detail=f"Tạm hoãn vì pin {bat['percentage']}% (< {self.settings.autopilot_min_battery_pct}%, chưa cắm sạc).",
                    battery_pct=int(bat["percentage"]),
                    battery_charging=bool(bat["charging"]),
                    next_tick_iso=self._next_tick_iso(),
                    next_upcoming_slot_iso=target_slot.slot_iso_utc,
                    next_upcoming_slot_format=target_slot.video_format,
                )
                return

            # Guard 3: YouTube API Daily Quota Guard (>= 1800 units remaining)
            quota = await self.db.get_daily_quota()
            if int(quota["remaining_guard"]) < 1800:
                self.tracker.set_non_running_state(
                    "IDLE" if st["enabled"] else "OFF",
                    detail=(
                        f"Tạm chờ kỳ reset PT (Los Angeles) mới: hạn mức YouTube còn `{quota['remaining_guard']:,}` units "
                        "(cần >= 1,800 units cho 1 video)."
                    ),
                    next_tick_iso=self._next_tick_iso(),
                    next_upcoming_slot_iso=target_slot.slot_iso_utc,
                    next_upcoming_slot_format=target_slot.video_format,
                )
                return

            # Execute strictly ONE slot in this cycle
            slot_succeeded = await self.run_autopilot_slot(target_slot, ch)

            # Post-run state transition (COOLDOWN if more slots remain & still enabled, else IDLE/PAUSED/OFF)
            latest_st = await self.db.get_autopilot_state()
            if latest_st["paused_reason"]:
                await self.sync_tracker_from_db()
                return

            rem_missing, _, rem_win = await self._compute_channel_buffer_info(
                channel_id, latest_st
            )
            next_ref = rem_missing[0] if rem_missing else (rem_win[0] if rem_win else None)

            if slot_succeeded and latest_st["enabled"] and rem_missing and self.settings.autopilot_cooldown_minutes > 0:
                cd_until = datetime.now(timezone.utc) + timedelta(
                    minutes=int(self.settings.autopilot_cooldown_minutes)
                )
                self._cooldown_until_utc = cd_until
                cd_iso = cd_until.strftime("%Y-%m-%dT%H:%M:%SZ")
                self._schedule_post_cooldown_wakeup(cd_until)
                self.tracker.set_non_running_state(
                    "COOLDOWN",
                    detail=f"Đang nghỉ làm mát {self.settings.autopilot_cooldown_minutes} phút (còn {len(rem_missing)} slot trong vùng đệm 24–48h).",
                    cooldown_until_iso=cd_iso,
                    next_tick_iso=cd_iso,
                    next_upcoming_slot_iso=next_ref.slot_iso_utc if next_ref else "",
                    next_upcoming_slot_format=next_ref.video_format if next_ref else "",
                )
            else:
                self._cooldown_until_utc = None
                await self.sync_tracker_from_db()

    async def _select_best_idea_with_critic(
        self,
        *,
        channel: dict[str, Any],
        video_format: VideoFormat,
    ) -> tuple[dict[str, Any], int, int]:
        """Generate 4 Christ-centered ideas and use AI Critic to score & select #1."""
        channel_id = int(channel["id"])
        anchor_data = await self.db.get_channel_niche_anchor_videos(
            channel_id, top_limit=15, recent_limit=10
        )
        history_rows = await self.db.list_channel_video_history(channel_id, limit=50)
        existing_entries: list[str] = []
        seen_low: set[str] = set()
        for row in history_rows:
            t = str(row["title"]).strip()
            if t and t.lower() not in seen_low:
                seen_low.add(t.lower())
                existing_entries.append(f"- {t}")
        for jt in await self.db.list_recent_video_titles(channel_id, limit=30):
            if jt.strip() and jt.strip().lower() not in seen_low:
                seen_low.add(jt.strip().lower())
                existing_entries.append(f"- {jt.strip()}")

        preset = channel.get("media_preset") or {}
        llm = LLMClient(settings=self.settings)
        base_focus = (
            "Vary deep Biblical devotionals across 8 to 13 minutes with vivid Gospel/Psalm narratives and extended guided prayer"
            if video_format == "LONG_FORM"
            else "High-retention 35-50s Christ-centered encouragement & short daily prayer"
        )
        trend_signal_block = ""
        if self.settings.autopilot_use_trending_signals:
            try:
                recent_trends = await self.db.get_recent_in_niche_trending_signals(
                    max_age_days=7, limit=3
                )
                trend_signal_block = format_trending_signals_for_autopilot(
                    recent_trends
                )
            except Exception as t_exc:
                logger.debug("Autopilot trending signal lookup skipped: %s", t_exc)

        focus_hint = (
            f"{base_focus}\n\n{trend_signal_block}"
            if trend_signal_block
            else base_focus
        )
        ideas = await llm.generate_video_ideas(
            channel_name=str(channel["name"]),
            channel_handle=str(channel.get("channel_handle") or "@divinewisdom258"),
            existing_entries=existing_entries,
            winning_past_videos=list(anchor_data.get("formatted_anchor_lines") or []),
            channel_niche=str(preset.get("niche") or self.settings.channel_core_niche),
            channel_persona=str(preset.get("persona") or ""),
            count=4,
            format_mode=video_format,
            focus=focus_hint,
            channel_language=str(preset.get("default_language") or "en"),
        )

        self.tracker.update_stage(
            "stage_1_idea",
            status="ACTIVE",
            note="AI Critic đang chấm điểm 4 ý tưởng...",
            current=1,
            total=2,
            detail="AI Critic đang chấm điểm 4 ý tưởng (Hook • Chiều sâu Kinh Thánh • Độ mới)...",
        )

        candidates_digest = [
            {
                "candidate_number": idx,
                "title": it.get("title"),
                "angle": it.get("angle"),
                "hook": it.get("hook"),
                "target_minutes": it.get("target_minutes"),
            }
            for idx, it in enumerate(ideas, start=1)
        ]
        trend_critic_note = (
            f"\n{trend_signal_block}\n(Bonus tie-breaker: reward ideas that tap naturally into one of these fresh Christ-centered breakout sub-niches while staying 100% Biblical.)\n"
            if trend_signal_block
            else ""
        )
        critic_prompt = (
            "You are the Executive Christian YouTube Showrunner Critic.\n"
            f"Evaluate these {len(ideas)} `{video_format}` candidates on 3 criteria (0-100 total):\n"
            "1. Spoken 3-second Hook emotional & spiritual pull (0-40)\n"
            "2. Authentic Christ-centered / Biblical Scripture depth (0-35)\n"
            "3. Freshness & non-repetition against past channel titles (0-25)\n"
            f"{trend_critic_note}\n"
            f"Candidates:\n{json.dumps(candidates_digest, ensure_ascii=False, indent=2)}\n\n"
            'Return ONLY valid JSON: {"winner_number": 1, "winner_score": 94, "reason": "Short 1-sentence reason"}'
        )
        winner_num = 1
        winner_score = 90
        try:
            verdict = await llm.generate_json(
                critic_prompt,
                temperature=0.25,
                max_tokens=450,
            )
            cand_n = int(verdict.get("winner_number") or 1)
            if 1 <= cand_n <= len(ideas):
                winner_num = cand_n
            winner_score = max(70, min(100, int(verdict.get("winner_score") or 92)))
        except Exception as exc:
            logger.warning("AI Critic fallback to candidate #1: %s", exc)

        chosen = dict(ideas[winner_num - 1])
        return chosen, winner_num, winner_score

    async def run_autopilot_slot(
        self,
        slot: AutopilotSlot,
        channel: dict[str, Any],
    ) -> bool:
        """Produce, validate (6-Point Auto-QA), backup to Drive, and schedule ONE Autopilot video."""
        channel_id = int(channel["id"])
        job_id = f"vid_auto_{uuid.uuid4().hex[:6]}"
        now_iso = utc_now_iso()
        await self.db.set_autopilot_state_values({"last_run_at": now_iso})
        run_id = await self.db.create_autopilot_run(
            job_id=job_id,
            slot_iso=slot.slot_iso_utc,
            video_format=slot.video_format,
            status="RUNNING",
        )
        self.tracker.start_run(
            job_id=job_id,
            video_format=slot.video_format,
            target_slot_iso=slot.slot_iso_utc,
            next_tick_iso=self._next_tick_iso(),
        )

        slot_target_minutes: Optional[float] = None
        ep_ctx: Optional[dict[str, Any]] = None
        try:
            # Stage 1 (5%): Active Multi-Episode Series Check OR Idea Generation + AI Critic
            series_eng = SeriesEngine(settings=self.settings, db=self.db)
            if self.settings.series_autopilot_priority:
                ep_ctx = await series_eng.get_next_episode_context(
                    fmt=slot.video_format,
                    autopilot_only=True,
                )

            if ep_ctx is not None:
                topic_en = str(ep_ctx["standardized_title_en"]).strip()
                init_title_vi = str(ep_ctx["standardized_title_vi"]).strip()
                win_score = 100
                notes_parts: list[str] = []
                if slot.video_format == "LONG_FORM":
                    slot_target_minutes = float(random.choice((9, 10, 11, 12)))
                    script_budget_min = min(15.0, round(slot_target_minutes * 1.10, 1))
                    notes_parts.append(f"Target duration: {script_budget_min:.1f} minutes")
                notes_parts.append(str(ep_ctx["prompt_injection_notes"]))
                notes_str = " | ".join(notes_parts) or None

                self.tracker.update_stage(
                    "stage_1_idea",
                    status="DONE",
                    note=f"Series {ep_ctx['series_id']} Tập {ep_ctx['episode_number']}/{ep_ctx['total_episodes']}",
                    current=2,
                    total=2,
                    detail=(
                        f"📚 Ưu tiên chuỗi {ep_ctx['series_id']} "
                        f"({ep_ctx['label_prefix_en']}) — bắt đầu viết kịch bản nối mạch..."
                    ),
                    title_en=topic_en,
                    title_vi=init_title_vi,
                    force_mirror=True,
                )
            else:
                chosen_idea, win_idx, win_score = await self._select_best_idea_with_critic(
                    channel=channel,
                    video_format=slot.video_format,
                )
                topic_en = str(chosen_idea.get("title") or "Trusting Jesus in Every Storm").strip()
                init_title_vi = str(chosen_idea.get("title_vi") or "").strip()

                notes_parts = []
                if slot.video_format == "LONG_FORM":
                    raw_tm = str(chosen_idea.get("target_minutes") or "")
                    nums = [
                        float(x)
                        for x in __import__("re").findall(r"\d+(?:\.\d+)?", raw_tm)
                    ]
                    parsed_tm = (sum(nums[:2]) / len(nums[:2])) if nums else float(random.choice((8, 9, 10, 11, 12)))
                    slot_target_minutes = float(max(8.0, min(13.0, round(parsed_tm, 1))))
                    # Add 10% word-budget headroom so spoken neural TTS pace (~160 WPM) reliably clears >=92% of slot_target_minutes
                    script_budget_min = min(15.0, round(slot_target_minutes * 1.10, 1))
                    notes_parts.append(f"Target duration: {script_budget_min:.1f} minutes")

                if chosen_idea.get("angle"):
                    notes_parts.append(f"Thematic angle: {chosen_idea['angle']}")
                if chosen_idea.get("hook"):
                    notes_parts.append(
                        f"Opening hook concept (express in 100% original English): {chosen_idea['hook']}"
                    )
                if slot.video_format == "LONG_FORM" and chosen_idea.get("chapter_outline"):
                    joined_out = " ; ".join(
                        str(b).strip() for b in chosen_idea["chapter_outline"][:8] if str(b).strip()
                    )
                    if joined_out:
                        notes_parts.append(f"Suggested chapter structure: {joined_out}")
                notes_str = " | ".join(notes_parts) or None

                self.tracker.update_stage(
                    "stage_1_idea",
                    status="DONE",
                    note=f"Đã chọn #{win_idx}/4 ({win_score}/100)",
                    current=2,
                    total=2,
                    detail=f"Đã chọn ý tưởng #{win_idx}/4 ({win_score}/100) — bắt đầu viết kịch bản...",
                    title_en=topic_en,
                    title_vi=init_title_vi,
                    force_mirror=True,
                )

            await self.db.create_video_job(
                job_id=job_id,
                channel_id=channel_id,
                discord_thread_id=None,
                video_format=slot.video_format,
                request_data={
                    "topic": topic_en,
                    "notes": notes_str,
                    "requested_by": "AutopilotEngine",
                    "schedule_source": "AUTO",
                    "target_slot_iso": slot.slot_iso_utc,
                    "slot_target_minutes": slot_target_minutes,
                    "initial_title_vi": init_title_vi,
                    "critic_score": win_score,
                    "series_id": ep_ctx["series_id"] if ep_ctx else None,
                    "episode_number": ep_ctx["episode_number"] if ep_ctx else None,
                },
                state="RUNNING",
            )

            # Stages 2..5 (70%): Silent Full HD 1080p Pipeline with Live Tracker Events
            self.tracker.update_stage(
                "stage_2_script",
                status="ACTIVE",
                note="Đang khởi tạo kịch bản...",
                current=0,
                total=2,
            )
            result = await self.pipeline.run(
                job_id=job_id,
                channel_id=channel_id,
                topic=topic_en,
                video_format=slot.video_format,
                notes=notes_str,
                version=1,
                on_event=self.tracker.handle_pipeline_event,
                run_source="AUTO",
                series_context=ep_ctx,
            )
            if slot_target_minutes is not None:
                result.storyboard["slot_target_minutes"] = slot_target_minutes

            # Stage 6 (5%): Strict 6-Point Auto-QA Gate
            self.tracker.update_stage(
                "stage_6_qa",
                status="ACTIVE",
                note="Đang kiểm tra 6 tiêu chí...",
                current=0,
                total=6,
                detail="🔍 Đang kiểm tra Cổng Auto-QA nghiêm ngặt (6 tiêu chí)...",
                title_en=str(result.storyboard.get("title") or topic_en),
                title_vi=str(result.storyboard.get("title_vi") or init_title_vi),
            )
            auto_qa = await run_auto_qa(
                video_path=result.video_path,
                subtitles_path=result.subtitles_path,
                storyboard=result.storyboard,
                scene_diagnostics=result.scene_diagnostics,
                video_format=slot.video_format,
                target_minutes=slot_target_minutes,
                min_sharpness_threshold=self.settings.image_min_sharpness,
            )

            preview_url = (
                f"http://127.0.0.1:{self.settings.local_preview_port}/preview/{job_id}.mp4"
            )
            merged_qa = {**result.qa_report, "autopilot_6pt": auto_qa}
            req_payload = {
                "topic": topic_en,
                "notes": notes_str,
                "requested_by": "AutopilotEngine",
                "schedule_source": "AUTO",
                "target_slot_iso": slot.slot_iso_utc,
                "slot_target_minutes": slot_target_minutes,
                "storyboard": result.storyboard,
                "title_vi": result.storyboard.get("title_vi") or init_title_vi,
                "overview_vi": result.storyboard.get("overview_vi") or "",
                "outline_vi": result.storyboard.get("outline_vi") or [],
                "discord_review_vi": result.storyboard.get("discord_review_vi") or {},
                "qa_report": merged_qa,
                "scene_diagnostics": result.scene_diagnostics,
                "visual_summary": result.visual_summary or result.stock_summary,
                "preview_url": preview_url,
            }

            if not auto_qa["passed"]:
                self.tracker.update_stage(
                    "stage_6_qa",
                    status="FAILED",
                    note=auto_qa["summary"],
                    current=int(auto_qa["passed_count"]),
                    total=6,
                    detail=f"Auto-QA chặn đăng YouTube ({auto_qa['summary']})",
                    force_mirror=True,
                )
                await self.db.update_video_job(
                    job_id,
                    state="QA_FAILED",
                    request_data=req_payload,
                    local_paths=result.to_local_paths_dict(),
                    audit_event=f"Autopilot 6-Point QA FAILED ({auto_qa['summary']}): {'; '.join(auto_qa['failed_reasons'])}",
                )
                await self.db.update_autopilot_run(
                    run_id,
                    status="QA_FAILED",
                    qa_report=auto_qa,
                    error_message="; ".join(auto_qa["failed_reasons"])[:500],
                )
                await self._record_failure_and_maybe_trip_breaker(
                    job_id=job_id,
                    slot=slot,
                    reason="; ".join(auto_qa["failed_reasons"]),
                    preview_url=preview_url,
                    qa_report=auto_qa,
                )
                return False

            self.tracker.update_stage(
                "stage_6_qa",
                status="DONE",
                note="6/6 PASS",
                current=6,
                total=6,
                detail="✅ Auto-QA đạt tuyệt đối 6/6 tiêu chí — chuẩn bị sao lưu Drive & hẹn giờ YouTube...",
                force_mirror=True,
            )

            # Stage 7 (10%): Google Drive Backup + YouTube Scheduled Upload
            self.tracker.update_stage(
                "stage_7_publish",
                status="ACTIVE",
                note="Đang sao lưu Google Drive...",
                current=1,
                total=3,
                detail="☁️ Đang sao lưu bộ tệp Full HD 1080p lên Google Drive...",
            )
            drive_info: dict[str, Any] = {}
            drive_url = ""
            try:
                gdrive = GDriveClient(
                    channel_id=channel_id, settings=self.settings, db=self.db
                )
                drive_info = await gdrive.upload_job_artifacts(
                    job_id=job_id,
                    local_paths=result.to_local_paths_dict(),
                )
                drive_url = str(drive_info.get("folder_link") or "")
            except (GDriveAPIError, Exception) as gd_exc:
                logger.warning("Autopilot Drive backup warning (continuing to YouTube): %s", gd_exc)

            vn_slot_short = slot.slot_vn.strftime("%H:%M %d/%m")
            self.tracker.update_stage(
                "stage_7_publish",
                status="ACTIVE",
                note="Đang tải lên & hẹn giờ YouTube...",
                current=2,
                total=3,
                detail=f"🚀 Đang tải video 1080p lên YouTube & hẹn giờ công chiếu ({vn_slot_short})...",
            )

            final_en_title = str(result.storyboard.get("title") or topic_en).strip()
            final_en_desc = str(result.storyboard.get("description") or final_en_title).strip()
            final_tags = (
                result.storyboard.get("tags")
                if isinstance(result.storyboard.get("tags"), list)
                else []
            )
            dur_int = int(round(float(auto_qa["duration_sec"])))

            yt_client = YouTubeClient(
                channel_id=channel_id, settings=self.settings, db=self.db
            )
            upload_res = await yt_client.upload_scheduled_video(
                video_path=result.video_path,
                title=final_en_title,
                description=final_en_desc,
                publish_at_iso=slot.slot_iso_utc,
                tags=final_tags,
                thumbnail_path=result.thumbnail_path,
                subtitles_path=result.subtitles_path,
                language="en",
                video_format=slot.video_format,
                duration_sec=dur_int,
                job_id=job_id,
            )
            yt_vid_id = str(upload_res["youtube_video_id"])
            studio_url = str(
                upload_res.get("studio_url")
                or f"https://studio.youtube.com/video/{yt_vid_id}/edit"
            )

            series_done_info = await series_eng.mark_episode_uploaded(
                job_id=job_id,
                youtube_video_id=yt_vid_id,
                new_status="SCHEDULED",
            )
            if (
                series_done_info
                and series_done_info.get("series_completed")
                and series_done_info.get("series")
                and self._on_series_completed is not None
            ):
                try:
                    await self._on_series_completed(
                        build_series_completed_embed(series_done_info["series"])
                    )
                except Exception as sc_exc:
                    logger.debug("Series completion Discord notify skipped: %s", sc_exc)

            await self.db.update_video_job(
                job_id,
                state="SCHEDULED",
                request_data=req_payload,
                local_paths=result.to_local_paths_dict(),
                gdrive_links=drive_info,
                audit_event=f"Autopilot SCHEDULED on YouTube ({yt_vid_id}) for {slot.slot_iso_utc}",
            )
            await self.db.upsert_publish_schedule(
                job_id=job_id,
                channel_id=channel_id,
                publish_at=slot.slot_iso_utc,
                youtube_video_id=yt_vid_id,
                upload_status="SCHEDULED",
                verify_status="VERIFIED",
                video_format=slot.video_format,
                duration_sec=dur_int,
                resolution=auto_qa["resolution"],
                title_en=final_en_title,
                title_vi=str(req_payload["title_vi"] or ""),
                overview_vi=str(req_payload["overview_vi"] or ""),
                outline_vi=list(req_payload["outline_vi"] or []),
                schedule_source="AUTO",
                qa_summary="✅ 6/6 PASS",
                drive_url=drive_url,
                youtube_studio_url=studio_url,
                status="SCHEDULED",
            )
            await self.db.update_autopilot_run(
                run_id,
                status="SCHEDULED",
                qa_report=auto_qa,
                error_message=None,
            )

            state_updates: dict[str, Any] = {
                "consecutive_failures": 0,
                "paused_reason": "",
                "last_success_at": utc_now_iso(),
            }
            if slot.video_format == "LONG_FORM":
                state_updates["last_long_slot_date"] = slot.slot_date_vn
            await self.db.set_autopilot_state_values(state_updates)

            self.tracker.update_stage(
                "stage_7_publish",
                status="DONE",
                note=f"Đã hẹn giờ {slot.slot_vn.strftime('%H:%M')}",
                current=3,
                total=3,
                detail=f"✅ Đã hẹn giờ YouTube thành công: {format_vn_schedule_time(slot.slot_iso_utc, self.settings.timezone)}",
                force_mirror=True,
            )
            bilingual_done = _bilingual_heading_short(
                final_en_title, str(req_payload["title_vi"] or "") or None, max_len=140
            )
            self.tracker.record_completed_summary(
                f"🤖 **`{job_id}`** (`{slot.video_format}`) — **{bilingual_done}**\n"
                f"🗓️ {format_vn_schedule_bold_countdown(slot.slot_iso_utc, self.settings.timezone)} • [YT Studio]({studio_url})"
            )

            if self._on_slot_scheduled is not None:
                await self._on_slot_scheduled(
                    {
                        "job_id": job_id,
                        "youtube_video_id": yt_vid_id,
                        "format": slot.video_format,
                        "duration_sec": dur_int,
                        "resolution": auto_qa["resolution"],
                        "title_en": final_en_title,
                        "title_vi": str(req_payload["title_vi"] or ""),
                        "overview_vi": str(req_payload["overview_vi"] or ""),
                        "outline_vi": list(req_payload["outline_vi"] or []),
                        "publish_at_iso": slot.slot_iso_utc,
                        "schedule_source": "AUTO",
                        "qa_summary": "✅ 6/6 PASS",
                        "drive_url": drive_url,
                        "youtube_studio_url": studio_url,
                        "watch_url": upload_res.get("watch_url") or f"https://youtu.be/{yt_vid_id}",
                        "thumbnail_path": str(result.thumbnail_path),
                    }
                )
            return True

        except Exception as exc:
            logger.exception("Autopilot slot failed for %s (%s)", job_id, slot.slot_iso_utc)
            err_txt = str(exc)[:450]
            await self.db.update_autopilot_run(
                run_id,
                status="ERROR",
                error_message=err_txt,
            )
            try:
                existing = await self.db.get_video_job(job_id)
                if existing is not None:
                    await self.db.update_video_job(
                        job_id,
                        state="FAILED",
                        audit_event=f"Autopilot error: {err_txt}",
                    )
            except Exception:
                pass
            await self._record_failure_and_maybe_trip_breaker(
                job_id=job_id,
                slot=slot,
                reason=err_txt,
                preview_url=None,
                qa_report=None,
            )
            return False

    async def _record_failure_and_maybe_trip_breaker(
        self,
        *,
        job_id: str,
        slot: AutopilotSlot,
        reason: str,
        preview_url: Optional[str],
        qa_report: Optional[dict[str, Any]],
    ) -> None:
        st = await self.db.get_autopilot_state()
        fails = int(st["consecutive_failures"]) + 1
        max_fails = int(self.settings.autopilot_max_consecutive_fails)
        tripped = fails >= max_fails

        updates: dict[str, Any] = {"consecutive_failures": fails}
        if tripped:
            pause_msg = f"Dừng tự động sau {fails}/{max_fails} lỗi liên tiếp ({job_id}: {reason[:160]})"
            updates["paused_reason"] = pause_msg
            updates["enabled"] = False
            self.tracker.set_non_running_state(
                "PAUSED",
                detail=pause_msg,
                paused_reason=pause_msg,
                next_tick_iso=self._next_tick_iso(),
            )
            if self._on_state_changed is not None:
                try:
                    await self._on_state_changed()
                except Exception:
                    pass

        await self.db.set_autopilot_state_values(updates)

        if self._on_alert is not None:
            vn_slot_str = format_vn_schedule_time(
                slot.slot_iso_utc, tz_name=self.settings.timezone
            )
            title = (
                "🛑 CẦU DAO AUTOPILOT ĐÃ KÍCH HOẠT (TẠM DỪNG AN TOÀN)"
                if tripped
                else "⚠️ AUTOPILOT CHẶN ĐĂNG VIDEO / GẶP LỖI"
            )
            desc_lines = [
                f"• **Job ID:** `{job_id}` (`{slot.video_format}`)",
                f"• **Slot mục tiêu:** `{vn_slot_str}`",
                f"• **Số lỗi liên tiếp:** `{fails}/{max_fails}`",
                f"• **Nguyên nhân:** {reason[:600]}",
            ]
            if preview_url:
                desc_lines.append(
                    f"• **Xem bản nháp cục bộ (đã chặn tải lên YouTube):** {preview_url}"
                )
            if tripped:
                desc_lines.append(
                    "\n👉 **Cách mở lại:** Sau khi kiểm tra `/check-apis`, gõ `/autopilot-toggle` hoặc `/autopilot-run-now`."
                )
            alert_embed = discord.Embed(
                title=title,
                description="\n".join(desc_lines)[:3900],
                color=discord.Color(STUDIO_COLOR_RED),
                timestamp=datetime.now(timezone.utc),
            )
            if qa_report and qa_report.get("checks"):
                chk_lines = [
                    f"{'✅' if ok else '❌'} `{k}`"
                    for k, ok in (qa_report["checks"] or {}).items()
                ]
                alert_embed.add_field(
                    name=f"Chi tiết Auto-QA ({qa_report.get('summary')})",
                    value=" • ".join(chk_lines)[:1000],
                    inline=False,
                )
            alert_embed.set_footer(text=STUDIO_FOOTER_TEXT)
            try:
                await self._on_alert(alert_embed)
            except Exception as exc:
                logger.debug("Autopilot alert send notice: %s", exc)

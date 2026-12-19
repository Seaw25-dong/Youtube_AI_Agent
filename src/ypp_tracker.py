"""YouTube Partner Program (YPP) Monetization Progress Tracker (`/ypp-progress` & `/ypp-set-hours`).

Tracks live channel metrics against YouTube's official two-tier Partner Program thresholds:
  - Tier 1 (Early YPP — Fan Funding: Memberships, Super Chat, Shopping):
      * 500 Subscribers
      * 3 public uploads in the last 90 days
      * AND (3,000 public watch hours in 365d OR 3,000,000 public Shorts views in 90d)
  - Tier 2 (Full YPP — Watch Page + Shorts Feed Ad Revenue Sharing):
      * 1,000 Subscribers
      * AND (4,000 public watch hours in 365d OR 10,000,000 public Shorts views in 90d)
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo

import discord
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from src.config import Settings, get_settings
from src.db import Database, get_db, utc_now_iso
from src.integrations.youtube_client import YouTubeClient
from src.slot_calculator import parse_iso_utc
from src.studio_utils import (
    STUDIO_COLOR_BLUE,
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_FOOTER_TEXT,
)

logger = logging.getLogger(__name__)

# Official YouTube Partner Program (YPP) Threshold Constants
YPP_TIER1_SUBSCRIBERS = 500
YPP_TIER1_UPLOADS_90D = 3
YPP_TIER1_WATCH_HOURS_365D = 3000.0
YPP_TIER1_SHORTS_VIEWS_90D = 3_000_000

YPP_TIER2_SUBSCRIBERS = 1000
YPP_TIER2_WATCH_HOURS_365D = 4000.0
YPP_TIER2_SHORTS_VIEWS_90D = 10_000_000

WatchHoursSource = Literal["ANALYTICS_API", "MANUAL", "UNAVAILABLE"]

YT_ANALYTICS_READONLY_SCOPE = "https://www.googleapis.com/auth/yt-analytics.readonly"


def build_ypp_progress_bar(
    current: float,
    target: float,
    *,
    width: int = 20,
) -> tuple[str, float]:
    """Build `[████████░░░░░░░░░░░░] 42.5%` ASCII progress bar and return `(bar_str, display_pct)`."""
    if target <= 0:
        return f"[{'█' * width}] 100.0%", 100.0
    raw_pct = max(0.0, (float(current) / float(target)) * 100.0)
    clamped_pct = min(100.0, raw_pct)
    filled = int(round((clamped_pct / 100.0) * width))
    filled = max(0, min(width, filled))
    bar = f"[{'█' * filled}{'░' * (width - filled)}] {clamped_pct:.1f}%"
    return bar, round(clamped_pct, 2)


def _format_signed_int_delta(val: Optional[int], unit: str = "") -> str:
    if val is None:
        return ""
    suffix = f" {unit}".rstrip() if unit else ""
    if val > 0:
        return f" (`+{val:,}{suffix}`)"
    if val < 0:
        return f" (`{val:,}{suffix}`)"
    return f" (`±0{suffix}`)"


def _format_signed_float_delta(val: Optional[float], unit: str = "h") -> str:
    if val is None:
        return ""
    if abs(val) < 0.05:
        return f" (`±0.0{unit}`)"
    sign = "+" if val > 0 else ""
    return f" (`{sign}{val:,.1f}{unit}`)"


def _format_vn_timestamp(iso_str: str, tz_name: str = "Asia/Ho_Chi_Minh") -> str:
    dt = parse_iso_utc(iso_str)
    if dt is None:
        return iso_str or "N/A"
    try:
        tz = ZoneInfo((tz_name or "Asia/Ho_Chi_Minh").strip())
    except Exception:
        tz = ZoneInfo("Asia/Ho_Chi_Minh")
    return dt.astimezone(tz).strftime("%d/%m/%Y %H:%M")


def is_short_video_record(video: dict[str, Any]) -> bool:
    """Classify a synced `youtube_videos` record as YouTube Shorts vs Long-form.

    Matches official Shorts rule: duration <= 180s (when duration > 0) OR tagged `#shorts`.
    """
    title_low = str(video.get("title") or "").lower()
    if "#shorts" in title_low or "#short " in f"{title_low} ":
        return True
    raw_tags = video.get("tags")
    if isinstance(raw_tags, list):
        for t in raw_tags:
            cleaned_t = str(t).strip().lower().lstrip("#")
            if cleaned_t in ("shorts", "short", "youtubeshorts"):
                return True
    dur = int(video.get("duration_sec") or 0)
    return 0 < dur <= 180


def compute_video_window_metrics(
    videos: Sequence[dict[str, Any]],
    *,
    now_dt: Optional[datetime] = None,
) -> dict[str, int]:
    """Compute 90-day public uploads, 90-day public Shorts views, and 365-day public Long-form views."""
    ref_now = (now_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
    cutoff_90d = ref_now - timedelta(days=90)
    cutoff_365d = ref_now - timedelta(days=365)

    uploads_90d = 0
    shorts_uploads_90d = 0
    shorts_views_90d = 0
    long_uploads_365d = 0
    long_views_365d = 0
    public_total_counted = 0

    for v in videos:
        privacy = str(v.get("privacy_status") or "").strip().lower()
        if privacy != "public":
            continue
        pub_raw = str(v.get("published_at") or v.get("synced_at") or "").strip()
        pub_dt = parse_iso_utc(pub_raw)
        if pub_dt is None:
            continue

        public_total_counted += 1
        views = max(0, int(v.get("views") or 0))
        short_flag = is_short_video_record(v)

        if pub_dt >= cutoff_90d:
            uploads_90d += 1
            if short_flag:
                shorts_uploads_90d += 1
                shorts_views_90d += views

        if (not short_flag) and pub_dt >= cutoff_365d:
            long_uploads_365d += 1
            long_views_365d += views

    return {
        "uploads_90d": uploads_90d,
        "shorts_uploads_90d": shorts_uploads_90d,
        "shorts_views_90d": shorts_views_90d,
        "long_uploads_365d": long_uploads_365d,
        "long_views_365d": long_views_365d,
        "public_videos_evaluated": public_total_counted,
    }


async def try_fetch_analytics_watch_hours_365d(
    credentials: Optional[Credentials],
    *,
    now_dt: Optional[datetime] = None,
    analytics_service_builder: Optional[Any] = None,
) -> tuple[Optional[float], str]:
    """Query YouTube Analytics API v2 (`estimatedMinutesWatched` over 365d) if authorized.

    Returns `(watch_hours_or_none, status_reason)` and NEVER raises on missing scope / 401 / 403.
    """
    if credentials is None:
        return None, "missing_credentials"

    scopes = {str(s).strip() for s in (credentials.scopes or []) if str(s).strip()}
    has_analytics_scope = any(
        s == YT_ANALYTICS_READONLY_SCOPE
        or s.endswith("/yt-analytics.readonly")
        or s.endswith("/yt-analytics-monetary.readonly")
        for s in scopes
    )
    if not has_analytics_scope:
        return None, "scope_not_authorized"

    ref_now = (now_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
    end_date_str = ref_now.strftime("%Y-%m-%d")
    start_date_str = (ref_now - timedelta(days=365)).strftime("%Y-%m-%d")

    def _query_analytics() -> dict[str, Any]:
        if analytics_service_builder is not None:
            service = analytics_service_builder(credentials)
        else:
            service = build(
                "youtubeAnalytics",
                "v2",
                credentials=credentials,
                cache_discovery=False,
            )
        return (
            service.reports()
            .query(
                ids="channel==MINE",
                startDate=start_date_str,
                endDate=end_date_str,
                metrics="estimatedMinutesWatched",
            )
            .execute()
        )

    try:
        resp = await asyncio.to_thread(_query_analytics)
        rows = resp.get("rows") or []
        minutes_watched = float(rows[0][0]) if (rows and rows[0]) else 0.0
        hours_watched = round(max(0.0, minutes_watched / 60.0), 2)
        return hours_watched, "ok"
    except HttpError as http_exc:
        status_code = getattr(getattr(http_exc, "resp", None), "status", "unknown")
        logger.info(
            "YouTube Analytics API watch-hours fallback (HTTP %s) — using SQLite manual_watch_hours_365d.",
            status_code,
        )
        return None, f"http_{status_code}"
    except Exception as exc:
        logger.info("YouTube Analytics API watch-hours fallback: %s", exc)
        return None, f"error:{type(exc).__name__}"


def evaluate_ypp_progress(
    *,
    subscribers: int,
    total_views: int,
    uploads_90d: int,
    shorts_views_90d: int,
    watch_hours_365d: float,
    watch_hours_source: WatchHoursSource,
    long_views_365d: int = 0,
    long_uploads_365d: int = 0,
    shorts_uploads_90d: int = 0,
    manual_watch_hours_updated_at: str = "",
    previous_snapshot: Optional[dict[str, Any]] = None,
    historical_snapshots: Sequence[dict[str, Any]] = (),
    now_iso: Optional[str] = None,
) -> dict[str, Any]:
    """Deterministically compute all YPP Tier 1 & Tier 2 percentages, bars, deltas, closer path & ETA."""
    subs = max(0, int(subscribers))
    tot_views = max(0, int(total_views))
    up_90 = max(0, int(uploads_90d))
    sh_views_90 = max(0, int(shorts_views_90d))
    wh_365 = round(max(0.0, float(watch_hours_365d)), 2)
    curr_iso = now_iso or utc_now_iso()

    # Progress bars & percentages
    subs_t1_bar, subs_t1_pct = build_ypp_progress_bar(subs, YPP_TIER1_SUBSCRIBERS)
    subs_t2_bar, subs_t2_pct = build_ypp_progress_bar(subs, YPP_TIER2_SUBSCRIBERS)
    uploads_t1_bar, uploads_t1_pct = build_ypp_progress_bar(up_90, YPP_TIER1_UPLOADS_90D)

    shorts_t1_bar, shorts_t1_pct = build_ypp_progress_bar(
        sh_views_90, YPP_TIER1_SHORTS_VIEWS_90D
    )
    shorts_t2_bar, shorts_t2_pct = build_ypp_progress_bar(
        sh_views_90, YPP_TIER2_SHORTS_VIEWS_90D
    )

    wh_t1_bar, wh_t1_pct = build_ypp_progress_bar(wh_365, YPP_TIER1_WATCH_HOURS_365D)
    wh_t2_bar, wh_t2_pct = build_ypp_progress_bar(wh_365, YPP_TIER2_WATCH_HOURS_365D)

    # Remaining counts
    subs_t1_rem = max(0, YPP_TIER1_SUBSCRIBERS - subs)
    subs_t2_rem = max(0, YPP_TIER2_SUBSCRIBERS - subs)
    uploads_t1_rem = max(0, YPP_TIER1_UPLOADS_90D - up_90)
    shorts_t1_rem = max(0, YPP_TIER1_SHORTS_VIEWS_90D - sh_views_90)
    shorts_t2_rem = max(0, YPP_TIER2_SHORTS_VIEWS_90D - sh_views_90)
    wh_t1_rem = round(max(0.0, YPP_TIER1_WATCH_HOURS_365D - wh_365), 2)
    wh_t2_rem = round(max(0.0, YPP_TIER2_WATCH_HOURS_365D - wh_365), 2)

    # Tier 1 & Tier 2 eligibility evaluation
    t1_subs_ok = subs >= YPP_TIER1_SUBSCRIBERS
    t1_uploads_ok = up_90 >= YPP_TIER1_UPLOADS_90D
    t1_watch_ok = wh_365 >= YPP_TIER1_WATCH_HOURS_365D
    t1_shorts_ok = sh_views_90 >= YPP_TIER1_SHORTS_VIEWS_90D
    tier1_unlocked = t1_subs_ok and t1_uploads_ok and (t1_watch_ok or t1_shorts_ok)
    if tier1_unlocked:
        if t1_watch_ok and t1_shorts_ok:
            tier1_via: Optional[str] = "BOTH"
        elif t1_watch_ok:
            tier1_via = "WATCH_HOURS"
        else:
            tier1_via = "SHORTS_VIEWS"
    else:
        tier1_via = None

    t2_subs_ok = subs >= YPP_TIER2_SUBSCRIBERS
    t2_watch_ok = wh_365 >= YPP_TIER2_WATCH_HOURS_365D
    t2_shorts_ok = sh_views_90 >= YPP_TIER2_SHORTS_VIEWS_90D
    tier2_unlocked = t2_subs_ok and (t2_watch_ok or t2_shorts_ok)
    if tier2_unlocked:
        if t2_watch_ok and t2_shorts_ok:
            tier2_via: Optional[str] = "BOTH"
        elif t2_watch_ok:
            tier2_via = "WATCH_HOURS"
        else:
            tier2_via = "SHORTS_VIEWS"
    else:
        tier2_via = None

    # Closer path comparison (Watch Hours 365d vs Shorts Views 90d)
    t1_wh_ratio = wh_365 / YPP_TIER1_WATCH_HOURS_365D
    t1_sh_ratio = sh_views_90 / YPP_TIER1_SHORTS_VIEWS_90D
    closer_path_t1 = "WATCH_HOURS" if t1_wh_ratio >= t1_sh_ratio else "SHORTS_VIEWS"

    t2_wh_ratio = wh_365 / YPP_TIER2_WATCH_HOURS_365D
    t2_sh_ratio = sh_views_90 / YPP_TIER2_SHORTS_VIEWS_90D
    closer_path_t2 = "WATCH_HOURS" if t2_wh_ratio >= t2_sh_ratio else "SHORTS_VIEWS"

    # Deltas against previous snapshot
    deltas: dict[str, Any] = {
        "has_previous": previous_snapshot is not None,
        "previous_captured_at": previous_snapshot.get("captured_at") if previous_snapshot else None,
        "subscribers": None,
        "total_views": None,
        "uploads_90d": None,
        "shorts_views_90d": None,
        "watch_hours_365d": None,
    }
    if previous_snapshot is not None:
        deltas["subscribers"] = subs - int(previous_snapshot.get("subscribers") or 0)
        deltas["total_views"] = tot_views - int(previous_snapshot.get("total_views") or 0)
        deltas["uploads_90d"] = up_90 - int(previous_snapshot.get("uploads_90d") or 0)
        deltas["shorts_views_90d"] = sh_views_90 - int(
            previous_snapshot.get("shorts_views_90d") or 0
        )
        deltas["watch_hours_365d"] = round(
            wh_365 - float(previous_snapshot.get("watch_hours_365d") or 0.0), 2
        )

    # Growth velocity & estimated days remaining across historical snapshots
    est_days_tier1: Optional[int] = None
    est_days_tier2: Optional[int] = None
    curr_dt = parse_iso_utc(curr_iso) or datetime.now(timezone.utc)

    anchor_snap: Optional[dict[str, Any]] = None
    for snap in reversed(list(historical_snapshots)):
        snap_dt = parse_iso_utc(str(snap.get("captured_at") or ""))
        if snap_dt is None:
            continue
        elapsed_days = (curr_dt - snap_dt).total_seconds() / 86400.0
        if elapsed_days >= 0.125:  # At least 3 hours elapsed to estimate daily velocity safely
            anchor_snap = snap
            break

    velocity: dict[str, Optional[float]] = {
        "subs_per_day": None,
        "shorts_views_per_day": None,
        "watch_hours_per_day": None,
    }
    if anchor_snap is not None:
        anchor_dt = parse_iso_utc(str(anchor_snap.get("captured_at") or ""))
        assert anchor_dt is not None
        dt_days = max(0.125, (curr_dt - anchor_dt).total_seconds() / 86400.0)
        d_subs = subs - int(anchor_snap.get("subscribers") or 0)
        d_sh = sh_views_90 - int(anchor_snap.get("shorts_views_90d") or 0)
        d_wh = wh_365 - float(anchor_snap.get("watch_hours_365d") or 0.0)

        if d_subs > 0:
            velocity["subs_per_day"] = round(d_subs / dt_days, 2)
        if d_sh > 0:
            velocity["shorts_views_per_day"] = round(d_sh / dt_days, 1)
        if d_wh > 0:
            velocity["watch_hours_per_day"] = round(d_wh / dt_days, 2)

        def _eta_for_tier(
            sub_rem: int,
            wh_rem: float,
            sh_rem: int,
        ) -> Optional[int]:
            sub_eta: Optional[int] = 0 if sub_rem == 0 else None
            if sub_rem > 0 and velocity["subs_per_day"]:
                sub_eta = math.ceil(sub_rem / velocity["subs_per_day"])

            path_candidates: list[int] = []
            if wh_rem <= 0 or sh_rem <= 0:
                path_candidates.append(0)
            else:
                if velocity["watch_hours_per_day"]:
                    path_candidates.append(
                        math.ceil(wh_rem / velocity["watch_hours_per_day"])
                    )
                if velocity["shorts_views_per_day"]:
                    path_candidates.append(
                        math.ceil(sh_rem / velocity["shorts_views_per_day"])
                    )
            if sub_eta is None or not path_candidates:
                return None
            combined_days = max(sub_eta, min(path_candidates))
            return combined_days if combined_days <= 3650 else None

        est_days_tier1 = 0 if tier1_unlocked else _eta_for_tier(subs_t1_rem, wh_t1_rem, shorts_t1_rem)
        est_days_tier2 = 0 if tier2_unlocked else _eta_for_tier(subs_t2_rem, wh_t2_rem, shorts_t2_rem)

    return {
        "captured_at": curr_iso,
        "subscribers": subs,
        "total_views": tot_views,
        "uploads_90d": up_90,
        "shorts_uploads_90d": int(shorts_uploads_90d),
        "shorts_views_90d": sh_views_90,
        "long_uploads_365d": int(long_uploads_365d),
        "long_views_365d": int(long_views_365d),
        "watch_hours_365d": wh_365,
        "watch_hours_source": watch_hours_source,
        "manual_watch_hours_updated_at": manual_watch_hours_updated_at,
        "bars": {
            "subs_tier1": subs_t1_bar,
            "subs_tier2": subs_t2_bar,
            "uploads_90d": uploads_t1_bar,
            "shorts_tier1": shorts_t1_bar,
            "shorts_tier2": shorts_t2_bar,
            "watch_hours_tier1": wh_t1_bar,
            "watch_hours_tier2": wh_t2_bar,
        },
        "percentages": {
            "subs_tier1": subs_t1_pct,
            "subs_tier2": subs_t2_pct,
            "uploads_90d": uploads_t1_pct,
            "shorts_tier1": shorts_t1_pct,
            "shorts_tier2": shorts_t2_pct,
            "watch_hours_tier1": wh_t1_pct,
            "watch_hours_tier2": wh_t2_pct,
        },
        "remaining": {
            "subs_tier1": subs_t1_rem,
            "subs_tier2": subs_t2_rem,
            "uploads_90d": uploads_t1_rem,
            "shorts_tier1": shorts_t1_rem,
            "shorts_tier2": shorts_t2_rem,
            "watch_hours_tier1": wh_t1_rem,
            "watch_hours_tier2": wh_t2_rem,
        },
        "tier1": {
            "unlocked": tier1_unlocked,
            "unlocked_via": tier1_via,
            "subs_ok": t1_subs_ok,
            "uploads_ok": t1_uploads_ok,
            "watch_ok": t1_watch_ok,
            "shorts_ok": t1_shorts_ok,
            "closer_path": closer_path_t1,
            "estimated_days_remaining": est_days_tier1,
        },
        "tier2": {
            "unlocked": tier2_unlocked,
            "unlocked_via": tier2_via,
            "subs_ok": t2_subs_ok,
            "watch_ok": t2_watch_ok,
            "shorts_ok": t2_shorts_ok,
            "closer_path": closer_path_t2,
            "estimated_days_remaining": est_days_tier2,
        },
        "deltas": deltas,
        "velocity": velocity,
    }


def build_ypp_progress_embed(
    report: dict[str, Any],
    *,
    channel_title: str = "Divine Wisdom Daily",
    channel_handle: str = "",
    tz_name: str = "Asia/Ho_Chi_Minh",
    is_daily_auto_report: bool = False,
) -> discord.Embed:
    """Render rich Vietnamese YPP Monetization Progress Discord Embed."""
    t1 = report["tier1"]
    t2 = report["tier2"]
    bars = report["bars"]
    rem = report["remaining"]
    pcts = report["percentages"]
    deltas = report["deltas"]

    subs = int(report["subscribers"])
    tot_views = int(report["total_views"])
    up_90 = int(report["uploads_90d"])
    sh_views_90 = int(report["shorts_views_90d"])
    long_views_365 = int(report.get("long_views_365d") or 0)
    wh_365 = float(report["watch_hours_365d"])
    wh_source = str(report["watch_hours_source"] or "UNAVAILABLE").upper()
    manual_upd = str(report.get("manual_watch_hours_updated_at") or "").strip()

    if t2["unlocked"]:
        color_hex = STUDIO_COLOR_EMERALD
        status_badge = "🎉 ĐÃ MỞ KHÓA ĐẦY ĐỦ YPP MỐC 2 (DOANH THU QUẢNG CÁO)"
    elif t1["unlocked"]:
        color_hex = STUDIO_COLOR_GOLD
        status_badge = "🟢 ĐÃ ĐẠT MỐC 1 (FAN FUNDING) — ĐANG TIẾN TỚI MỐC 2"
    else:
        color_hex = STUDIO_COLOR_BLUE
        status_badge = "🚀 ĐANG XÂY KÊNH TIẾN TỚI BẬT KIẾM TIỀN YPP"

    title_prefix = "📊 Báo Cáo YPP Hằng Ngày" if is_daily_auto_report else "💰 Tiến Độ Bật Kiếm Tiền YouTube (YPP)"
    handle_txt = f" (`{channel_handle}`)" if channel_handle else ""
    total_v_delta = _format_signed_int_delta(deltas.get("total_views"), "view")
    prev_note = ""
    if deltas.get("has_previous") and deltas.get("previous_captured_at"):
        prev_vn = _format_vn_timestamp(str(deltas["previous_captured_at"]), tz_name=tz_name)
        prev_note = f"\n📈 _So sánh biến động với mốc kiểm tra trước (`{prev_vn}` Giờ VN)_"

    embed = discord.Embed(
        title=f"{title_prefix} — {channel_title}",
        description=(
            f"**{status_badge}**\n"
            f"• **Kênh:** **{channel_title}**{handle_txt}\n"
            f"• **Tổng lượt xem toàn kênh:** `{tot_views:,}`{total_v_delta}"
            f"{prev_note}"
        ),
        color=discord.Color(color_hex),
        timestamp=datetime.now(timezone.utc),
    )

    # 1. Subscribers field
    sub_delta = _format_signed_int_delta(deltas.get("subscribers"), "sub")
    sub_t1_status = "✅ Đạt Mốc 1" if t1["subs_ok"] else f"Còn thiếu `{rem['subs_tier1']:,}` sub"
    sub_t2_status = "✅ Đạt Mốc 2" if t2["subs_ok"] else f"Còn thiếu `{rem['subs_tier2']:,}` sub"
    embed.add_field(
        name=f"👥 Người đăng ký (Subscribers): {subs:,}{sub_delta}",
        value=(
            f"• **Mốc 1 (`500`):** `{bars['subs_tier1']}` — {sub_t1_status}\n"
            f"• **Mốc 2 (`1,000`):** `{bars['subs_tier2']}` — {sub_t2_status}"
        )[:1020],
        inline=False,
    )

    # 2. Public Uploads (90 days)
    up_delta = _format_signed_int_delta(deltas.get("uploads_90d"))
    up_status = (
        f"✅ **Đạt chuẩn** (`{up_90}/3` video công khai)"
        if t1["uploads_ok"]
        else f"⏳ **Thiếu `{rem['uploads_90d']}` video** (`{up_90}/3`)"
    )
    embed.add_field(
        name=f"📤 Video công khai 90 ngày qua: {up_90}/3{up_delta}",
        value=f"`{bars['uploads_90d']}` — {up_status}",
        inline=False,
    )

    # 3. Shorts Path (90 days)
    sh_delta = _format_signed_int_delta(deltas.get("shorts_views_90d"), "view")
    sh_t1_status = (
        "✅ Đạt Mốc 1"
        if t1["shorts_ok"]
        else f"Thiếu `{rem['shorts_tier1']:,}` view"
    )
    sh_t2_status = (
        "✅ Đạt Mốc 2"
        if t2["shorts_ok"]
        else f"Thiếu `{rem['shorts_tier2']:,}` view"
    )
    embed.add_field(
        name=f"📱 Hướng Shorts (Lượt xem công khai 90 ngày): {sh_views_90:,}{sh_delta}",
        value=(
            f"• **Mốc 1 (`3,000,000`):** `{bars['shorts_tier1']}` — {sh_t1_status}\n"
            f"• **Mốc 2 (`10,000,000`):** `{bars['shorts_tier2']}` — {sh_t2_status}"
        )[:1020],
        inline=False,
    )

    # 4. Long-Form Watch Hours Path (365 days)
    wh_delta = _format_signed_float_delta(deltas.get("watch_hours_365d"), "h")
    if wh_source == "ANALYTICS_API":
        src_label = "📡 Nguồn: `YouTube Analytics API (Tự động)`"
    elif wh_source == "MANUAL":
        upd_txt = f" • cập nhật `{_format_vn_timestamp(manual_upd, tz_name)}`" if manual_upd else ""
        src_label = f"✍️ Nguồn: `Nhập tay từ YT Studio`{upd_txt}"
    else:
        src_label = "⚠️ Nguồn: `Chưa đồng bộ — dùng /ypp-set-hours để nhập từ YT Studio`"

    wh_t1_status = (
        "✅ Đạt Mốc 1"
        if t1["watch_ok"]
        else f"Thiếu `{rem['watch_hours_tier1']:,.1f}h`"
    )
    wh_t2_status = (
        "✅ Đạt Mốc 2"
        if t2["watch_ok"]
        else f"Thiếu `{rem['watch_hours_tier2']:,.1f}h`"
    )
    embed.add_field(
        name=f"🎬 Hướng Video Dài — Giờ xem (365 ngày): {wh_365:,.1f}h{wh_delta}",
        value=(
            f"{src_label} • Lượt xem video dài 365d: `{long_views_365:,}`\n"
            f"• **Mốc 1 (`3,000h`):** `{bars['watch_hours_tier1']}` — {wh_t1_status}\n"
            f"• **Mốc 2 (`4,000h`):** `{bars['watch_hours_tier2']}` — {wh_t2_status}"
        )[:1020],
        inline=False,
    )

    # 5. Clear YPP Conclusion & Closer-Path Recommendation
    path_name_map = {
        "WATCH_HOURS": "🎬 Hướng Video Dài (Giờ xem 365 ngày)",
        "SHORTS_VIEWS": "📱 Hướng Shorts (Lượt xem 90 ngày)",
        "BOTH": "🎬 Giờ xem Video Dài & 📱 Lượt xem Shorts",
    }
    conclusion_lines: list[str] = []
    if t2["unlocked"]:
        via_lbl = path_name_map.get(str(t2["unlocked_via"]), "YPP")
        conclusion_lines.append(
            f"✅ **Chúc mừng!** Kênh đã vượt đầy đủ điều kiện **Mốc 2 (Bật kiếm tiền quảng cáo đầy đủ)** qua **{via_lbl}**. "
            "Hãy mở thẻ **Kiếm tiền (Earn)** trong YouTube Studio để gửi hồ sơ xét duyệt AdSense!"
        )
    elif t1["unlocked"]:
        via_1 = path_name_map.get(str(t1["unlocked_via"]), "YPP")
        closer_2 = path_name_map[t2["closer_path"]]
        c2_pct = (
            pcts["watch_hours_tier2"]
            if t2["closer_path"] == "WATCH_HOURS"
            else pcts["shorts_tier2"]
        )
        conclusion_lines.append(
            f"🟢 **Đã đủ điều kiện mở khóa Mốc 1 (Fan Funding)** qua **{via_1}**!\n"
            f"🎯 **Đường gần nhất tới Mốc 2 (Quảng cáo đầy đủ):** **{closer_2}** (`{c2_pct:.1f}%`)."
        )
        if t2.get("estimated_days_remaining"):
            conclusion_lines.append(
                f"⏱️ **Dự kiến chạm Mốc 2 (theo tốc độ tăng trưởng hiện tại):** ~`{t2['estimated_days_remaining']} ngày`."
            )
    else:
        closer_1 = path_name_map[t1["closer_path"]]
        c1_pct = (
            pcts["watch_hours_tier1"]
            if t1["closer_path"] == "WATCH_HOURS"
            else pcts["shorts_tier1"]
        )
        closer_2 = path_name_map[t2["closer_path"]]
        c2_pct = (
            pcts["watch_hours_tier2"]
            if t2["closer_path"] == "WATCH_HOURS"
            else pcts["shorts_tier2"]
        )
        conclusion_lines.append(
            f"• **Đường gần nhất tới Mốc 1 (500 Sub):** **{closer_1}** (`{c1_pct:.1f}%` chỉ tiêu lượt xem/giờ xem).\n"
            f"• **Đường gần nhất tới Mốc 2 (1,000 Sub):** **{closer_2}** (`{c2_pct:.1f}%` chỉ tiêu lượt xem/giờ xem)."
        )
        eta_parts: list[str] = []
        if t1.get("estimated_days_remaining"):
            eta_parts.append(f"Mốc 1: ~`{t1['estimated_days_remaining']} ngày`")
        if t2.get("estimated_days_remaining"):
            eta_parts.append(f"Mốc 2: ~`{t2['estimated_days_remaining']} ngày`")
        if eta_parts:
            conclusion_lines.append(
                f"⏱️ **Ước tính theo đà tăng trưởng:** {' • '.join(eta_parts)}"
            )
        if wh_source == "UNAVAILABLE":
            conclusion_lines.append(
                "💡 _Mẹo: Gõ `/ypp-set-hours hours:<số_giờ>` theo thẻ Earn trên YouTube Studio để theo dõi chính xác giờ xem Video Dài._"
            )

    embed.add_field(
        name="🧭 Kết luận trạng thái & Lộ trình YPP",
        value="\n".join(conclusion_lines)[:1020],
        inline=False,
    )
    embed.set_footer(
        text=f"{STUDIO_FOOTER_TEXT} • Bấm 🔄 Cập nhật ngay hoặc dùng /ypp-set-hours để đồng bộ giờ xem"
    )
    return embed


class YPPProgressTracker:
    """Collects live YouTube Data + Analytics/Manual Watch Hours, records snapshots, and evaluates YPP."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or get_db()

    def _select_comparison_snapshot(
        self,
        prior_snapshots: Sequence[dict[str, Any]],
        now_dt: datetime,
    ) -> Optional[dict[str, Any]]:
        """Prefer a snapshot closest to ~24h ago (>=6h old); fall back to the immediately previous snapshot."""
        if not prior_snapshots:
            return None
        target_age_sec = 24.0 * 3600.0
        candidates_6h: list[tuple[float, dict[str, Any]]] = []
        for snap in prior_snapshots:
            s_dt = parse_iso_utc(str(snap.get("captured_at") or ""))
            if s_dt is None:
                continue
            age_sec = (now_dt - s_dt).total_seconds()
            if age_sec >= 6.0 * 3600.0:
                candidates_6h.append((abs(age_sec - target_age_sec), snap))
        if candidates_6h:
            candidates_6h.sort(key=lambda pair: pair[0])
            return candidates_6h[0][1]
        return prior_snapshots[0]

    async def capture_and_evaluate(
        self,
        *,
        channel_id: Optional[int] = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Fetch live channel stats + 90d video stats + 365d watch hours, persist snapshot, and return YPP report."""
        channels = await self.db.list_channels(active_only=True)
        if not channels:
            raise RuntimeError(
                "Chưa có kênh YouTube nào được liên kết trong SQLite. Hãy chạy `/channel-add` trước."
            )
        channel_row = (
            next((c for c in channels if int(c["id"]) == int(channel_id)), channels[0])
            if channel_id is not None
            else channels[0]
        )
        resolved_channel_id = int(channel_row["id"])

        yt = YouTubeClient(
            channel_id=resolved_channel_id,
            settings=self.settings,
            db=self.db,
        )
        creds, _ = await yt._resolve_credentials()

        # Quota-efficient (~3-5 units) sync of live channel stats + up to 2 pages of recent uploads
        channel_info, synced_cnt, quota_spent = await yt.sync_videos_for_ypp_window(
            max_pages=2,
            lookback_days=95,
        )

        all_videos = await self.db.list_all_channel_videos_for_ypp(resolved_channel_id)
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        win_metrics = compute_video_window_metrics(all_videos, now_dt=now_dt)

        # Resolve 365-day Watch Hours: Analytics API (if scope present) -> SQLite manual fallback -> UNAVAILABLE
        analytics_wh, analytics_reason = await try_fetch_analytics_watch_hours_365d(
            creds, now_dt=now_dt
        )
        manual_wh, manual_updated_at = await self.db.get_manual_watch_hours()

        if analytics_wh is not None:
            watch_hours_365d = analytics_wh
            watch_hours_source: WatchHoursSource = "ANALYTICS_API"
        elif manual_wh is not None:
            watch_hours_365d = manual_wh
            watch_hours_source = "MANUAL"
        else:
            watch_hours_365d = 0.0
            watch_hours_source = "UNAVAILABLE"

        prior_snapshots = await self.db.list_ypp_snapshots(limit=30)
        prev_snap = self._select_comparison_snapshot(prior_snapshots, now_dt)

        note_str = (
            notes
            or f"quota={quota_spent}u, synced={synced_cnt}, analytics={analytics_reason}"
        )
        saved_snap = await self.db.insert_ypp_snapshot(
            subscribers=int(channel_info["subscriber_count"]),
            total_views=int(channel_info["view_count"]),
            uploads_90d=int(win_metrics["uploads_90d"]),
            shorts_views_90d=int(win_metrics["shorts_views_90d"]),
            watch_hours_365d=watch_hours_365d,
            watch_hours_source=watch_hours_source,
            notes=note_str,
            captured_at=now_iso,
        )

        report = evaluate_ypp_progress(
            subscribers=int(channel_info["subscriber_count"]),
            total_views=int(channel_info["view_count"]),
            uploads_90d=int(win_metrics["uploads_90d"]),
            shorts_views_90d=int(win_metrics["shorts_views_90d"]),
            watch_hours_365d=watch_hours_365d,
            watch_hours_source=watch_hours_source,
            long_views_365d=int(win_metrics["long_views_365d"]),
            long_uploads_365d=int(win_metrics["long_uploads_365d"]),
            shorts_uploads_90d=int(win_metrics["shorts_uploads_90d"]),
            manual_watch_hours_updated_at=manual_updated_at,
            previous_snapshot=prev_snap,
            historical_snapshots=prior_snapshots,
            now_iso=now_iso,
        )
        report["snapshot_id"] = saved_snap["id"]
        report["channel"] = {
            "id": resolved_channel_id,
            "youtube_channel_id": channel_info["youtube_channel_id"],
            "title": channel_info["title"],
            "handle": channel_info.get("handle") or channel_row.get("channel_handle") or "",
            "video_count": channel_info["video_count"],
        }
        report["quota_spent"] = quota_spent
        report["analytics_status"] = analytics_reason
        return report

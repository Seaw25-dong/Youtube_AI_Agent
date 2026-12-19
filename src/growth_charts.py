"""Pure-Pillow Dark-Theme Growth Charts (`7d` / `30d`) & Automated Viral Spike Alert Engine.

Zero heavy dependencies (`Pillow` + Python stdlib only — NO `matplotlib` or `numpy`):
  1. `render_growth_chart(days=7|30)`: Renders crisp `1200x720` dark-slate PNG charts
     (`Subscribers` smooth cyan line + translucent fill; `Total / Daily Views` amber bar+line)
     from `ypp_snapshots` to `work/growth_chart_{days}d.png`.
  2. `check_viral_spikes()`: Inspects channel's newly published videos (`<= 72h`), refreshes
     their live stats in 1 API call (`~1-2 units`), compares against format-specific median
     (`>= 2.5x` + anti-noise floors `300` Shorts / `100` Long-form), deduplicates via `viral_alerts`,
     and produces actionable Discord alerts (`💬 Gợi ý Bình luận ghim` & `💡 Làm Phần 2 đón sóng`).
"""

from __future__ import annotations

import asyncio
import logging
import re
import statistics
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Union
from zoneinfo import ZoneInfo

import discord
from PIL import Image, ImageDraw, ImageFont

from src.config import PROJECT_ROOT, Settings, get_settings
from src.db import Database, get_db
from src.integrations.llm_client import LLMClient
from src.integrations.youtube_client import YouTubeClient
from src.slot_calculator import parse_iso_utc
from src.studio_utils import (
    STUDIO_COLOR_BLUE,
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_FOOTER_TEXT,
)
from src.ypp_tracker import is_short_video_record

logger = logging.getLogger(__name__)

CHART_WIDTH = 1200
CHART_HEIGHT = 720

# Dark-Slate Studio Palette
_BG_SLATE = (15, 23, 42, 255)        # #0F172A
_PANEL_BG = (30, 41, 59, 255)        # #1E293B
_PANEL_BORDER = (51, 65, 85, 255)    # #334155
_GRID_LINE = (51, 65, 85, 165)       # #334155
_TEXT_PRIMARY = (248, 250, 252, 255) # #F8FAFC
_TEXT_MUTED = (148, 163, 184, 255)   # #94A3B8
_CYAN_LINE = (56, 189, 248, 255)     # #38BDF8
_CYAN_FILL = (56, 189, 248, 46)
_CYAN_GLOW = (56, 189, 248, 100)
_AMBER_LINE = (251, 191, 36, 255)    # #FBBF24
_AMBER_BAR = (245, 158, 11, 150)     # #F59E0B
_AMBER_PILL_BG = (120, 53, 15, 155)
_EMERALD_ACCENT = (16, 185, 129, 255)

_FONT_CANDIDATES_REGULAR: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/system/fonts/Roboto-Regular.ttf",
)
_FONT_CANDIDATES_BOLD: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/system/fonts/Roboto-Bold.ttf",
)


def _load_font(size: int, *, bold: bool = False) -> Union[ImageFont.FreeTypeFont, ImageFont.ImageFont]:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path_str in candidates:
        if Path(path_str).is_file():
            try:
                return ImageFont.truetype(path_str, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _compact_num(n: float) -> str:
    val = float(n)
    abs_v = abs(val)
    sign = "-" if val < 0 else ""
    if abs_v >= 1_000_000:
        return f"{sign}{abs_v / 1_000_000:.2f}M"
    if abs_v >= 10_000:
        return f"{sign}{abs_v / 1_000:.1f}K"
    if abs_v >= 1_000:
        return f"{sign}{int(round(abs_v)):,}"
    return f"{sign}{int(round(abs_v))}"


def _signed_compact(n: int) -> str:
    if n > 0:
        return f"+{_compact_num(n)}"
    if n < 0:
        return _compact_num(n)
    return "+0"


def _resolve_tz(tz_name: str = "Asia/Ho_Chi_Minh") -> ZoneInfo:
    try:
        return ZoneInfo((tz_name or "Asia/Ho_Chi_Minh").strip())
    except Exception:
        return ZoneInfo("Asia/Ho_Chi_Minh")


def _aggregate_daily_points(
    snapshots: Sequence[dict[str, Any]],
    *,
    days: int,
    tz_name: str = "Asia/Ho_Chi_Minh",
    now_dt: Optional[datetime] = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Group `ypp_snapshots` by VN calendar date (latest point per day) over the last `days`.

    Returns `(daily_points, synthesized_baseline_used)`.
    """
    vn_tz = _resolve_tz(tz_name)
    ref_vn = (now_dt or datetime.now(timezone.utc)).astimezone(vn_tz)
    cutoff_date = ref_vn.date() - timedelta(days=max(1, int(days)) - 1)

    by_day: dict[str, tuple[datetime, dict[str, Any]]] = {}
    latest_overall: Optional[tuple[datetime, dict[str, Any]]] = None

    for snap in snapshots:
        dt = parse_iso_utc(str(snap.get("captured_at") or ""))
        if dt is None:
            continue
        vn_dt = dt.astimezone(vn_tz)
        if latest_overall is None or vn_dt >= latest_overall[0]:
            latest_overall = (vn_dt, snap)
        if vn_dt.date() < cutoff_date:
            continue
        d_key = vn_dt.strftime("%Y-%m-%d")
        prev = by_day.get(d_key)
        if prev is None or vn_dt >= prev[0]:
            by_day[d_key] = (vn_dt, snap)

    ordered_keys = sorted(by_day.keys())
    points: list[dict[str, Any]] = []
    for k in ordered_keys:
        vn_dt, s = by_day[k]
        points.append(
            {
                "date_key": k,
                "label": vn_dt.strftime("%d/%m"),
                "subscribers": max(0, int(s.get("subscribers") or 0)),
                "total_views": max(0, int(s.get("total_views") or 0)),
            }
        )

    if len(points) >= 2:
        for i, pt in enumerate(points):
            pt["daily_views_gain"] = (
                max(0, pt["total_views"] - points[i - 1]["total_views"])
                if i > 0
                else 0
            )
        return points, False

    # Synthesize a clean 2-point baseline card when <2 daily snapshots exist
    if len(points) == 1:
        only = points[0]
        prev_d = datetime.strptime(only["date_key"], "%Y-%m-%d").date() - timedelta(days=1)
        synth_points = [
            {
                "date_key": prev_d.isoformat(),
                "label": prev_d.strftime("%d/%m"),
                "subscribers": only["subscribers"],
                "total_views": only["total_views"],
                "daily_views_gain": 0,
            },
            {
                **only,
                "daily_views_gain": 0,
            },
        ]
        return synth_points, True

    if latest_overall is not None:
        vn_dt, s = latest_overall
        subs_v = max(0, int(s.get("subscribers") or 0))
        views_v = max(0, int(s.get("total_views") or 0))
    else:
        subs_v = 0
        views_v = 0

    yesterday = ref_vn.date() - timedelta(days=1)
    today = ref_vn.date()
    return (
        [
            {
                "date_key": yesterday.isoformat(),
                "label": yesterday.strftime("%d/%m"),
                "subscribers": subs_v,
                "total_views": views_v,
                "daily_views_gain": 0,
            },
            {
                "date_key": today.isoformat(),
                "label": today.strftime("%d/%m"),
                "subscribers": subs_v,
                "total_views": views_v,
                "daily_views_gain": 0,
            },
        ],
        True,
    )


def render_growth_chart_from_snapshots(
    snapshots: Sequence[dict[str, Any]],
    *,
    days: int = 7,
    output_path: Optional[Path] = None,
    channel_title: str = "Divine Wisdom Daily",
    tz_name: str = "Asia/Ho_Chi_Minh",
    now_dt: Optional[datetime] = None,
) -> tuple[Path, dict[str, Any]]:
    """Pure-Pillow synchronous `1200x720` dark-slate PNG growth chart renderer."""
    clean_days = 30 if int(days) >= 15 else 7
    vn_tz = _resolve_tz(tz_name)
    ref_vn = (now_dt or datetime.now(timezone.utc)).astimezone(vn_tz)

    points, is_baseline = _aggregate_daily_points(
        snapshots, days=clean_days, tz_name=tz_name, now_dt=ref_vn
    )

    target_path = output_path or (
        PROJECT_ROOT / "work" / f"growth_chart_{clean_days}d.png"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    canvas = Image.new("RGBA", (CHART_WIDTH, CHART_HEIGHT), _BG_SLATE)
    draw = ImageDraw.Draw(canvas, "RGBA")

    f_title = _load_font(24, bold=True)
    f_sub = _load_font(15, bold=False)
    f_kpi_lbl = _load_font(13, bold=True)
    f_kpi_val = _load_font(20, bold=True)
    f_panel_h = _load_font(17, bold=True)
    f_axis = _load_font(13, bold=False)
    f_badge = _load_font(13, bold=True)

    # 1. Header Bar
    draw.rounded_rectangle(
        [(24, 16), (CHART_WIDTH - 24, 96)],
        radius=14,
        fill=_PANEL_BG,
        outline=_PANEL_BORDER,
        width=1,
    )
    draw.text(
        (44, 28),
        f"CHANNEL GROWTH — {clean_days} NGÀY QUA",
        font=f_title,
        fill=_TEXT_PRIMARY,
    )
    ts_label = ref_vn.strftime("%H:%M • %d/%m/%Y (Giờ VN)")
    draw.text(
        (44, 62),
        f"Kênh: {channel_title[:42]}   |   Cập nhật: {ts_label}",
        font=f_sub,
        fill=_TEXT_MUTED,
    )

    cur_subs = points[-1]["subscribers"]
    sub_delta = cur_subs - points[0]["subscribers"]
    cur_views = points[-1]["total_views"]
    view_delta = cur_views - points[0]["total_views"]

    # Header KPI Cards (Right side)
    # Subs pill
    draw.rounded_rectangle(
        [(690, 26), (922, 86)],
        radius=10,
        fill=(15, 23, 42, 210),
        outline=(56, 189, 248, 130),
        width=1,
    )
    draw.text((706, 32), "SUBSCRIBERS", font=f_kpi_lbl, fill=_CYAN_LINE)
    draw.text(
        (706, 52),
        f"{cur_subs:,} ({_signed_compact(sub_delta)})",
        font=f_kpi_val,
        fill=_TEXT_PRIMARY,
    )

    # Views pill
    draw.rounded_rectangle(
        [(936, 26), (1158, 86)],
        radius=10,
        fill=(15, 23, 42, 210),
        outline=(245, 158, 11, 130),
        width=1,
    )
    draw.text((952, 32), "TOTAL VIEWS", font=f_kpi_lbl, fill=_AMBER_LINE)
    draw.text(
        (952, 52),
        f"{_compact_num(cur_views)} ({_signed_compact(view_delta)})",
        font=f_kpi_val,
        fill=_TEXT_PRIMARY,
    )

    # Optional baseline notice banner if <2 real daily snapshots exist
    top_panel_y1 = 110
    if is_baseline:
        draw.rounded_rectangle(
            [(24, 104), (CHART_WIDTH - 24, 138)],
            radius=9,
            fill=_AMBER_PILL_BG,
            outline=(245, 158, 11, 180),
            width=1,
        )
        draw.text(
            (44, 112),
            "Cần thêm dữ liệu theo ngày — hệ thống đang tự lưu mốc mỗi 6 giờ (đang hiển thị đường cơ sở hiện tại)",
            font=f_badge,
            fill=(254, 243, 199, 255),
        )
        top_panel_y1 = 148

    avail_h = CHART_HEIGHT - 20 - top_panel_y1
    panel_gap = 16
    each_h = (avail_h - panel_gap) // 2
    p1_box = (24, top_panel_y1, CHART_WIDTH - 24, top_panel_y1 + each_h)
    p2_box = (
        24,
        top_panel_y1 + each_h + panel_gap,
        CHART_WIDTH - 24,
        top_panel_y1 + each_h * 2 + panel_gap,
    )

    # ------------------------------------------------------------------
    # Top Panel: Subscribers Line + Area Fill
    # ------------------------------------------------------------------
    draw.rounded_rectangle(
        [(p1_box[0], p1_box[1]), (p1_box[2], p1_box[3])],
        radius=14,
        fill=_PANEL_BG,
        outline=_PANEL_BORDER,
        width=1,
    )
    subs_vals = [p["subscribers"] for p in points]
    min_s, max_s = min(subs_vals), max(subs_vals)
    draw.text(
        (p1_box[0] + 22, p1_box[1] + 14),
        "NGƯỜI ĐĂNG KÝ (SUBSCRIBERS)",
        font=f_panel_h,
        fill=_CYAN_LINE,
    )
    draw.text(
        (p1_box[2] - 410, p1_box[1] + 16),
        f"Thấp nhất: {min_s:,}   |   Cao nhất: {max_s:,}   |   Hiện tại: {cur_subs:,}",
        font=f_axis,
        fill=_TEXT_MUTED,
    )

    plot1_x0, plot1_x1 = p1_box[0] + 78, p1_box[2] - 36
    plot1_y0, plot1_y1 = p1_box[1] + 52, p1_box[3] - 36

    s_pad = max(2.0, (max_s - min_s) * 0.18) if max_s > min_s else max(5.0, max_s * 0.05 or 10.0)
    y1_low = max(0.0, float(min_s) - s_pad)
    y1_high = float(max_s) + s_pad
    if y1_high <= y1_low:
        y1_high = y1_low + 10.0

    # Gridlines (4 horizontal steps)
    for step_i in range(4):
        ratio = step_i / 3.0
        gy = plot1_y1 - ratio * (plot1_y1 - plot1_y0)
        gval = y1_low + ratio * (y1_high - y1_low)
        draw.line([(plot1_x0, gy), (plot1_x1, gy)], fill=_GRID_LINE, width=1)
        draw.text(
            (p1_box[0] + 16, gy - 8),
            _compact_num(gval),
            font=f_axis,
            fill=_TEXT_MUTED,
        )

    n_pts = len(points)
    sub_coords: list[tuple[float, float]] = []
    for idx, pt in enumerate(points):
        px = (
            plot1_x0 + (idx / max(1, n_pts - 1)) * (plot1_x1 - plot1_x0)
            if n_pts > 1
            else (plot1_x0 + plot1_x1) / 2.0
        )
        norm_y = (float(pt["subscribers"]) - y1_low) / (y1_high - y1_low)
        py = plot1_y1 - max(0.0, min(1.0, norm_y)) * (plot1_y1 - plot1_y0)
        sub_coords.append((px, py))

    if len(sub_coords) >= 2:
        poly = [
            (sub_coords[0][0], float(plot1_y1)),
            *sub_coords,
            (sub_coords[-1][0], float(plot1_y1)),
        ]
        area_layer = Image.new("RGBA", (CHART_WIDTH, CHART_HEIGHT), (0, 0, 0, 0))
        area_draw = ImageDraw.Draw(area_layer, "RGBA")
        area_draw.polygon(poly, fill=_CYAN_FILL)
        canvas = Image.alpha_composite(canvas, area_layer)
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.line(sub_coords, fill=_CYAN_GLOW, width=7, joint="curve")
        draw.line(sub_coords, fill=_CYAN_LINE, width=3, joint="curve")

    label_stride = max(1, n_pts // 8)
    for idx, ((px, py), pt) in enumerate(zip(sub_coords, points)):
        draw.ellipse([(px - 5, py - 5), (px + 5, py + 5)], fill=_CYAN_LINE, outline=_TEXT_PRIMARY, width=2)
        if idx in (0, n_pts - 1) or (idx % label_stride == 0):
            draw.text((px - 16, plot1_y1 + 8), pt["label"], font=f_axis, fill=_TEXT_MUTED)
        if idx in (0, n_pts - 1) or pt["subscribers"] in (min_s, max_s):
            draw.text(
                (max(plot1_x0, min(plot1_x1 - 38, px - 14)), max(p1_box[1] + 34, py - 22)),
                f"{pt['subscribers']:,}",
                font=f_badge,
                fill=_TEXT_PRIMARY,
            )

    # ------------------------------------------------------------------
    # Bottom Panel: Total Views Trend Line + Daily Views Bars
    # ------------------------------------------------------------------
    draw.rounded_rectangle(
        [(p2_box[0], p2_box[1]), (p2_box[2], p2_box[3])],
        radius=14,
        fill=_PANEL_BG,
        outline=_PANEL_BORDER,
        width=1,
    )
    views_vals = [p["total_views"] for p in points]
    gains_vals = [p["daily_views_gain"] for p in points]
    min_v, max_v = min(views_vals), max(views_vals)
    base_v = points[0]["total_views"]
    growth_pct_str = (
        f"+{((cur_views - base_v) / base_v) * 100.0:.1f}%"
        if base_v > 0 and cur_views >= base_v
        else f"{_signed_compact(view_delta)} views"
    )

    draw.text(
        (p2_box[0] + 22, p2_box[1] + 14),
        "LƯỢT XEM TOÀN KÊNH & TĂNG TRƯỞNG NGÀY (TOTAL / DAILY VIEWS)",
        font=f_panel_h,
        fill=_AMBER_LINE,
    )
    draw.text(
        (p2_box[2] - 340, p2_box[1] + 16),
        f"Tăng ròng: {_signed_compact(view_delta)}   |   Tốc độ: {growth_pct_str}",
        font=f_axis,
        fill=_EMERALD_ACCENT if view_delta >= 0 else _TEXT_MUTED,
    )

    plot2_x0, plot2_x1 = p2_box[0] + 78, p2_box[2] - 36
    plot2_y0, plot2_y1 = p2_box[1] + 52, p2_box[3] - 36

    v_pad = max(10.0, (max_v - min_v) * 0.18) if max_v > min_v else max(20.0, max_v * 0.04 or 50.0)
    y2_low = max(0.0, float(min_v) - v_pad)
    y2_high = float(max_v) + v_pad
    if y2_high <= y2_low:
        y2_high = y2_low + 50.0

    for step_i in range(4):
        ratio = step_i / 3.0
        gy = plot2_y1 - ratio * (plot2_y1 - plot2_y0)
        gval = y2_low + ratio * (y2_high - y2_low)
        draw.line([(plot2_x0, gy), (plot2_x1, gy)], fill=_GRID_LINE, width=1)
        draw.text(
            (p2_box[0] + 16, gy - 8),
            _compact_num(gval),
            font=f_axis,
            fill=_TEXT_MUTED,
        )

    max_gain = max(gains_vals) if gains_vals else 0
    bar_half_w = max(8.0, min(26.0, ((plot2_x1 - plot2_x0) / max(2, n_pts)) * 0.28))

    view_coords: list[tuple[float, float]] = []
    for idx, pt in enumerate(points):
        px = (
            plot2_x0 + (idx / max(1, n_pts - 1)) * (plot2_x1 - plot2_x0)
            if n_pts > 1
            else (plot2_x0 + plot2_x1) / 2.0
        )
        # Subtle daily-gain bar in lower 55% of panel when daily gains exist
        gain = int(pt["daily_views_gain"])
        if max_gain > 0 and gain > 0:
            bar_h = (gain / float(max_gain)) * ((plot2_y1 - plot2_y0) * 0.55)
            by0 = plot2_y1 - max(4.0, bar_h)
            draw.rounded_rectangle(
                [(px - bar_half_w, by0), (px + bar_half_w, plot2_y1)],
                radius=4,
                fill=_AMBER_BAR,
            )

        norm_vy = (float(pt["total_views"]) - y2_low) / (y2_high - y2_low)
        py = plot2_y1 - max(0.0, min(1.0, norm_vy)) * (plot2_y1 - plot2_y0)
        view_coords.append((px, py))

    if len(view_coords) >= 2:
        draw.line(view_coords, fill=_AMBER_LINE, width=3, joint="curve")

    for idx, ((px, py), pt) in enumerate(zip(view_coords, points)):
        draw.ellipse([(px - 5, py - 5), (px + 5, py + 5)], fill=_AMBER_LINE, outline=_TEXT_PRIMARY, width=2)
        if idx in (0, n_pts - 1) or (idx % label_stride == 0):
            draw.text((px - 16, plot2_y1 + 8), pt["label"], font=f_axis, fill=_TEXT_MUTED)
        if idx in (0, n_pts - 1) or pt["total_views"] in (min_v, max_v):
            lbl_v = _compact_num(pt["total_views"])
            draw.text(
                (max(plot2_x0, min(plot2_x1 - 46, px - 18)), max(p2_box[1] + 34, py - 22)),
                lbl_v,
                font=f_badge,
                fill=_TEXT_PRIMARY,
            )

    final_rgb = canvas.convert("RGB")
    final_rgb.save(target_path, format="PNG", optimize=True)

    meta = {
        "days": clean_days,
        "points_count": len(points),
        "is_baseline": is_baseline,
        "current_subscribers": cur_subs,
        "subscribers_delta": sub_delta,
        "current_views": cur_views,
        "views_delta": view_delta,
        "growth_rate_label": growth_pct_str,
        "output_path": str(target_path),
    }
    return target_path, meta


async def render_growth_chart(
    days: int = 7,
    *,
    db: Optional[Database] = None,
    settings: Optional[Settings] = None,
    work_dir: Optional[Path] = None,
    channel_title: Optional[str] = None,
) -> Path:
    """Async entry point querying `ypp_snapshots` and rendering `work/growth_chart_{days}d.png`."""
    resolved_path, _ = await render_growth_chart_with_meta(
        days=days,
        db=db,
        settings=settings,
        work_dir=work_dir,
        channel_title=channel_title,
    )
    return resolved_path


async def render_growth_chart_with_meta(
    days: int = 7,
    *,
    db: Optional[Database] = None,
    settings: Optional[Settings] = None,
    work_dir: Optional[Path] = None,
    channel_title: Optional[str] = None,
) -> tuple[Path, dict[str, Any]]:
    """Query `ypp_snapshots` over `days` (`7` or `30`) and render PNG chart + summary metadata."""
    cfg = settings or get_settings()
    database = db or get_db()
    clean_days = 30 if int(days) >= 15 else 7

    since_dt = datetime.now(timezone.utc) - timedelta(days=clean_days + 2)
    since_iso = since_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    snapshots = await database.list_ypp_snapshots_since(since_iso)
    if not snapshots:
        snapshots = list(reversed(await database.list_ypp_snapshots(limit=10)))

    resolved_title = channel_title
    if not resolved_title:
        channels = await database.list_channels(active_only=True)
        resolved_title = str(channels[0]["name"]) if channels else "Divine Wisdom Daily"

    out_dir = work_dir or (PROJECT_ROOT / "work")
    out_file = out_dir / f"growth_chart_{clean_days}d.png"

    return await asyncio.to_thread(
        render_growth_chart_from_snapshots,
        snapshots,
        days=clean_days,
        output_path=out_file,
        channel_title=resolved_title,
        tz_name=cfg.timezone,
    )


def build_growth_chart_embed(
    days: int,
    meta: dict[str, Any],
    *,
    image_filename: str,
) -> discord.Embed:
    """Build Discord Embed displaying the rendered `growth_chart_{days}d.png` image."""
    clean_days = int(meta.get("days") or days)
    subs = int(meta.get("current_subscribers") or 0)
    sub_d = int(meta.get("subscribers_delta") or 0)
    views = int(meta.get("current_views") or 0)
    view_d = int(meta.get("views_delta") or 0)
    is_base = bool(meta.get("is_baseline"))

    sub_d_txt = f"+{sub_d:,}" if sub_d >= 0 else f"{sub_d:,}"
    view_d_txt = f"+{view_d:,}" if view_d >= 0 else f"{view_d:,}"
    note = (
        "\n📌 _Hệ thống đang tự chụp mốc `ypp_snapshots` mỗi **6 giờ** để làm mượt đường cong tăng trưởng theo ngày._"
        if is_base
        else f"\n📊 _Tổng hợp từ `{meta.get('points_count', 2)}` mốc ngày gần nhất (tự lưu định kỳ mỗi 6 giờ)._"
    )

    embed = discord.Embed(
        title=f"📈 Biểu Đồ Tăng Trưởng Kênh — {clean_days} Ngày Qua",
        description=(
            f"• **Người đăng ký (Subscribers):** **`{subs:,}`** (`{sub_d_txt}` trong {clean_days}d)\n"
            f"• **Tổng lượt xem (Views):** **`{views:,}`** (`{view_d_txt}` • `{meta.get('growth_rate_label', '+0')}`)"
            f"{note}"
        ),
        color=discord.Color(STUDIO_COLOR_BLUE),
        timestamp=datetime.now(timezone.utc),
    )
    embed.set_image(url=f"attachment://{image_filename}")
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Pure-Pillow Dark Chart")
    return embed


# ======================================================================
# VIRAL SPIKE DETECTOR & PINNED COMMENT GENERATOR
# ======================================================================
def compute_format_medians(
    public_videos: Sequence[dict[str, Any]],
    *,
    default_fallback: float = 100.0,
) -> dict[str, float]:
    """Compute separate historical median views for public `SHORTS` and `LONG_FORM` videos."""
    shorts_views: list[int] = []
    long_views: list[int] = []
    for v in public_videos:
        if str(v.get("privacy_status") or "").lower() != "public":
            continue
        views = max(0, int(v.get("views") or 0))
        if is_short_video_record(v):
            shorts_views.append(views)
        else:
            long_views.append(views)

    med_shorts = (
        float(statistics.median(shorts_views))
        if shorts_views
        else float(default_fallback)
    )
    med_long = (
        float(statistics.median(long_views))
        if long_views
        else float(default_fallback)
    )
    return {
        "SHORTS": round(max(1.0, med_shorts if med_shorts > 0 else default_fallback), 1),
        "LONG_FORM": round(max(1.0, med_long if med_long > 0 else default_fallback), 1),
    }


async def check_viral_spikes(
    *,
    db: Optional[Database] = None,
    settings: Optional[Settings] = None,
    channel_id: Optional[int] = None,
    refresh_from_youtube: bool = True,
    now_dt: Optional[datetime] = None,
) -> dict[str, Any]:
    """Detect newly published (`<= 72h`) videos outperforming channel median by `>= SPIKE_MULTIPLIER`."""
    cfg = settings or get_settings()
    database = db or get_db()
    ref_now = (now_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)

    channels = await database.list_channels(active_only=True)
    if not channels:
        return {
            "spikes": [],
            "recent_evaluated": [],
            "medians": {"SHORTS": 100.0, "LONG_FORM": 100.0},
            "quota_spent": 0,
        }

    ch_row = (
        next((c for c in channels if int(c["id"]) == int(channel_id)), channels[0])
        if channel_id is not None
        else channels[0]
    )
    resolved_cid = int(ch_row["id"])
    all_videos = await database.list_all_channel_videos_for_ypp(resolved_cid)

    lookback_cutoff = ref_now - timedelta(hours=72)
    recent_ids: list[str] = []
    for v in all_videos:
        pub_dt = parse_iso_utc(
            str(v.get("published_at") or v.get("scheduled_publish_at") or "")
        )
        if pub_dt is not None and pub_dt >= lookback_cutoff:
            recent_ids.append(str(v["youtube_video_id"]))

    quota_spent = 0
    if refresh_from_youtube and recent_ids:
        try:
            yt = YouTubeClient(channel_id=resolved_cid, settings=cfg, db=database)
            live_map = await yt.verify_videos_status(recent_ids[:50])
            if live_map:
                quota_spent += 1
                for v in all_videos:
                    vid_id = str(v["youtube_video_id"])
                    if vid_id in live_map:
                        live_st = live_map[vid_id]
                        v["privacy_status"] = live_st["privacy_status"]
                        v["views"] = int(live_st["views"])
                        await database.upsert_youtube_video(
                            youtube_video_id=vid_id,
                            channel_id=resolved_cid,
                            title=str(v["title"]),
                            tags=list(v.get("tags") or []),
                            privacy_status=str(live_st["privacy_status"]),
                            published_at=v.get("published_at"),
                            scheduled_publish_at=live_st.get("publish_at")
                            or v.get("scheduled_publish_at"),
                            duration_sec=int(v.get("duration_sec") or 0),
                            views=int(live_st["views"]),
                        )
        except Exception as exc:
            logger.debug("check_viral_spikes live refresh skipped: %s", exc)

    public_videos = [
        v for v in all_videos if str(v.get("privacy_status") or "").lower() == "public"
    ]
    historical_public = [
        v
        for v in public_videos
        if (
            (pub_d := parse_iso_utc(str(v.get("published_at") or ""))) is None
            or (ref_now - pub_d).total_seconds() > 72.0 * 3600.0
        )
    ]
    medians_all = compute_format_medians(public_videos, default_fallback=100.0)
    medians_hist = compute_format_medians(historical_public, default_fallback=0.0)
    medians = {
        fmt_k: (
            medians_hist[fmt_k]
            if sum(
                1
                for hv in historical_public
                if ("SHORTS" if is_short_video_record(hv) else "LONG_FORM") == fmt_k
            )
            >= 2
            else medians_all[fmt_k]
        )
        for fmt_k in ("SHORTS", "LONG_FORM")
    }
    mult_req = float(cfg.spike_multiplier)

    spikes: list[dict[str, Any]] = []
    recent_evaluated: list[dict[str, Any]] = []

    for v in public_videos:
        pub_dt = parse_iso_utc(str(v.get("published_at") or ""))
        if pub_dt is None:
            continue
        age_hours = (ref_now - pub_dt).total_seconds() / 3600.0
        if age_hours < 0 or age_hours > 72.0:
            continue

        vid_id = str(v["youtube_video_id"])
        fmt = "SHORTS" if is_short_video_record(v) else "LONG_FORM"
        med = float(medians[fmt])
        min_floor = (
            int(cfg.spike_min_views_shorts)
            if fmt == "SHORTS"
            else int(cfg.spike_min_views_long)
        )
        views = max(0, int(v.get("views") or 0))
        required_views = max(float(min_floor), med * mult_req)
        actual_mult = round(float(views) / max(1.0, med), 2)
        safe_hours = round(max(0.25, age_hours), 1)
        vph = round(float(views) / max(0.5, age_hours), 1)

        candidate_info = {
            "video_id": vid_id,
            "title": str(v.get("title") or vid_id),
            "format": fmt,
            "views": views,
            "median_views": med,
            "required_views": int(round(required_views)),
            "multiplier": actual_mult,
            "hours_live": safe_hours,
            "views_per_hour": vph,
            "thumbnail_url": f"https://i.ytimg.com/vi/{vid_id}/hqdefault.jpg",
            "studio_url": f"https://studio.youtube.com/video/{vid_id}/edit",
            "watch_url": f"https://youtu.be/{vid_id}",
        }
        recent_evaluated.append(candidate_info)

        if float(views) < required_views:
            continue

        prev_alert = await database.get_viral_alert(vid_id)
        if prev_alert is not None and views < int(prev_alert["last_alerted_views"]) * 2:
            continue

        alert_rec = await database.upsert_viral_alert(
            video_id=vid_id,
            views=views,
            multiplier=actual_mult,
        )
        spikes.append({**candidate_info, "alert_count": alert_rec["alert_count"]})

    spikes.sort(key=lambda x: float(x["multiplier"]), reverse=True)
    recent_evaluated.sort(key=lambda x: float(x["multiplier"]), reverse=True)
    return {
        "spikes": spikes,
        "recent_evaluated": recent_evaluated,
        "medians": medians,
        "quota_spent": quota_spent,
        "channel_title": str(ch_row["name"]),
    }


async def generate_viral_pinned_comments(
    *,
    video_title: str,
    video_format: str = "SHORTS",
    settings: Optional[Settings] = None,
    llm: Optional[LLMClient] = None,
) -> list[dict[str, str]]:
    """Generate 3 engaging pure-English pinned comments (with Vietnamese translations) for a viral video."""
    cfg = settings or get_settings()
    client = llm or LLMClient(settings=cfg)

    prompt = (
        "You are a Christian YouTube Audience Engagement Specialist for 'Divine Wisdom Daily'.\n"
        f"Our `{video_format}` video titled \"{video_title}\" is experiencing a viral recommendation spike!\n"
        "Write 3 warm, authentic, high-engagement PINNED COMMENTS in 100% natural English (inviting viewers "
        "to type 'Amen', share a prayer request in the comments, or subscribe for daily Scripture encouragement), "
        "paired with accurate Vietnamese translations for the creator.\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "comments": [\n'
        '    {"style": "Prayer Request Invite", "comment_en": "Pure English pinned comment 1...", "translation_vi": "Bản dịch tiếng Việt..."},\n'
        '    {"style": "Faith Declaration / Amen", "comment_en": "Pure English pinned comment 2...", "translation_vi": "Bản dịch tiếng Việt..."},\n'
        '    {"style": "Warm Subscribe & Blessing", "comment_en": "Pure English pinned comment 3...", "translation_vi": "Bản dịch tiếng Việt..."}\n'
        "  ]\n"
        "}"
    )
    try:
        raw = await client.generate_json(prompt, temperature=0.45, max_tokens=900)
        items = raw.get("comments")
        if isinstance(items, list) and items:
            parsed: list[dict[str, str]] = []
            for idx, it in enumerate(items[:3], start=1):
                if not isinstance(it, dict):
                    continue
                en_c = str(it.get("comment_en") or "").strip()
                vi_c = str(it.get("translation_vi") or "").strip()
                st_c = str(it.get("style") or f"Mẫu #{idx}").strip()
                if en_c:
                    parsed.append(
                        {"style": st_c, "comment_en": en_c, "translation_vi": vi_c}
                    )
            if parsed:
                return parsed
    except Exception as exc:
        logger.warning("Pinned comments LLM fallback: %s", exc)

    return [
        {
            "style": "Mời để lại lời cầu nguyện (Tương tác cao nhất)",
            "comment_en": "If God brought this message to your screen today, it wasn't by accident. 🙏 Drop a prayer request below so our community can pray for you today!",
            "translation_vi": "Nếu Chúa đưa thông điệp này tới màn hình bạn hôm nay, đó không phải ngẫu nhiên. Hãy để lại lời cầu nguyện bên dưới để cộng đồng cùng cầu thay cho bạn!",
        },
        {
            "style": "Xác quyết đức tin (Kéo bình luận 'Amen')",
            "comment_en": "Type 'AMEN' if you are trusting Jesus with every battle you're facing right now. He never fails! ✝️",
            "translation_vi": "Hãy gõ 'AMEN' nếu bạn đang đặt trọn niềm tin nơi Chúa Giê-su trong mọi thử thách hiện tại. Ngài không bao giờ thất hứa!",
        },
        {
            "style": "Chúc phước & Mời đăng ký kênh",
            "comment_en": "May the peace of Christ guard your heart and home tonight. Subscribe for daily Biblical encouragement & prayers! 🕊️",
            "translation_vi": "Nguyện sự bình an của Đấng Christ gìn giữ lòng và gia đình bạn tối nay. Hãy đăng ký kênh để nhận lời khích lệ Kinh Thánh mỗi ngày!",
        },
    ]


def build_viral_spike_alert_embed(spike: dict[str, Any]) -> discord.Embed:
    """Build rich Discord alert Embed when a newly published video hits a >= 2.5x Viral Spike."""
    fmt_icon = "📱 SHORTS" if spike["format"] == "SHORTS" else "🎬 LONG_FORM"
    tier_note = (
        f" _(Đợt bùng nổ cấp #{spike['alert_count']}!)_"
        if int(spike.get("alert_count") or 1) > 1
        else ""
    )
    embed = discord.Embed(
        title=f"🔥 CẢNH BÁO CẮN ĐỀ XUẤT: Vượt x{spike['multiplier']:.1f} Trung Bình Kênh!{tier_note}",
        url=str(spike.get("watch_url") or ""),
        description=(
            f"**[{spike['title']}]({spike['watch_url']})**\n"
            f"• **Định dạng:** `{fmt_icon}` • **Thời gian lên sóng:** `{spike['hours_live']:.1f} giờ trước`\n"
            f"• **Lượt xem hiện tại:** **`{spike['views']:,} views`** _(Trung vị kênh: `{spike['median_views']:,.0f}` ➔ **`x{spike['multiplier']:.2f}`**)_ \n"
            f"• **Tốc độ kéo view:** **`{spike['views_per_hour']:,.1f} views/giờ`**\n"
            f"• 🔗 [Mở YouTube Studio]({spike['studio_url']}) • [Xem trên YouTube]({spike['watch_url']})\n\n"
            "⚡ **Đón sóng ngay:** Ghim 1 bình luận kêu gọi tương tác hoặc bấm **`💡 Làm Phần 2 đón sóng`** bên dưới!"
        ),
        color=discord.Color(STUDIO_COLOR_GOLD),
        timestamp=datetime.now(timezone.utc),
    )
    if str(spike.get("thumbnail_url") or "").startswith("http"):
        embed.set_thumbnail(url=str(spike["thumbnail_url"]))
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Viral Spike Radar (72h)")
    return embed


def build_check_spikes_status_embed(report: dict[str, Any]) -> discord.Embed:
    """Build `/check-spikes` status summary comparing recent `<=72h` uploads against channel medians."""
    spikes = report.get("spikes") or []
    recent = report.get("recent_evaluated") or []
    medians = report.get("medians") or {"SHORTS": 100.0, "LONG_FORM": 100.0}
    ch_title = str(report.get("channel_title") or "Divine Wisdom Daily")

    heading = (
        f"🔥 Phát Hiện {len(spikes)} Video Đang Cắn Đề Xuất!"
        if spikes
        else "📡 Kiểm Tra Cắn Đề Xuất (72 Giờ Qua) — Đang Theo Dõi"
    )
    color = STUDIO_COLOR_GOLD if spikes else STUDIO_COLOR_EMERALD

    desc = (
        f"• **Kênh:** **{ch_title}**\n"
        f"• **Mốc trung vị kênh (Baseline):** Shorts `{medians['SHORTS']:,.0f} views` • Long-form `{medians['LONG_FORM']:,.0f} views`\n"
        f"• **Video công khai đăng trong 72h qua:** `{len(recent)}` video"
    )
    embed = discord.Embed(
        title=heading,
        description=desc,
        color=discord.Color(color),
        timestamp=datetime.now(timezone.utc),
    )

    if recent:
        lines: list[str] = []
        for idx, it in enumerate(recent[:6], start=1):
            badge = "🔥 **SPIKE**" if it["views"] >= it["required_views"] else "⏳ Đang lên"
            fmt_b = "📱" if it["format"] == "SHORTS" else "🎬"
            lines.append(
                f"**#{idx}** {fmt_b} [{it['title'][:70]}]({it['watch_url']})\n"
                f"  └ {badge}: **`{it['views']:,}`** / mốc cắn `{it['required_views']:,}` views "
                f"(`x{it['multiplier']:.2f}` • `{it['views_per_hour']:,.1f} v/h` • `{it['hours_live']:.1f}h`)"
            )
        embed.add_field(
            name="📊 Hiệu Suất Sớm Các Video Mới Đăng (<= 72h)",
            value="\n".join(lines)[:1020],
            inline=False,
        )
    else:
        embed.add_field(
            name="📭 Chưa có video công khai mới trong 72h qua",
            value=(
                "Hệ thống tự động quét ngầm mỗi **3 giờ**. Ngay khi có video mới đăng vượt **`>= 2.5x`** trung vị kênh "
                "(tối thiểu `300` view Shorts / `100` view Long-form), bot sẽ bắn thẻ báo động kèm nút làm Phần 2 vào kênh này!"
            ),
            inline=False,
        )

    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Tiêu tốn {report.get('quota_spent', 0)} units API")
    return embed


def build_pinned_comments_embed(
    video_title: str,
    video_url: str,
    comments: Sequence[dict[str, str]],
) -> discord.Embed:
    """Format 3 ready-to-copy English pinned comments + Vietnamese translations."""
    embed = discord.Embed(
        title="💬 3 Mẫu Bình Luận Ghim Kéo Tương Tác (Copy 1 Chạm)",
        description=f"Dành cho video đang cắn đề xuất: **[{video_title[:140]}]({video_url})**",
        color=discord.Color(STUDIO_COLOR_EMERALD),
        timestamp=datetime.now(timezone.utc),
    )
    for idx, c in enumerate(list(comments)[:3], start=1):
        val = (
            f"```text\n{c.get('comment_en', '')}\n```\n"
            f"🇻🇳 _{c.get('translation_vi', '')}_"
        )[:1020]
        embed.add_field(
            name=f"Mẫu #{idx} — {c.get('style', 'Engagement')}"[:256],
            value=val,
            inline=False,
        )
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Copy phần tiếng Anh dán và Ghim (Pin) trên YouTube Studio")
    return embed

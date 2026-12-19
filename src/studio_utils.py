"""Studio Mission Control utilities: persistent layout routing store, palette & Pillow icon generator."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFilter

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

# Standardized Mobile-Lite Studio Embed Accent Palette (Task 4)
STUDIO_COLOR_GOLD = 0xF59E0B     # Ideas, Storyboard, Control Panel
STUDIO_COLOR_BLUE = 0x3B82F6     # Rendering, Progress, Info
STUDIO_COLOR_EMERALD = 0x10B981  # Approved, Scheduled, Healthy / Success
STUDIO_COLOR_RED = 0xEF4444      # Errors, Cancelled, Diagnostics Alerts

STUDIO_FOOTER_TEXT = "YT_Agent Studio • Mobile-Lite"

DEFAULT_STUDIO_ICON_PATH = Path("/sdcard/YT_Agent/studio_icon.png")
DEFAULT_STUDIO_LAYOUT_PATH = PROJECT_ROOT / "data" / "studio_layout.json"

STUDIO_STRUCTURE_SPEC: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "🎛️ ── ĐIỀU KHIỂN ──",
        (
            (
                "dashboard",
                "📌│bang-dieu-khien",
                "Bảng nút bấm điều khiển 1 chạm cho YT_Agent",
            ),
            (
                "ideas",
                "💡│y-tuong-moi",
                "Chạy /suggest-ideas và lưu kho ý tưởng",
            ),
            (
                "trending",
                "🔥│ngach-trending",
                "Radar ngách Trending & ngách con Chúa Jesus đang kéo view mạnh (/trending-niches)",
            ),
            (
                "competitor",
                "🕵️│soi-doi-thu",
                "Tự động soi 5 video đối thủ mới đăng cùng bộ tag ngách Chúa Jesus & gợi ý góc làm tốt hơn (/competitor-scan)",
            ),
            (
                "diagnostics",
                "🩺│trang-thai-api",
                "Kiểm tra /check-apis, /quota-status và cảnh báo hệ thống",
            ),
        ),
    ),
    (
        "🎬 ── XƯỞNG DỰNG PHIM ──",
        (
            (
                "production",
                "🎞️│san-xuat-video",
                "Chạy /make-vid — mỗi video tự mở 1 Thread riêng tại đây",
            ),
            (
                "approved",
                "✅│kho-da-duyet",
                "Lưu lịch sử video đã phê duyệt & link Google Drive",
            ),
        ),
    ),
    (
        "📅 ── XUẤT BẢN YOUTUBE ──",
        (
            (
                "schedule",
                "🗓️│lich-cong-chieu",
                "Quản lý /schedule-vid, /schedule-list và xác nhận lên sóng",
            ),
            (
                "stats",
                "📊│thong-ke-kenh",
                "Báo cáo đồng bộ /sync-yt định kỳ & tiến độ bật kiếm tiền YPP hằng ngày",
            ),
            (
                "policy",
                "📜│chinh-sach-yt",
                "Tự động theo dõi chính sách kiếm tiền YouTube (YPP), quy định AI/Synthetic Content & đánh giá tác động cho kênh",
            ),
        ),
    ),
)


def strip_variation_selectors(text: str) -> str:
    """Normalize Discord channel/category names where U+FE0F emoji selectors may be stripped."""
    return text.replace("\ufe0f", "").replace("\ufe0e", "").strip().lower()


def channel_slug_tail(channel_name: str) -> str:
    """Extract ASCII slug portion after '│' (e.g. '📌│bang-dieu-khien' -> 'bang-dieu-khien')."""
    if "│" in channel_name:
        return channel_name.split("│", 1)[1].strip().lower()
    return strip_variation_selectors(channel_name)


def _four_point_spark_polygon(
    cx: float, cy: float, outer_r: float, inner_r: float
) -> list[tuple[float, float]]:
    """Build an 8-vertex 4-pointed AI spark star polygon centered at `(cx, cy)`."""
    pts: list[tuple[float, float]] = []
    for i in range(8):
        angle = i * (math.pi / 4.0) - (math.pi / 2.0)
        r = outer_r if i % 2 == 0 else inner_r
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return pts


def _draw_rounded_triangle(
    draw: ImageDraw.ImageDraw,
    vertices: list[tuple[float, float]],
    corner_radius: float,
    fill: tuple[int, int, int, int],
) -> None:
    """Render a sleek rounded-corner geometric Play emblem."""
    draw.polygon(vertices, fill=fill)
    n = len(vertices)
    width = int(round(corner_radius * 2))
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        draw.line([(x1, y1), (x2, y2)], fill=fill, width=width)
        draw.ellipse(
            [
                (x1 - corner_radius, y1 - corner_radius),
                (x1 + corner_radius, y1 + corner_radius),
            ],
            fill=fill,
        )


def ensure_studio_icon(
    preferred_path: Path = DEFAULT_STUDIO_ICON_PATH,
) -> Path:
    """Return `/sdcard/YT_Agent/studio_icon.png`, generating a 512x512 minimalist icon if missing."""
    target = preferred_path
    if target.is_file() and target.stat().st_size > 1024:
        return target

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        probe = target.parent / ".icon_write_probe"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
    except OSError:
        target = PROJECT_ROOT / "data" / "studio_icon.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size > 1024:
            return target

    # Render at 2x supersampled 1024x1024 and downsample with LANCZOS for crisp anti-aliased edges
    size = 1024
    base = Image.new("RGBA", (size, size), (11, 15, 25, 255))  # #0B0F19 deep charcoal

    # Soft radial charcoal-slate + warm amber ambient center glow
    glow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow_layer, "RGBA")
    glow_draw.ellipse([(140, 140), (884, 884)], fill=(30, 41, 59, 175))
    glow_draw.ellipse([(260, 260), (764, 764)], fill=(245, 158, 11, 48))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=110))
    base = Image.alpha_composite(base, glow_layer)

    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    # Minimalist Studio Gold Ring (#F59E0B) + deep slate medallion interior
    cx, cy = 512, 512
    ring_outer = 388
    ring_inner = 368
    draw.ellipse(
        [(cx - ring_outer, cy - ring_outer), (cx + ring_outer, cy + ring_outer)],
        fill=(245, 158, 11, 230),
    )
    draw.ellipse(
        [(cx - ring_inner, cy - ring_inner), (cx + ring_inner, cy + ring_inner)],
        fill=(15, 21, 34, 248),
    )

    # Subtle drop glow behind Play emblem
    play_glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pg_draw = ImageDraw.Draw(play_glow, "RGBA")
    _draw_rounded_triangle(
        pg_draw,
        [(412.0, 358.0), (412.0, 666.0), (684.0, 512.0)],
        corner_radius=30.0,
        fill=(245, 158, 11, 95),
    )
    play_glow = play_glow.filter(ImageFilter.GaussianBlur(radius=36))
    base = Image.alpha_composite(base, overlay)
    base = Image.alpha_composite(base, play_glow)

    fg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg, "RGBA")

    # Warm-gold rounded Play Triangle (#F59E0B) + lighter gold inner highlight (#FBBF24)
    _draw_rounded_triangle(
        fg_draw,
        [(412.0, 360.0), (412.0, 664.0), (682.0, 512.0)],
        corner_radius=28.0,
        fill=(245, 158, 11, 255),
    )
    _draw_rounded_triangle(
        fg_draw,
        [(422.0, 374.0), (422.0, 636.0), (658.0, 505.0)],
        corner_radius=18.0,
        fill=(251, 191, 36, 255),
    )

    # Upper-right AI Spark emblem with clean charcoal halo cutout across the gold ring
    spark_x, spark_y = 748.0, 268.0
    fg_draw.ellipse(
        [(spark_x - 96, spark_y - 96), (spark_x + 96, spark_y + 96)],
        fill=(13, 18, 30, 255),
    )
    fg_draw.polygon(
        _four_point_spark_polygon(spark_x, spark_y, outer_r=78.0, inner_r=21.0),
        fill=(251, 191, 36, 255),
    )
    fg_draw.polygon(
        _four_point_spark_polygon(spark_x, spark_y, outer_r=44.0, inner_r=11.0),
        fill=(254, 243, 199, 255),
    )

    # Secondary micro-spark accent
    sub_x, sub_y = 826.0, 196.0
    fg_draw.polygon(
        _four_point_spark_polygon(sub_x, sub_y, outer_r=28.0, inner_r=7.5),
        fill=(245, 158, 11, 245),
    )

    composed = Image.alpha_composite(base, fg).convert("RGB")
    final_icon = composed.resize((512, 512), resample=Image.Resampling.LANCZOS)
    final_icon.save(target, format="PNG", optimize=True)
    logger.info("Generated 512x512 minimalist Studio icon at %s", target)
    return target


class StudioLayoutStore:
    """Persistent JSON routing store (`data/studio_layout.json`) for Studio channels & roles."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = (path or DEFAULT_STUDIO_LAYOUT_PATH).resolve()

    def _read_raw(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"guilds": {}, "active_guild_id": None}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("guilds", {})
                return data
        except Exception as exc:
            logger.warning("Failed reading studio_layout.json (%s); resetting", exc)
        return {"guilds": {}, "active_guild_id": None}

    def _write_raw(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(self.path)

    def save_guild_layout(
        self,
        *,
        guild_id: int,
        guild_name: str,
        channels: dict[str, int],
        roles: Optional[dict[str, int]] = None,
        dashboard_message_id: Optional[int] = None,
    ) -> dict[str, Any]:
        data = self._read_raw()
        g_key = str(guild_id)
        prev = data["guilds"].get(g_key) or {}
        entry = {
            "guild_id": g_key,
            "guild_name": guild_name,
            "channels": {k: str(v) for k, v in channels.items()},
            "roles": {k: str(v) for k, v in (roles or {}).items()},
            "dashboard_message_id": (
                str(dashboard_message_id)
                if dashboard_message_id is not None
                else prev.get("dashboard_message_id")
            ),
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        data["guilds"][g_key] = entry
        data["active_guild_id"] = g_key
        self._write_raw(data)
        return entry

    def get_guild_layout(self, guild_id: Optional[int] = None) -> Optional[dict[str, Any]]:
        data = self._read_raw()
        guilds = data.get("guilds") or {}
        if not guilds:
            return None
        if guild_id is not None and str(guild_id) in guilds:
            return guilds[str(guild_id)]
        active_id = data.get("active_guild_id")
        if active_id and str(active_id) in guilds:
            return guilds[str(active_id)]
        return next(iter(guilds.values()), None)

    def get_channel_id(
        self, key: str, guild_id: Optional[int] = None
    ) -> Optional[int]:
        layout = self.get_guild_layout(guild_id=guild_id)
        if not layout:
            return None
        raw_id = (layout.get("channels") or {}).get(key)
        if raw_id and str(raw_id).isdigit():
            return int(raw_id)
        return None

    def upsert_guild_channel(
        self,
        *,
        guild_id: int,
        guild_name: str,
        key: str,
        channel_id: int,
    ) -> None:
        """Persist or update a single channel mapping in `studio_layout.json` non-destructively."""
        data = self._read_raw()
        g_key = str(guild_id)
        entry = data["guilds"].get(g_key) or {
            "guild_id": g_key,
            "guild_name": guild_name,
            "channels": {},
            "roles": {},
            "dashboard_message_id": None,
        }
        entry["guild_name"] = guild_name or entry.get("guild_name", "")
        entry.setdefault("channels", {})[str(key)] = str(channel_id)
        entry["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        data["guilds"][g_key] = entry
        if not data.get("active_guild_id"):
            data["active_guild_id"] = g_key
        self._write_raw(data)

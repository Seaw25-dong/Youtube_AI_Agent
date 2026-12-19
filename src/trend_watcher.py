"""Quota-Safe Trending Niches & Breakout Sub-Niche Radar (`#🔥│ngach-trending` & `/trending-niches`).

Combines:
  1. Zero-Quota Signal Collectors (always run first, 0 YouTube API units):
     - YouTube Search Autocomplete (`suggestqueries.google.com`, rotating `IN_NICHE` & `GLOBAL` seeds)
     - Google Trends Daily US/Global English RSS (`trends.google.com/trending/rss?geo=US`)
  2. Quota-Capped YouTube Breakout Outlier Detector (optional when remaining quota >= `TREND_MIN_REMAINING_QUOTA`):
     - Strictly capped at `<= TREND_MAX_API_SEARCHES` (`<= 3` `search.list` calls = max 300 search units)
       plus 1 batched `videos.list` (1u) + 1 batched `channels.list` (1u) => **<= 302 units total** (hard cap <= 400u).
     - Computes real Outlier Ratio: `outlier_score = round(views / max(subscribers, 500), 2)` + `views_per_day`.
  3. Gemini Trend Synthesis (`analyze_trending_niches`):
     - Produces top 4 `IN_NICHE` Christ-centered breakout sub-niches and/or top 4 `GLOBAL` English Faceless/AI niches,
       persists them in SQLite `trending_niches`, and formats rich Discord Embeds.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import discord
import httpx

from src.config import Settings, get_settings
from src.db import DAILY_QUOTA_GUARD_LIMIT, Database, get_db, utc_now_iso
from src.integrations.llm_client import LLMClient
from src.integrations.youtube_client import (
    QUOTA_COST_LIST,
    YouTubeClient,
    parse_iso8601_duration,
)
from src.slot_calculator import parse_iso_utc
from src.studio_utils import (
    STUDIO_COLOR_BLUE,
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_FOOTER_TEXT,
)

logger = logging.getLogger(__name__)

TrendScope = Literal["IN_NICHE", "GLOBAL", "BOTH"]

QUOTA_COST_SEARCH_LIST = 100
HARD_MAX_UNITS_PER_SCAN = 400

IN_NICHE_AUTOCOMPLETE_SEEDS: tuple[str, ...] = (
    "jesus prayer for ",
    "god wants you to ",
    "psalm for ",
    "bible story ",
    "christian sleep ",
    "when god is silent ",
    "god message for you ",
)

GLOBAL_AUTOCOMPLETE_SEEDS: tuple[str, ...] = (
    "stoic advice ",
    "ancient history documentary ",
    "bedtime story ",
    "dark psychology ",
    "bible facts ",
    "untold history documentary ",
    "calm sleep documentary ",
)

IN_NICHE_YT_SEARCH_POOL: tuple[str, ...] = (
    "Jesus prayer message",
    "Bible wisdom God timing",
    "Psalms sleep peace",
    "God promise encouragement",
    "Jesus parable devotional",
)

GLOBAL_YT_SEARCH_POOL: tuple[str, ...] = (
    "faceless storytelling documentary",
    "ancient history documentary narration",
    "biblical mysteries documentary",
    "philosophy life lessons storytelling",
)

GOOGLE_TRENDS_RSS_URLS: tuple[str, ...] = (
    "https://trends.google.com/trending/rss?geo=US",
    "https://trends.google.com/trends/trendingsearches/daily/rss?geo=US",
)

_AUTOCOMPLETE_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 14; Mobile) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
    ),
    "Accept": "application/json,text/javascript,application/xml,text/xml,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_JSONP_WRAPPER_RE = re.compile(r"^[^(]*\((.*)\)\s*;?\s*$", re.DOTALL)


def normalize_trend_scope(raw: Optional[str]) -> TrendScope:
    val = str(raw or "BOTH").strip().upper()
    if val in ("IN_NICHE", "CHRISTIAN", "NICHE"):
        return "IN_NICHE"
    if val in ("GLOBAL", "FACELESS"):
        return "GLOBAL"
    return "BOTH"


def compute_video_outlier_score(
    *,
    views: int,
    subscribers: int,
    published_at_iso: str = "",
    now_dt: Optional[datetime] = None,
) -> tuple[float, float]:
    """Compute `(outlier_score, views_per_day)` where `outlier_score = round(views / max(subscribers, 500), 2)`."""
    safe_views = max(0, int(views))
    denom_subs = max(int(subscribers), 500)
    outlier_score = round(float(safe_views) / float(denom_subs), 2)

    ref_now = (now_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
    pub_dt = parse_iso_utc(published_at_iso)
    if pub_dt is not None:
        age_days = max(0.5, (ref_now - pub_dt).total_seconds() / 86400.0)
    else:
        age_days = 7.0
    views_per_day = round(float(safe_views) / age_days, 1)
    return outlier_score, views_per_day


def parse_youtube_autocomplete_payload(raw_text: str) -> list[str]:
    """Parse YouTube `suggestqueries.google.com` JSON or JSONP (`window.google.ac.h(...)`) response."""
    s = (raw_text or "").strip()
    if not s:
        return []
    if not s.startswith("["):
        m = _JSONP_WRAPPER_RE.match(s)
        if not m:
            return []
        s = m.group(1).strip()
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list) or len(parsed) < 2 or not isinstance(parsed[1], list):
        return []

    suggestions: list[str] = []
    for entry in parsed[1]:
        candidate = ""
        if isinstance(entry, str):
            candidate = entry.strip()
        elif isinstance(entry, list) and entry and isinstance(entry[0], str):
            candidate = entry[0].strip()
        if candidate and candidate not in suggestions:
            suggestions.append(candidate)
    return suggestions


def parse_google_trends_rss(xml_text: str, max_items: int = 12) -> list[str]:
    """Extract trending topic titles from Google Trends RSS XML."""
    raw = (xml_text or "").strip().lstrip("\ufeff")
    if not raw:
        return []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []

    topics: list[str] = []
    for item_el in root.iter():
        tag = item_el.tag.split("}", 1)[-1].lower()
        if tag != "item":
            continue
        for child in item_el:
            ctag = child.tag.split("}", 1)[-1].lower()
            if ctag == "title" and (child.text or "").strip():
                t = (child.text or "").strip()
                if t not in topics:
                    topics.append(t)
                break
        if len(topics) >= max_items:
            break
    return topics


def _format_badge(fmt_fit: str) -> str:
    f = str(fmt_fit or "BOTH").strip().upper()
    if f == "SHORTS":
        return "📱 SHORTS"
    if f == "LONG_FORM":
        return "🎬 LONG"
    return "🔀 CẢ 2"


def _format_vn_scan_time(iso_str: str, tz_name: str = "Asia/Ho_Chi_Minh") -> str:
    dt = parse_iso_utc(iso_str)
    if dt is None:
        return "Mới quét"
    try:
        tz = ZoneInfo((tz_name or "Asia/Ho_Chi_Minh").strip())
    except Exception:
        tz = ZoneInfo("Asia/Ho_Chi_Minh")
    return dt.astimezone(tz).strftime("%H:%M — %d/%m/%Y (Giờ VN)")


def build_trending_niches_embeds(
    *,
    in_niche_rows: Sequence[dict[str, Any]] = (),
    global_rows: Sequence[dict[str, Any]] = (),
    quota_spent: int = 0,
    remaining_quota: Optional[int] = None,
    mode_used: str = "API_OUTLIER",
    is_cached_view: bool = False,
    scan_timestamp_iso: str = "",
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> list[discord.Embed]:
    """Render clean Vietnamese Discord Embed(s) for `IN_NICHE` and/or `GLOBAL` trending results."""
    embeds: list[discord.Embed] = []
    scan_time_str = _format_vn_scan_time(
        scan_timestamp_iso
        or (
            str(in_niche_rows[0].get("created_at"))
            if in_niche_rows
            else (str(global_rows[0].get("created_at")) if global_rows else "")
        ),
        tz_name=tz_name,
    )

    if is_cached_view:
        quota_footer = "0 units — Hiển thị bản quét lưu đệm gần nhất (bấm 🔄 Quét mới khi cần làm mới)"
    elif quota_spent > 0:
        rem_part = f" • Còn lại {remaining_quota:,}u hôm nay" if remaining_quota is not None else ""
        quota_footer = f"Tiêu tốn ~{quota_spent} units YouTube API{rem_part}"
    else:
        quota_footer = "0 units — Chế độ tiết kiệm quota (YouTube Autocomplete + Google Trends RSS)"

    mode_badge = (
        "📊 YouTube Outlier 14 Ngày + Autocomplete"
        if (mode_used == "API_OUTLIER" and (quota_spent > 0 or is_cached_view))
        else "⚡ 0-Quota Autocomplete + Google Trends RSS"
    )

    if in_niche_rows:
        in_embed = discord.Embed(
            title="✝️ NGÁCH CON CHÚA JESUS ĐANG KÉO VIEW MẠNH (IN-NICHE RADAR)",
            description=(
                f"• **Phương pháp đo:** `{mode_badge}`\n"
                f"• **Thời điểm cập nhật:** `{scan_time_str}`\n"
                "• 👉 _Bấm **`💡 Tạo ý tưởng: Trend #1/#2/#3`** bên dưới để sinh ngay 4 ý tưởng song ngữ sẵn nút dựng video!_"
            ),
            color=discord.Color(STUDIO_COLOR_GOLD),
            timestamp=datetime.now(timezone.utc),
        )
        for idx, row in enumerate(list(in_niche_rows)[:4], start=1):
            rank = int(row.get("rank") or idx)
            en_n = str(row.get("niche_name_en") or "Christian Sub-Niche").strip()
            vi_n = str(row.get("niche_name_vi") or "").strip()
            bilingual = f"{en_n} ({vi_n})" if (vi_n and vi_n.lower() != en_n.lower()) else en_n
            fmt_b = _format_badge(str(row.get("format_fit") or "BOTH"))
            outlier = float(row.get("outlier_score") or 0.0)
            metric_b = (
                f"🚀 Outlier x{outlier:.1f}"
                if outlier >= 1.05
                else "🔥 Autocomplete / Rising Search"
            )
            why_vi = str(row.get("why_trending_vi") or "").strip()
            angles = [
                str(a).strip()
                for a in (row.get("sample_angles_en") or [])
                if str(a).strip()
            ][:2]
            urls = [
                str(u).strip()
                for u in (row.get("sample_video_urls") or [])
                if str(u).strip().startswith("http")
            ][:1]

            angle_lines = "\n".join(f"  `•` _{a[:155]}_" for a in angles)
            url_line = f"\n🔗 [Xem video Outlier tham khảo]({urls[0]})" if urls else ""
            field_val = (
                f"`{fmt_b}` • `{metric_b}`\n"
                f"🇻🇳 {why_vi[:340]}\n"
                f"🎯 **Góc chủ đề mẫu (100% English):**\n{angle_lines or '  `•` _ Ready for /suggest-ideas_'}"
                f"{url_line}"
            )[:1020]
            in_embed.add_field(
                name=f"#{rank} • {bilingual}"[:256],
                value=field_val,
                inline=False,
            )
        in_embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • {quota_footer}")
        embeds.append(in_embed)

    if global_rows:
        gl_embed = discord.Embed(
            title="🌍 NGÁCH YOUTUBE FACELESS / AI TIẾNG ANH ĐANG HOT (GLOBAL RADAR)",
            description=(
                f"• **Phương pháp đo:** `{mode_badge}` • **Cập nhật:** `{scan_time_str}`\n"
                "• _Bản đồ tham khảo các ngách AI/Faceless RPM tốt, phù hợp quy trình render Full HD 1080p trên Termux._"
            ),
            color=discord.Color(STUDIO_COLOR_EMERALD if not embeds else STUDIO_COLOR_BLUE),
            timestamp=datetime.now(timezone.utc),
        )
        for idx, row in enumerate(list(global_rows)[:4], start=1):
            rank = int(row.get("rank") or idx)
            en_n = str(row.get("niche_name_en") or "Faceless AI Niche").strip()
            vi_n = str(row.get("niche_name_vi") or "").strip()
            bilingual = f"{en_n} ({vi_n})" if (vi_n and vi_n.lower() != en_n.lower()) else en_n
            fmt_b = _format_badge(str(row.get("format_fit") or "BOTH"))
            outlier = float(row.get("outlier_score") or 0.0)
            metric_b = (
                f"🚀 Outlier x{outlier:.1f}"
                if outlier >= 1.05
                else "🔥 Autocomplete / Trends"
            )
            rpm_raw = str(row.get("rpm_tier") or "Cao").strip()
            why_vi = str(row.get("why_trending_vi") or "").strip()
            angles = [
                str(a).strip()
                for a in (row.get("sample_angles_en") or [])
                if str(a).strip()
            ][:2]
            urls = [
                str(u).strip()
                for u in (row.get("sample_video_urls") or [])
                if str(u).strip().startswith("http")
            ][:1]

            angle_lines = "\n".join(f"  `•` _{a[:155]}_" for a in angles)
            url_line = f"\n🔗 [Xem video Outlier mẫu]({urls[0]})" if urls else ""
            field_val = (
                f"`{fmt_b}` • `{metric_b}` • `💰 RPM: {rpm_raw}`\n"
                f"🇻🇳 {why_vi[:380]}\n"
                f"🎯 **Góc chủ đề mẫu (English):**\n{angle_lines or '  `•` _Evergreen faceless documentary_'}"
                f"{url_line}"
            )[:1020]
            gl_embed.add_field(
                name=f"#{rank} • {bilingual}"[:256],
                value=field_val,
                inline=False,
            )
        gl_embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • {quota_footer}")
        embeds.append(gl_embed)

    if not embeds:
        empty = discord.Embed(
            title="🔥 Radar Ngách Trending — Chưa Có Bản Quét Lưu Đệm",
            description=(
                "Chưa có dữ liệu quét ngách trending nào trong SQLite.\n"
                "👉 Bấm nút **`🔄 Quét mới`** bên dưới hoặc gõ `/trending-niches` để chạy phiên quét đầu tiên!"
            ),
            color=discord.Color(STUDIO_COLOR_BLUE),
            timestamp=datetime.now(timezone.utc),
        )
        empty.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Bảo vệ hạn mức <= 400 units/lần quét")
        embeds.append(empty)

    return embeds


def format_trending_signals_for_autopilot(
    trend_rows: Sequence[dict[str, Any]],
) -> str:
    """Format top recent `IN_NICHE` trending sub-niches into an optional prompt block for Autopilot."""
    if not trend_rows:
        return ""
    lines = [
        "[CURRENTLY BREAKOUT SUB-NICHES IN CHRISTIAN NICHE — OPTIONAL FRESH ANGLES]",
        "Recent 7-day YouTube Outlier & Autocomplete data shows viewers are responding strongly to these Christ-centered sub-niches (consider weaving one of these fresh themes if it fits naturally without duplicating past channel videos):",
    ]
    for idx, r in enumerate(list(trend_rows)[:3], start=1):
        en_n = str(r.get("niche_name_en") or "").strip()
        outlier = float(r.get("outlier_score") or 0.0)
        angles = [
            str(a).strip() for a in (r.get("sample_angles_en") or []) if str(a).strip()
        ][:2]
        out_tag = f" (Outlier x{outlier:.1f})" if outlier >= 1.05 else ""
        sample_txt = f" — e.g., {'; '.join(angles)}" if angles else ""
        if en_n:
            lines.append(f"  {idx}. {en_n}{out_tag}{sample_txt}")
    return "\n".join(lines) if len(lines) > 2 else ""


class TrendWatcher:
    """Quota-safe YouTube Autocomplete + Google Trends RSS + Outlier Score Trend Radar."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
        llm: Optional[LLMClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or get_db()
        self._llm = llm
        self._rotation_counter = 0

    def _get_llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient(settings=self.settings)
        return self._llm

    async def fetch_youtube_autocomplete(
        self,
        seeds: Sequence[str],
        *,
        max_per_seed: int = 6,
    ) -> dict[str, list[str]]:
        """Query `suggestqueries.google.com` (0 YouTube API quota) for each seed phrase."""
        results: dict[str, list[str]] = {}
        timeout = httpx.Timeout(10.0, connect=6.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            for seed in seeds:
                encoded_q = quote_plus(seed)
                # Primary endpoint specified in Task 2.1, with pure-JSON client=firefox&ds=yt fallback
                urls = (
                    f"https://suggestqueries.google.com/complete/search?client=youtube&ds=yt&hl=en&q={encoded_q}",
                    f"https://suggestqueries.google.com/complete/search?client=firefox&ds=yt&hl=en&q={encoded_q}",
                )
                collected: list[str] = []
                for url in urls:
                    try:
                        resp = await client.get(
                            url, headers=_AUTOCOMPLETE_HEADERS, follow_redirects=True
                        )
                        if resp.status_code == 200 and resp.text:
                            collected = parse_youtube_autocomplete_payload(resp.text)
                            if collected:
                                break
                    except Exception as exc:
                        logger.debug("Autocomplete skip for '%s': %s", seed, exc)
                results[seed] = collected[:max_per_seed]
        return results

    async def fetch_google_trends_rss(self, max_items: int = 12) -> list[str]:
        """Fetch lightweight Google Trends US English RSS (`0` quota) with graceful fallback."""
        timeout = httpx.Timeout(10.0, connect=6.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            for url in GOOGLE_TRENDS_RSS_URLS:
                try:
                    resp = await client.get(
                        url, headers=_AUTOCOMPLETE_HEADERS, follow_redirects=True
                    )
                    if resp.status_code == 200 and resp.text:
                        topics = parse_google_trends_rss(resp.text, max_items=max_items)
                        if topics:
                            return topics
                except Exception as exc:
                    logger.debug("Google Trends RSS skip (%s): %s", url, exc)
        return []

    def _pick_rotating_queries(
        self, pool: Sequence[str], count: int
    ) -> list[str]:
        if count <= 0 or not pool:
            return []
        n = len(pool)
        start = self._rotation_counter % n
        self._rotation_counter += 1
        picked: list[str] = []
        for i in range(min(count, n)):
            picked.append(pool[(start + i) % n])
        return picked

    async def collect_youtube_breakout_outliers(
        self,
        scope: TrendScope,
    ) -> dict[str, Any]:
        """Run strictly capped `search.list` + batched `videos.list` & `channels.list` if quota >= threshold."""
        quota_info = await self.db.get_daily_quota()
        remaining = int(quota_info["remaining_guard"])
        min_req = int(self.settings.trend_min_remaining_quota)
        # Hard-cap searches so total units never exceed 400 (max 3 searches * 100 + 2 batch calls = 302u)
        max_searches = min(3, max(0, int(self.settings.trend_max_api_searches)))

        if max_searches == 0:
            return {
                "mode": "ZERO_QUOTA_CONFIG",
                "quota_spent": 0,
                "in_niche_outliers": [],
                "global_outliers": [],
                "reason": "TREND_MAX_API_SEARCHES=0",
            }

        if remaining < min_req:
            logger.info(
                "TrendWatcher entering 0-quota saver mode: remaining_quota=%d < TREND_MIN_REMAINING_QUOTA=%d",
                remaining,
                min_req,
            )
            return {
                "mode": "ZERO_QUOTA_SAVER",
                "quota_spent": 0,
                "in_niche_outliers": [],
                "global_outliers": [],
                "reason": f"remaining_quota ({remaining}) < {min_req}",
            }

        channels = await self.db.list_channels(active_only=True)
        if not channels:
            return {
                "mode": "ZERO_QUOTA_NO_OAUTH",
                "quota_spent": 0,
                "in_niche_outliers": [],
                "global_outliers": [],
                "reason": "no_linked_channel",
            }

        # Allocate at most max_searches across requested scope(s)
        planned_queries: list[tuple[str, str]] = []  # (bucket_scope, query_str)
        if scope == "IN_NICHE":
            for q in self._pick_rotating_queries(IN_NICHE_YT_SEARCH_POOL, min(2, max_searches)):
                planned_queries.append(("IN_NICHE", q))
        elif scope == "GLOBAL":
            for q in self._pick_rotating_queries(GLOBAL_YT_SEARCH_POOL, min(2, max_searches)):
                planned_queries.append(("GLOBAL", q))
        else:  # BOTH: 2 IN_NICHE + 1 GLOBAL (or scaled down if max_searches < 3)
            in_cnt = min(2, max_searches)
            gl_cnt = min(1, max(0, max_searches - in_cnt))
            for q in self._pick_rotating_queries(IN_NICHE_YT_SEARCH_POOL, in_cnt):
                planned_queries.append(("IN_NICHE", q))
            for q in self._pick_rotating_queries(GLOBAL_YT_SEARCH_POOL, gl_cnt):
                planned_queries.append(("GLOBAL", q))

        estimated_units = len(planned_queries) * QUOTA_COST_SEARCH_LIST + (QUOTA_COST_LIST * 2)
        if estimated_units > HARD_MAX_UNITS_PER_SCAN:
            planned_queries = planned_queries[:3]
            estimated_units = len(planned_queries) * QUOTA_COST_SEARCH_LIST + 2

        allowed, _ = await self.db.check_quota_guard(estimated_units)
        if not allowed or not planned_queries:
            return {
                "mode": "ZERO_QUOTA_GUARD",
                "quota_spent": 0,
                "in_niche_outliers": [],
                "global_outliers": [],
                "reason": "quota_guard_cap",
            }

        yt = YouTubeClient(
            channel_id=int(channels[0]["id"]),
            settings=self.settings,
            db=self.db,
        )
        try:
            creds, _ = await yt._resolve_credentials()
        except Exception as cred_exc:
            logger.warning("TrendWatcher OAuth fallback to 0-quota mode: %s", cred_exc)
            return {
                "mode": "ZERO_QUOTA_OAUTH_FALLBACK",
                "quota_spent": 0,
                "in_niche_outliers": [],
                "global_outliers": [],
                "reason": str(cred_exc),
            }

        now_dt = datetime.now(timezone.utc)
        published_after_iso = (now_dt - timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")

        quota_spent = 0
        # video_id -> {"bucket": ..., "query": ..., "channel_id": ..., "title": ..., "published_at": ...}
        discovered: dict[str, dict[str, Any]] = {}

        for bucket, q_str in planned_queries:
            if quota_spent + QUOTA_COST_SEARCH_LIST + 2 > HARD_MAX_UNITS_PER_SCAN:
                break

            def _do_search(query_val: str = q_str) -> dict[str, Any]:
                service = yt._build_service(creds)
                return (
                    service.search()
                    .list(
                        part="snippet",
                        q=query_val,
                        type="video",
                        order="viewCount",
                        publishedAfter=published_after_iso,
                        relevanceLanguage="en",
                        maxResults=15,
                    )
                    .execute()
                )

            try:
                s_resp = await asyncio.to_thread(_do_search)
                await self.db.record_quota_usage(youtube_units=QUOTA_COST_SEARCH_LIST)
                quota_spent += QUOTA_COST_SEARCH_LIST
                for item in s_resp.get("items") or []:
                    vid_id = str((item.get("id") or {}).get("videoId") or "").strip()
                    snip = item.get("snippet") or {}
                    ch_id = str(snip.get("channelId") or "").strip()
                    if not vid_id:
                        continue
                    if vid_id not in discovered:
                        discovered[vid_id] = {
                            "video_id": vid_id,
                            "bucket": bucket,
                            "query": q_str,
                            "channel_id": ch_id,
                            "channel_title": str(snip.get("channelTitle") or ""),
                            "title": str(snip.get("title") or ""),
                            "published_at": str(snip.get("publishedAt") or ""),
                        }
            except Exception as s_exc:
                logger.warning("TrendWatcher search.list warning for '%s': %s", q_str, s_exc)

        if not discovered:
            return {
                "mode": "ZERO_QUOTA_EMPTY_SEARCH" if quota_spent == 0 else "API_OUTLIER",
                "quota_spent": quota_spent,
                "in_niche_outliers": [],
                "global_outliers": [],
                "reason": "no_search_items",
            }

        unique_video_ids = list(discovered.keys())[:50]
        video_details: dict[str, dict[str, Any]] = {}

        def _fetch_videos_batch() -> dict[str, Any]:
            service = yt._build_service(creds)
            return (
                service.videos()
                .list(
                    part="statistics,contentDetails,snippet",
                    id=",".join(unique_video_ids),
                )
                .execute()
            )

        try:
            v_resp = await asyncio.to_thread(_fetch_videos_batch)
            await self.db.record_quota_usage(youtube_units=QUOTA_COST_LIST)
            quota_spent += QUOTA_COST_LIST
            for v_it in v_resp.get("items") or []:
                vid_key = str(v_it.get("id") or "")
                if vid_key:
                    video_details[vid_key] = v_it
                    ch_from_v = str((v_it.get("snippet") or {}).get("channelId") or "")
                    if ch_from_v and vid_key in discovered and not discovered[vid_key]["channel_id"]:
                        discovered[vid_key]["channel_id"] = ch_from_v
        except Exception as v_exc:
            logger.warning("TrendWatcher videos.list batch warning: %s", v_exc)

        unique_channel_ids = list(
            {
                d["channel_id"]
                for vid, d in discovered.items()
                if d.get("channel_id") and vid in unique_video_ids
            }
        )[:50]
        channel_subs_map: dict[str, int] = {}
        if unique_channel_ids:
            def _fetch_channels_batch() -> dict[str, Any]:
                service = yt._build_service(creds)
                return (
                    service.channels()
                    .list(
                        part="statistics",
                        id=",".join(unique_channel_ids),
                    )
                    .execute()
                )

            try:
                c_resp = await asyncio.to_thread(_fetch_channels_batch)
                await self.db.record_quota_usage(youtube_units=QUOTA_COST_LIST)
                quota_spent += QUOTA_COST_LIST
                for c_it in c_resp.get("items") or []:
                    cid = str(c_it.get("id") or "")
                    subs_n = int((c_it.get("statistics") or {}).get("subscriberCount") or 0)
                    if cid:
                        channel_subs_map[cid] = subs_n
            except Exception as c_exc:
                logger.warning("TrendWatcher channels.list batch warning: %s", c_exc)

        in_outliers: list[dict[str, Any]] = []
        gl_outliers: list[dict[str, Any]] = []
        for vid_id in unique_video_ids:
            base = discovered[vid_id]
            rich = video_details.get(vid_id) or {}
            stats = rich.get("statistics") or {}
            content = rich.get("contentDetails") or {}
            snip = rich.get("snippet") or {}

            views = int(stats.get("viewCount") or 0)
            subs = int(channel_subs_map.get(base["channel_id"], 0))
            pub_iso = str(snip.get("publishedAt") or base["published_at"] or "")
            dur_sec = parse_iso8601_duration(content.get("duration"))
            title_txt = str(snip.get("title") or base["title"] or "")
            is_short = (0 < dur_sec <= 180) or ("#shorts" in title_txt.lower())
            outlier_ratio, vpd = compute_video_outlier_score(
                views=views,
                subscribers=subs,
                published_at_iso=pub_iso,
                now_dt=now_dt,
            )
            entry = {
                "video_id": vid_id,
                "url": f"https://youtu.be/{vid_id}",
                "title": title_txt,
                "channel_title": str(snip.get("channelTitle") or base["channel_title"]),
                "views": views,
                "subscribers": subs,
                "outlier_score": outlier_ratio,
                "views_per_day": vpd,
                "duration_sec": dur_sec,
                "format": "SHORTS" if is_short else "LONG_FORM",
                "published_at": pub_iso,
                "seed_query": base["query"],
            }
            if base["bucket"] == "IN_NICHE":
                in_outliers.append(entry)
            else:
                gl_outliers.append(entry)

        in_outliers.sort(
            key=lambda x: (float(x["outlier_score"]), float(x["views_per_day"])),
            reverse=True,
        )
        gl_outliers.sort(
            key=lambda x: (float(x["outlier_score"]), float(x["views_per_day"])),
            reverse=True,
        )
        return {
            "mode": "API_OUTLIER",
            "quota_spent": quota_spent,
            "in_niche_outliers": in_outliers[:12],
            "global_outliers": gl_outliers[:12],
            "reason": "ok",
        }

    async def analyze_trending_niches(
        self,
        *,
        scope: TrendScope,
        in_autocomplete: dict[str, list[str]],
        global_autocomplete: dict[str, list[str]],
        google_trends_topics: Sequence[str],
        in_outliers: Sequence[dict[str, Any]],
        global_outliers: Sequence[dict[str, Any]],
    ) -> dict[str, list[dict[str, Any]]]:
        """Synthesize Top 4 `IN_NICHE` and/or Top 4 `GLOBAL` trending niches via Gemini JSON."""
        want_in = scope in ("IN_NICHE", "BOTH")
        want_gl = scope in ("GLOBAL", "BOTH")

        schema_parts: list[str] = []
        if want_in:
            schema_parts.append(
                '  "in_niche": [\n'
                "    {\n"
                '      "rank": 1,\n'
                '      "niche_name_en": "Specific Christ-centered breakout sub-niche in English (e.g. Psalm 91 Nighttime Sleep Prayers & God\'s Protection)",\n'
                '      "niche_name_vi": "Tên tiếng Việt ngắn gọn tự nhiên",\n'
                '      "format_fit": "SHORTS or LONG_FORM or BOTH",\n'
                '      "outlier_score": 4.5,\n'
                '      "why_trending_vi": "1-2 câu tiếng Việt giải thích vì sao ngách con Chúa Jesus/Kinh Thánh này đang hút view mạnh hiện nay",\n'
                '      "sample_angles_en": [\n'
                '        "Pure English ready-to-use video title/hook angle 1 centered on Jesus, God, Prayer, or Scripture",\n'
                '        "Pure English ready-to-use video title/hook angle 2"\n'
                "      ],\n"
                '      "sample_video_urls": ["https://youtu.be/..."]\n'
                "    }\n"
                "  ] (MUST contain 4 distinct Christ-centered sub-niches)"
            )
        if want_gl:
            schema_parts.append(
                '  "global": [\n'
                "    {\n"
                '      "rank": 1,\n'
                '      "niche_name_en": "Trending English Faceless/AI YouTube Niche",\n'
                '      "niche_name_vi": "Tên tiếng Việt ngắn gọn",\n'
                '      "format_fit": "SHORTS or LONG_FORM or BOTH",\n'
                '      "outlier_score": 3.8,\n'
                '      "rpm_tier": "Cao or Trung bình or Thấp",\n'
                '      "competition_vi": "Thấp / Trung bình / Cao",\n'
                '      "why_trending_vi": "1-2 câu tiếng Việt phân tích sức hút & nhu cầu khán giả Mỹ/Quốc tế",\n'
                '      "mobile_fit_vi": "1 câu ngắn đánh giá độ phù hợp với pipeline yt-agent-mobile 1080p (TTS + AI Art Ken Burns)",\n'
                '      "sample_angles_en": [\n'
                '        "Pure English sample video title/hook angle 1",\n'
                '        "Pure English sample video title/hook angle 2"\n'
                "      ],\n"
                '      "sample_video_urls": ["https://youtu.be/..."]\n'
                "    }\n"
                "  ] (MUST contain 4 distinct Faceless/AI niches)"
            )

        prompt = (
            "You are an Elite YouTube Outlier & Sub-Niche Strategist for an automated Full HD 1080p "
            "English Faceless/AI Studio ('yt-agent-mobile', primary channel niche: Jesus Christ, God's promises, "
            "Christian daily prayers, Psalms, and Biblical wisdom).\n\n"
            "Synthesize the live zero-quota YouTube Autocomplete signals, Google Trends US RSS themes, and "
            "14-day YouTube Breakout Outlier videos below:\n\n"
            f"1. Live YouTube Autocomplete (Christian IN_NICHE seeds):\n{json.dumps(in_autocomplete, ensure_ascii=False)}\n\n"
            f"2. Live YouTube Autocomplete (Global Faceless seeds):\n{json.dumps(global_autocomplete, ensure_ascii=False)}\n\n"
            f"3. Google Trends US Rising Topics:\n{json.dumps(list(google_trends_topics)[:10], ensure_ascii=False)}\n\n"
            f"4. 14-Day YouTube Breakout Outlier Videos (IN_NICHE):\n{json.dumps(list(in_outliers)[:10], ensure_ascii=False)}\n\n"
            f"5. 14-Day YouTube Breakout Outlier Videos (GLOBAL Faceless):\n{json.dumps(list(global_outliers)[:10], ensure_ascii=False)}\n\n"
            "STRICT RULES:\n"
            "- Every `in_niche` item and its `sample_angles_en` MUST stay 100% anchored in Jesus Christ, God, Prayer, Psalms, or Biblical narratives (zero secular self-help drift).\n"
            "- If real Outlier videos were provided, use their genuine `outlier_score` and `url` in `sample_video_urls`; if running in 0-quota mode (empty outlier list), set `outlier_score` to `0.0` and `sample_video_urls` to `[]`.\n"
            "- Keep all `sample_angles_en` in 100% pure natural English, and all `*_vi` explanations in concise natural Vietnamese.\n\n"
            "Return ONLY valid JSON matching:\n{\n" + ",\n".join(schema_parts) + "\n}"
        )

        in_res: list[dict[str, Any]] = []
        gl_res: list[dict[str, Any]] = []
        try:
            raw = await self._get_llm().generate_json(
                prompt,
                temperature=0.35,
                max_tokens=2200,
            )
            if want_in and isinstance(raw.get("in_niche"), list):
                for idx, item in enumerate(raw["in_niche"][:4], start=1):
                    if not isinstance(item, dict):
                        continue
                    in_res.append(
                        {
                            "rank": idx,
                            "niche_name_en": str(item.get("niche_name_en") or "").strip(),
                            "niche_name_vi": str(item.get("niche_name_vi") or "").strip(),
                            "format_fit": str(item.get("format_fit") or "BOTH").upper(),
                            "outlier_score": float(item.get("outlier_score") or 0.0)
                            if in_outliers
                            else 0.0,
                            "rpm_tier": "Cao",
                            "why_trending_vi": str(item.get("why_trending_vi") or "").strip(),
                            "sample_angles_en": list(item.get("sample_angles_en") or [])[:3],
                            "sample_video_urls": list(item.get("sample_video_urls") or [])[:2]
                            if in_outliers
                            else [],
                        }
                    )
            if want_gl and isinstance(raw.get("global"), list):
                for idx, item in enumerate(raw["global"][:4], start=1):
                    if not isinstance(item, dict):
                        continue
                    rpm_base = str(item.get("rpm_tier") or "Cao").strip()
                    comp_vi = str(item.get("competition_vi") or "").strip()
                    mob_vi = str(item.get("mobile_fit_vi") or "").strip()
                    why_base = str(item.get("why_trending_vi") or "").strip()
                    rpm_packed = (
                        f"{rpm_base} • Cạnh tranh: {comp_vi}" if comp_vi else rpm_base
                    )
                    why_packed = (
                        f"{why_base}\n📱 **Độ hợp Mobile 1080p:** {mob_vi}"
                        if mob_vi
                        else why_base
                    )
                    gl_res.append(
                        {
                            "rank": idx,
                            "niche_name_en": str(item.get("niche_name_en") or "").strip(),
                            "niche_name_vi": str(item.get("niche_name_vi") or "").strip(),
                            "format_fit": str(item.get("format_fit") or "LONG_FORM").upper(),
                            "outlier_score": float(item.get("outlier_score") or 0.0)
                            if global_outliers
                            else 0.0,
                            "rpm_tier": rpm_packed,
                            "why_trending_vi": why_packed,
                            "competition_vi": comp_vi,
                            "mobile_fit_vi": mob_vi,
                            "sample_angles_en": list(item.get("sample_angles_en") or [])[:3],
                            "sample_video_urls": list(item.get("sample_video_urls") or [])[:2]
                            if global_outliers
                            else [],
                        }
                    )
        except Exception as exc:
            logger.warning("LLM analyze_trending_niches fallback triggered: %s", exc)

        # Safe deterministic fallback if LLM output was empty/interrupted
        if want_in and not in_res:
            top_out = float(in_outliers[0]["outlier_score"]) if in_outliers else 0.0
            top_url = [str(in_outliers[0]["url"])] if in_outliers else []
            in_res = [
                {
                    "rank": 1,
                    "niche_name_en": "Nighttime Psalm 91 & Peaceful Sleep Prayers in Jesus",
                    "niche_name_vi": "Cầu Nguyện Thi Thiên 91 & Giấc Ngủ Bình An Trong Chúa",
                    "format_fit": "LONG_FORM",
                    "outlier_score": top_out,
                    "rpm_tier": "Cao",
                    "why_trending_vi": "Khán giả tìm kiếm lời cầu nguyện ban đêm dài 10–15 phút giúp xua tan lo âu và giữ thời lượng xem trung bình rất cao.",
                    "sample_angles_en": [
                        "Rest Your Mind Tonight: A Guided Psalm 91 Evening Prayer Under God's Wings",
                        "Before You Sleep, Let Jesus Quiet Every Anxious Thought in Your Heart",
                    ],
                    "sample_video_urls": top_url,
                },
                {
                    "rank": 2,
                    "niche_name_en": "Urgent 60-Second Morning Prayers Before Starting Your Day",
                    "niche_name_vi": "Lời Cầu Nguyện Buổi Sáng 60 Giây Dâng Ngày Mới Cho Chúa",
                    "format_fit": "SHORTS",
                    "outlier_score": round(top_out * 0.9, 2) if top_out else 0.0,
                    "rpm_tier": "Trung bình",
                    "why_trending_vi": "Tỷ lệ xem hết 100% và chia sẻ cao vào khung 07:00 sáng trên nguồn cấp Shorts.",
                    "sample_angles_en": [
                        "Don't Scroll Past Jesus This Morning: A 45-Second Prayer for Strength #jesus #shorts",
                        "Lord, Walk Ahead of Me Today: Morning Surrender Prayer #prayer #shorts",
                    ],
                    "sample_video_urls": [],
                },
                {
                    "rank": 3,
                    "niche_name_en": "Trusting God's Silent Seasons & Unseen Timing",
                    "niche_name_vi": "Tin Cậy Chúa Giữa Mùa Thinh Lặng & Thời Điểm Của Ngài",
                    "format_fit": "BOTH",
                    "outlier_score": 0.0,
                    "rpm_tier": "Cao",
                    "why_trending_vi": "Cụm từ tìm kiếm về sự im lặng của Chúa và kiên nhẫn chờ đợi lời hứa Kinh Thánh tăng mạnh trên YouTube Autocomplete.",
                    "sample_angles_en": [
                        "When God Seems Silent, Here Is What Jesus Is Preparing Behind the Scenes",
                        "Stop Forcing Closed Doors: How God Uses Waiting Seasons to Protect You",
                    ],
                    "sample_video_urls": [],
                },
            ]

        if want_gl and not gl_res:
            gl_out = float(global_outliers[0]["outlier_score"]) if global_outliers else 0.0
            gl_url = [str(global_outliers[0]["url"])] if global_outliers else []
            gl_res = [
                {
                    "rank": 1,
                    "niche_name_en": "Biblical History & Ancient Scripture Mysteries Documentary",
                    "niche_name_vi": "Phim Tài Liệu Lịch Sử Kinh Thánh & Cổ Đại",
                    "format_fit": "LONG_FORM",
                    "outlier_score": gl_out,
                    "rpm_tier": "Cao • Cạnh tranh: Trung bình",
                    "why_trending_vi": "Tệp khán giả Mỹ/Châu Âu lớn tuổi có RPM rất cao và thời gian xem dài.\n📱 **Độ hợp Mobile 1080p:** Rất hợp với giọng đọc ChristopherNeural trầm ấm và ảnh cổ điển 16:9.",
                    "sample_angles_en": [
                        "The Forgotten Journey of the Apostles After Pentecost: Biblical History Deep Dive",
                        "Inside Ancient Galilee: How Everyday Life Shaped Jesus's Parables",
                    ],
                    "sample_video_urls": gl_url,
                },
                {
                    "rank": 2,
                    "niche_name_en": "Calm Bedtime Storytelling & Contemplative Wisdom",
                    "niche_name_vi": "Kể Chuyện Suy Ngẫm Đêm Khuya Thư Giãn",
                    "format_fit": "LONG_FORM",
                    "outlier_score": 0.0,
                    "rpm_tier": "Cao • Cạnh tranh: Thấp",
                    "why_trending_vi": "Thời lượng giữ chân 8–15 phút vượt trội vào buổi tối.\n📱 **Độ hợp Mobile 1080p:** Chạy cực mượt với Ken Burns chậm 24fps trên Termux.",
                    "sample_angles_en": [
                        "A Quiet Evening Story of Grace Along the Sea of Galilee",
                        "Peaceful Reflections on the Shepherd's Psalm for Deep Rest",
                    ],
                    "sample_video_urls": [],
                },
            ]

        return {"in_niche": in_res, "global": gl_res}

    async def run_scan(
        self,
        scope: TrendScope = "BOTH",
        *,
        force_zero_quota: bool = False,
    ) -> dict[str, Any]:
        """Execute full 0-quota signal collection + capped Outlier scoring + Gemini synthesis + SQLite save."""
        norm_scope = normalize_trend_scope(scope)
        scan_id = f"trend_{uuid.uuid4().hex[:8]}"

        in_seeds = (
            self._pick_rotating_queries(IN_NICHE_AUTOCOMPLETE_SEEDS, 4)
            if norm_scope in ("IN_NICHE", "BOTH")
            else []
        )
        gl_seeds = (
            self._pick_rotating_queries(GLOBAL_AUTOCOMPLETE_SEEDS, 4)
            if norm_scope in ("GLOBAL", "BOTH")
            else []
        )

        in_ac, gl_ac, gtrends = await asyncio.gather(
            self.fetch_youtube_autocomplete(in_seeds) if in_seeds else asyncio.sleep(0, result={}),
            self.fetch_youtube_autocomplete(gl_seeds) if gl_seeds else asyncio.sleep(0, result={}),
            self.fetch_google_trends_rss(max_items=10),
        )

        if force_zero_quota:
            outlier_bundle = {
                "mode": "ZERO_QUOTA_FORCED",
                "quota_spent": 0,
                "in_niche_outliers": [],
                "global_outliers": [],
                "reason": "forced_zero_quota",
            }
        else:
            outlier_bundle = await self.collect_youtube_breakout_outliers(norm_scope)

        synthesized = await self.analyze_trending_niches(
            scope=norm_scope,
            in_autocomplete=in_ac,
            global_autocomplete=gl_ac,
            google_trends_topics=gtrends,
            in_outliers=outlier_bundle["in_niche_outliers"],
            global_outliers=outlier_bundle["global_outliers"],
        )

        quota_after = await self.db.get_daily_quota()
        remaining_after = int(quota_after["remaining_guard"])
        quota_spent = int(outlier_bundle["quota_spent"])
        mode_used = str(outlier_bundle["mode"])
        now_iso = utc_now_iso()

        meta_obj = {
            "mode_used": mode_used,
            "quota_spent": quota_spent,
            "remaining_quota": remaining_after,
            "scope": norm_scope,
            "scanned_at": now_iso,
        }

        saved_in: list[dict[str, Any]] = []
        saved_gl: list[dict[str, Any]] = []
        if synthesized["in_niche"]:
            saved_in = await self.db.save_trending_niches_scan(
                scan_id=scan_id,
                scope="IN_NICHE",
                items=synthesized["in_niche"],
                scan_meta=meta_obj,
            )
        if synthesized["global"]:
            saved_gl = await self.db.save_trending_niches_scan(
                scan_id=scan_id,
                scope="GLOBAL",
                items=synthesized["global"],
                scan_meta=meta_obj,
            )

        return {
            "scan_id": scan_id,
            "scope": norm_scope,
            "mode_used": mode_used,
            "quota_spent": quota_spent,
            "remaining_quota": remaining_after,
            "scanned_at": now_iso,
            "in_niche_rows": saved_in,
            "global_rows": saved_gl,
            "in_autocomplete": in_ac,
            "global_autocomplete": gl_ac,
            "google_trends_topics": gtrends,
        }

    async def get_cached_report(
        self, scope: TrendScope = "BOTH"
    ) -> dict[str, Any]:
        """Load the most recent cached `trending_niches` rows from SQLite (`0` API units, `0` LLM calls)."""
        norm_scope = normalize_trend_scope(scope)
        in_rows: list[dict[str, Any]] = []
        gl_rows: list[dict[str, Any]] = []
        meta: dict[str, Any] = {}

        if norm_scope in ("IN_NICHE", "BOTH"):
            in_rows, in_meta = await self.db.get_latest_trending_niches_by_scope("IN_NICHE")
            if in_meta:
                meta = in_meta
        if norm_scope in ("GLOBAL", "BOTH"):
            gl_rows, gl_meta = await self.db.get_latest_trending_niches_by_scope("GLOBAL")
            if not meta and gl_meta:
                meta = gl_meta

        return {
            "has_cache": bool(in_rows or gl_rows),
            "scope": norm_scope,
            "in_niche_rows": in_rows,
            "global_rows": gl_rows,
            "mode_used": str(meta.get("mode_used") or "API_OUTLIER"),
            "scanned_at": str(meta.get("scanned_at") or ""),
            "quota_spent": 0,
        }

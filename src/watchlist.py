"""Zero-Quota YouTube Competitor Channel Watchlist (`#🕵️│soi-doi-thu`).

Pins up to `WATCHLIST_MAX_CHANNELS` (default 5) niche channels and monitors their new
uploads automatically every `WATCHLIST_POLL_INTERVAL_HOURS` (default 2h) via YouTube's
public Atom/Media RSS feeds (`https://www.youtube.com/feeds/videos.xml?channel_id=...`)
consuming **0 YouTube Data API quota**.

For each newly published video detected after baseline seeding:
  - Runs 1 concise Gemini JSON analysis in Vietnamese (`title_vi`, `hook_analysis_vi`,
    `why_it_works_vi`, `counter_angle_en`, `counter_angle_vi`, `suggested_format`).
  - Stores in `watchlist_videos` (`notified=1`) and posts an actionable Vietnamese alert
    embed to `#🕵️│soi-doi-thu` with a persistent `✨ Tạo ý tưởng đối trọng` button.
"""

from __future__ import annotations

import asyncio
import html
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional
from zoneinfo import ZoneInfo

import discord
import httpx

from src.config import Settings, get_settings
from src.db import Database, get_db, utc_now_iso
from src.integrations.llm_client import LLMClient
from src.policy_watcher import normalize_published_iso, strip_html_clean
from src.slot_calculator import parse_iso_utc
from src.studio_utils import (
    STUDIO_COLOR_BLUE,
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_FOOTER_TEXT,
)

logger = logging.getLogger(__name__)

_CHANNEL_ID_EXACT_RE = re.compile(r"^UC[A-Za-z0-9_-]{22}$")
_CHANNEL_URL_ID_RE = re.compile(r"youtube\.com/channel/(UC[A-Za-z0-9_-]{22})", re.IGNORECASE)
_HANDLE_URL_RE = re.compile(r"youtube\.com/@([A-Za-z0-9._-]{2,60})", re.IGNORECASE)
_RAW_HANDLE_RE = re.compile(r"^@?([A-Za-z0-9._-]{2,60})$")

_HTML_CHANNEL_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r'"externalId"\s*:\s*"(UC[A-Za-z0-9_-]{22})"'),
    re.compile(r"channel_id=(UC[A-Za-z0-9_-]{22})"),
    re.compile(r'"browseId"\s*:\s*"(UC[A-Za-z0-9_-]{22})"'),
    re.compile(r'"channelId"\s*:\s*"(UC[A-Za-z0-9_-]{22})"'),
    re.compile(r"youtube\.com/channel/(UC[A-Za-z0-9_-]{22})"),
)
_HTML_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_OG_TITLE_RE = re.compile(
    r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)

_WATCHLIST_HTTP_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 14; Mobile) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
    ),
    "Accept": "application/atom+xml,application/xml,text/xml,text/html;q=0.9,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
    "Cookie": "CONSENT=YES+cb.20240101-00-p0.en+FX+999",
}


class WatchlistError(RuntimeError):
    """Base error for Channel Watchlist operations."""


class WatchlistLimitError(WatchlistError):
    """Raised when attempting to pin more than `WATCHLIST_MAX_CHANNELS` active channels."""


def build_channel_rss_url(channel_id: str) -> str:
    """Build official YouTube Atom RSS feed URL for a `UC...` channel ID."""
    return f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id.strip()}"


def _local_xml_name(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def parse_watchlist_atom_xml(xml_text: str) -> tuple[str, list[dict[str, str]]]:
    """Parse a YouTube channel Atom/Media RSS XML document using stdlib `ElementTree`.

    Returns `(channel_title, entries)` where each entry dict contains:
      `video_id`, `title`, `published_at` (UTC ISO-8601), `link`, `description`, `channel_id`.
    Consumes **0 YouTube Data API quota**.
    """
    raw = (xml_text or "").strip().lstrip("\ufeff")
    if not raw:
        return "", []

    root = ET.fromstring(raw)
    channel_title = ""
    feed_channel_id = ""
    entries: list[dict[str, str]] = []

    for child in root:
        cname = _local_xml_name(child.tag)
        ctext = (child.text or "").strip()
        if cname == "title" and ctext and not channel_title:
            channel_title = strip_html_clean(ctext, max_len=160)
        elif cname == "channelid" and ctext and not feed_channel_id:
            feed_channel_id = ctext
        elif cname == "author" and not channel_title:
            for achild in child:
                if _local_xml_name(achild.tag) == "name" and (achild.text or "").strip():
                    channel_title = strip_html_clean(achild.text or "", max_len=160)
                    break
        elif cname == "entry":
            vid_id = ""
            entry_channel_id = feed_channel_id
            title = ""
            published = ""
            updated = ""
            link = ""
            description = ""

            for echild in child:
                ename = _local_xml_name(echild.tag)
                etext = (echild.text or "").strip()
                if ename == "videoid" and etext:
                    vid_id = etext
                elif ename == "channelid" and etext:
                    entry_channel_id = etext
                elif ename == "id" and etext and not vid_id:
                    if "yt:video:" in etext:
                        vid_id = etext.split("yt:video:", 1)[1].strip()
                elif ename == "title" and etext:
                    title = strip_html_clean(etext, max_len=240)
                elif ename == "published" and etext:
                    published = etext
                elif ename == "updated" and etext:
                    updated = etext
                elif ename == "link":
                    href = (echild.attrib.get("href") or etext).strip()
                    rel = (echild.attrib.get("rel") or "alternate").strip().lower()
                    if href and (not link or rel == "alternate"):
                        link = href
                elif ename == "group":
                    for mchild in echild:
                        if _local_xml_name(mchild.tag) == "description" and (mchild.text or "").strip():
                            description = strip_html_clean(mchild.text or "", max_len=700)
                            break
                elif ename in ("summary", "content") and etext and not description:
                    description = strip_html_clean(etext, max_len=700)

            if not vid_id and link:
                parsed_link = urllib.parse.urlparse(link)
                qs = urllib.parse.parse_qs(parsed_link.query)
                if qs.get("v"):
                    vid_id = qs["v"][0].strip()
                elif "/shorts/" in parsed_link.path:
                    vid_id = parsed_link.path.split("/shorts/", 1)[1].split("/", 1)[0].strip()

            if not vid_id:
                continue

            if not link:
                link = f"https://www.youtube.com/watch?v={vid_id}"

            entries.append(
                {
                    "video_id": vid_id,
                    "channel_id": entry_channel_id,
                    "title": title or f"YouTube Video ({vid_id})",
                    "published_at": normalize_published_iso(published or updated),
                    "link": link,
                    "description": description,
                }
            )

    entries.sort(key=lambda item: item["published_at"], reverse=True)
    return channel_title, entries


def _format_vn_timestamp(iso_str: str, tz_name: str = "Asia/Ho_Chi_Minh") -> str:
    dt = parse_iso_utc(iso_str)
    if dt is None:
        return iso_str or "Chưa rõ"
    try:
        tz = ZoneInfo((tz_name or "Asia/Ho_Chi_Minh").strip())
    except Exception:
        tz = ZoneInfo("Asia/Ho_Chi_Minh")
    vn = dt.astimezone(tz)
    return vn.strftime("%H:%M — %d/%m/%Y (Giờ VN)")


def _extract_channel_id_and_title_from_html(html_body: str) -> tuple[str, str]:
    """Extract `(UC_channel_id, channel_title)` from YouTube channel HTML with 0 API quota."""
    if not html_body:
        return "", ""

    found_cid = ""
    for pat in _HTML_CHANNEL_ID_PATTERNS:
        m = pat.search(html_body)
        if m:
            found_cid = m.group(1).strip()
            break

    found_title = ""
    og_m = _OG_TITLE_RE.search(html_body)
    if og_m:
        found_title = html.unescape(og_m.group(1)).strip()
    if not found_title:
        t_m = _HTML_TITLE_RE.search(html_body)
        if t_m:
            raw_t = html.unescape(t_m.group(1)).strip()
            raw_t = re.sub(r"\s*-\s*YouTube\s*$", "", raw_t, flags=re.IGNORECASE).strip()
            found_title = raw_t

    return found_cid, found_title


def _infer_format_from_rss_entry(entry: Mapping[str, Any]) -> str:
    link = str(entry.get("link") or "").lower()
    title = str(entry.get("title") or "").lower()
    desc = str(entry.get("description") or "").lower()
    if "/shorts/" in link or "#shorts" in title or "#shorts" in desc:
        return "SHORTS"
    return "LONG_FORM"


class ChannelWatchlistManager:
    """Manages up to 5 pinned YouTube competitor channels via 0-quota RSS feeds."""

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

    def _get_llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient(settings=self.settings)
        return self._llm

    async def _fetch_text(
        self, client: httpx.AsyncClient, url: str
    ) -> Optional[str]:
        try:
            resp = await client.get(
                url,
                headers=_WATCHLIST_HTTP_HEADERS,
                follow_redirects=True,
            )
            if resp.status_code == 200 and resp.text:
                return resp.text
            logger.debug("Watchlist HTTP %s on %s", resp.status_code, url)
            return None
        except Exception as exc:
            logger.debug("Watchlist HTTP error on %s: %s", url, exc)
            return None

    async def _resolve_handle_via_api_fallback(
        self, clean_handle: str
    ) -> tuple[str, str]:
        """1-unit YouTube Data API fallback (`channels.list(forHandle=...)`) ONLY if HTML parse fails."""
        try:
            from src.integrations.youtube_client import YouTubeClient

            yt = YouTubeClient(settings=self.settings, db=self.db)
            creds, _ = await yt._resolve_credentials()

            def _query() -> dict[str, Any]:
                svc = yt._build_service(creds)
                return (
                    svc.channels()
                    .list(part="snippet", forHandle=clean_handle.lstrip("@"))
                    .execute()
                )

            resp = await asyncio.to_thread(_query)
            await self.db.record_quota_usage(1)
            items = resp.get("items") or []
            if items:
                cid = str(items[0].get("id") or "").strip()
                title = str((items[0].get("snippet") or {}).get("title") or "").strip()
                if _CHANNEL_ID_EXACT_RE.match(cid):
                    return cid, title
        except Exception as exc:
            logger.debug("1-unit API handle fallback failed for '%s': %s", clean_handle, exc)
        return "", ""

    async def resolve_youtube_channel(
        self,
        raw_input: str,
        *,
        rss_xml_override: Optional[str] = None,
    ) -> dict[str, Any]:
        """Resolve `UC...` ID, `youtube.com/channel/UC...`, `youtube.com/@handle`, or `@handle`.

        Returns `{"channel_id", "handle", "channel_title", "rss_url", "entries"}`.
        Uses 0 YouTube Data API quota first, falling back to 1-unit `forHandle` only if needed.
        """
        cleaned = (raw_input or "").strip()
        if not cleaned:
            raise WatchlistError("Vui lòng nhập URL kênh, `@handle` hoặc mã `UC...` hợp lệ.")

        channel_id = ""
        handle = ""
        fallback_title = ""

        # Case 1: Exact UC... channel ID
        if _CHANNEL_ID_EXACT_RE.match(cleaned):
            channel_id = cleaned
        else:
            # Case 2: youtube.com/channel/UC...
            m_cid = _CHANNEL_URL_ID_RE.search(cleaned)
            if m_cid:
                channel_id = m_cid.group(1)
            else:
                # Case 3: youtube.com/@handle
                m_hdl_url = _HANDLE_URL_RE.search(cleaned)
                if m_hdl_url:
                    handle = f"@{m_hdl_url.group(1)}"
                elif cleaned.startswith(("http://", "https://")) and "youtube.com/" in cleaned.lower():
                    # Other YouTube URL (/c/..., /user/..., /watch?v=...)
                    pass
                else:
                    m_raw_hdl = _RAW_HANDLE_RE.match(cleaned)
                    if m_raw_hdl:
                        handle = f"@{m_raw_hdl.group(1)}"
                    else:
                        raise WatchlistError(
                            f"Không nhận diện được định dạng kênh `{cleaned[:80]}`. "
                            "Hãy nhập `@handle`, link `https://youtube.com/@handle`, hoặc mã `UC...`."
                        )

        timeout = httpx.Timeout(10.0, connect=6.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            if not channel_id:
                page_url = (
                    cleaned
                    if cleaned.startswith(("http://", "https://"))
                    else f"https://www.youtube.com/{handle}"
                )
                html_body = await self._fetch_text(client, page_url)
                if html_body:
                    channel_id, fallback_title = _extract_channel_id_and_title_from_html(html_body)

                if not channel_id and handle:
                    channel_id, api_title = await self._resolve_handle_via_api_fallback(handle)
                    if api_title:
                        fallback_title = api_title

            if not channel_id or not _CHANNEL_ID_EXACT_RE.match(channel_id):
                raise WatchlistError(
                    f"Không tìm thấy `channel_id` (UC...) cho `{cleaned[:80]}`. "
                    "Bạn có thể dán trực tiếp link `https://www.youtube.com/@handle` hoặc mã `UC...` của kênh."
                )

            rss_url = build_channel_rss_url(channel_id)
            xml_body = (
                rss_xml_override
                if rss_xml_override is not None
                else await self._fetch_text(client, rss_url)
            )
            if not xml_body:
                raise WatchlistError(
                    f"Không tải được RSS feed của kênh `{channel_id}` (`{rss_url}`). "
                    "Vui lòng kiểm tra lại mã kênh hoặc kết nối mạng."
                )

            try:
                feed_title, entries = parse_watchlist_atom_xml(xml_body)
            except ET.ParseError as exc:
                raise WatchlistError(f"RSS XML của kênh `{channel_id}` không hợp lệ: {exc}") from exc

        final_title = (feed_title or fallback_title or handle or channel_id).strip()
        return {
            "channel_id": channel_id,
            "handle": handle,
            "channel_title": final_title,
            "rss_url": rss_url,
            "entries": entries,
        }

    async def add_channel_to_watchlist(
        self,
        raw_input: str,
        *,
        rss_xml_override: Optional[str] = None,
    ) -> dict[str, Any]:
        """Resolve a YouTube channel, enforce max 5 active channels, and seed baseline RSS entries (`notified=1`)."""
        resolved = await self.resolve_youtube_channel(
            raw_input,
            rss_xml_override=rss_xml_override,
        )
        cid = resolved["channel_id"]
        existing = await self.db.get_watchlist_channel(cid)
        active_channels = await self.db.list_watchlist_channels(active_only=True)
        max_allowed = int(self.settings.watchlist_max_channels)

        is_already_active = any(str(ch["channel_id"]) == cid for ch in active_channels)
        if not is_already_active and len(active_channels) >= max_allowed:
            names = ", ".join(
                f"**{ch.get('channel_title') or ch['channel_id']}**"
                for ch in active_channels[:max_allowed]
            )
            raise WatchlistLimitError(
                f"⚠️ Danh sách Watchlist đã đầy tối đa **{max_allowed}/{max_allowed} kênh** ({names}).\n"
                "Hãy dùng lệnh `/watchlist-remove` để gỡ bớt 1 kênh trước khi ghim kênh mới."
            )

        saved_channel = await self.db.upsert_watchlist_channel(
            channel_id=cid,
            handle=resolved["handle"],
            channel_title=resolved["channel_title"],
            rss_url=resolved["rss_url"],
            active=1,
        )

        # Seed ALL existing RSS entries with notified=1 so historical uploads never spam alerts!
        entries: list[dict[str, str]] = resolved["entries"]
        existing_vids = await self.db.get_existing_watchlist_video_ids(
            [e["video_id"] for e in entries]
        )
        seeded_count = 0
        for entry in entries:
            if entry["video_id"] not in existing_vids:
                await self.db.upsert_watchlist_video(
                    video_id=entry["video_id"],
                    channel_id=cid,
                    title=entry["title"],
                    published_at=entry["published_at"],
                    link=entry["link"],
                    analysis_vi={"seeded_baseline": True},
                    notified=1,
                )
                seeded_count += 1

        latest_video = entries[0] if entries else await self.db.get_latest_watchlist_video_for_channel(cid)
        updated_active = await self.db.list_watchlist_channels(active_only=True)
        return {
            "channel": saved_channel,
            "already_existed": existing is not None and is_already_active,
            "seeded_count": seeded_count,
            "total_feed_entries": len(entries),
            "latest_video": latest_video,
            "active_count": len(updated_active),
            "max_channels": max_allowed,
        }

    async def analyze_new_watchlist_video(
        self,
        *,
        channel_title: str,
        entry: Mapping[str, str],
        use_llm: bool = True,
    ) -> dict[str, str]:
        """Analyze 1 newly uploaded Watchlist competitor video in Vietnamese + propose an original Christ-centered counter-angle."""
        vid_title = str(entry.get("title") or "").strip()
        vid_desc = str(entry.get("description") or "").strip()
        inferred_fmt = _infer_format_from_rss_entry(entry)

        if use_llm:
            prompt = (
                "You are a Senior YouTube Christian Niche Strategist advising the English Christ-centered channel "
                "'Divine Wisdom Daily' (core niche: Jesus Christ, God's promises, Christian prayer, Psalms, Gospel encouragement).\n\n"
                "A competitor channel on our Watchlist just uploaded a brand-new video:\n"
                f"- Competitor Channel: {channel_title}\n"
                f"- Video Title: {vid_title}\n"
                f"- Detected Format Hint: {inferred_fmt}\n"
                f"- Description Excerpt: {vid_desc[:500] or '(No description)'}\n\n"
                "Analyze why this upload works and craft ONE 100% ORIGINAL, non-copycat English Christ-centered counter-angle "
                "for our channel that taps into the same spiritual audience need with deeper Biblical truth.\n"
                "Return ONLY valid JSON with these exact keys:\n"
                "{\n"
                '  "title_vi": "Natural Vietnamese translation of the competitor video title",\n'
                '  "hook_analysis_vi": "1-2 concise Vietnamese sentences analyzing the emotional/curiosity hook in their title & opening",\n'
                '  "why_it_works_vi": "1-2 concise Vietnamese sentences explaining why viewers click and watch this topic",\n'
                '  "counter_angle_en": "100% original English topic/title centered on Jesus Christ, Prayer, or Scripture (NEVER copy their wording)",\n'
                '  "counter_angle_vi": "Concise Vietnamese explanation of our original counter-angle",\n'
                '  "suggested_format": "SHORTS or LONG_FORM"\n'
                "}"
            )
            try:
                data = await self._get_llm().generate_json(
                    prompt,
                    temperature=0.35,
                    max_tokens=650,
                )
                sug_fmt = str(data.get("suggested_format") or inferred_fmt).strip().upper()
                if sug_fmt not in ("SHORTS", "LONG_FORM"):
                    sug_fmt = inferred_fmt
                counter_en = str(data.get("counter_angle_en") or "").strip()
                if counter_en:
                    return {
                        "title_vi": str(data.get("title_vi") or vid_title).strip(),
                        "hook_analysis_vi": str(
                            data.get("hook_analysis_vi")
                            or "Tiêu đề đánh trúng nỗi trăn trở tâm linh và khơi gợi niềm hy vọng nơi Chúa."
                        ).strip(),
                        "why_it_works_vi": str(
                            data.get("why_it_works_vi")
                            or "Chủ đề chạm đúng nhu cầu tìm kiếm sự bình an và lời cầu nguyện thực tế hằng ngày."
                        ).strip(),
                        "counter_angle_en": counter_en,
                        "counter_angle_vi": str(
                            data.get("counter_angle_vi")
                            or "Khai thác góc nhìn Kinh Thánh sâu sắc hơn, đặt trọng tâm vào lời hứa của Chúa Jesus."
                        ).strip(),
                        "suggested_format": sug_fmt,
                    }
            except Exception as exc:
                logger.warning("Watchlist LLM analysis fallback for '%s': %s", vid_title, exc)

        # Deterministic zero-cost fallback (also used in offline unit tests)
        clean_topic_words = re.sub(r"[^A-Za-z0-9\s]", " ", vid_title).split()
        focus_hint = " ".join(clean_topic_words[:6]).strip() or "Times of Uncertainty"
        return {
            "title_vi": vid_title,
            "hook_analysis_vi": "Tiêu đề trực diện, chạm vào cảm xúc cần sự nâng đỡ đức tin và lời cầu nguyện kịp thời.",
            "why_it_works_vi": "Khán giả ngách Cơ Đốc thường xuyên tìm kiếm lời khích lệ Kinh Thánh ngắn gọn, giàu cảm xúc.",
            "counter_angle_en": f"Jesus's Unshakable Promise of Peace When Facing {focus_hint}",
            "counter_angle_vi": "Phát triển góc nhìn Kinh Thánh nguyên bản tập trung vào lời hứa bình an của Chúa Jesus.",
            "suggested_format": inferred_fmt,
        }

    async def poll_watchlist_updates(
        self,
        *,
        manual: bool = False,
        rss_map_override: Optional[Mapping[str, str]] = None,
        use_llm: bool = True,
        post_alert_callback: Optional[Callable[[dict[str, Any]], Awaitable[bool]]] = None,
    ) -> list[dict[str, Any]]:
        """Poll all active pinned Watchlist RSS feeds (`0` YouTube API quota) and return newly detected alerts."""
        channels = await self.db.list_watchlist_channels(active_only=True)
        if not channels:
            return []

        new_alerts: list[dict[str, Any]] = []
        timeout = httpx.Timeout(12.0, connect=6.0)

        async with httpx.AsyncClient(timeout=timeout) as client:
            for ch in channels:
                cid = str(ch["channel_id"]).strip()
                rss_url = str(ch.get("rss_url") or build_channel_rss_url(cid)).strip()
                ch_title = str(ch.get("channel_title") or cid).strip()
                ch_handle = str(ch.get("handle") or "").strip()

                try:
                    if rss_map_override is not None and cid in rss_map_override:
                        xml_body: Optional[str] = rss_map_override[cid]
                    else:
                        xml_body = await self._fetch_text(client, rss_url)

                    if not xml_body:
                        logger.warning(
                            "Watchlist RSS fetch skipped/timed out for channel %s (%s)",
                            ch_title,
                            cid,
                        )
                        continue

                    feed_title, entries = parse_watchlist_atom_xml(xml_body)
                    if feed_title and feed_title != ch_title:
                        ch_title = feed_title
                    await self.db.touch_watchlist_channel_checked(cid)

                    if not entries:
                        continue

                    existing_ids = await self.db.get_existing_watchlist_video_ids(
                        [e["video_id"] for e in entries]
                    )
                    brand_new = [e for e in entries if e["video_id"] not in existing_ids]
                    if not brand_new:
                        continue

                    # Cap LLM analysis burst to 3 newest videos per channel per cycle; mark older unseen quietly
                    to_analyze = brand_new[:3]
                    older_overflow = brand_new[3:]
                    for old_entry in older_overflow:
                        await self.db.upsert_watchlist_video(
                            video_id=old_entry["video_id"],
                            channel_id=cid,
                            title=old_entry["title"],
                            published_at=old_entry["published_at"],
                            link=old_entry["link"],
                            analysis_vi={"seeded_overflow": True},
                            notified=1,
                        )

                    # Process oldest-to-newest among newly published entries
                    for entry in reversed(to_analyze):
                        analysis_vi = await self.analyze_new_watchlist_video(
                            channel_title=ch_title,
                            entry=entry,
                            use_llm=use_llm,
                        )
                        await self.db.upsert_watchlist_video(
                            video_id=entry["video_id"],
                            channel_id=cid,
                            title=entry["title"],
                            published_at=entry["published_at"],
                            link=entry["link"],
                            analysis_vi=analysis_vi,
                            notified=1,
                        )
                        alert_item: dict[str, Any] = {
                            "video_id": entry["video_id"],
                            "channel_id": cid,
                            "channel_title": ch_title,
                            "handle": ch_handle,
                            "title": entry["title"],
                            "published_at": entry["published_at"],
                            "link": entry["link"],
                            "description": entry.get("description", ""),
                            "analysis_vi": analysis_vi,
                            "manual_trigger": manual,
                        }
                        if post_alert_callback is not None:
                            try:
                                await post_alert_callback(alert_item)
                            except Exception as cb_exc:
                                logger.warning(
                                    "Watchlist Discord alert callback failed for %s: %s",
                                    entry["video_id"],
                                    cb_exc,
                                )
                        new_alerts.append(alert_item)
                except Exception as ch_exc:
                    # Per-channel fault isolation: never break polling of remaining channels
                    logger.warning(
                        "Watchlist error isolated on channel %s (%s): %s",
                        ch_title,
                        cid,
                        ch_exc,
                    )
                    continue

        return new_alerts

    async def list_channels_with_latest(self) -> list[dict[str, Any]]:
        """Return active Watchlist channels enriched with their latest known RSS video."""
        channels = await self.db.list_watchlist_channels(active_only=True)
        enriched: list[dict[str, Any]] = []
        for ch in channels:
            cid = str(ch["channel_id"])
            latest = await self.db.get_latest_watchlist_video_for_channel(cid)
            enriched.append({**ch, "latest_video": latest})
        return enriched


async def poll_watchlist_updates(
    manual: bool = False,
    *,
    settings: Optional[Settings] = None,
    db: Optional[Database] = None,
    llm: Optional[LLMClient] = None,
    rss_map_override: Optional[Mapping[str, str]] = None,
    use_llm: bool = True,
    post_alert_callback: Optional[Callable[[dict[str, Any]], Awaitable[bool]]] = None,
) -> list[dict[str, Any]]:
    """Module-level convenience entrypoint for 0-quota Watchlist RSS polling."""
    mgr = ChannelWatchlistManager(settings=settings, db=db, llm=llm)
    return await mgr.poll_watchlist_updates(
        manual=manual,
        rss_map_override=rss_map_override,
        use_llm=use_llm,
        post_alert_callback=post_alert_callback,
    )


def build_watchlist_alert_embed(
    alert: Mapping[str, Any],
    *,
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> discord.Embed:
    """Render a Vietnamese alert Embed for a newly published Watchlist competitor video."""
    an = alert.get("analysis_vi") or {}
    ch_title = str(alert.get("channel_title") or alert.get("channel_id") or "Watchlist").strip()
    hdl = str(alert.get("handle") or "").strip()
    ch_badge = f"{ch_title} ({hdl})" if hdl else ch_title

    title_en = str(alert.get("title") or "New Upload").strip()
    title_vi = str(an.get("title_vi") or "").strip()
    link = str(alert.get("link") or "").strip()
    pub_vn = _format_vn_timestamp(str(alert.get("published_at") or ""), tz_name=tz_name)
    sug_fmt = str(an.get("suggested_format") or "LONG_FORM").upper()
    fmt_badge = "📱 SHORTS" if sug_fmt == "SHORTS" else "🎬 LONG-FORM"

    desc_lines = [
        f"👁️ **Kênh theo dõi:** **{ch_badge}** • `{fmt_badge}`",
        f"🕒 **Thời điểm đăng:** `{pub_vn}` • `0 API Quota (RSS)`",
        f"🇺🇸 **Tiêu đề gốc:** [{title_en[:200]}]({link})" if link else f"🇺🇸 **Tiêu đề gốc:** {title_en[:200]}",
    ]
    if title_vi and title_vi.lower() != title_en.lower():
        desc_lines.append(f"🇻🇳 **Tạm dịch:** _{title_vi[:220]}_")

    embed = discord.Embed(
        title=f"🔔 Video Mới Từ Watchlist: {ch_title}"[:250],
        url=link if link.startswith("http") else None,
        description="\n".join(desc_lines)[:3800],
        color=discord.Color(STUDIO_COLOR_GOLD),
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name="🪝 Phân tích Hook & Lý do thu hút",
        value=(
            f"• **Hook:** {str(an.get('hook_analysis_vi') or '')[:460]}\n"
            f"• **Điểm ăn khách:** {str(an.get('why_it_works_vi') or '')[:460]}"
        )[:1020],
        inline=False,
    )
    embed.add_field(
        name="✨ Góc nhìn đối trọng 100% nguyên bản cho kênh mình",
        value=(
            f"🇺🇸 **`{str(an.get('counter_angle_en') or '')[:350]}`**\n"
            f"🇻🇳 _{str(an.get('counter_angle_vi') or '')[:450]}_\n"
            f"👉 Bấm nút **`✨ Tạo ý tưởng đối trọng`** bên dưới để đẩy thẳng 4 ý tưởng sang `#💡│y-tuong-moi`!"
        )[:1020],
        inline=False,
    )
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Watchlist RSS Monitor (0 Quota)")
    return embed


def build_watchlist_added_embed(
    result: Mapping[str, Any],
    *,
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> discord.Embed:
    """Render confirmation Embed when `/watchlist-add` pins a channel and seeds baseline RSS."""
    ch = result.get("channel") or {}
    ch_title = str(ch.get("channel_title") or ch.get("channel_id") or "").strip()
    hdl = str(ch.get("handle") or "").strip()
    cid = str(ch.get("channel_id") or "").strip()
    active_cnt = int(result.get("active_count") or 1)
    max_cnt = int(result.get("max_channels") or 5)
    seeded = int(result.get("seeded_count") or 0)
    already = bool(result.get("already_existed"))
    latest = result.get("latest_video") or {}

    heading = (
        f"👁️ Đã Cập Nhật Kênh Watchlist ({active_cnt}/{max_cnt})"
        if already
        else f"✅ Đã Ghim Kênh Vào Watchlist ({active_cnt}/{max_cnt})"
    )
    embed = discord.Embed(
        title=heading,
        description=(
            f"• **Tên kênh:** **{ch_title}** {f'(`{hdl}`)' if hdl else ''}\n"
            f"• **Channel ID:** `{cid}`\n"
            f"• **Nguồn theo dõi:** `Atom RSS Feed (0 YouTube API Quota)`\n"
            f"• **Đã đánh dấu mốc nền:** `{seeded}` video cũ _(không spam lại video cũ)_"
        ),
        color=discord.Color(STUDIO_COLOR_EMERALD),
        timestamp=datetime.now(timezone.utc),
    )
    if latest and latest.get("title"):
        l_title = str(latest.get("title") or "")[:180]
        l_link = str(latest.get("link") or "")
        l_pub = _format_vn_timestamp(str(latest.get("published_at") or ""), tz_name=tz_name)
        embed.add_field(
            name="🎬 Video gần nhất trên RSS hiện tại",
            value=(
                f"[{l_title}]({l_link})\n🕒 Đăng lúc: `{l_pub}`"
                if l_link.startswith("http")
                else f"**{l_title}**\n🕒 Đăng lúc: `{l_pub}`"
            ),
            inline=False,
        )
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Tự động quét RSS mỗi 2 giờ")
    return embed


def build_watchlist_list_embed(
    channels_with_latest: Sequence[Mapping[str, Any]],
    *,
    max_channels: int = 5,
    poll_hours: int = 2,
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> discord.Embed:
    """Render `/watchlist-list` Embed showing all pinned channels, last check time, and latest upload."""
    count = len(channels_with_latest)
    embed = discord.Embed(
        title=f"👁️ Danh Sách Kênh Watchlist Đang Ghim ({count}/{max_channels})",
        description=(
            f"• **Cơ chế:** Quét Atom RSS tự động mỗi **`{poll_hours}` giờ** (**`0` YouTube API Quota**).\n"
            "• Mỗi khi kênh đối thủ đăng video mới, bot tự phân tích bằng tiếng Việt tại `#🕵️│soi-doi-thu`."
        ),
        color=discord.Color(STUDIO_COLOR_BLUE),
        timestamp=datetime.now(timezone.utc),
    )
    if not channels_with_latest:
        embed.add_field(
            name="📭 Chưa ghim kênh nào",
            value=(
                "Dùng lệnh `/watchlist-add kenh:@handle` (hoặc dán link kênh / mã `UC...`) "
                f"để theo dõi tối đa **{max_channels} kênh** cùng ngách!"
            ),
            inline=False,
        )
    else:
        for idx, ch in enumerate(channels_with_latest, start=1):
            ch_title = str(ch.get("channel_title") or ch.get("channel_id") or "").strip()
            hdl = str(ch.get("handle") or "").strip()
            cid = str(ch.get("channel_id") or "").strip()
            checked_vn = _format_vn_timestamp(str(ch.get("last_checked_at") or ""), tz_name=tz_name)
            latest = ch.get("latest_video") or {}
            if latest and latest.get("title"):
                lt = str(latest.get("title") or "")[:130]
                ll = str(latest.get("link") or "")
                lp = _format_vn_timestamp(str(latest.get("published_at") or ""), tz_name=tz_name)
                latest_line = (
                    f"🎬 Mới nhất: [{lt}]({ll}) (`{lp}`)"
                    if ll.startswith("http")
                    else f"🎬 Mới nhất: **{lt}** (`{lp}`)"
                )
            else:
                latest_line = "🎬 Mới nhất: _Chưa có video trên RSS_"

            embed.add_field(
                name=f"#{idx} • {ch_title} {f'({hdl})' if hdl else ''}"[:250],
                value=(
                    f"🆔 `{cid}` • 🔄 Quét gần nhất: `{checked_vn}`\n"
                    f"{latest_line}"
                )[:1020],
                inline=False,
            )
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • /watchlist-add • /watchlist-remove • /watchlist-check")
    return embed

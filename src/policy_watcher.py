"""Official YouTube Monetization, YPP & AI-Policy Watcher (`#📜│chinh-sach-yt`).

Polls lightweight official YouTube RSS feeds + official Help Center policy pages:
  1. YouTube Official Blog RSS (`https://blog.youtube/rss/`)
  2. Creator Insider RSS (`https://www.youtube.com/feeds/videos.xml?channel_id=UCGg-UllPWaSzzdCbdDLZZow`)
  3. YouTube Creators RSS (`https://www.youtube.com/feeds/videos.xml?channel_id=UCkRfArvrzheW2E7b6SVT7vQ`)
  4. Official Monetization & Altered/Synthetic Content Help Pages (lightweight text hash check)

Filters for monetization / YPP / AI-disclosure / reused-content relevance, deduplicates in
`yt_policy_updates` (seeding only the 3 newest items on first run so older items never spam),
and summarizes each update in Vietnamese with concrete guidance for an English Christ-centered
AI/Faceless channel.
"""

from __future__ import annotations

import email.utils
import hashlib
import html
import json
import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional
from zoneinfo import ZoneInfo

import discord
import httpx

from src.config import Settings, get_settings
from src.db import Database, get_db, utc_now_iso
from src.integrations.llm_client import LLMClient
from src.slot_calculator import parse_iso_utc
from src.studio_utils import (
    STUDIO_COLOR_BLUE,
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_COLOR_RED,
    STUDIO_FOOTER_TEXT,
)

logger = logging.getLogger(__name__)

OFFICIAL_YOUTUBE_RSS_SOURCES: tuple[tuple[str, str], ...] = (
    ("YouTube Official Blog", "https://blog.youtube/rss/"),
    (
        "Creator Insider (Official YouTube Team)",
        "https://www.youtube.com/feeds/videos.xml?channel_id=UCGg-UllPWaSzzdCbdDLZZow",
    ),
    (
        "YouTube Creators (Official)",
        "https://www.youtube.com/feeds/videos.xml?channel_id=UCkRfArvrzheW2E7b6SVT7vQ",
    ),
)

OFFICIAL_POLICY_DOC_PAGES: tuple[tuple[str, str, str], ...] = (
    (
        "yt_channel_monetization_policies",
        "YouTube Help — Channel Monetization Policies",
        "https://support.google.com/youtube/answer/1311392?hl=en",
    ),
    (
        "yt_altered_synthetic_content",
        "YouTube Help — Disclosing Altered or Synthetic (AI) Content",
        "https://support.google.com/youtube/answer/14328491?hl=en",
    ),
)

POLICY_RELEVANCE_KEYWORDS: tuple[str, ...] = (
    "monetiz",
    "ypp",
    "partner program",
    "policy",
    "policies",
    "terms",
    "guideline",
    "ai ",
    "artificial intelligence",
    "synthetic",
    "altered",
    "repetit",
    "reused",
    "inauthentic",
    "shorts",
    "adsense",
    "revenue",
    "copyright",
    "demonetiz",
    "disclosure",
    "rpm",
    "cpm",
    "creator update",
    "eligibility",
)

_AI_WORD_BOUNDARY_RE = re.compile(r"\bai(?:[-/]\w+)?\b", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_WHITESPACE_RE = re.compile(r"\s+")

_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 14; Mobile) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
    ),
    "Accept": "application/atom+xml,application/rss+xml,application/xml,text/xml,text/html;q=0.8,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass
class PolicyFeedItem:
    """Normalized candidate entry from an official YouTube RSS feed or policy doc."""

    item_id: str
    source: str
    title: str
    url: str
    published_at: str  # UTC ISO-8601
    snippet: str = ""


def strip_html_clean(raw: str, max_len: int = 900) -> str:
    """Strip HTML tags, decode entities, and collapse whitespace cleanly."""
    if not raw:
        return ""
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def normalize_published_iso(raw_date: str) -> str:
    """Parse RFC-2822 (RSS) or ISO-8601 (Atom) date strings into UTC ISO-8601."""
    s = (raw_date or "").strip()
    if not s:
        return utc_now_iso()
    iso_dt = parse_iso_utc(s)
    if iso_dt is not None:
        return iso_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        rfc_dt = email.utils.parsedate_to_datetime(s)
        if rfc_dt.tzinfo is None:
            rfc_dt = rfc_dt.replace(tzinfo=timezone.utc)
        return rfc_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return utc_now_iso()


def format_policy_date_vn(published_iso: str, tz_name: str = "Asia/Ho_Chi_Minh") -> str:
    """Format an ISO-8601 timestamp into readable VN time (`DD/MM/YYYY HH:MM Giờ VN`)."""
    dt = parse_iso_utc(published_iso)
    if dt is None:
        return published_iso or "Mới cập nhật"
    try:
        vn_tz = ZoneInfo((tz_name or "Asia/Ho_Chi_Minh").strip())
    except Exception:
        vn_tz = ZoneInfo("Asia/Ho_Chi_Minh")
    vn_dt = dt.astimezone(vn_tz)
    return vn_dt.strftime("%d/%m/%Y %H:%M (Giờ VN)")


def is_relevant_policy_item(title: str, snippet: str = "") -> tuple[bool, list[str]]:
    """Check whether an RSS/blog entry matches monetization, YPP, Shorts, or AI policy keywords."""
    combined_raw = f"{title or ''} \n {snippet or ''}"
    lowered = combined_raw.lower()
    matched: list[str] = []
    for kw in POLICY_RELEVANCE_KEYWORDS:
        if kw in lowered:
            matched.append(kw.strip())
    if "ai" not in matched and _AI_WORD_BOUNDARY_RE.search(combined_raw):
        matched.append("ai")
    return (len(matched) > 0), matched


def _local_tag_name(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def parse_rss_or_atom_xml(xml_text: str, source_name: str) -> list[PolicyFeedItem]:
    """Parse both RSS 2.0 (`<item>`) and Atom (`<entry>`) XML feeds using stdlib ElementTree."""
    raw = (xml_text or "").strip()
    if not raw:
        return []
    # Strip leading BOM if present
    raw = raw.lstrip("\ufeff")
    root = ET.fromstring(raw)
    root_name = _local_tag_name(root.tag)
    items: list[PolicyFeedItem] = []

    if root_name == "feed":
        # Atom feed (e.g., YouTube channel videos.xml or Atom blog feed)
        for entry in root.iter():
            if _local_tag_name(entry.tag) != "entry":
                continue
            entry_id = ""
            video_id = ""
            title = ""
            link_url = ""
            published = ""
            updated = ""
            summary = ""

            for child in entry:
                cname = _local_tag_name(child.tag)
                ctext = (child.text or "").strip()
                if cname == "id" and ctext:
                    entry_id = ctext
                elif cname == "videoid" and ctext:
                    video_id = ctext
                elif cname == "title" and ctext:
                    title = strip_html_clean(ctext, max_len=260)
                elif cname == "link":
                    href = (child.attrib.get("href") or ctext).strip()
                    rel = (child.attrib.get("rel") or "alternate").strip().lower()
                    if href and (not link_url or rel == "alternate"):
                        link_url = href
                elif cname == "published" and ctext:
                    published = ctext
                elif cname == "updated" and ctext:
                    updated = ctext
                elif cname in ("summary", "content") and ctext and not summary:
                    summary = strip_html_clean(ctext, max_len=800)
                elif cname == "group":
                    # <media:group><media:description>...</media:description></media:group>
                    for mchild in child:
                        if _local_tag_name(mchild.tag) == "description" and (mchild.text or "").strip():
                            summary = strip_html_clean(mchild.text or "", max_len=800)
                            break

            if not link_url and video_id:
                link_url = f"https://www.youtube.com/watch?v={video_id}"
            canonical_id = (
                f"yt_video:{video_id}"
                if video_id
                else (entry_id or link_url or f"{source_name}:{title[:80]}")
            )
            if not title and not link_url:
                continue
            items.append(
                PolicyFeedItem(
                    item_id=canonical_id.strip(),
                    source=source_name,
                    title=title or "YouTube Official Update",
                    url=link_url.strip(),
                    published_at=normalize_published_iso(published or updated),
                    snippet=summary,
                )
            )
    else:
        # RSS 2.0 (<rss><channel><item>...</item></channel></rss>)
        for item_el in root.iter():
            if _local_tag_name(item_el.tag) != "item":
                continue
            guid = ""
            title = ""
            link_url = ""
            pub_date = ""
            desc = ""

            for child in item_el:
                cname = _local_tag_name(child.tag)
                ctext = (child.text or "").strip()
                if cname == "guid" and ctext:
                    guid = ctext
                elif cname == "title" and ctext:
                    title = strip_html_clean(ctext, max_len=260)
                elif cname == "link" and ctext:
                    link_url = ctext
                elif cname in ("pubdate", "date", "published") and ctext:
                    pub_date = ctext
                elif cname in ("description", "encoded") and ctext and not desc:
                    desc = strip_html_clean(ctext, max_len=800)

            canonical_id = link_url or guid or f"{source_name}:{title[:80]}"
            if not title and not link_url:
                continue
            items.append(
                PolicyFeedItem(
                    item_id=canonical_id.strip(),
                    source=source_name,
                    title=title or "YouTube Blog Announcement",
                    url=(link_url or guid).strip(),
                    published_at=normalize_published_iso(pub_date),
                    snippet=desc,
                )
            )

    return items


def extract_policy_page_fingerprint(html_text: str) -> tuple[str, int, str]:
    """Extract normalized policy article text from a YouTube Help HTML page and return `(sha256, char_len, excerpt)`."""
    if not html_text:
        return "", 0, ""
    lower_html = html_text.lower()
    # Ignore captcha / challenge pages gracefully
    if "unusual traffic" in lower_html or "g-recaptcha" in lower_html:
        return "", 0, ""

    # Focus on <article> or <main> content if available to avoid footer/sidebar noise
    article_match = re.search(
        r"<(article|main)[^>]*>(.*?)</\1>", html_text, flags=re.IGNORECASE | re.DOTALL
    )
    core_html = article_match.group(2) if article_match else html_text
    cleaned = _SCRIPT_STYLE_RE.sub(" ", core_html)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    # Remove volatile numeric counters / session fragments while preserving policy wording
    stable_text = re.sub(r"\b[0-9a-f]{16,}\b", "", cleaned, flags=re.IGNORECASE)
    stable_text = _WHITESPACE_RE.sub(" ", stable_text).strip()
    if len(stable_text) < 500:
        return "", len(stable_text), ""
    digest = hashlib.sha256(stable_text.lower().encode("utf-8")).hexdigest()
    return digest, len(stable_text), stable_text[:850]


IMPACT_VISUAL_META: dict[str, tuple[str, int]] = {
    "HIGH": ("🔴 Cảnh báo quan trọng", STUDIO_COLOR_RED),
    "MEDIUM": ("🟡 Cần lưu ý", STUDIO_COLOR_GOLD),
    "LOW": ("🟢 Tham khảo", STUDIO_COLOR_EMERALD),
}


def build_policy_update_embed(
    record: dict[str, Any],
    *,
    tz_name: str = "Asia/Ho_Chi_Minh",
    is_baseline_seed: bool = False,
) -> discord.Embed:
    """Render a color-coded Vietnamese YouTube Policy / Monetization update Embed for `#📜│chinh-sach-yt`."""
    impact = str(record.get("impact_level") or "MEDIUM").strip().upper()
    if impact not in IMPACT_VISUAL_META:
        impact = "MEDIUM"
    impact_badge, color_hex = IMPACT_VISUAL_META[impact]

    title_en = str(record.get("title") or "YouTube Policy Update").strip()
    title_vi = str(record.get("title_vi") or "").strip()
    url = str(record.get("url") or "").strip()
    source = str(record.get("source") or "YouTube Official").strip()
    pub_vn = format_policy_date_vn(str(record.get("published_at") or ""), tz_name=tz_name)
    summary_vi = str(record.get("summary_vi") or "Cập nhật chính thức từ YouTube dành cho nhà sáng tạo.").strip()
    action_vi = str(record.get("action_vi") or "• Duy trì kịch bản tiếng Anh nguyên bản, gắn cờ công bố AI minh bạch.").strip()

    heading_title = title_vi if title_vi else title_en
    seed_tag = " _(Mốc nền ban đầu)_" if is_baseline_seed else ""

    desc_lines = [
        f"**{impact_badge}** • 📡 Nguồn: **{source}**{seed_tag}",
        f"🕒 **Ngày công bố:** `{pub_vn}`",
    ]
    if title_vi and title_vi.lower() != title_en.lower():
        desc_lines.append(f"🌐 **Tiêu đề gốc:** _{title_en[:210]}_")

    embed = discord.Embed(
        title=f"📜 {heading_title}"[:250],
        url=url if url.startswith("http") else None,
        description="\n".join(desc_lines)[:3800],
        color=discord.Color(color_hex),
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name="🇻🇳 Tóm tắt nội dung cập nhật",
        value=summary_vi[:1020],
        inline=False,
    )
    embed.add_field(
        name="🎯 Tác động tới kênh AI / Faceless (Divine Wisdom Daily)",
        value=action_vi[:1020],
        inline=False,
    )
    if url.startswith("http"):
        embed.add_field(
            name="🔗 Nguồn chính thức",
            value=f"[Đọc bài gốc / Xem chi tiết trên YouTube]({url})",
            inline=False,
        )
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Theo dõi chính sách YPP & AI tự động")
    return embed


def build_policy_check_summary_embed(
    result: dict[str, Any],
    recent_records: Sequence[dict[str, Any]],
    *,
    policy_channel_mention: str = "`#📜│chinh-sach-yt`",
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> discord.Embed:
    """Build `/yt-policy-check` status reply showing newly posted items or latest 3 saved updates."""
    new_cnt = int(result.get("new_posted_count") or 0)
    seeded = bool(result.get("first_run_seeded"))
    checked_sources = int(result.get("sources_ok") or 0)
    total_sources = int(result.get("sources_total") or 5)

    if new_cnt > 0:
        heading = (
            f"📜 Đã Khởi Tạo {new_cnt} Bản Tin Chính Sách Nền Vào #chinh-sach-yt"
            if seeded
            else f"📜 Phát Hiện {new_cnt} Cập Nhật Chính Sách YouTube Mới!"
        )
        color = STUDIO_COLOR_GOLD
        intro = (
            f"• **Nguồn chính thức phản hồi:** `{checked_sources}/{total_sources}` nguồn RSS & Help Center\n"
            f"• **Đã đăng chi tiết tại:** {policy_channel_mention}"
        )
    else:
        heading = "📜 Chính Sách YouTube & YPP — Chưa Có Thay Đổi Mới Hôm Nay"
        color = STUDIO_COLOR_BLUE
        intro = (
            f"• **Đã quét:** `{checked_sources}/{total_sources}` nguồn chính thức (`YouTube Blog`, `Creator Insider`, `YouTube Creators`, `Help Center`)\n"
            f"• **Kênh theo dõi tự động:** {policy_channel_mention} _(quét định kỳ hằng ngày lúc `{result.get('schedule_hour_vn', 8):02d}:00` Giờ VN)_\n"
            "• Dưới đây là **3 bản tin chính sách / kiếm tiền gần nhất** đã lưu:"
        )

    embed = discord.Embed(
        title=heading,
        description=intro,
        color=discord.Color(color),
        timestamp=datetime.now(timezone.utc),
    )

    for idx, rec in enumerate(list(recent_records)[:3], start=1):
        imp = str(rec.get("impact_level") or "LOW").upper()
        badge = IMPACT_VISUAL_META.get(imp, IMPACT_VISUAL_META["LOW"])[0]
        pub_vn = format_policy_date_vn(str(rec.get("published_at") or ""), tz_name=tz_name)
        t_head = str(rec.get("title") or "YouTube Update")[:160]
        sum_vi = str(rec.get("summary_vi") or "").strip()
        act_vi = str(rec.get("action_vi") or "").strip()
        url = str(rec.get("url") or "").strip()
        link_line = f"\n🔗 [Xem nguồn chính thức]({url})" if url.startswith("http") else ""
        val = (
            f"`{badge}` • `{rec.get('source', 'YouTube')}` • `{pub_vn}`\n"
            f"{sum_vi[:380]}\n"
            f"**Khuyến nghị kênh AI:** {act_vi[:320]}"
            f"{link_line}"
        )[:1020]
        embed.add_field(
            name=f"#{idx} • {t_head}"[:256],
            value=val,
            inline=False,
        )

    if not recent_records:
        embed.add_field(
            name="📭 Trạng thái kho dữ liệu",
            value="Chưa có mục nào khớp từ khóa kiếm tiền/AI từ RSS hiện tại.",
            inline=False,
        )

    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Lệnh /yt-policy-check")
    return embed


class YouTubePolicyWatcher:
    """Polls official YouTube feeds & policy docs, summarizes in Vietnamese, and posts new updates."""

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

    async def _fetch_url_text(
        self, client: httpx.AsyncClient, url: str
    ) -> Optional[str]:
        try:
            resp = await client.get(url, headers=_BROWSER_HEADERS, follow_redirects=True)
            if resp.status_code == 200 and resp.text:
                return resp.text
            logger.debug("Policy watcher HTTP %s skipped for %s", resp.status_code, url)
            return None
        except Exception as exc:
            logger.debug("Policy watcher network skip for %s: %s", url, exc)
            return None

    async def fetch_candidate_items(
        self,
        *,
        include_policy_hash_check: bool = True,
    ) -> tuple[list[PolicyFeedItem], int, int]:
        """Poll all official RSS feeds + optional Help Center hash checks.

        Returns `(relevant_sorted_items, sources_ok, sources_total)`.
        """
        candidates: list[PolicyFeedItem] = []
        sources_total = len(OFFICIAL_YOUTUBE_RSS_SOURCES) + (
            len(OFFICIAL_POLICY_DOC_PAGES) if include_policy_hash_check else 0
        )
        sources_ok = 0

        timeout = httpx.Timeout(15.0, connect=8.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            for source_name, feed_url in OFFICIAL_YOUTUBE_RSS_SOURCES:
                xml_body = await self._fetch_url_text(client, feed_url)
                if not xml_body:
                    continue
                try:
                    parsed_entries = parse_rss_or_atom_xml(xml_body, source_name)
                    sources_ok += 1
                    for entry in parsed_entries:
                        relevant, _ = is_relevant_policy_item(entry.title, entry.snippet)
                        if relevant:
                            candidates.append(entry)
                except ET.ParseError as p_exc:
                    logger.debug("XML parse skip for %s: %s", feed_url, p_exc)

            if include_policy_hash_check:
                for page_key, page_label, page_url in OFFICIAL_POLICY_DOC_PAGES:
                    html_body = await self._fetch_url_text(client, page_url)
                    if not html_body:
                        continue
                    digest, text_len, excerpt = extract_policy_page_fingerprint(html_body)
                    if not digest:
                        continue
                    sources_ok += 1
                    hash_state_key = f"policy_hash:{page_key}"
                    len_state_key = f"policy_len:{page_key}"
                    prev_hash = await self.db.get_state_kv(hash_state_key, "")
                    prev_len_raw = await self.db.get_state_kv(len_state_key, "0")
                    try:
                        prev_len = int(prev_len_raw or "0")
                    except ValueError:
                        prev_len = 0

                    if not prev_hash:
                        # First baseline capture: save hash quietly without firing a false change alert
                        await self.db.set_state_kv(hash_state_key, digest)
                        await self.db.set_state_kv(len_state_key, str(text_len))
                        continue

                    if digest != prev_hash:
                        await self.db.set_state_kv(hash_state_key, digest)
                        await self.db.set_state_kv(len_state_key, str(text_len))
                        # Trigger alert only when substantial text changed (>= 100 chars delta)
                        if abs(text_len - prev_len) >= 100:
                            candidates.append(
                                PolicyFeedItem(
                                    item_id=f"policy_doc:{page_key}:{digest[:12]}",
                                    source=page_label,
                                    title=f"Official Help Page Updated: {page_label}",
                                    url=page_url,
                                    published_at=utc_now_iso(),
                                    snippet=excerpt,
                                )
                            )

        # Deduplicate within batch by item_id and sort newest first
        dedup_map: dict[str, PolicyFeedItem] = {}
        for item in candidates:
            if item.item_id not in dedup_map:
                dedup_map[item.item_id] = item

        sorted_items = sorted(
            dedup_map.values(),
            key=lambda x: x.published_at,
            reverse=True,
        )
        return sorted_items, sources_ok, sources_total

    async def summarize_policy_item_vi(self, item: PolicyFeedItem) -> dict[str, str]:
        """Generate Vietnamese headline, impact level, summary, and AI/Faceless action steps via Gemini."""
        prompt = (
            "You are a Senior YouTube Monetization & Policy Compliance Advisor for a Vietnamese creator "
            "who operates an English Christ-centered AI/Faceless YouTube channel ('Divine Wisdom Daily', "
            "producing original daily Shorts & 8-15 min Long-form devotionals with neural TTS, custom AI art, "
            "and altered/synthetic content disclosure enabled).\n\n"
            "Analyze this official YouTube announcement / creator update and summarize it in natural Vietnamese:\n"
            f"- Source: {item.source}\n"
            f"- Title: {item.title}\n"
            f"- Published: {item.published_at}\n"
            f"- Excerpt: {item.snippet or '(No additional excerpt)'}\n"
            f"- URL: {item.url}\n\n"
            "Return ONLY valid JSON with these exact keys:\n"
            "{\n"
            '  "title_vi": "Concise natural Vietnamese translation of the headline",\n'
            '  "impact_level": "HIGH or MEDIUM or LOW (HIGH = direct YPP monetization/AI disclosure/reused-content rule change; MEDIUM = Shorts/RPM/creator feature affecting growth or revenue; LOW = general reference)",\n'
            '  "summary_vi": "2-3 clear Vietnamese sentences explaining what YouTube announced or changed.",\n'
            '  "action_for_ai_channel_vi": [\n'
            '    "Concrete Vietnamese bullet 1 specifically advising how our English Christ-centered AI/Faceless channel should adapt or stay compliant",\n'
            '    "Concrete Vietnamese bullet 2 (e.g. AI disclosure flag, script originality, visual variety, Shorts/Long pacing)"\n'
            "  ]\n"
            "}"
        )

        try:
            data = await self._get_llm().generate_json(
                prompt,
                temperature=0.25,
                max_tokens=700,
            )
            title_vi = str(data.get("title_vi") or item.title).strip()
            impact = str(data.get("impact_level") or "MEDIUM").strip().upper()
            if impact not in ("HIGH", "MEDIUM", "LOW"):
                impact = "MEDIUM"
            summary_vi = str(data.get("summary_vi") or "").strip()
            raw_actions = data.get("action_for_ai_channel_vi")
            if isinstance(raw_actions, list):
                bullets = [
                    "• " + re.sub(r"^[\s•\-*]+", "", str(b)).strip()
                    for b in raw_actions
                    if str(b).strip()
                ][:3]
                action_vi = "\n".join(bullets)
            else:
                act_str = str(raw_actions or "").strip()
                action_vi = (
                    act_str
                    if act_str.startswith("•")
                    else (f"• {act_str}" if act_str else "")
                )

            if summary_vi and action_vi:
                return {
                    "title_vi": title_vi,
                    "impact_level": impact,
                    "summary_vi": summary_vi,
                    "action_vi": action_vi,
                }
        except Exception as exc:
            logger.warning("LLM policy summary fallback for '%s': %s", item.title, exc)

        # Deterministic safe fallback if LLM is unreachable
        low_text = f"{item.title} {item.snippet}".lower()
        is_high = any(
            k in low_text
            for k in (
                "synthetic",
                "altered",
                "inauthentic",
                "reused",
                "repetit",
                "partner program",
                "ypp",
                "demonetiz",
                "disclosure",
            )
        )
        fallback_impact = "HIGH" if is_high else "MEDIUM"
        snippet_preview = f" Nội dung chính: {item.snippet[:220]}" if item.snippet else ""
        return {
            "title_vi": item.title,
            "impact_level": fallback_impact,
            "summary_vi": (
                f"Thông báo chính thức từ {item.source}: \"{item.title}\".{snippet_preview}"
            ),
            "action_vi": (
                "• Giữ bật nhãn công bố nội dung AI/tổng hợp (Altered/Synthetic Content) khi đăng video dài và kiểm tra tính nguyên bản kịch bản tiếng Anh.\n"
                "• Đảm bảo hình ảnh minh họa Cơ Đốc đa dạng, không lặp lại mẫu cố định hàng loạt để tuân thủ chuẩn YPP."
            ),
        }

    async def check_and_publish(
        self,
        *,
        post_embed_callback: Optional[Callable[[discord.Embed], Awaitable[bool]]] = None,
        candidate_items_override: Optional[Sequence[PolicyFeedItem]] = None,
    ) -> dict[str, Any]:
        """Run full poll -> filter -> first-run seed guard -> Vietnamese summary -> Discord delivery."""
        existing_total = await self.db.count_policy_updates()
        is_first_run = existing_total == 0

        if candidate_items_override is not None:
            relevant_items = [
                it
                for it in candidate_items_override
                if is_relevant_policy_item(it.title, it.snippet)[0]
            ]
            relevant_items.sort(key=lambda x: x.published_at, reverse=True)
            sources_ok = len({it.source for it in candidate_items_override}) or 1
            sources_total = max(sources_ok, 3)
        else:
            relevant_items, sources_ok, sources_total = await self.fetch_candidate_items(
                include_policy_hash_check=True
            )

        existing_ids = await self.db.get_existing_policy_ids(
            [it.item_id for it in relevant_items]
        )
        unseen_items = [it for it in relevant_items if it.item_id not in existing_ids]

        if is_first_run and unseen_items:
            # First run: summarize & post ONLY top 3 newest relevant items; mark older items seen quietly
            to_summarize = unseen_items[:3]
            historical_silent = unseen_items[3:]
            for old_it in historical_silent:
                await self.db.upsert_policy_update(
                    item_id=old_it.item_id,
                    source=old_it.source,
                    title=old_it.title,
                    url=old_it.url,
                    published_at=old_it.published_at,
                    impact_level="LOW",
                    summary_vi="",
                    action_vi="",
                    notified=1,
                )
        else:
            # Subsequent daily checks: cap per-cycle LLM bursts to 4 newest unseen updates
            to_summarize = unseen_items[:4]
            historical_silent = []

        posted_records: list[dict[str, Any]] = []
        for item in reversed(to_summarize):  # Post oldest-to-newest among the new batch
            vi_data = await self.summarize_policy_item_vi(item)
            stored_title = (
                f"{vi_data['title_vi']} ({item.title})"
                if vi_data["title_vi"]
                and vi_data["title_vi"].lower() != item.title.lower()
                else item.title
            )
            record = {
                "item_id": item.item_id,
                "source": item.source,
                "title": item.title,
                "title_vi": vi_data["title_vi"],
                "display_title": stored_title,
                "url": item.url,
                "published_at": item.published_at,
                "impact_level": vi_data["impact_level"],
                "summary_vi": vi_data["summary_vi"],
                "action_vi": vi_data["action_vi"],
            }
            delivered = False
            if post_embed_callback is not None:
                embed = build_policy_update_embed(
                    record,
                    tz_name=self.settings.timezone,
                    is_baseline_seed=is_first_run,
                )
                try:
                    delivered = bool(await post_embed_callback(embed))
                except Exception as post_exc:
                    logger.warning("Failed posting policy embed to Discord: %s", post_exc)

            await self.db.upsert_policy_update(
                item_id=item.item_id,
                source=item.source,
                title=stored_title[:280],
                url=item.url,
                published_at=item.published_at,
                impact_level=vi_data["impact_level"],
                summary_vi=vi_data["summary_vi"],
                action_vi=vi_data["action_vi"],
                notified=1 if (delivered or post_embed_callback is None) else 0,
            )
            posted_records.append(record)

        posted_records.reverse()
        return {
            "first_run_seeded": is_first_run and len(posted_records) > 0,
            "new_posted_count": len(posted_records),
            "historical_marked_seen": len(historical_silent),
            "relevant_scanned_count": len(relevant_items),
            "sources_ok": sources_ok,
            "sources_total": sources_total,
            "schedule_hour_vn": self.settings.policy_check_hour_vn,
            "posted_records": posted_records,
        }

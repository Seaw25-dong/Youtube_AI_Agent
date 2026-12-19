"""Automated 5-Video Tag-Matched Competitor Radar (`#🕵️│soi-doi-thu` & `/competitor-scan`).

100% Zero-Link, Quota-Capped (~102 YouTube Data API units per scan):
  1. `build_channel_niche_tags()`: Extracts frequent English tags from our `youtube_videos`
     and merges with core Christ-centered anchors (`jesus`, `bible`, `prayer`, `christian`, ...).
  2. `scan_newest_competitors(limit=5)`:
     - Guarded by `COMPETITOR_MIN_REMAINING_QUOTA` (`2,000` units) so Autopilot uploads are never starved.
     - Runs 1 `search.list` (100u, `order="date"`, `publishedAfter=72h_ago`) + 1 batched `videos.list` (1u)
       + 1 batched `channels.list` (1u) = **102 units total**.
     - Filters out own `channel_id`, already-scanned `video_id`s in `competitor_scans`, non-English titles,
       and `<15s` / live placeholders; ranks tag-matched newest uploads.
  3. `analyze_competitor_batch()`: Analyzes all 5 videos in **1 single Gemini JSON call** in Vietnamese
     with an original 100% English Christ-centered counter-angle per video, and saves to `competitor_scans`.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import uuid
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

import discord
import httpx

from src.config import Settings, get_settings
from src.db import Database, get_db, utc_now_iso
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
    STUDIO_COLOR_RED,
    STUDIO_FOOTER_TEXT,
)

logger = logging.getLogger(__name__)

QUOTA_COST_SEARCH_LIST = 100

CORE_CHRISTIAN_NICHE_TAGS: tuple[str, ...] = (
    "jesus",
    "bible",
    "prayer",
    "christian",
    "god",
    "faith",
    "psalm",
    "scripture",
    "gospel",
    "christianmotivation",
    "jesuslovesyou",
    "bibleverse",
    "jesuschrist",
    "dailyprayer",
    "holyspirit",
)

ROTATING_TAG_SEARCH_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("Jesus", "prayer", "Bible"),
    ("God", "promise", "faith", "scripture"),
    ("Psalm", "peace", "Christian", "prayer"),
    ("Jesus", "gospel", "encouragement"),
    ("Bible", "verse", "daily", "prayer"),
)

_GENERIC_NOISE_TAGS: frozenset[str] = frozenset(
    {
        "shorts",
        "short",
        "youtubeshorts",
        "youtube",
        "video",
        "viral",
        "trending",
        "fyp",
        "foryou",
        "reels",
        "tiktok",
        "subscribe",
    }
)

# Reject non-English scripts (Vietnamese diacritics, Cyrillic, CJK, Arabic, Devanagari, Thai, Hangul)
_NON_ENGLISH_SCRIPT_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]",
    re.IGNORECASE,
)
_HASHTAG_RE = re.compile(r"#([A-Za-z][A-Za-z0-9_]{2,28})")


def _normalize_tag_token(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9 ]+", "", str(raw or "").strip().lower().lstrip("#"))
    return re.sub(r"\s+", " ", cleaned).strip()


def _compact_tag_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(raw or "").strip().lower())


def is_predominantly_english_title(title: str) -> bool:
    """Return True if `title` is predominantly clean English (no foreign scripts, >=85% ASCII letters)."""
    s = (title or "").strip()
    if len(s) < 4:
        return False
    if _NON_ENGLISH_SCRIPT_RE.search(s):
        return False
    alpha_chars = [ch for ch in s if ch.isalpha()]
    if len(alpha_chars) < 3:
        return False
    ascii_alpha = sum(1 for ch in alpha_chars if ch.isascii())
    return (ascii_alpha / float(len(alpha_chars))) >= 0.85


def build_channel_niche_tags(
    channel_videos: Sequence[dict[str, Any]],
    *,
    rotation_index: int = 0,
) -> tuple[list[str], str]:
    """Extract frequent English tags from our `youtube_videos` merged with core Christian anchors.

    Returns `(ordered_niche_tags, focused_search_query)`.
    """
    counter: Counter[str] = Counter()
    for v in channel_videos:
        raw_tags = v.get("tags") or []
        if isinstance(raw_tags, list):
            for t in raw_tags:
                norm = _normalize_tag_token(str(t))
                if (
                    norm
                    and len(norm) >= 3
                    and norm not in _GENERIC_NOISE_TAGS
                    and not _NON_ENGLISH_SCRIPT_RE.search(norm)
                ):
                    counter[norm] += 2
        for h_match in _HASHTAG_RE.findall(str(v.get("title") or "")):
            norm_h = _normalize_tag_token(h_match)
            if norm_h and norm_h not in _GENERIC_NOISE_TAGS:
                counter[norm_h] += 1

    ordered: list[str] = []
    seen_compact: set[str] = set()

    # Always keep core Christ-centered anchors in the primary pool
    for core_t in CORE_CHRISTIAN_NICHE_TAGS:
        ck = _compact_tag_key(core_t)
        if ck and ck not in seen_compact:
            seen_compact.add(ck)
            ordered.append(core_t)

    for tag_str, _cnt in counter.most_common(25):
        ck = _compact_tag_key(tag_str)
        if ck and ck not in seen_compact:
            seen_compact.add(ck)
            ordered.append(tag_str)

    cluster = ROTATING_TAG_SEARCH_CLUSTERS[
        int(rotation_index) % len(ROTATING_TAG_SEARCH_CLUSTERS)
    ]
    # Enrich query with top learned tag if distinct
    query_terms = list(cluster)
    for learned, _ in counter.most_common(5):
        if (
            learned
            and " " not in learned
            and _compact_tag_key(learned) not in {_compact_tag_key(x) for x in query_terms}
            and len(query_terms) < 4
        ):
            query_terms.append(learned)
            break

    return ordered, " ".join(query_terms[:4])


def compute_matched_niche_tags(
    *,
    video_tags: Sequence[str],
    title: str,
    description: str,
    niche_tag_pool: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Return `(matched_studio_tags, matched_combined_tags)` against `niche_tag_pool`."""
    pool_by_compact: dict[str, str] = {}
    for nt in niche_tag_pool:
        ck = _compact_tag_key(nt)
        if ck and ck not in pool_by_compact:
            pool_by_compact[ck] = nt

    matched_studio: list[str] = []
    for raw_vt in video_tags:
        norm_vt = _normalize_tag_token(raw_vt)
        ck_vt = _compact_tag_key(raw_vt)
        if not ck_vt or norm_vt in _GENERIC_NOISE_TAGS:
            continue
        if ck_vt in pool_by_compact:
            canonical = pool_by_compact[ck_vt]
            if canonical not in matched_studio:
                matched_studio.append(canonical)
            continue
        # Check word-level match inside multi-word studio tag (e.g. "jesus prayer for sleep" matches "jesus", "prayer")
        for word in norm_vt.split():
            ck_w = _compact_tag_key(word)
            if ck_w in pool_by_compact:
                canonical = pool_by_compact[ck_w]
                if canonical not in matched_studio:
                    matched_studio.append(canonical)

    matched_combined = list(matched_studio)
    # Also inspect title/description hashtags & core anchor words
    text_blob = f"{title or ''} {description[:350] if description else ''}"
    for h_tok in _HASHTAG_RE.findall(text_blob):
        ck_h = _compact_tag_key(h_tok)
        if ck_h in pool_by_compact and pool_by_compact[ck_h] not in matched_combined:
            matched_combined.append(pool_by_compact[ck_h])

    low_title = (title or "").lower()
    for core_anchor in CORE_CHRISTIAN_NICHE_TAGS[:10]:
        if re.search(rf"\b{re.escape(core_anchor)}\b", low_title):
            if core_anchor not in matched_combined:
                matched_combined.append(core_anchor)

    return matched_studio, matched_combined


def filter_and_rank_competitor_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    own_youtube_channel_id: str,
    already_scanned_video_ids: set[str],
    niche_tag_pool: Sequence[str],
    limit: int = 5,
    now_dt: Optional[datetime] = None,
) -> list[dict[str, Any]]:
    """Pure deterministic filter & ranker for tag-matched newest competitor videos.

    Rules:
      - Exclude our own YouTube `channel_id`.
      - Exclude any `video_id` already present in `competitor_scans`.
      - Exclude non-English titles and live-stream placeholders / `<15s` clips.
      - Prioritize videos with `len(matched_studio_tags) >= 2` (Tier 1), falling back to
        `len(matched_combined_tags) >= 2` or (`>= 1` + Christian title anchor) (Tier 2).
      - Sort newest published first (breaking ties by `views_per_hour` & tag overlap).
    """
    ref_now = (now_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
    own_cid_clean = (own_youtube_channel_id or "").strip()

    tier1: list[tuple[float, float, int, dict[str, Any]]] = []
    tier2: list[tuple[float, float, int, dict[str, Any]]] = []

    seen_batch_ids: set[str] = set()
    for cand in candidates:
        vid_id = str(cand.get("video_id") or "").strip()
        if not vid_id or vid_id in seen_batch_ids or vid_id in already_scanned_video_ids:
            continue

        ch_id = str(cand.get("channel_id") or "").strip()
        if own_cid_clean and ch_id == own_cid_clean:
            continue

        live_flag = str(cand.get("live_broadcast_content") or "none").strip().lower()
        if live_flag in ("live", "upcoming"):
            continue

        dur_sec = int(cand.get("duration_sec") or 0)
        if dur_sec < 15:
            continue

        title = str(cand.get("title") or "").strip()
        if not is_predominantly_english_title(title):
            continue

        desc = str(cand.get("description") or "")
        raw_tags = [str(t).strip() for t in (cand.get("tags") or []) if str(t).strip()]
        matched_studio, matched_all = compute_matched_niche_tags(
            video_tags=raw_tags,
            title=title,
            description=desc,
            niche_tag_pool=niche_tag_pool,
        )
        if not matched_all:
            continue

        pub_iso = str(cand.get("published_at") or "").strip()
        pub_dt = parse_iso_utc(pub_iso)
        if pub_dt is None:
            continue

        age_hours = max(0.25, (ref_now - pub_dt).total_seconds() / 3600.0)
        views = max(0, int(cand.get("views") or 0))
        vph = round(float(views) / max(0.5, age_hours), 2)
        pub_ts = pub_dt.timestamp()

        enriched = {
            "video_id": vid_id,
            "channel_id": ch_id,
            "channel_title": str(cand.get("channel_title") or "YouTube Creator"),
            "channel_subs": max(0, int(cand.get("channel_subs") or 0)),
            "title": title,
            "description": desc[:450],
            "published_at": pub_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "age_hours": round(age_hours, 1),
            "duration_sec": dur_sec,
            "views": views,
            "views_per_hour": vph,
            "matched_tags": (matched_studio if len(matched_studio) >= 2 else matched_all)[:8],
            "all_tags": raw_tags[:20],
        }
        seen_batch_ids.add(vid_id)

        if len(matched_studio) >= 2:
            tier1.append((pub_ts, vph, len(matched_studio), enriched))
        elif len(matched_all) >= 2 or (len(matched_studio) >= 1 and len(matched_all) >= 1):
            tier2.append((pub_ts, vph, len(matched_all), enriched))

    tier1.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    tier2.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)

    selected = [item[3] for item in tier1[:limit]]
    if len(selected) < limit:
        needed = limit - len(selected)
        selected.extend(item[3] for item in tier2[:needed])

    return selected[:limit]


def _format_duration_mmss(seconds: int) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    if mins >= 60:
        hrs, rem_m = divmod(mins, 60)
        return f"{hrs}:{rem_m:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _format_upload_age_vi(published_iso: str, now_dt: Optional[datetime] = None) -> str:
    pub_dt = parse_iso_utc(published_iso)
    if pub_dt is None:
        return "Mới đăng"
    ref_now = (now_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
    diff_sec = max(60.0, (ref_now - pub_dt).total_seconds())
    hours = diff_sec / 3600.0
    if hours < 1.0:
        return f"Đăng {int(round(diff_sec / 60.0))} phút trước"
    if hours < 48.0:
        return f"Đăng {hours:.1f} giờ trước"
    return f"Đăng {hours / 24.0:.1f} ngày trước"


def build_competitor_report_embeds(
    rows: Sequence[dict[str, Any]],
    *,
    quota_spent: int = 0,
    remaining_quota: Optional[int] = None,
    search_query: str = "",
    is_cached_view: bool = False,
    scanned_at_iso: str = "",
    tz_name: str = "Asia/Ho_Chi_Minh",
) -> list[discord.Embed]:
    """Render clean Vietnamese Competitor Tag-Radar Embed(s) for `#🕵️│soi-doi-thu`."""
    if not rows:
        empty = discord.Embed(
            title="🕵️ Radar Soi Đối Thủ Cùng Tag — Chưa Có Dữ Liệu",
            description=(
                "Chưa có bản quét đối thủ nào được lưu trong SQLite (hoặc chưa phát hiện video mới chưa từng quét).\n"
                "👉 Bấm nút **`🕵️ Quét 5 vid mới cùng tag`** hoặc gõ `/competitor-scan` để chạy ngay!"
            ),
            color=discord.Color(STUDIO_COLOR_BLUE),
            timestamp=datetime.now(timezone.utc),
        )
        empty.set_footer(text=f"{STUDIO_FOOTER_TEXT} • ~102 units/lần quét")
        return [empty]

    try:
        vn_tz = ZoneInfo((tz_name or "Asia/Ho_Chi_Minh").strip())
    except Exception:
        vn_tz = ZoneInfo("Asia/Ho_Chi_Minh")

    ts_raw = scanned_at_iso or str(rows[0].get("created_at") or "")
    ts_dt = parse_iso_utc(ts_raw)
    ts_vn = (
        ts_dt.astimezone(vn_tz).strftime("%H:%M — %d/%m/%Y (Giờ VN)")
        if ts_dt is not None
        else "Mới cập nhật"
    )

    if is_cached_view:
        footer_q = "0 units — Đang xem 5 video đối thủ vừa soi gần nhất"
    else:
        rem_txt = f" • Còn lại {remaining_quota:,}u" if remaining_quota is not None else ""
        footer_q = f"Tiêu tốn ~{quota_spent} units YouTube API{rem_txt}"

    q_line = f" • **Cụm tag dò:** `{search_query}`" if search_query else ""
    header_desc = (
        f"• **Thời điểm soi:** `{ts_vn}`{q_line}\n"
        f"• **Số lượng:** `{len(rows)}` video tiếng Anh mới đăng cùng bộ tag ngách Chúa Jesus (đã khử trùng lặp 100%).\n"
        "• 👉 _Bấm **`✨ Ý tưởng #1..#5`** bên dưới để AI sinh ngay 4 ý tưởng gốc vượt trội vào `#💡│y-tuong-moi`!_"
    )

    embeds: list[discord.Embed] = []
    cur_embed = discord.Embed(
        title="🕵️ RADAR ĐỐI THỦ MỚI ĐĂNG CÙNG TAG NGÁCH CHÚA JESUS",
        description=header_desc,
        color=discord.Color(STUDIO_COLOR_GOLD),
        timestamp=datetime.now(timezone.utc),
    )
    cur_chars = len(cur_embed.title or "") + len(cur_embed.description or "") + 90

    for idx, r in enumerate(list(rows)[:5], start=1):
        vid_id = str(r.get("video_id") or "")
        url = f"https://youtu.be/{vid_id}"
        dur = int(r.get("duration_sec") or 0)
        title_en = str(r.get("title") or vid_id).strip()
        is_short = (0 < dur <= 180) or ("#shorts" in title_en.lower())
        fmt_badge = f"{'📱 SHORTS' if is_short else '🎬 LONG'} ({_format_duration_mmss(dur)})"
        age_lbl = _format_upload_age_vi(str(r.get("published_at") or ""))

        ch_title = str(r.get("channel_title") or "Creator")
        ch_subs = int(r.get("channel_subs") or 0)
        views = int(r.get("views") or 0)
        vph = float(r.get("views_per_hour") or 0.0)

        m_tags = [str(t) for t in (r.get("matched_tags") or []) if str(t)][:6]
        tags_inline = " ".join(f"`{t}`" for t in m_tags) if m_tags else "`christian`"

        an = r.get("analysis_vi") if isinstance(r.get("analysis_vi"), dict) else {}
        title_vi = str(an.get("title_vi") or "").strip()
        hook_vi = str(an.get("hook_and_title_vi") or "").strip()
        gap_vi = str(an.get("gap_to_beat_vi") or "").strip()
        counter_en = str(an.get("counter_angle_en") or "").strip()
        counter_vi = str(an.get("counter_angle_vi") or "").strip()

        vi_sub = f"\n🇻🇳 _{title_vi[:120]}_" if title_vi else ""
        counter_line = (
            f"**{counter_en[:140]}**" + (f" _({counter_vi[:110]})_" if counter_vi else "")
            if counter_en
            else "_Bấm nút Ý tưởng bên dưới để khai thác_"
        )

        field_name = f"#{idx} • {fmt_badge} • {age_lbl}"[:256]
        field_val = (
            f"🔗 **[{title_en[:115]}]({url})**{vi_sub}\n"
            f"📺 **{ch_title[:45]}** (`{ch_subs:,} sub`) • 👁️ **`{views:,} views`** (`{vph:,.1f}/giờ`)\n"
            f"🏷️ **Tag trùng:** {tags_inline}\n"
            f"🎯 **Điểm ăn tiền:** {hook_vi[:190]}\n"
            f"⚡ **Cơ hội vượt trội:** {gap_vi[:180]}\n"
            f"💡 **Góc mới cho kênh mình:** {counter_line}"
        )[:1020]

        if (cur_chars + len(field_name) + len(field_val)) > 5400 and len(embeds) < 1:
            cur_embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Phần 1/2 • {footer_q}")
            embeds.append(cur_embed)
            cur_embed = discord.Embed(
                title="🕵️ RADAR ĐỐI THỦ CÙNG TAG (Tiếp theo)",
                color=discord.Color(STUDIO_COLOR_GOLD),
                timestamp=datetime.now(timezone.utc),
            )
            cur_chars = len(cur_embed.title or "") + 90

        cur_embed.add_field(name=field_name, value=field_val, inline=False)
        cur_chars += len(field_name) + len(field_val)

    cur_embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • {footer_q}")
    embeds.append(cur_embed)
    return embeds


class CompetitorSpy:
    """Automated 5-video tag-matched competitor discovery & batched Vietnamese AI breakdown."""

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
        self._rotation_idx = 0

    def _get_llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient(settings=self.settings)
        return self._llm

    async def _try_fetch_public_caption_snippet(
        self, client: httpx.AsyncClient, video_id: str
    ) -> str:
        """Best-effort 4s public YouTube timedtext XML snippet fetch (never blocks or raises)."""
        url = f"https://www.youtube.com/api/timedtext?lang=en&v={video_id}"
        try:
            resp = await client.get(url, follow_redirects=True)
            if resp.status_code != 200 or not resp.text.strip():
                return ""
            root = ET.fromstring(resp.text.strip())
            words: list[str] = []
            for el in root.iter("text"):
                if el.text:
                    words.append(html.unescape(el.text).replace("\n", " ").strip())
                if sum(len(w) for w in words) >= 320:
                    break
            return " ".join(words)[:340].strip()
        except Exception:
            return ""

    async def analyze_competitor_batch(
        self,
        videos: Sequence[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Analyze all `<= 5` competitor videos in ONE single Gemini JSON call."""
        if not videos:
            return {}

        timeout = httpx.Timeout(4.0, connect=2.5)
        caption_map: dict[str, str] = {}
        async with httpx.AsyncClient(timeout=timeout) as http_client:
            snippets = await asyncio.gather(
                *(
                    self._try_fetch_public_caption_snippet(
                        http_client, str(v["video_id"])
                    )
                    for v in videos
                ),
                return_exceptions=True,
            )
            for v, snip in zip(videos, snippets):
                if isinstance(snip, str) and snip:
                    caption_map[str(v["video_id"])] = snip

        digest_list: list[dict[str, Any]] = []
        for v in videos:
            vid_id = str(v["video_id"])
            cap = caption_map.get(vid_id)
            context_excerpt = (
                f"Transcript opening: {cap}"
                if cap
                else f"Description excerpt: {str(v.get('description') or '')[:400]}"
            )
            digest_list.append(
                {
                    "video_id": vid_id,
                    "title": v["title"],
                    "channel_title": v["channel_title"],
                    "channel_subs": v["channel_subs"],
                    "duration_sec": v["duration_sec"],
                    "views": v["views"],
                    "views_per_hour": v["views_per_hour"],
                    "matched_tags": v["matched_tags"],
                    "sample_tags": list(v.get("all_tags") or [])[:12],
                    "context": context_excerpt,
                }
            )

        prompt = (
            "You are a Senior Christian YouTube Growth Strategist analyzing newly uploaded competitor videos "
            "for our English Christ-centered channel ('Divine Wisdom Daily' — original Shorts & 8-15 min Long-form "
            "devotionals about Jesus Christ, God's promises, Psalms, and daily prayer).\n\n"
            f"Analyze ALL {len(digest_list)} competitor videos below in ONE batch:\n"
            f"{json.dumps(digest_list, ensure_ascii=False, indent=2)}\n\n"
            "Return ONLY valid JSON with key `analyses` (list of objects, 1 per `video_id`):\n"
            "{\n"
            '  "analyses": [\n'
            "    {\n"
            '      "video_id": "exact video_id",\n'
            '      "title_vi": "Natural Vietnamese translation of competitor title",\n'
            '      "hook_and_title_vi": "1-2 concise Vietnamese sentences explaining why this title/hook attracts clicks",\n'
            '      "winning_tags": ["tag1", "tag2", "tag3", "tag4"],\n'
            '      "gap_to_beat_vi": "1 specific angle/depth/visual upgrade our channel can execute better in Vietnamese",\n'
            '      "counter_angle_en": "1 100% ORIGINAL pure-English Christ-centered video title/hook inspired by this viewer demand (NEVER copycat)",\n'
            '      "counter_angle_vi": "Short Vietnamese translation/explanation of counter_angle_en"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        by_id: dict[str, dict[str, Any]] = {}
        try:
            raw = await self._get_llm().generate_json(
                prompt,
                temperature=0.35,
                max_tokens=2400,
            )
            items = raw.get("analyses")
            if isinstance(items, list):
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    vid_key = str(it.get("video_id") or "").strip()
                    if not vid_key:
                        continue
                    w_tags = [
                        str(t).strip()
                        for t in (it.get("winning_tags") or [])
                        if str(t).strip()
                    ][:6]
                    by_id[vid_key] = {
                        "title_vi": str(it.get("title_vi") or "").strip(),
                        "hook_and_title_vi": str(it.get("hook_and_title_vi") or "").strip(),
                        "winning_tags": w_tags,
                        "gap_to_beat_vi": str(it.get("gap_to_beat_vi") or "").strip(),
                        "counter_angle_en": str(it.get("counter_angle_en") or "").strip(),
                        "counter_angle_vi": str(it.get("counter_angle_vi") or "").strip(),
                    }
        except Exception as exc:
            logger.warning("CompetitorSpy batched LLM fallback: %s", exc)

        # Ensure every video has complete analysis fields even if LLM omitted one
        for v in videos:
            vid_id = str(v["video_id"])
            if vid_id not in by_id or not by_id[vid_id].get("counter_angle_en"):
                m_tags = list(v.get("matched_tags") or ["jesus", "prayer", "faith"])
                primary_tag = m_tags[0].capitalize()
                by_id[vid_id] = {
                    "title_vi": by_id.get(vid_id, {}).get("title_vi") or v["title"],
                    "hook_and_title_vi": (
                        by_id.get(vid_id, {}).get("hook_and_title_vi")
                        or "Đánh trúng cảm xúc tìm kiếm sự an ủi tâm linh tức thì ngay trong 3 giây đầu."
                    ),
                    "winning_tags": m_tags[:6],
                    "gap_to_beat_vi": (
                        by_id.get(vid_id, {}).get("gap_to_beat_vi")
                        or "Đào sâu câu chuyện Kinh Thánh cụ thể với hình ảnh Chúa Giê-su sắc nét 1080p và lời cầu nguyện dẫn dắt."
                    ),
                    "counter_angle_en": (
                        f"When Your Heart Feels Heavy Tonight, Hear This Promise of {primary_tag} From Scripture"
                    ),
                    "counter_angle_vi": "Lời hứa Kinh Thánh sâu sắc xoa dịu tâm hồn nặng trĩu.",
                }
        return by_id

    async def scan_newest_competitors(
        self,
        *,
        limit: Optional[int] = None,
    ) -> dict[str, Any]:
        """Discover, filter, analyze, and store `limit` (default 5) newest tag-matched competitor videos."""
        target_limit = int(limit or self.settings.competitor_scan_limit or 5)
        quota = await self.db.get_daily_quota()
        remaining = int(quota["remaining_guard"])
        min_req = int(self.settings.competitor_min_remaining_quota)

        if remaining < min_req:
            return {
                "status": "QUOTA_PROTECTED",
                "quota_spent": 0,
                "remaining_quota": remaining,
                "message_vi": (
                    f"🛡️ **Bảo vệ hạn mức Quota tự động:** Hôm nay còn **`{remaining:,}` units** "
                    f"(ngưỡng an toàn để soi đối thủ là `>= {min_req:,}` units nhằm ưu tiên 100% cho đăng video YouTube & Autopilot).\n"
                    "👉 Bạn vẫn có thể bấm **`📋 Xem 5 vid vừa soi`** để khai thác dữ liệu đã lưu mà không tốn quota!"
                ),
                "rows": [],
                "search_query": "",
            }

        channels = await self.db.list_channels(active_only=True)
        if not channels:
            raise RuntimeError(
                "Chưa có kênh YouTube nào được liên kết. Hãy chạy `/channel-add` trước."
            )

        own_ch = channels[0]
        own_db_cid = int(own_ch["id"])
        own_yt_cid = str(own_ch["youtube_channel_id"])

        own_videos = await self.db.list_all_channel_videos_for_ypp(own_db_cid)
        niche_tags, search_query = build_channel_niche_tags(
            own_videos, rotation_index=self._rotation_idx
        )
        self._rotation_idx += 1

        already_scanned = await self.db.list_scanned_competitor_video_ids(limit=800)

        yt = YouTubeClient(
            channel_id=own_db_cid, settings=self.settings, db=self.db
        )
        creds, _ = await yt._resolve_credentials()

        now_dt = datetime.now(timezone.utc)
        lookback_h = max(12, int(self.settings.competitor_lookback_hours))
        published_after_iso = (now_dt - timedelta(hours=lookback_h)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

        # 1. Exactly ONE search.list call (100 units)
        def _do_search() -> dict[str, Any]:
            service = yt._build_service(creds)
            return (
                service.search()
                .list(
                    part="snippet",
                    type="video",
                    order="date",
                    publishedAfter=published_after_iso,
                    relevanceLanguage="en",
                    maxResults=35,
                    q=search_query,
                )
                .execute()
            )

        search_resp = await asyncio.to_thread(_do_search)
        await self.db.record_quota_usage(youtube_units=QUOTA_COST_SEARCH_LIST)
        quota_spent = QUOTA_COST_SEARCH_LIST

        raw_search_map: dict[str, dict[str, Any]] = {}
        for item in search_resp.get("items") or []:
            vid_id = str((item.get("id") or {}).get("videoId") or "").strip()
            snip = item.get("snippet") or {}
            ch_id = str(snip.get("channelId") or "").strip()
            if not vid_id or vid_id in already_scanned or ch_id == own_yt_cid:
                continue
            if vid_id not in raw_search_map:
                raw_search_map[vid_id] = {
                    "video_id": vid_id,
                    "channel_id": ch_id,
                    "channel_title": str(snip.get("channelTitle") or ""),
                    "title": str(snip.get("title") or ""),
                    "description": str(snip.get("description") or ""),
                    "published_at": str(snip.get("publishedAt") or ""),
                    "live_broadcast_content": str(snip.get("liveBroadcastContent") or "none"),
                }

        if not raw_search_map:
            after_q = await self.db.get_daily_quota()
            return {
                "status": "NO_NEW_MATCHES",
                "quota_spent": quota_spent,
                "remaining_quota": int(after_q["remaining_guard"]),
                "message_vi": "Chưa có video đối thủ mới nào chưa từng quét trong cửa sổ 72 giờ qua.",
                "rows": [],
                "search_query": search_query,
            }

        # 2. Exactly ONE batched videos.list call (1 unit)
        cand_vids = list(raw_search_map.keys())[:50]

        def _do_videos_batch() -> dict[str, Any]:
            service = yt._build_service(creds)
            return (
                service.videos()
                .list(
                    part="snippet,statistics,contentDetails",
                    id=",".join(cand_vids),
                )
                .execute()
            )

        videos_resp = await asyncio.to_thread(_do_videos_batch)
        await self.db.record_quota_usage(youtube_units=QUOTA_COST_LIST)
        quota_spent += QUOTA_COST_LIST

        video_rich_map: dict[str, dict[str, Any]] = {}
        channel_ids_needed: list[str] = []
        for v_it in videos_resp.get("items") or []:
            v_id = str(v_it.get("id") or "")
            if not v_id:
                continue
            video_rich_map[v_id] = v_it
            c_id = str(
                (v_it.get("snippet") or {}).get("channelId")
                or raw_search_map.get(v_id, {}).get("channel_id")
                or ""
            )
            if c_id and c_id not in channel_ids_needed:
                channel_ids_needed.append(c_id)

        # 3. Exactly ONE batched channels.list call (1 unit)
        channel_subs_map: dict[str, int] = {}
        if channel_ids_needed:
            def _do_channels_batch() -> dict[str, Any]:
                service = yt._build_service(creds)
                return (
                    service.channels()
                    .list(
                        part="statistics",
                        id=",".join(channel_ids_needed[:50]),
                    )
                    .execute()
                )

            ch_resp = await asyncio.to_thread(_do_channels_batch)
            await self.db.record_quota_usage(youtube_units=QUOTA_COST_LIST)
            quota_spent += QUOTA_COST_LIST
            for c_it in ch_resp.get("items") or []:
                c_id = str(c_it.get("id") or "")
                c_subs = int((c_it.get("statistics") or {}).get("subscriberCount") or 0)
                if c_id:
                    channel_subs_map[c_id] = c_subs

        assembled_candidates: list[dict[str, Any]] = []
        for vid_id in cand_vids:
            base = raw_search_map[vid_id]
            rich = video_rich_map.get(vid_id)
            if not rich:
                continue
            snip = rich.get("snippet") or {}
            stats = rich.get("statistics") or {}
            content = rich.get("contentDetails") or {}
            ch_id = str(snip.get("channelId") or base["channel_id"] or "")

            assembled_candidates.append(
                {
                    "video_id": vid_id,
                    "channel_id": ch_id,
                    "channel_title": str(snip.get("channelTitle") or base["channel_title"]),
                    "channel_subs": channel_subs_map.get(ch_id, 0),
                    "title": str(snip.get("title") or base["title"]),
                    "description": str(snip.get("description") or base["description"]),
                    "published_at": str(snip.get("publishedAt") or base["published_at"]),
                    "live_broadcast_content": str(
                        snip.get("liveBroadcastContent") or base["live_broadcast_content"]
                    ),
                    "duration_sec": parse_iso8601_duration(content.get("duration")),
                    "views": int(stats.get("viewCount") or 0),
                    "tags": snip.get("tags") if isinstance(snip.get("tags"), list) else [],
                }
            )

        selected_top = filter_and_rank_competitor_candidates(
            assembled_candidates,
            own_youtube_channel_id=own_yt_cid,
            already_scanned_video_ids=already_scanned,
            niche_tag_pool=niche_tags,
            limit=target_limit,
            now_dt=now_dt,
        )

        after_q = await self.db.get_daily_quota()
        rem_after = int(after_q["remaining_guard"])

        if not selected_top:
            return {
                "status": "NO_NEW_MATCHES",
                "quota_spent": quota_spent,
                "remaining_quota": rem_after,
                "message_vi": (
                    f"Đã quét cụm tag `{search_query}` nhưng không có video tiếng Anh mới nào chưa soi trùng khớp bộ tag kênh."
                ),
                "rows": [],
                "search_query": search_query,
            }

        analyses_map = await self.analyze_competitor_batch(selected_top)
        for item in selected_top:
            item["analysis_vi"] = analyses_map.get(str(item["video_id"]), {})

        scan_id = f"comp_{uuid.uuid4().hex[:8]}"
        now_iso = utc_now_iso()
        saved_rows = await self.db.save_competitor_scan_batch(
            scan_id=scan_id,
            items=selected_top,
            scan_meta={
                "quota_spent": quota_spent,
                "remaining_quota": rem_after,
                "search_query": search_query,
                "scanned_at": now_iso,
            },
        )
        return {
            "status": "OK",
            "scan_id": scan_id,
            "quota_spent": quota_spent,
            "remaining_quota": rem_after,
            "scanned_at": now_iso,
            "search_query": search_query,
            "rows": saved_rows,
        }

    async def get_cached_scan(self) -> dict[str, Any]:
        """Return the most recent saved 5-video competitor scan from SQLite (`0` API units)."""
        rows, meta = await self.db.get_latest_competitor_scan()
        return {
            "has_cache": len(rows) > 0,
            "rows": rows,
            "search_query": str(meta.get("search_query") or ""),
            "scanned_at": str(meta.get("scanned_at") or ""),
            "quota_spent": 0,
        }

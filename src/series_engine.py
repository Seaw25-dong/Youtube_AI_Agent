"""Multi-Episode Content Series Engine (`src/series_engine.py`, `#💡│y-tuong-moi`).

Creates and orchestrates structured multi-episode Christ-centered series
(e.g., *7 Days of Psalms for Peace — Day 1/7 to Day 7/7*) for `LONG_FORM` or `SHORTS`:
  - Persists series arc & per-episode Scripture anchors in SQLite (`content_series`, `series_episodes`).
  - Injects Episode `N-1` continuity recap & closing Episode `N+1` cliffhanger bridge into Stage 1 scripting.
  - Standardizes YouTube episode numbering (`Day 2/7: ...` / `Part 2/5: ...`) and auto-appends
    `Watch Previous Episode: https://youtu.be/{prev_id}` to pure-English YouTube descriptions.
  - Seamlessly integrates with Autopilot (`SERIES_AUTOPILOT_PRIORITY=true`) to advance planned
    episodes on schedule and posts a Vietnamese celebration embed upon series completion.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Optional

import discord

from src.config import Settings, get_settings
from src.db import Database, get_db
from src.integrations.llm_client import LLMClient
from src.studio_utils import (
    STUDIO_COLOR_BLUE,
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_FOOTER_TEXT,
)

logger = logging.getLogger(__name__)

_EPISODE_PREFIX_STRIP_RE = re.compile(
    r"^(?:day|part|episode|ep\.?)\s*\d+(?:\s*/\s*\d+)?\s*[:\-–—]\s*",
    re.IGNORECASE,
)

_FALLBACK_SCRIPTURE_ANCHORS: tuple[tuple[str, str, str, str], ...] = (
    (
        "Psalm 23:1-4",
        "The Shepherd Who Walks Beside You in Quiet Valleys",
        "Đấng Chăn Hiền Lành Bước Đi Cùng Bạn Qua Thung Lũng Tối",
        "Resting in Jesus's faithful guidance when life feels uncertain.",
    ),
    (
        "Matthew 11:28-30",
        "Laying Down Heavy Burdens at the Feet of Jesus",
        "Đặt Xuống Gánh Nặng Mệt Mỏi Dưới Chân Chúa Jesus",
        "Trading exhaustion and anxiety for Christ's gentle yoke of peace.",
    ),
    (
        "Philippians 4:6-7",
        "A Prayer That Guards Your Heart Through the Night",
        "Lời Cầu Nguyện Gìn Giữ Trái Tim Bình An Giữa Đêm Khuya",
        "Replacing Midnight Worry with Thanksgiving and God's Surpassing Peace.",
    ),
    (
        "Isaiah 41:10",
        "Fear Not: Held Steady by God's Righteous Right Hand",
        "Đừng Sợ Hãi: Được Nâng Đỡ Bởi Tay Hữu Công Chính Của Chúa",
        "Standing courageous in faith when unexpected storms arise.",
    ),
    (
        "John 14:27",
        "Receiving the Peace of Christ the World Cannot Take Away",
        "Đón Nhận Sự Bình An Của Chúa Mà Thế Gian Không Thể Lấy Mất",
        "Anchoring your daily identity and calm in Jesus's unchanging words.",
    ),
    (
        "Psalm 46:1-3",
        "Be Still and Know: Finding Refuge in God's Presence",
        "Hãy Yên Lặng Và Nhận Biết Chúa Là Nơi Nương Ná Vững Bền",
        "Practicing quiet trust and stillness before the Lord.",
    ),
    (
        "Romans 8:28-39",
        "Nothing Can Separate You From the Love of Christ",
        "Không Điều Gì Chia Lìa Được Bạn Khỏi Tình Yêu Chúa Cứu Thế",
        "Walking forward in unshakable hope knowing God works all things for good.",
    ),
    (
        "Psalm 91:1-4",
        "Dwelling Safely Under the Shadow of the Almighty",
        "Ở Nơi Kín Đáo Dưới Bóng Cánh Đấng Toàn Năng",
        "Trusting God's protective grace over your home and family.",
    ),
    (
        "Lamentations 3:22-23",
        "New Mercies Every Morning at Sunrise",
        "Ơn Thương Xót Của Chúa Mới Luôn Mỗi Buổi Sáng",
        "Letting go of yesterday's regrets and embracing Christ's fresh grace.",
    ),
    (
        "2 Corinthians 12:9",
        "When You Feel Weak, Christ's Grace Is Enough",
        "Khi Bạn Yếu Đuối, Ân Điển Của Chúa Luôn Đủ Cho Bạn",
        "Discovering God's quiet strength made perfect in human weakness.",
    ),
    (
        "Psalm 121:1-8",
        "Lifting Your Eyes to the Hills Where Help Comes From",
        "Ngước Mắt Lên Núi Nơi Sự Tiếp Trợ Đến Từ Đức Chúa Trời",
        "Remembering the Lord watches over your coming and going.",
    ),
    (
        "Joshua 1:9",
        "Stepping Into Tomorrow With Courage and Faith",
        "Bước Vào Ngày Mới Với Lòng Can Đảm Và Đức Tin",
        "Moving forward boldly because the Lord your God is with you wherever you go.",
    ),
    (
        "John 15:4-5",
        "Abiding Quietly in the True Vine Every Day",
        "Cứ Ở Trong Gốc Nho Thật Mỗi Ngày Để Kết Quả Bình An",
        "Drawing daily spiritual nourishment directly from fellowship with Jesus.",
    ),
    (
        "Numbers 6:24-26",
        "Walking Forward Under the Lord's Blessing and Grace",
        "Bước Đi Trong Phước Hạnh Và Ánh Sáng Mặt Chúa Chiếu Rạng",
        "Closing the spiritual journey with gratitude, renewal, and steadfast faith.",
    ),
)

_VI_ACCENT_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)


class SeriesEngineError(RuntimeError):
    """Raised on invalid Series Engine lookups or operations."""


def _strip_episode_prefix(title: str) -> str:
    return _EPISODE_PREFIX_STRIP_RE.sub("", (title or "").strip()).strip()


def _truncate_word_boundary(text: str, max_chars: int = 96) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip())
    if len(s) <= max_chars:
        return s
    cut = s[: max_chars - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-–—")


def _uses_day_numbering(series_title_en: str, theme: str) -> bool:
    combined = f"{series_title_en} {theme}".lower()
    return any(tok in combined for tok in ("day", "days", "daily", "ngày", "morning", "night"))


def build_episode_label_en(
    episode_number: int,
    total_episodes: int,
    *,
    series_title_en: str = "",
    theme: str = "",
) -> str:
    """Return standardized English prefix (`Day 2/7` or `Part 2/5`)."""
    word = "Day" if _uses_day_numbering(series_title_en, theme) else "Part"
    return f"{word} {episode_number}/{total_episodes}"


def extract_recap_from_storyboard(storyboard: Mapping[str, Any]) -> str:
    """Extract a clean 2-sentence pure-English continuity recap from a generated storyboard."""
    title = _strip_episode_prefix(str(storyboard.get("title") or "").strip())
    scenes = storyboard.get("scenes") if isinstance(storyboard.get("scenes"), list) else []
    first_sentence = ""
    closing_sentence = ""

    if scenes:
        first_raw = str((scenes[0] if isinstance(scenes[0], Mapping) else {}).get("text") or "").strip()
        if first_raw:
            parts = re.split(r"(?<=[.!?])\s+", first_raw)
            first_sentence = parts[0].strip()
        if len(scenes) > 1:
            last_raw = str((scenes[-1] if isinstance(scenes[-1], Mapping) else {}).get("text") or "").strip()
            if last_raw:
                lparts = re.split(r"(?<=[.!?])\s+", last_raw)
                closing_sentence = lparts[0].strip()

    if first_sentence and closing_sentence and first_sentence != closing_sentence:
        recap = f"{first_sentence} {closing_sentence}"
    elif first_sentence:
        recap = f"In '{title}', we reflected on how {first_sentence[0].lower() + first_sentence[1:] if len(first_sentence) > 1 else first_sentence}"
    else:
        recap = (
            f"In our previous episode, '{title or 'Walking With Christ'}', we anchored our hearts "
            "in God's faithful promises and quiet prayer."
        )

    return _truncate_word_boundary(recap, max_chars=280)


class SeriesEngine:
    """Orchestrates Multi-Episode Christ-Centered Content Series across Manual & Autopilot flows."""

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

    def _has_live_llm_key(self) -> bool:
        return bool((self.settings.gemini_api_key or "").strip())

    def _build_deterministic_series_plan(
        self,
        theme_input: str,
        total_episodes: int,
        clean_fmt: str,
    ) -> tuple[str, str, list[dict[str, Any]]]:
        """Deterministic pure-English + Vietnamese Biblical arc fallback when LLM is offline."""
        has_vi = bool(_VI_ACCENT_RE.search(theme_input))
        clean_theme_en = (
            f"{total_episodes} Days of God's Unshakable Peace and Psalms"
            if has_vi or not theme_input.strip()
            else _truncate_word_boundary(theme_input.strip(), 72)
        )
        if not any(
            k in clean_theme_en.lower()
            for k in ("jesus", "christ", "god", "psalm", "bible", "prayer", "faith", "lord")
        ):
            clean_theme_en = f"{clean_theme_en}: Walking With Christ in Scripture"

        title_vi = (
            theme_input.strip()
            if has_vi
            else f"Hành Trình {total_episodes} Tập Lời Chúa & Cầu Nguyện Bình An ({clean_theme_en})"
        )

        episodes: list[dict[str, Any]] = []
        for idx in range(total_episodes):
            ep_num = idx + 1
            sc_ref, ep_en, ep_vi, focus_core = _FALLBACK_SCRIPTURE_ANCHORS[
                idx % len(_FALLBACK_SCRIPTURE_ANCHORS)
            ]
            if ep_num < total_episodes:
                next_sc, next_en, _, _ = _FALLBACK_SCRIPTURE_ANCHORS[
                    (idx + 1) % len(_FALLBACK_SCRIPTURE_ANCHORS)
                ]
                bridge = (
                    f"In our next episode, we will open {next_sc} together to discover "
                    f"'{next_en}' and deepen this walk of faith."
                )
            else:
                bridge = (
                    "As we complete this series journey together, may the peace of Jesus Christ "
                    "abide richly in your heart every single day."
                )

            episodes.append(
                {
                    "episode_number": ep_num,
                    "episode_title_en": ep_en,
                    "episode_title_vi": ep_vi,
                    "scripture_ref": sc_ref,
                    "focus_prompt": (
                        f"Focus deeply on {sc_ref}: {focus_core} "
                        f"Format: {clean_fmt}. Center every scene on Jesus Christ, Biblical truth, and sincere prayer."
                    ),
                    "cliffhanger_bridge_en": bridge,
                }
            )
        return clean_theme_en, title_vi, episodes

    async def create_series(
        self,
        theme_input: str,
        total_episodes: int = 7,
        fmt: str = "LONG_FORM",
        autopilot_enabled: bool = True,
        *,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Design and persist a new 2..14 episode Christ-centered series in SQLite."""
        clamped_total = max(2, min(14, int(total_episodes)))
        clean_fmt = "SHORTS" if str(fmt or "").strip().upper() == "SHORTS" else "LONG_FORM"
        raw_theme = (theme_input or "").strip() or f"{clamped_total} Days of Psalms for Peace in Christ"
        series_id = f"ser_{uuid.uuid4().hex[:6]}"

        title_en = ""
        title_vi = ""
        episodes: list[dict[str, Any]] = []

        if use_llm and self._has_live_llm_key():
            prompt = (
                "You are a Master Christian Devotional Showrunner designing a structured multi-episode YouTube series "
                "for the English Christ-centered channel 'Divine Wisdom Daily' (core niche: Jesus Christ, God's promises, "
                "Christian prayer, Psalms, and Gospel encouragement).\n\n"
                f"- User Requested Theme (may be English or Vietnamese): {raw_theme}\n"
                f"- Total Episodes: {clamped_total}\n"
                f"- Video Format: {clean_fmt}\n\n"
                "STRICT LANGUAGE & STRUCTURE RULES:\n"
                "1. `title_en` and ALL `*_en`, `scripture_ref`, `focus_prompt`, `cliffhanger_bridge_en` fields MUST be 100% PURE NATURAL ENGLISH (ZERO Vietnamese words or diacritics!).\n"
                "2. `title_vi` and `episode_title_vi` MUST be natural Vietnamese translations for Discord review.\n"
                "3. Do NOT include 'Day 1:' or 'Part 1:' prefixes inside `episode_title_en` (our system adds standardized `Day N/Total:` automatically).\n"
                "4. Assign a DISTINCT primary Bible passage (`scripture_ref`) to every single episode so there is zero repetition across the arc.\n"
                "5. `cliffhanger_bridge_en` for Episodes 1..(N-1) must warmly tease the next episode's spiritual theme in 1-2 English sentences; for the final episode N, write a warm series-finale blessing.\n\n"
                "Return ONLY valid JSON with this exact schema:\n"
                "{\n"
                '  "title_en": "Pure English Series Title",\n'
                '  "title_vi": "Tiêu đề chuỗi bằng tiếng Việt",\n'
                '  "episodes": [\n'
                "    {\n"
                '      "episode_number": 1,\n'
                '      "episode_title_en": "Pure English Episode Subtitle (no Day/Part prefix)",\n'
                '      "episode_title_vi": "Tiêu đề tập bằng tiếng Việt",\n'
                '      "scripture_ref": "e.g. Psalm 23:1-4",\n'
                '      "focus_prompt": "2-3 pure English sentences detailing the unique Biblical message, emotional progression, and prayer focus of this episode",\n'
                '      "cliffhanger_bridge_en": "1-2 pure English closing sentences leading naturally into Episode 2"\n'
                "    }\n"
                "  ]\n"
                "}"
            )
            try:
                data = await self._get_llm().generate_json(
                    prompt,
                    temperature=0.4,
                    max_tokens=2600,
                )
                cand_title_en = str(data.get("title_en") or "").strip()
                cand_title_vi = str(data.get("title_vi") or "").strip()
                raw_eps = data.get("episodes")
                if (
                    cand_title_en
                    and not _VI_ACCENT_RE.search(cand_title_en)
                    and isinstance(raw_eps, list)
                    and len(raw_eps) >= clamped_total
                ):
                    parsed_eps: list[dict[str, Any]] = []
                    valid_all = True
                    for i in range(clamped_total):
                        item = raw_eps[i] if isinstance(raw_eps[i], Mapping) else {}
                        ep_t_en = _strip_episode_prefix(str(item.get("episode_title_en") or ""))
                        sc_ref = str(item.get("scripture_ref") or "").strip()
                        f_prompt = str(item.get("focus_prompt") or "").strip()
                        c_bridge = str(item.get("cliffhanger_bridge_en") or "").strip()
                        if not ep_t_en or _VI_ACCENT_RE.search(
                            f"{ep_t_en} {sc_ref} {f_prompt} {c_bridge}"
                        ):
                            valid_all = False
                            break
                        parsed_eps.append(
                            {
                                "episode_number": i + 1,
                                "episode_title_en": ep_t_en,
                                "episode_title_vi": str(item.get("episode_title_vi") or ep_t_en).strip(),
                                "scripture_ref": sc_ref or "Psalm 23:1-4",
                                "focus_prompt": f_prompt,
                                "cliffhanger_bridge_en": c_bridge,
                            }
                        )
                    if valid_all and len(parsed_eps) == clamped_total:
                        title_en = cand_title_en
                        title_vi = cand_title_vi or cand_title_en
                        episodes = parsed_eps
            except Exception as exc:
                logger.warning("SeriesEngine LLM plan fallback to deterministic Biblical arc: %s", exc)

        if not episodes:
            title_en, title_vi, episodes = self._build_deterministic_series_plan(
                raw_theme, clamped_total, clean_fmt
            )

        return await self.db.save_content_series(
            series_id=series_id,
            title_en=title_en,
            title_vi=title_vi,
            theme=raw_theme,
            video_format=clean_fmt,
            total_episodes=clamped_total,
            autopilot_enabled=autopilot_enabled,
            episodes=episodes,
        )

    async def resolve_series_by_id_or_prefix(
        self, series_id: str
    ) -> Optional[dict[str, Any]]:
        """Lookup a series by exact `series_id` or case-insensitive prefix."""
        q = (series_id or "").strip()
        if not q:
            return None
        exact = await self.db.get_content_series(q)
        if exact is not None:
            return exact
        all_series = await self.db.list_content_series(limit=30)
        q_low = q.lower()
        for s in all_series:
            sid = str(s["series_id"]).lower()
            if sid == q_low or sid.startswith(q_low):
                return s
        return None

    async def get_next_episode_context(
        self,
        series_id: Optional[str] = None,
        fmt: Optional[str] = None,
        *,
        autopilot_only: Optional[bool] = None,
    ) -> Optional[dict[str, Any]]:
        """Locate the next `PLANNED` episode and build its continuity + metadata injection payload.

        - When `series_id` is given: targets that series directly (regardless of `autopilot_enabled`).
        - When `series_id` is omitted: selects the oldest/highest-priority `ACTIVE` series matching
          `fmt` (filtering to `autopilot_enabled == 1` by default when `fmt` is specified or
          `autopilot_only=True`).
        """
        target_series: Optional[dict[str, Any]] = None
        next_ep: Optional[dict[str, Any]] = None

        if series_id:
            s = await self.resolve_series_by_id_or_prefix(series_id)
            if s is None or str(s.get("status") or "").upper() == "COMPLETED":
                return None
            for ep in s.get("episodes") or []:
                if str(ep.get("status") or "").upper() == "PLANNED":
                    target_series = s
                    next_ep = ep
                    break
        else:
            require_auto = (
                bool(autopilot_only)
                if autopilot_only is not None
                else (fmt is not None)
            )
            clean_fmt = str(fmt).strip().upper() if fmt else None
            active_list = await self.db.list_content_series(status="ACTIVE", limit=25)
            # Prioritize oldest created ACTIVE series first so an ongoing arc finishes cleanly
            active_list.sort(key=lambda item: str(item.get("created_at") or ""))
            for s in active_list:
                if require_auto and not int(s.get("autopilot_enabled") or 0):
                    continue
                if clean_fmt and str(s.get("format") or "").upper() != clean_fmt:
                    continue
                for ep in s.get("episodes") or []:
                    if str(ep.get("status") or "").upper() == "PLANNED":
                        target_series = s
                        next_ep = ep
                        break
                if target_series is not None:
                    break

        if target_series is None or next_ep is None:
            return None

        sid = str(target_series["series_id"])
        s_title_en = str(target_series["title_en"]).strip()
        s_title_vi = str(target_series.get("title_vi") or s_title_en).strip()
        s_theme = str(target_series.get("theme") or "").strip()
        s_fmt = str(target_series.get("format") or "LONG_FORM").upper()
        total_eps = int(target_series["total_episodes"])
        ep_num = int(next_ep["episode_number"])
        ep_title_en = _strip_episode_prefix(str(next_ep.get("episode_title_en") or ""))
        ep_title_vi = str(next_ep.get("episode_title_vi") or ep_title_en).strip()
        scripture_ref = str(next_ep.get("scripture_ref") or "").strip()
        focus_prompt = str(next_ep.get("focus_prompt") or "").strip()
        cliffhanger_en = str(next_ep.get("cliffhanger_bridge_en") or "").strip()

        label_en = build_episode_label_en(
            ep_num,
            total_eps,
            series_title_en=s_title_en,
            theme=s_theme,
        )
        standardized_title_en = _truncate_word_boundary(
            f"{label_en}: {ep_title_en}",
            max_chars=96,
        )
        standardized_title_vi = f"Tập {ep_num}/{total_eps}: {ep_title_vi} ({s_title_vi})"

        prev_ep_data: Optional[dict[str, Any]] = None
        continuity_opening_en = ""
        prev_watch_line = ""

        if ep_num > 1:
            for cand in target_series.get("episodes") or []:
                if int(cand.get("episode_number") or 0) == ep_num - 1:
                    prev_ep_data = cand
                    break

            if prev_ep_data is not None:
                prev_label = build_episode_label_en(
                    ep_num - 1,
                    total_eps,
                    series_title_en=s_title_en,
                    theme=s_theme,
                )
                prev_title_en = _strip_episode_prefix(
                    str(prev_ep_data.get("episode_title_en") or "")
                )
                prev_recap = str(prev_ep_data.get("recap_summary_en") or "").strip()
                prev_yt_id = str(prev_ep_data.get("youtube_video_id") or "").strip()

                recap_basis = (
                    prev_recap
                    if prev_recap
                    else f"our reflection on '{prev_title_en}' ({prev_ep_data.get('scripture_ref', 'Scripture')})"
                )
                continuity_opening_en = (
                    f"SERIES CONTINUITY OPENING ({label_en} of '{s_title_en}'): "
                    f"After the opening hook, naturally include 1-2 warm pure-English continuity sentences "
                    f"bridging from {prev_label} ('{prev_title_en}'): {recap_basis}"
                )
                if prev_yt_id:
                    prev_watch_line = (
                        f"▶️ Watch Previous Episode ({prev_label} — {prev_title_en}): "
                        f"https://youtu.be/{prev_yt_id}"
                    )

        if ep_num < total_eps:
            closing_instruction_en = (
                f"SERIES CLOSING BRIDGE: Near the end of the final scene, weave in this warm teaser "
                f"for Episode {ep_num + 1}/{total_eps}: {cliffhanger_en}"
            )
        else:
            closing_instruction_en = (
                f"SERIES FINALE CONCLUSION: Because this is the final episode ({label_en}) of "
                f"'{s_title_en}', conclude with a heartfelt culminating blessing and prayer: {cliffhanger_en}"
            )

        prompt_parts = [
            f"[MULTI-EPISODE SERIES EPISODE — {label_en} of '{s_title_en}']",
            f"REQUIRED YOUTUBE TITLE FORMAT: Keep the exact prefix '{label_en}:' at the start of the English `title` (e.g. \"{standardized_title_en}\").",
            f"PRIMARY SCRIPTURE ANCHOR: {scripture_ref}.",
            f"EPISODE CORE FOCUS: {focus_prompt}",
        ]
        if continuity_opening_en:
            prompt_parts.append(continuity_opening_en)
        prompt_parts.append(closing_instruction_en)
        prompt_injection_notes = "\n".join(prompt_parts)

        desc_lines = [
            f"📖 Series: {s_title_en} ({label_en})",
        ]
        if scripture_ref:
            desc_lines.append(f"✝️ Today's Scripture Focus: {scripture_ref}")
        if prev_watch_line:
            desc_lines.append(prev_watch_line)
        desc_lines.append(
            f"🔔 Subscribe to Divine Wisdom Daily so you never miss an episode of '{s_title_en}'."
        )
        description_append_block = "\n".join(desc_lines)

        return {
            "series_id": sid,
            "series_title_en": s_title_en,
            "series_title_vi": s_title_vi,
            "format": s_fmt,
            "total_episodes": total_eps,
            "episode_number": ep_num,
            "label_prefix_en": label_en,
            "episode_title_en": ep_title_en,
            "episode_title_vi": ep_title_vi,
            "standardized_title_en": standardized_title_en,
            "standardized_title_vi": standardized_title_vi,
            "scripture_ref": scripture_ref,
            "focus_prompt": focus_prompt,
            "cliffhanger_bridge_en": cliffhanger_en,
            "prev_episode": prev_ep_data,
            "continuity_opening_en": continuity_opening_en,
            "closing_bridge_instruction_en": closing_instruction_en,
            "prompt_injection_notes": prompt_injection_notes,
            "description_append_block": description_append_block,
        }

    def apply_series_metadata_to_storyboard(
        self,
        storyboard: dict[str, Any],
        series_context: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Ensure storyboard carries standardized `Day N/Total:` title prefix and previous-episode link in description."""
        label_en = str(series_context.get("label_prefix_en") or "").strip()
        fallback_std_title = str(series_context.get("standardized_title_en") or "").strip()
        raw_title = str(storyboard.get("title") or "").strip()

        if label_en:
            stripped = _strip_episode_prefix(raw_title) if raw_title else ""
            if stripped:
                storyboard["title"] = _truncate_word_boundary(
                    f"{label_en}: {stripped}", max_chars=96
                )
            elif fallback_std_title:
                storyboard["title"] = fallback_std_title

        append_block = str(series_context.get("description_append_block") or "").strip()
        if append_block:
            cur_desc = str(storyboard.get("description") or "").strip()
            if "Watch Previous Episode" not in cur_desc and f"Series: {series_context.get('series_title_en')}" not in cur_desc:
                storyboard["description"] = (
                    f"{cur_desc}\n\n{append_block}".strip() if cur_desc else append_block
                )

        storyboard["series_metadata"] = {
            "series_id": series_context.get("series_id"),
            "series_title_en": series_context.get("series_title_en"),
            "series_title_vi": series_context.get("series_title_vi"),
            "episode_number": series_context.get("episode_number"),
            "total_episodes": series_context.get("total_episodes"),
            "label_prefix_en": label_en,
        }
        return storyboard

    async def record_episode_draft_generated(
        self,
        *,
        series_id: str,
        episode_number: int,
        job_id: str,
        storyboard: Optional[Mapping[str, Any]] = None,
        recap_summary_en: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Persist 2-sentence English recap + `job_id`, mark episode `DRAFTING`, and advance `current_episode`."""
        series = await self.db.get_content_series(series_id)
        if series is None:
            return None

        recap = (
            recap_summary_en.strip()
            if recap_summary_en and recap_summary_en.strip()
            else extract_recap_from_storyboard(storyboard or {})
        )
        await self.db.update_series_episode(
            series_id,
            int(episode_number),
            recap_summary_en=recap,
            job_id=str(job_id),
            status="DRAFTING",
        )
        new_cur = max(int(series.get("current_episode") or 0), int(episode_number))
        return await self.db.update_content_series(
            series_id,
            current_episode=new_cur,
        )

    async def mark_episode_uploaded(
        self,
        *,
        job_id: str = "",
        youtube_video_id: str = "",
        new_status: str = "SCHEDULED",
        series_id: Optional[str] = None,
        episode_number: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        """Update episode with `youtube_video_id` on upload/schedule and auto-complete series after final episode."""
        clean_status = (
            "PUBLISHED"
            if str(new_status or "").upper() == "PUBLISHED"
            else "SCHEDULED"
        )
        if series_id and episode_number is not None:
            sid = str(series_id)
            ep_num = int(episode_number)
        else:
            ep_row = await self.db.get_series_episode_by_job_id(job_id)
            if ep_row is None:
                return None
            sid = str(ep_row["series_id"])
            ep_num = int(ep_row["episode_number"])

        await self.db.update_series_episode(
            sid,
            ep_num,
            job_id=job_id if job_id else None,
            youtube_video_id=str(youtube_video_id or ""),
            status=clean_status,
        )
        series = await self.db.get_content_series(sid)
        if series is None:
            return None

        total_eps = int(series["total_episodes"])
        new_cur = max(int(series.get("current_episode") or 0), ep_num)
        episodes = series.get("episodes") or []
        all_done = len(episodes) >= total_eps and all(
            str(e.get("status") or "").upper() in ("SCHEDULED", "PUBLISHED")
            for e in episodes
        )
        was_already_completed = str(series.get("status") or "").upper() == "COMPLETED"
        final_series_status = "COMPLETED" if all_done else str(series.get("status") or "ACTIVE")

        updated_series = await self.db.update_content_series(
            sid,
            status=final_series_status,
            current_episode=new_cur,
        )
        return {
            "series_id": sid,
            "episode_number": ep_num,
            "total_episodes": total_eps,
            "youtube_video_id": youtube_video_id,
            "series_completed": bool(all_done and not was_already_completed),
            "series": updated_series,
        }

    async def toggle_series(
        self,
        series_id: str,
        action: str,
    ) -> dict[str, Any]:
        """Update a series state (`ACTIVE`, `PAUSED`, `AUTOPILOT_ON`, `AUTOPILOT_OFF`)."""
        series = await self.resolve_series_by_id_or_prefix(series_id)
        if series is None:
            raise SeriesEngineError(
                f"Không tìm thấy chuỗi có mã `{series_id}`. Hãy dùng `/series-status` để xem danh sách mã `ser_...`."
            )
        sid = str(series["series_id"])
        act = (action or "").strip().upper()
        if act == "ACTIVE":
            updated = await self.db.update_content_series(sid, status="ACTIVE")
        elif act == "PAUSED":
            updated = await self.db.update_content_series(sid, status="PAUSED")
        elif act == "AUTOPILOT_ON":
            updated = await self.db.update_content_series(sid, autopilot_enabled=True)
        elif act == "AUTOPILOT_OFF":
            updated = await self.db.update_content_series(sid, autopilot_enabled=False)
        else:
            raise SeriesEngineError(
                f"Trạng thái `{action}` không hợp lệ (chọn `ACTIVE`, `PAUSED`, `AUTOPILOT_ON`, hoặc `AUTOPILOT_OFF`)."
            )
        assert updated is not None
        return updated


_EP_STATUS_ICON: dict[str, str] = {
    "PLANNED": "⬜",
    "DRAFTING": "⏳",
    "SCHEDULED": "✅",
    "PUBLISHED": "🟢",
}


def build_series_created_embed(series: Mapping[str, Any]) -> discord.Embed:
    """Render `/series-create` confirmation Embed showing the full episode Scripture arc."""
    sid = str(series.get("series_id") or "")
    title_en = str(series.get("title_en") or "")
    title_vi = str(series.get("title_vi") or "")
    fmt = str(series.get("format") or "LONG_FORM").upper()
    total = int(series.get("total_episodes") or 7)
    auto_on = bool(int(series.get("autopilot_enabled") or 0))
    fmt_badge = "📱 SHORTS (9:16)" if fmt == "SHORTS" else "🎬 LONG-FORM (16:9)"
    auto_badge = "🤖 Tự động chạy cùng Autopilot: BẬT" if auto_on else "✋ Chế độ tạo tay (/series-next)"

    embed = discord.Embed(
        title=f"📚 Đã Khởi Tạo Chuỗi Nhiều Tập: {sid}",
        description=(
            f"🇺🇸 **`{title_en}`**\n"
            f"🇻🇳 _{title_vi}_\n"
            f"• **Định dạng:** `{fmt_badge}` • **Số tập:** `{total} tập`\n"
            f"• **Chế độ:** `{auto_badge}`"
        ),
        color=discord.Color(STUDIO_COLOR_GOLD),
        timestamp=datetime.now(timezone.utc),
    )

    ep_lines: list[str] = []
    for ep in list(series.get("episodes") or [])[:14]:
        num = int(ep.get("episode_number") or 1)
        lbl = build_episode_label_en(
            num,
            total,
            series_title_en=title_en,
            theme=str(series.get("theme") or ""),
        )
        ep_en = str(ep.get("episode_title_en") or "")[:68]
        ep_vi = str(ep.get("episode_title_vi") or "")[:65]
        sc_ref = str(ep.get("scripture_ref") or "")
        ep_lines.append(f"`{lbl}` **{ep_en}** _({sc_ref})_\n↳ 🇻🇳 _{ep_vi}_")

    # Split across two fields if > 7 episodes to stay comfortably under 1,024 chars/field
    chunk_1 = "\n".join(ep_lines[:7])
    embed.add_field(
        name=f"🗺️ Lộ trình kịch bản Tập 1–{min(7, len(ep_lines))}",
        value=chunk_1[:1020] or "_Đang cập nhật_",
        inline=False,
    )
    if len(ep_lines) > 7:
        chunk_2 = "\n".join(ep_lines[7:14])
        embed.add_field(
            name=f"🗺️ Lộ trình kịch bản Tập 8–{len(ep_lines)}",
            value=chunk_2[:1020],
            inline=False,
        )

    embed.add_field(
        name="🚀 Cách sản xuất tập tiếp theo",
        value=(
            f"• Bấm nút **`🎬 Tạo Tập tiếp theo`** tại `#💡│y-tuong-moi` hoặc gõ `/series-next series_id:{sid}` để dựng ngay Tập 1.\n"
            "• Khi Autopilot bật, hệ thống tự động nối mạch recap tập trước và chèn link `Watch Previous Episode` vào mô tả YouTube!"
        ),
        inline=False,
    )
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Series ID: {sid}")
    return embed


def build_series_status_embed(series_list: Sequence[Mapping[str, Any]]) -> discord.Embed:
    """Render `/series-status` Embed displaying active/paused/completed series checklists."""
    embed = discord.Embed(
        title=f"📚 Tiến Độ Các Chuỗi Nhiều Tập ({len(series_list)} chuỗi)",
        description=(
            "Chú thích tiến độ từng tập: `⬜ Chưa dựng` • `⏳ Đã tạo bản nháp` • `✅ Đã hẹn lịch YouTube` • `🟢 Đã công chiếu`"
        ),
        color=discord.Color(STUDIO_COLOR_BLUE),
        timestamp=datetime.now(timezone.utc),
    )

    if not series_list:
        embed.add_field(
            name="📭 Chưa có chuỗi nhiều tập nào",
            value=(
                "Bấm nút **`📚 Chuỗi nhiều tập`** bên dưới hoặc gõ `/series-create chu_de:... so_tap:7` "
                "để tạo series Kinh Thánh / Cầu nguyện giữ chân người xem quay lại mỗi ngày!"
            ),
            inline=False,
        )
    else:
        for s in list(series_list)[:6]:
            sid = str(s.get("series_id") or "")
            st = str(s.get("status") or "ACTIVE").upper()
            st_badge = (
                "🟢 ĐANG CHẠY"
                if st == "ACTIVE"
                else ("⏸️ TẠM DỪNG" if st == "PAUSED" else "🏆 ĐÃ HOÀN THÀNH")
            )
            auto_badge = "🤖 Auto: BẬT" if int(s.get("autopilot_enabled") or 0) else "✋ Auto: TẮT"
            fmt = "📱 SHORTS" if str(s.get("format") or "").upper() == "SHORTS" else "🎬 LONG"
            total = int(s.get("total_episodes") or 0)
            eps = list(s.get("episodes") or [])
            done_cnt = sum(
                1
                for e in eps
                if str(e.get("status") or "").upper() in ("SCHEDULED", "PUBLISHED")
            )

            checklist_lines: list[str] = []
            for e in eps[:10]:
                icon = _EP_STATUS_ICON.get(str(e.get("status") or "PLANNED").upper(), "⬜")
                en_num = int(e.get("episode_number") or 1)
                e_title = str(e.get("episode_title_en") or "")[:44]
                yt_id = str(e.get("youtube_video_id") or "").strip()
                yt_tag = f" ([YT](https://youtu.be/{yt_id}))" if yt_id else ""
                checklist_lines.append(f"{icon} **Tập {en_num}/{total}:** {e_title}{yt_tag}")
            if len(eps) > 10:
                checklist_lines.append(f"_…và {len(eps) - 10} tập tiếp theo_")

            val = (
                f"🇻🇳 _{str(s.get('title_vi') or '')[:120]}_\n"
                f"`{st_badge}` • `{fmt}` • `{auto_badge}` • **Hoàn thành:** `{done_cnt}/{total} tập`\n"
                + "\n".join(checklist_lines)
            )
            embed.add_field(
                name=f"🆔 {sid} — {str(s.get('title_en') or '')[:180]}"[:250],
                value=val[:1020],
                inline=False,
            )

    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • /series-create • /series-next • /series-toggle")
    return embed


def build_series_completed_embed(series: Mapping[str, Any]) -> discord.Embed:
    """Render Vietnamese celebration summary posted to `#💡│y-tuong-moi` when a series finishes all episodes."""
    sid = str(series.get("series_id") or "")
    title_en = str(series.get("title_en") or "")
    title_vi = str(series.get("title_vi") or "")
    total = int(series.get("total_episodes") or 0)
    eps = list(series.get("episodes") or [])

    lines: list[str] = []
    for e in eps[:14]:
        num = int(e.get("episode_number") or 1)
        et = str(e.get("episode_title_en") or "")[:58]
        yt_id = str(e.get("youtube_video_id") or "").strip()
        if yt_id:
            lines.append(f"✅ **Tập {num}/{total}:** [{et}](https://youtu.be/{yt_id})")
        else:
            lines.append(f"✅ **Tập {num}/{total}:** {et}")

    embed = discord.Embed(
        title=f"🏆 Hoàn Thành Trọn Bộ Chuỗi {total} Tập: {title_en}"[:250],
        description=(
            f"🇻🇳 **{title_vi}** (`{sid}`)\n"
            f"Toàn bộ **`{total}/{total}` tập** đã được sản xuất và lên lịch công chiếu với đầy đủ mạch nối tập & link xem tập trước trong mô tả YouTube!"
        ),
        color=discord.Color(STUDIO_COLOR_EMERALD),
        timestamp=datetime.now(timezone.utc),
    )
    if lines:
        embed.add_field(
            name="🎬 Danh sách tập đã hoàn tất",
            value="\n".join(lines)[:1020],
            inline=False,
        )
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Series Engine Completed")
    return embed

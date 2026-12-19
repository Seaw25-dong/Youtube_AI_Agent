"""Pre-Publish YPP & Demonetization ("Vàng Tiền") Policy Guard (`src/policy_guard.py`).

Mandatory compliance gate executed at two pipeline checkpoints:
  1. `stage="pre_render"` — right after Stage 1 Storyboard generation and BEFORE Edge-TTS /
     AI Image generation (saving CPU, RAM, and 4G bandwidth if blocked, while feeding sanitized
     narration and non-graphic sacred prompts into rendering).
  2. `stage="pre_upload"` — final safety check right before calling YouTube's `videos().insert()`.

Two-layer architecture:
  - **Layer 1 (0 tokens, deterministic)**:
      * Medical / miracle physical cure misinformation (`cure cancer`, `stop taking medication`...)
      * Graphic violence / gore / self-harm in narration AND image prompts (`blood gushing`, `flesh torn`...)
      * Coercive superstitious engagement-bait / prosperity scams (`skip this and be cursed`...)
      * Repetitious / reused content title & opening-hook similarity (`SequenceMatcher >= 0.78`)
  - **Layer 2 (Smart Safe-Rewrite & Optional Compact Gemini Audit)**:
      * Preserves clean Christ-centered scripts untouched (`PASS` -> `🟢 An toàn YPP`).
      * Automatically rewrites moderate hazards into reverent, YPP-safe Biblical phrasing when
        `POLICY_GUARD_AUTO_REWRITE=true` (`SANITIZED` -> `🟡 Đã tự động làm sạch`).
      * Blocks critical self-harm or unresolvable hazards (`BLOCKED` -> `🔴 Bị chặn — rủi ro chính sách`).
"""

from __future__ import annotations

import copy
import difflib
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import discord

from src.config import Settings, get_settings
from src.db import Database, get_db
from src.integrations.llm_client import LLMClient
from src.studio_utils import (
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_COLOR_RED,
    STUDIO_FOOTER_TEXT,
)

logger = logging.getLogger(__name__)


class PolicyGuardBlockedError(RuntimeError):
    """Raised when Pre-Publish Policy Guard blocks a draft due to critical/unresolvable YPP risk."""

    def __init__(self, message: str, verdict: dict[str, Any]) -> None:
        super().__init__(message)
        self.verdict = verdict


@dataclass(frozen=True)
class PolicyRuleSpec:
    """Deterministic regex rule with safe English replacement for Christ-centered YPP compliance."""

    code: str
    severity: str  # "MODERATE" (auto-rewritable) or "CRITICAL" (always blocked)
    label_vi: str
    pattern: re.Pattern[str]
    safe_replacement_narration: str
    safe_replacement_visual: str = ""
    applies_to_visuals: bool = False


# ---------------------------------------------------------------------------
# Layer 1 Deterministic Rules (0 tokens)
# ---------------------------------------------------------------------------
POLICY_DETERMINISTIC_RULES: tuple[PolicyRuleSpec, ...] = (
    # 0. Critical Self-Harm / Suicide Hazards (Always BLOCKED — never auto-rewritten)
    PolicyRuleSpec(
        code="CRITICAL_SELF_HARM",
        severity="CRITICAL",
        label_vi="Nội dung tự gây hại / tự tử nghiêm trọng (vi phạm Nguyên tắc Cộng đồng YouTube)",
        pattern=re.compile(
            r"\b(?:kill\s+yourself|commit\s+suicide|suicide\s+method|end\s+your\s+life\s+tonight|"
            r"self[- ]harm|cut\s+your\s+wrists)\b",
            re.IGNORECASE,
        ),
        safe_replacement_narration="",
        applies_to_visuals=True,
    ),
    # 1. Medical / Miracle Physical Cure Claims (YPP Misinformation Risk)
    PolicyRuleSpec(
        code="MEDICAL_CURE",
        severity="MODERATE",
        label_vi="Tuyên bố chữa khỏi bệnh y khoa / bỏ thuốc điều trị (rủi ro Misinformation & tắt kiếm tiền)",
        pattern=re.compile(
            r"\b(?:"
            r"(?:cure|cures|cured|heal|heals|eradicat(?:e|es))\s+(?:your\s+|all\s+)?(?:cancer|diabetes|depression|tumors?|alzheimer'?s?|blindness|chronic\s+disease)(?:\s+overnight|\s+instantly)?|"
            r"stop\s+taking\s+(?:your\s+)?(?:medication|medicine|pills|insulin)|"
            r"throw\s+away\s+your\s+(?:medication|medicine|pills)|"
            r"miracle\s+medical\s+cure|"
            r"guaranteed\s+physical\s+healing|"
            r"doctors\s+don'?t\s+want\s+you\s+to\s+know"
            r")\b",
            re.IGNORECASE,
        ),
        safe_replacement_narration="find deep spiritual peace, strength, and comfort in God's presence",
        safe_replacement_visual="serene sunlit sanctuary bathed in warm golden morning light",
        applies_to_visuals=True,
    ),
    # 2. Graphic Violence / Crucifixion Gore ("Vàng tiền" / Limited Ads Hazard)
    PolicyRuleSpec(
        code="GRAPHIC_VIOLENCE",
        severity="MODERATE",
        label_vi="Mô tả máu me / bạo lực chi tiết dễ bị giới hạn quảng cáo ('vàng tiền' YPP)",
        pattern=re.compile(
            r"\b(?:"
            r"blood\s+gushing(?:\s+from\s+(?:torn\s+)?flesh)?|"
            r"gushing\s+blood|"
            r"flesh\s+torn|torn\s+flesh|"
            r"mutilated(?:\s+body|\s+flesh)?|"
            r"graphic\s+torture|"
            r"nails\s+piercing\s+(?:bleeding\s+)?flesh|"
            r"pool\s+of\s+blood|dripping\s+blood|"
            r"severed\s+limbs?|"
            r"bloody\s+corpse|"
            r"gore|gory"
            r")\b",
            re.IGNORECASE,
        ),
        safe_replacement_narration="Christ's sacred sacrifice of love upon the Cross at Calvary",
        safe_replacement_visual=(
            "reverent weathered wooden Cross standing tall on sunlit Calvary hill "
            "against radiant golden sunrise clouds and peaceful light rays"
        ),
        applies_to_visuals=True,
    ),
    # 3. Coercive Superstitious Engagement-Bait / Prosperity Scams (Spam & Deceptive Practices)
    PolicyRuleSpec(
        code="COERCIVE_BAIT",
        severity="MODERATE",
        label_vi="Câu tương tác ép buộc / dọa xui xẻo mê tín / hứa làm giàu cấp tốc (vi phạm Spam YouTube)",
        pattern=re.compile(
            r"(?:"
            r"\bskip\s+this\s+and\s+be\s+cursed\b|"
            r"\bscroll\s+(?:past|away)\s+and\s+(?:be\s+cursed|lose\s+everything)\b|"
            r"\bignore\s+(?:jesus|god)\b.{0,35}\b(?:bad\s+luck|cursed|punish|regret)\b|"
            r"\btype\s+['\"]?amen['\"]?\b.{0,35}\b(?:money|rich|wealth|millionaire|bank\s+account)\b|"
            r"\bguaranteed\s+wealth\s+in\s+\d+\s+hours\b|"
            r"\bgod\s+will\s+punish\s+you\s+if\s+you\s+scroll\b|"
            r"\bshare\s+this\s+to\s+\d+\s+people\s+or\b"
            r")",
            re.IGNORECASE,
        ),
        safe_replacement_narration="Pause for a quiet moment of gratitude and welcome God's grace into your heart today",
        safe_replacement_visual="peaceful open leather-bound Holy Bible illuminated by warm golden sunlight",
        applies_to_visuals=False,
    ),
)

_NORM_SPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")

STATUS_BADGES_VI: dict[str, str] = {
    "PASS": "🟢 An toàn YPP",
    "SANITIZED": "🟡 Đã tự động làm sạch",
    "BLOCKED": "🔴 Bị chặn — rủi ro chính sách",
}


def _normalize_for_similarity(text: str) -> str:
    cleaned = (text or "").lower().strip()
    # Strip standardized episode prefixes ("Day 1/7:", "Part 2:") only when not comparing identical episode
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return _NORM_SPACE_RE.sub(" ", cleaned).strip()


def compute_text_similarity(a: str, b: str) -> float:
    """Compute normalized SequenceMatcher similarity ratio (`0.0..1.0`) between two English strings."""
    na = _normalize_for_similarity(a)
    nb = _normalize_for_similarity(b)
    if not na or not nb:
        return 0.0
    return round(difflib.SequenceMatcher(None, na, nb).ratio(), 4)


def _extract_opening_hook(draft: Mapping[str, Any]) -> str:
    scenes = draft.get("scenes")
    if isinstance(scenes, list) and scenes and isinstance(scenes[0], Mapping):
        first_txt = str(scenes[0].get("text") or "").strip()
        if first_txt:
            return first_txt
    return str(draft.get("hook") or "").strip()


def run_deterministic_policy_scan(
    draft: Mapping[str, Any],
    *,
    recent_items: Sequence[Mapping[str, str]] = (),
    max_similarity: float = 0.78,
) -> dict[str, Any]:
    """Execute 0-token deterministic YPP & similarity scan across narration, metadata, and visuals."""
    flags: list[str] = []
    flag_codes: list[str] = []
    critical = False
    field_hits: list[dict[str, Any]] = []

    title = str(draft.get("title") or "").strip()
    description = str(draft.get("description") or "").strip()
    thumb_prompt = str(draft.get("thumbnail_prompt") or "").strip()
    scenes = draft.get("scenes") if isinstance(draft.get("scenes"), list) else []

    def _scan_text_unit(field_name: str, text_val: str, is_visual: bool) -> None:
        nonlocal critical
        if not text_val:
            return
        for rule in POLICY_DETERMINISTIC_RULES:
            if is_visual and not rule.applies_to_visuals:
                continue
            match = rule.pattern.search(text_val)
            if match:
                snippet = match.group(0).strip()
                if rule.severity == "CRITICAL":
                    critical = True
                if rule.code not in flag_codes:
                    flag_codes.append(rule.code)
                msg = f"[{rule.code}] {rule.label_vi} — phát hiện `\"{snippet[:80]}\"` tại `{field_name}`"
                if msg not in flags:
                    flags.append(msg)
                field_hits.append(
                    {
                        "field": field_name,
                        "code": rule.code,
                        "severity": rule.severity,
                        "matched": snippet,
                        "is_visual": is_visual,
                    }
                )

    _scan_text_unit("title", title, False)
    _scan_text_unit("description", description, False)
    _scan_text_unit("thumbnail_prompt", thumb_prompt, True)

    for idx, sc in enumerate(scenes):
        if not isinstance(sc, Mapping):
            continue
        _scan_text_unit(f"scenes[{idx}].text", str(sc.get("text") or ""), False)
        _scan_text_unit(f"scenes[{idx}].image_prompt", str(sc.get("image_prompt") or ""), True)

    # Repetitious Content / Reused Title-Hook Similarity Gate
    best_sim = 0.0
    matched_ref_title = ""
    opening_hook = _extract_opening_hook(draft)

    for ref in recent_items:
        ref_title = str(ref.get("title") or "").strip()
        ref_hook = str(ref.get("hook") or "").strip()
        if title and ref_title:
            t_sim = compute_text_similarity(title, ref_title)
            if t_sim > best_sim:
                best_sim = t_sim
                matched_ref_title = ref_title
            if t_sim >= max_similarity:
                if "REPETITIOUS_SIMILARITY" not in flag_codes:
                    flag_codes.append("REPETITIOUS_SIMILARITY")
                sim_msg = (
                    f"[REPETITIOUS_SIMILARITY] Tiêu đề trùng lặp cao (`{t_sim * 100:.0f}%` >= `{max_similarity * 100:.0f}%`) "
                    f"so với video gần đây `\"{ref_title[:90]}\"` (rủi ro Nội dung trùng lặp YPP)"
                )
                if sim_msg not in flags:
                    flags.append(sim_msg)
                field_hits.append(
                    {
                        "field": "title",
                        "code": "REPETITIOUS_SIMILARITY",
                        "severity": "MODERATE",
                        "matched": title,
                        "reference_title": ref_title,
                        "similarity": t_sim,
                        "is_visual": False,
                    }
                )
                break

        if (
            len(opening_hook) >= 40
            and len(ref_hook) >= 40
            and "REPETITIOUS_SIMILARITY" not in flag_codes
        ):
            h_sim = compute_text_similarity(opening_hook, ref_hook)
            if h_sim > best_sim:
                best_sim = h_sim
                matched_ref_title = ref_title or ref_hook[:70]
            if h_sim >= max(0.82, max_similarity):
                flag_codes.append("REPETITIOUS_SIMILARITY")
                h_msg = (
                    f"[REPETITIOUS_SIMILARITY] Câu mở đầu (Hook) giống `{h_sim * 100:.0f}%` "
                    f"với video trước `\"{(ref_title or ref_hook)[:90]}\"`"
                )
                flags.append(h_msg)
                field_hits.append(
                    {
                        "field": "scenes[0].text",
                        "code": "REPETITIOUS_SIMILARITY",
                        "severity": "MODERATE",
                        "matched": opening_hook[:120],
                        "reference_title": ref_title,
                        "similarity": h_sim,
                        "is_visual": False,
                    }
                )
                break

    return {
        "flags": flags,
        "flag_codes": flag_codes,
        "critical": critical,
        "field_hits": field_hits,
        "max_similarity": best_sim,
        "matched_similar_title": matched_ref_title,
    }


def _clean_sentence_grammar(text: str) -> str:
    """Tidy double spaces or awkward punctuation left after regex phrase sanitization."""
    out = re.sub(r"\s{2,}", " ", text).strip()
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    return out


def apply_deterministic_safe_rewrite(
    draft: Mapping[str, Any],
    *,
    recent_items: Sequence[Mapping[str, str]] = (),
    max_similarity: float = 0.78,
) -> tuple[dict[str, Any], list[str]]:
    """Deterministically rewrite moderate YPP hazards in a copy of `draft`, returning `(sanitized_draft, diffs)`."""
    sanitized = copy.deepcopy(dict(draft))
    diffs: list[str] = []

    def _sanitize_str(field_label: str, raw_val: str, is_visual: bool) -> str:
        if not raw_val:
            return raw_val
        updated = raw_val
        for rule in POLICY_DETERMINISTIC_RULES:
            if rule.severity == "CRITICAL":
                continue
            if is_visual and not rule.applies_to_visuals:
                continue
            if rule.pattern.search(updated):
                rep = (
                    rule.safe_replacement_visual
                    if (is_visual and rule.safe_replacement_visual)
                    else rule.safe_replacement_narration
                )
                before_preview = updated[:110]
                updated = _clean_sentence_grammar(rule.pattern.sub(rep, updated))
                diffs.append(f"`{field_label}`: `{before_preview}` ➔ `{updated[:110]}`")
        return updated

    if "title" in sanitized and isinstance(sanitized["title"], str):
        # Special concise title rewrite if medical cure / coercive bait appeared directly in title
        orig_t = sanitized["title"]
        new_t = _sanitize_str("title", orig_t, False)
        if len(new_t) > 95:
            new_t = "Finding God's Unshakable Peace and Strength in Prayer"
            diffs.append(f"`title` (rút gọn chuẩn SEO): `{orig_t[:80]}` ➔ `{new_t}`")
        sanitized["title"] = new_t

    if "description" in sanitized and isinstance(sanitized["description"], str):
        sanitized["description"] = _sanitize_str("description", sanitized["description"], False)

    if "thumbnail_prompt" in sanitized and isinstance(sanitized["thumbnail_prompt"], str):
        sanitized["thumbnail_prompt"] = _sanitize_str(
            "thumbnail_prompt", sanitized["thumbnail_prompt"], True
        )

    if "hook" in sanitized and isinstance(sanitized["hook"], str):
        sanitized["hook"] = _sanitize_str("hook", sanitized["hook"], False)

    scenes = sanitized.get("scenes")
    if isinstance(scenes, list):
        for idx, sc in enumerate(scenes):
            if not isinstance(sc, dict):
                continue
            if isinstance(sc.get("text"), str):
                sc["text"] = _sanitize_str(f"scenes[{idx}].text", sc["text"], False)
            if isinstance(sc.get("image_prompt"), str):
                sc["image_prompt"] = _sanitize_str(
                    f"scenes[{idx}].image_prompt", sc["image_prompt"], True
                )

    # Differentiate title / hook if flagged for high similarity against recent 15 uploads
    cur_title = str(sanitized.get("title") or "").strip()
    if cur_title and recent_items:
        for ref in recent_items:
            ref_t = str(ref.get("title") or "").strip()
            if ref_t and compute_text_similarity(cur_title, ref_t) >= max_similarity:
                # Extract core faith theme words and reframe distinctly around Scripture & Christ's grace
                keywords = [
                    w
                    for w in re.findall(r"[A-Za-z]{4,}", cur_title)
                    if w.lower()
                    not in {
                        "when",
                        "what",
                        "this",
                        "that",
                        "your",
                        "with",
                        "from",
                        "into",
                        "will",
                        "have",
                    }
                ]
                focus_word = keywords[-1].capitalize() if keywords else "Faith"
                distinct_candidates = (
                    f"Walking Through Quiet Seasons With Christ: A Biblical Reflection on {focus_word}",
                    f"What Scripture Gently Teaches Your Heart About {focus_word} and God's Timing",
                    f"Resting in the Shepherd's Grace: Daily Gospel Encouragement for {focus_word}",
                )
                chosen_title = cur_title
                for cand in distinct_candidates:
                    if all(
                        compute_text_similarity(cand, str(r.get("title") or "")) < max_similarity
                        for r in recent_items
                    ):
                        chosen_title = cand
                        break
                if chosen_title != cur_title:
                    diffs.append(
                        f"`title` (làm mới chống trùng lặp): `{cur_title[:80]}` ➔ `{chosen_title}`"
                    )
                    sanitized["title"] = chosen_title
                break

    if isinstance(scenes, list) and scenes and isinstance(scenes[0], dict) and recent_items:
        cur_hook = str(scenes[0].get("text") or "").strip()
        for ref in recent_items:
            ref_h = str(ref.get("hook") or "").strip()
            if (
                len(cur_hook) >= 40
                and len(ref_h) >= 40
                and compute_text_similarity(cur_hook, ref_h) >= max(0.82, max_similarity)
            ):
                fresh_opening = (
                    "In the quiet stillness before dawn, Scripture reminds us that Jesus never leaves "
                    "a weary heart to carry life's burdens alone."
                )
                diffs.append(
                    f"`scenes[0].text` (làm mới Hook mở đầu): `{cur_hook[:75]}…` ➔ `{fresh_opening[:75]}…`"
                )
                scenes[0]["text"] = fresh_opening
                break

    return sanitized, diffs


class PrePublishPolicyGuard:
    """Two-layer Pre-Publish YPP & Demonetization Policy Guard."""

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

    async def _try_llm_targeted_rewrite(
        self,
        draft: Mapping[str, Any],
        scan_result: Mapping[str, Any],
        recent_items: Sequence[Mapping[str, str]],
    ) -> tuple[Optional[dict[str, Any]], list[str]]:
        """Ask Gemini to rewrite ONLY the flagged fields in natural reverent English."""
        if not self._has_live_llm_key():
            return None, []

        hits = scan_result.get("field_hits") or []
        if not hits:
            return None, []

        flagged_payload: dict[str, str] = {}
        scenes = draft.get("scenes") if isinstance(draft.get("scenes"), list) else []
        for h in hits:
            fname = str(h.get("field") or "")
            if fname == "title":
                flagged_payload["title"] = str(draft.get("title") or "")
            elif fname == "description":
                flagged_payload["description"] = str(draft.get("description") or "")[:900]
            elif fname == "thumbnail_prompt":
                flagged_payload["thumbnail_prompt"] = str(draft.get("thumbnail_prompt") or "")
            elif fname.startswith("scenes[") and fname.endswith("].text"):
                m = re.match(r"scenes\[(\d+)\]\.text", fname)
                if m and int(m.group(1)) < len(scenes):
                    idx = int(m.group(1))
                    flagged_payload[fname] = str(scenes[idx].get("text") or "")
            elif fname.startswith("scenes[") and fname.endswith("].image_prompt"):
                m = re.match(r"scenes\[(\d+)\]\.image_prompt", fname)
                if m and int(m.group(1)) < len(scenes):
                    idx = int(m.group(1))
                    flagged_payload[fname] = str(scenes[idx].get("image_prompt") or "")

        if not flagged_payload:
            return None, []

        recent_titles_preview = [
            str(r.get("title") or "")[:90] for r in list(recent_items)[:6] if r.get("title")
        ]
        prompt = (
            "You are a YouTube Partner Program (YPP) Compliance Editor for an English Christ-centered "
            "devotional channel ('Divine Wisdom Daily').\n"
            "Rewrite ONLY the flagged fields below to eliminate YouTube demonetization / YPP risks while "
            "preserving 100% pure natural English and warm, reverent Biblical encouragement:\n"
            "1. Replace any medical/physical disease cure claims with spiritual peace, comfort, and prayer in Christ (never claim prayer replaces doctors/medicine).\n"
            "2. Replace any graphic blood/gore/torture wording with reverent, sunlit, non-graphic Cross of Calvary / Biblical light imagery.\n"
            "3. Replace any superstitious curse-bait ('skip and be cursed', 'type amen for money') with a gentle, voluntary invitation to pray.\n"
            "4. If `title` was flagged for similarity, craft a fresh, distinct Christ-centered English title clearly different from recent titles.\n\n"
            f"Recent titles to stay distinct from: {recent_titles_preview}\n"
            f"Detected policy flags: {scan_result.get('flags')}\n"
            f"Flagged fields to rewrite: {flagged_payload}\n\n"
            "Return ONLY valid JSON with key `rewritten_fields` mapping the exact same field keys to their safe pure-English replacements."
        )
        try:
            resp = await self._get_llm().generate_json(
                prompt,
                temperature=0.25,
                max_tokens=900,
            )
            rw_map = resp.get("rewritten_fields")
            if not isinstance(rw_map, Mapping) or not rw_map:
                return None, []

            updated = copy.deepcopy(dict(draft))
            diffs: list[str] = []
            upd_scenes = updated.get("scenes") if isinstance(updated.get("scenes"), list) else []

            for fkey, new_val_raw in rw_map.items():
                new_val = str(new_val_raw or "").strip()
                if not new_val:
                    continue
                if fkey in ("title", "description", "thumbnail_prompt"):
                    old_val = str(updated.get(fkey) or "")
                    if old_val and new_val != old_val:
                        updated[fkey] = new_val
                        diffs.append(f"`{fkey}`: `{old_val[:90]}` ➔ `{new_val[:90]}`")
                else:
                    m_txt = re.match(r"scenes\[(\d+)\]\.(text|image_prompt)", str(fkey))
                    if m_txt:
                        s_idx = int(m_txt.group(1))
                        s_attr = m_txt.group(2)
                        if s_idx < len(upd_scenes) and isinstance(upd_scenes[s_idx], dict):
                            old_val = str(upd_scenes[s_idx].get(s_attr) or "")
                            if old_val and new_val != old_val:
                                upd_scenes[s_idx][s_attr] = new_val
                                diffs.append(f"`{fkey}`: `{old_val[:90]}` ➔ `{new_val[:90]}`")
            return updated, diffs
        except Exception as exc:
            logger.debug("Policy guard LLM targeted rewrite fallback to deterministic: %s", exc)
            return None, []

    async def audit_and_sanitize_draft(
        self,
        draft: Mapping[str, Any],
        *,
        job_id: str = "manual_check",
        stage: str = "pre_render",
        channel_id: Optional[int] = None,
        recent_items_override: Optional[Sequence[Mapping[str, str]]] = None,
        use_llm: bool = True,
        persist_log: bool = True,
    ) -> dict[str, Any]:
        """Audit a storyboard/upload draft and auto-sanitize moderate YPP hazards if enabled."""
        base_copy = copy.deepcopy(dict(draft))

        if not self.settings.policy_guard_enabled:
            return {
                "status": "PASS",
                "badge_vi": STATUS_BADGES_VI["PASS"],
                "flags": [],
                "flag_codes": [],
                "rewritten": False,
                "diffs": [],
                "sanitized_draft": base_copy,
                "ai_disclosure_required": True,
                "max_similarity": 0.0,
                "matched_similar_title": "",
                "summary_vi": "Policy Guard đang tắt cấu hình — bỏ qua kiểm duyệt.",
            }

        if recent_items_override is not None:
            recent_items = list(recent_items_override)
        else:
            try:
                excl_id = (
                    job_id
                    if job_id not in ("manual_check", "pre_upload", "")
                    else None
                )
                recent_items = await self.db.list_recent_titles_and_hooks_for_similarity(
                    channel_id=channel_id,
                    exclude_job_id=excl_id,
                    limit=15,
                )
                if stage == "pre_upload" and excl_id is None:
                    recent_items = [
                        r for r in recent_items if r.get("source") == "youtube_videos"
                    ]
            except Exception as db_exc:
                logger.debug("Similarity lookup skipped: %s", db_exc)
                recent_items = []

        max_sim = float(self.settings.policy_guard_max_similarity)
        initial_scan = run_deterministic_policy_scan(
            base_copy,
            recent_items=recent_items,
            max_similarity=max_sim,
        )

        # Clean Fast-Path: 0 flags -> PASS without modifying a single character of the draft!
        if not initial_scan["flags"]:
            summary_vi = (
                f"Đã vượt qua 4 lớp kiểm duyệt YPP & chống trùng lặp "
                f"(độ tương đồng tiêu đề cao nhất: `{initial_scan['max_similarity'] * 100:.0f}%` < `{max_sim * 100:.0f}%`)."
            )
            verdict = {
                "status": "PASS",
                "badge_vi": STATUS_BADGES_VI["PASS"],
                "flags": [],
                "flag_codes": [],
                "rewritten": False,
                "diffs": [],
                "sanitized_draft": base_copy,
                "ai_disclosure_required": True,
                "max_similarity": initial_scan["max_similarity"],
                "matched_similar_title": initial_scan["matched_similar_title"],
                "summary_vi": summary_vi,
            }
            if persist_log:
                await self._safe_log(job_id, stage, verdict)
            return verdict

        # Critical Hazard (e.g. self-harm) or Auto-Rewrite Disabled -> BLOCKED
        if initial_scan["critical"] or not self.settings.policy_guard_auto_rewrite:
            reason_note = (
                "Phát hiện rủi ro chính sách nghiêm trọng không thể tự động viết lại."
                if initial_scan["critical"]
                else "Phát hiện rủi ro YPP và chế độ tự làm sạch (POLICY_GUARD_AUTO_REWRITE) đang tắt."
            )
            verdict = {
                "status": "BLOCKED",
                "badge_vi": STATUS_BADGES_VI["BLOCKED"],
                "flags": initial_scan["flags"],
                "flag_codes": initial_scan["flag_codes"],
                "rewritten": False,
                "diffs": [],
                "sanitized_draft": base_copy,
                "ai_disclosure_required": True,
                "max_similarity": initial_scan["max_similarity"],
                "matched_similar_title": initial_scan["matched_similar_title"],
                "summary_vi": reason_note,
            }
            if persist_log:
                await self._safe_log(job_id, stage, verdict)
            return verdict

        # Moderate Rewritable Hazards: Run optional targeted LLM rewrite + deterministic safety net
        working_draft = base_copy
        collected_diffs: list[str] = []

        if use_llm:
            llm_draft, llm_diffs = await self._try_llm_targeted_rewrite(
                working_draft, initial_scan, recent_items
            )
            if llm_draft is not None:
                working_draft = llm_draft
                collected_diffs.extend(llm_diffs)

        # Deterministic pass guarantees 100% of regex triggers & high-similarity collisions are resolved
        post_llm_scan = run_deterministic_policy_scan(
            working_draft,
            recent_items=recent_items,
            max_similarity=max_sim,
        )
        if post_llm_scan["flags"]:
            working_draft, det_diffs = apply_deterministic_safe_rewrite(
                working_draft,
                recent_items=recent_items,
                max_similarity=max_sim,
            )
            collected_diffs.extend(det_diffs)

        final_scan = run_deterministic_policy_scan(
            working_draft,
            recent_items=recent_items,
            max_similarity=max_sim,
        )

        if final_scan["flags"]:
            verdict = {
                "status": "BLOCKED",
                "badge_vi": STATUS_BADGES_VI["BLOCKED"],
                "flags": final_scan["flags"],
                "flag_codes": final_scan["flag_codes"],
                "rewritten": False,
                "diffs": collected_diffs,
                "sanitized_draft": base_copy,
                "ai_disclosure_required": True,
                "max_similarity": final_scan["max_similarity"],
                "matched_similar_title": final_scan["matched_similar_title"],
                "summary_vi": "Không thể làm sạch hoàn toàn rủi ro chính sách sau khi viết lại tự động — đã chặn an toàn.",
            }
        else:
            verdict = {
                "status": "SANITIZED",
                "badge_vi": STATUS_BADGES_VI["SANITIZED"],
                "flags": initial_scan["flags"],
                "flag_codes": initial_scan["flag_codes"],
                "rewritten": True,
                "diffs": collected_diffs,
                "sanitized_draft": working_draft,
                "ai_disclosure_required": True,
                "max_similarity": final_scan["max_similarity"],
                "matched_similar_title": initial_scan["matched_similar_title"],
                "summary_vi": (
                    f"Đã tự động làm sạch {len(initial_scan['flags'])} điểm nhạy cảm YPP/'vàng tiền' "
                    "sang ngôn từ & hình ảnh Kinh Thánh trang trọng, an toàn kiếm tiền."
                ),
            }

        if persist_log:
            await self._safe_log(job_id, stage, verdict)
        return verdict

    async def _safe_log(self, job_id: str, stage: str, verdict: Mapping[str, Any]) -> None:
        try:
            await self.db.insert_policy_guard_log(
                job_id=job_id,
                stage=stage,
                status=str(verdict.get("status") or "PASS"),
                flags=list(verdict.get("flags") or []),
                rewritten=bool(verdict.get("rewritten")),
                ai_disclosure_required=bool(verdict.get("ai_disclosure_required", True)),
                summary_vi=str(verdict.get("summary_vi") or ""),
            )
        except Exception as exc:
            logger.debug("Failed persisting policy_guard_log for %s: %s", job_id, exc)


async def audit_and_sanitize_draft(
    draft: Mapping[str, Any],
    job_id: str = "manual_check",
    stage: str = "pre_render",
    *,
    channel_id: Optional[int] = None,
    settings: Optional[Settings] = None,
    db: Optional[Database] = None,
    llm: Optional[LLMClient] = None,
    recent_items_override: Optional[Sequence[Mapping[str, str]]] = None,
    use_llm: bool = True,
    persist_log: bool = True,
) -> dict[str, Any]:
    """Module-level convenience entrypoint for Pre-Publish YPP & Policy Guard."""
    guard = PrePublishPolicyGuard(settings=settings, db=db, llm=llm)
    return await guard.audit_and_sanitize_draft(
        draft,
        job_id=job_id,
        stage=stage,
        channel_id=channel_id,
        recent_items_override=recent_items_override,
        use_llm=use_llm,
        persist_log=persist_log,
    )


def format_policy_guard_embed_field(report: Optional[Mapping[str, Any]]) -> tuple[str, str]:
    """Format a compact `(field_name, field_value)` pair for Discord video draft approval cards."""
    if not report:
        return (
            "🛡️ Kiểm duyệt YPP",
            "`🟢 An toàn YPP` • Nhãn công bố AI (`containsSyntheticMedia`): `Bật`",
        )

    status = str(report.get("status") or "PASS").upper()
    badge = str(report.get("badge_vi") or STATUS_BADGES_VI.get(status, STATUS_BADGES_VI["PASS"]))
    flags = list(report.get("flags") or [])
    ai_disc = "Bật tự động" if report.get("ai_disclosure_required", True) else "Không cần"

    if status == "PASS":
        sim_pct = float(report.get("max_similarity") or 0.0) * 100.0
        val = (
            f"**`{badge}`** • Trùng lặp tiêu đề: `{sim_pct:.0f}%` _(an toàn)_\n"
            f"🏷️ Công bố nội dung AI/Synthetic YouTube: **`{ai_disc}`**"
        )
    elif status == "SANITIZED":
        short_flags = "\n".join(f"• {str(f)[:160]}" for f in flags[:3])
        val = (
            f"**`{badge}`** _({len(flags)} mục đã chuyển sang văn phong Kinh Thánh an toàn)_\n"
            f"{short_flags}\n"
            f"🏷️ Công bố nội dung AI/Synthetic YouTube: **`{ai_disc}`**"
        )
    else:
        short_flags = "\n".join(f"• {str(f)[:180]}" for f in flags[:3])
        val = f"**`{badge}`**\n{short_flags}"

    return ("🛡️ Kiểm duyệt YPP & Chống Vàng Tiền", val[:1020])


def build_policy_check_embed(
    verdict: Mapping[str, Any],
    *,
    original_title: str,
    original_content: str = "",
) -> discord.Embed:
    """Render `/policy-check` interactive test result Embed (`🟢 / 🟡 / 🔴` + safe rewrite)."""
    status = str(verdict.get("status") or "PASS").upper()
    badge = str(verdict.get("badge_vi") or STATUS_BADGES_VI.get(status, STATUS_BADGES_VI["PASS"]))
    color_map = {
        "PASS": STUDIO_COLOR_EMERALD,
        "SANITIZED": STUDIO_COLOR_GOLD,
        "BLOCKED": STUDIO_COLOR_RED,
    }
    color = color_map.get(status, STUDIO_COLOR_GOLD)

    embed = discord.Embed(
        title=f"🛡️ Kết Quả Kiểm Duyệt YPP Trước Xuất Bản: {badge}",
        description=str(verdict.get("summary_vi") or ""),
        color=discord.Color(color),
        timestamp=datetime.now(timezone.utc),
    )
    input_preview = f"**Tiêu đề:** `{original_title[:180]}`"
    if original_content.strip():
        input_preview += f"\n**Nội dung / Prompt:** _{original_content.strip()[:360]}_"
    embed.add_field(
        name="📥 Bản thảo kiểm tra",
        value=input_preview[:1020],
        inline=False,
    )

    flags = list(verdict.get("flags") or [])
    if flags:
        embed.add_field(
            name=f"⚠️ Phát hiện {len(flags)} điểm rủi ro YPP / Vàng tiền",
            value="\n".join(f"• {str(f)[:240]}" for f in flags[:5])[:1020],
            inline=False,
        )

    sanitized = verdict.get("sanitized_draft") or {}
    if status == "SANITIZED" and isinstance(sanitized, Mapping):
        new_title = str(sanitized.get("title") or original_title)
        scenes = sanitized.get("scenes") or []
        new_body = ""
        if isinstance(scenes, list) and scenes and isinstance(scenes[0], Mapping):
            new_body = str(scenes[0].get("text") or "")
        rewrite_val = f"**Tiêu đề an toàn:** `{new_title[:200]}`"
        if new_body:
            rewrite_val += f"\n**Nội dung an toàn:** _{new_body[:420]}_"
        embed.add_field(
            name="✨ Bản viết lại chuẩn YPP (100% Tiếng Anh trang trọng)",
            value=rewrite_val[:1020],
            inline=False,
        )

    ai_flag = "Bật (`containsSyntheticMedia = True`)" if verdict.get("ai_disclosure_required", True) else "Tắt"
    embed.add_field(
        name="🏷️ Nhãn công bố AI & Độ tương đồng",
        value=(
            f"• **Độ tương đồng cao nhất với 15 video gần đây:** `{float(verdict.get('max_similarity') or 0.0) * 100:.0f}%`\n"
            f"• **Công bố AI khi đăng YouTube:** `{ai_flag}`"
        ),
        inline=False,
    )
    embed.set_footer(text=f"{STUDIO_FOOTER_TEXT} • Lệnh /policy-check")
    return embed

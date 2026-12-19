"""Pluggable async LLM client supporting Google Gemini (default) and OpenAI.

Hardened for Mobile-Lite v1.2:
  - Module-level timestamp pacing lock enforcing `LLM_MIN_DELAY_SEC` (default 3.0s)
    between consecutive LLM calls (prevents rapid-fire chapter 429 bursts).
  - Automatic anti-429 / 503 retry via `retry_utils.async_retry` (up to 4 retries,
    honoring Gemini `retryDelay` / `Retry-After` or backing off 8s -> 16s -> 32s -> 45s).
  - Automatic Gemini model fallback chain when primary model still exhausts quota
    (`GEMINI_MODEL` -> `gemini-3.5-flash-lite` -> `gemini-2.5-flash`).
  - Live `on_wait` callback integration for Discord Thread progress updates.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Mapping
from typing import Any, Literal, Optional

from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI

from src.config import Settings, get_settings
from src.integrations.retry_utils import (
    WaitCallback,
    async_retry,
    extract_exception_http_context,
)

logger = logging.getLogger(__name__)

_LLM_PACING_LOCK = asyncio.Lock()
_LAST_LLM_CALL_TS: float = 0.0

GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
)

IdeaFormatMode = Literal["MIXED", "SHORTS", "LONG_FORM"]

FAITH_ANCHOR_KEYWORDS_RE = re.compile(
    r"\b(?:"
    r"jesus|christ|christ's|god|god's|lord|lord's|bible|biblical|scriptures?|"
    r"psalms?|gospels?|pray(?:er|ers|ing)?|heaven(?:ly)?|grace|savior|saviour|"
    r"cross|christian|amen"
    r")\b",
    re.IGNORECASE,
)

_HOOK_STAGE_DIRECTION_BRACKETS_RE = re.compile(
    r"(?:\[\s*(?:visual|audio|music|scene|camera|sfx|b-roll)[^\]]*\]"
    r"|\(\s*(?:visual|audio|music|scene|camera|sfx|b-roll)[^)]*\))",
    re.IGNORECASE,
)
_HOOK_TRAILING_VISUAL_CUE_RE = re.compile(
    r"(?:\s*[+|•—–-]+\s*(?:visual|audio|music|scene|camera|sfx)\s*:[\s\S]*$"
    r"|[,.]?\s*\b(?:set against|over a backdrop of|accompanied by soft|visual\s*:|audio\s*:|music\s*:)[\s\S]*$)",
    re.IGNORECASE,
)


def has_faith_anchor(text: str) -> bool:
    """Return True if `text` contains at least one explicit Christ-centered / Biblical faith keyword."""
    return bool(FAITH_ANCHOR_KEYWORDS_RE.search(str(text or "")))


def sanitize_spoken_hook_only(raw_hook: str) -> str:
    """Ensure `hook` contains strictly spoken words only (strip camera/visual/music stage cues)."""
    cleaned = str(raw_hook or "").strip()
    if not cleaned:
        return ""
    cleaned = _HOOK_STAGE_DIRECTION_BRACKETS_RE.sub(" ", cleaned)
    cleaned = _HOOK_TRAILING_VISUAL_CUE_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" +|•—–-,")
    return cleaned


def build_christ_centered_niche_mandate(
    core_niche: str,
    *,
    persona: str = "",
    winning_videos: Optional[list[str]] = None,
    for_shorts: bool = False,
) -> str:
    """Build the hard Christ-centered niche & anti-secular-drift prompt block."""
    persona_line = f"\n- Channel Persona & Voice: {persona}" if persona.strip() else ""
    hashtags_rule = (
        "\n- SHORTS FAITH HASHTAGS: Include Christ-centered hashtags naturally (e.g., `#jesus #god #faith #shorts #christian` or `#prayer #amen #shorts`)."
        if for_shorts
        else ""
    )
    anchors_section = ""
    if winning_videos:
        joined_anchors = "\n".join(winning_videos[:15])
        anchors_section = (
            "\n[CHANNEL IDENTITY & WINNING PAST VIDEOS — STAY IN THIS EXACT NICHE]\n"
            f"{joined_anchors}\n"
            "Analyze the exact spiritual niche, audience, and phrasing of these published videos. "
            "Stay strictly aligned with this Christ-centered Christian identity while offering a fresh angle.\n"
        )

    return (
        f"{anchors_section}"
        "\nHARD CHRIST-CENTERED NICHE RULES (`REQUIRED_FAITH_ANCHOR=true`):\n"
        f"- Core Channel Niche: {core_niche}{persona_line}\n"
        "- Every single idea, chapter, and spoken narration MUST explicitly center on **Jesus Christ, God, Christian prayer, God's promises, or Biblical teachings** "
        "(e.g., Jesus's promises in dark valleys, trusting God's timing, praying when overwhelmed, finding your true identity in Christ, comforting lessons from Scripture, Psalms, and the Gospels).\n"
        "- FORBIDDEN SECULAR DRIFT: NEVER generate generic secular psychology, stoicism, productivity self-help, or vague 'universe / energy / rebuilding self-worth' topics that omit Jesus Christ and God.\n"
        "- MANDATORY FAITH ANCHOR: At least 1 explicit faith anchor (`Jesus`, `Christ`, `God`, `Lord`, `Bible`, `Scripture`, `Prayer`, `Psalm`, or `Gospel`) MUST appear naturally in the `title` or core `angle`, and resonate clearly throughout the spoken narration."
        f"{hashtags_rule}\n"
    )

DEFAULT_SHARP_VISUAL_STYLE_SHORT = (
    "reverent classical Christian realism, radiant golden-hour divine lighting, "
    "wide and medium-wide cinematic composition, deep depth of field f/8, "
    "sharp focus from foreground to background, rich historical biblical and natural textures, "
    "no text, no watermark"
)

DEFAULT_SHARP_VISUAL_STYLE_LONG = (
    "widescreen 16:9 reverent classical Christian realism and radiant oil-painting golden lighting, "
    "wide and medium-wide establishing shots, deep depth of field f/8, "
    "sharp focus edge to edge, rich historical biblical and natural textures, "
    "serene uplifting atmosphere, no text, no watermark"
)

SACRED_VISUAL_MOTIF_RE = re.compile(
    r"\b(?:"
    r"jesus|christ|savior|saviour|messiah|good\s+shepherd|shepherd|"
    r"cross|calvary|crucifix|holy\s+bible|bible|scriptures?|ancient\s+scroll|"
    r"cathedral|chapel|altar|stained[\s-]*glass|galilee|jerusalem|judea|damascus|"
    r"apostles?|disciples?|ancient\s+(?:biblical|stone|cobblestone|dusty|wooden\s+boat|courtyard)|"
    r"flowing\s+(?:warm\s+)?white\s+(?:and\s+(?:soft\s+)?beige\s+)?robes?|white\s+robes?"
    r")\b",
    re.IGNORECASE,
)


def is_sacred_christian_visual(prompt: str) -> bool:
    """Return True if an `image_prompt` explicitly depicts Jesus Christ, the Cross, the Bible, or historical Biblical imagery."""
    return bool(SACRED_VISUAL_MOTIF_RE.search(str(prompt or "")))


VISUAL_DIRECTION_AND_BAN_LIST = """SACRED CHRIST-CENTERED VISUAL MIX & SAFETY GUARDRAILS (MANDATORY FOR ALL `image_prompt`, `thumbnail_prompt`, AND `visual_style` FIELDS):
1. MANDATORY SACRED QUOTA (`>= 50%` OF ALL SCENES + THUMBNAIL + SCENE 1):
   - At least **50% of all scenes** — INCLUDING **Scene 1 (`scenes[0]`)** AND the **`thumbnail_prompt`** — MUST depict explicit, reverent Christian / Biblical imagery matching the spoken narration!
   - NEVER output more than **2 pure nature landscape scenes in a row**; weave sacred Christ-centered visuals throughout every chapter.
2. ALLOWED & ENCOURAGED SACRED MOTIFS (Cinematic Classical Realism / Radiant Oil-Painting Lighting, Wide or Medium-Wide f/8 Sharp Shots):
   - **Jesus Christ**: Jesus Christ in flowing warm white and soft beige robes standing peacefully in golden sunlight on a hillside or by the calm Sea of Galilee; Jesus as the Good Shepherd in a sunlit green meadow; Jesus walking along an ancient dusty golden stone path radiating warmth, peace, and compassion (use wide, medium-wide, or three-quarter cinematic framing — avoid extreme close-ups of hands/fingers).
   - **The Cross & Calvary**: Weathered wooden Cross standing tall on a sunlit ridge or Calvary hill against dramatic golden sunrise clouds and radiant divine light rays.
   - **Scripture & Worship**: Open leather-bound Holy Bible resting on an ancient carved wooden table bathed in golden sunbeams; warm sunlit stone cathedral or chapel interior with a glowing wooden cross at the altar and stained-glass sunbeams.
   - **Historical Biblical Accuracy**: Whenever narration mentions Damascus Road, Galilee, Jerusalem, Judea, wilderness, or Biblical figures (Peter, Paul, David, Moses), depict **ancient dusty dirt/stone biblical paths, ancient wooden fishing boats on the Sea of Galilee, olive groves, or ancient Jerusalem stone courtyards** — NEVER modern paved asphalt roads with painted yellow traffic lines, highways, streetlights, or modern classrooms!
   - **Complementary Nature Scenes (<= 50% of scenes)**: Sunlit alpine valleys, crystal mountain lakes, misty sunrise pine forests, glowing golden clouds, serene streams — all with deep `f/8` edge-to-edge sharp focus.
3. HARD SAFETY BANS — STILL STRICTLY FORBIDDEN:
   - NO hands/anatomy close-ups: NEVER write close-ups of human hands, fingers, palms, wrists, holding small objects up close, or extreme close-up faces.
   - NO heavy blur or macro bokeh: NEVER use `macro`, `extreme close-up`, `shallow depth of field`, `heavy bokeh`, `bokeh`, `out of focus`, `soft focus`, or blurry frames.
   - NO creepy / horror dark imagery: NEVER describe horror ghosts in white dresses with dark hair covering their face, creepy dark rooms, nightmares, floating doors in pitch darkness, or eerie horror lighting."""


def build_visual_guardrails_block(*, emphasize_scene_1_hook: bool = True) -> str:
    """Return the mandatory `SACRED CHRIST-CENTERED VISUAL MIX & SAFETY GUARDRAILS` block."""
    if emphasize_scene_1_hook:
        return (
            VISUAL_DIRECTION_AND_BAN_LIST
            + "\n   - SCENE 1 (`scenes[0]`) & THUMBNAIL GOLDEN RULE: Open Scene 1 with an awe-inspiring, sharp `f/8` Christ-centered visual (e.g., Jesus Christ in warm white robes on a sunlit hillside/shore at golden dawn, or the wooden Cross on a radiant sunrise ridge) — welcoming, reverent, and high-retention."
        )
    return (
        VISUAL_DIRECTION_AND_BAN_LIST
        + "\n   - Ensure at least HALF of the scenes in this chapter depict Jesus Christ, the Cross, the Holy Bible, or authentic ancient Biblical settings (never >2 pure nature landscapes in a row)."
    )


LONG_FORM_SPIRITUAL_PHASES: tuple[tuple[str, str], ...] = (
    (
        "Phase 1 — Opening Hook & Real Human Struggle",
        "Meet the viewer directly in their unspoken burden, grief, or exhaustion and bring it honestly into the presence of Jesus Christ.",
    ),
    (
        "Phase 2 — Biblical Narrative & Parable Deep-Dive",
        "Immerse the listener in a vivid, historically grounded Scripture account, Gospel encounter, Psalm, or parable of Jesus with contemplative detail.",
    ),
    (
        "Phase 3 — Gospel Truth & Jesus's Unshakable Promise",
        "Unpack the eternal truth of Christ's grace, the Cross of Calvary, and God's faithful character when human strength runs dry.",
    ),
    (
        "Phase 4 — Practical Daily Surrender & Faith Application",
        "Guide the believer gently on how to live out this trust daily — releasing control, forgiving, waiting in hope, and walking step-by-step with the Lord.",
    ),
    (
        "Phase 5 — Extended Guided Closing Prayer & Blessing",
        "Lead the listener line-by-line through an unhurried, deeply comforting Christian prayer and pastoral blessing in Jesus's name.",
    ),
)

_BIBLICAL_MEMORY_MOTIF_RE = re.compile(
    r"\b(?:"
    r"(?:psalms?|matthew|mark|luke|john|acts|romans|corinthians|galatians|ephesians|"
    r"philippians|colossians|thessalonians|timothy|hebrews|james|peter|isaiah|jeremiah|"
    r"lamentations|ezekiel|daniel|genesis|exodus|joshua|ruth|samuel|kings|proverbs|ecclesiastes)"
    r"(?:\s+\d+(?::\d+(?:-\d+)?)?)?"
    r"|david|moses|elijah|paul|job|abraham|joseph|mary|martha|lazarus|gideon|daniel"
    r"|galilee|calvary|gethsemane|jerusalem|jordan|damascus|bethlehem|red\s+sea"
    r"|good\s+shepherd|shepherd|prodigal|mustard\s+seed|anchor|furnace|potter|wilderness|"
    r"olive\s+grove|stormy\s+sea|stilled\s+the\s+storm|living\s+water|bread\s+of\s+life|true\s+vine"
    r")\b",
    re.IGNORECASE,
)


def assign_long_form_chapter_phase(
    chapter_index: int, total_chapters: int
) -> tuple[str, str]:
    """Map `chapter_index` (`1..total_chapters`) onto the 5 progressive LONG_FORM spiritual arc phases."""
    total = max(2, int(total_chapters))
    idx = max(1, min(int(chapter_index), total))
    if idx == 1:
        return LONG_FORM_SPIRITUAL_PHASES[0]
    if idx == total:
        return LONG_FORM_SPIRITUAL_PHASES[4]

    middle_pos = idx - 2
    middle_span = max(1, total - 2)
    # Progress monotonically across Phases 2, 3, and 4
    phase_slot = min(2, int((middle_pos * 3) / middle_span))
    return LONG_FORM_SPIRITUAL_PHASES[1 + phase_slot]


def plan_long_form_chapter_budget(
    target_minutes: float,
    *,
    wpm: int = 142,
    scene_words_min: int = 65,
    scene_words_max: int = 85,
) -> dict[str, Any]:
    """Scale chapters (`5–10`) and scene counts (`18–33` scenes @ `65–85` words/scene) dynamically from `target_minutes`."""
    mins = max(3.5, float(target_minutes))
    if mins <= 6.2:
        scene_counts = [3, 3, 4, 3, 3]  # 5 chapters, 16 scenes (<7 min custom fallback)
    elif mins <= 7.6:
        scene_counts = [4, 4, 3, 4, 3]  # 5 chapters, 18 scenes (~7 min)
    elif mins <= 8.5:
        scene_counts = [4, 3, 3, 4, 3, 3]  # 6 chapters, 20 scenes (~8 min)
    elif mins <= 9.5:
        scene_counts = [4, 4, 3, 4, 3, 3]  # 6 chapters, 21 scenes (~9 min)
    elif mins <= 10.6:
        scene_counts = [4, 3, 3, 4, 3, 3, 3]  # 7 chapters, 23 scenes (~10 min)
    elif mins <= 11.5:
        scene_counts = [4, 3, 4, 3, 4, 3, 3]  # 7 chapters, 24 scenes (~11 min)
    elif mins <= 12.5:
        scene_counts = [4, 4, 3, 4, 3, 4, 3]  # 7 chapters, 25 scenes (~12 min -> ~1,750 words)
    elif mins <= 13.5:
        scene_counts = [4, 3, 4, 3, 4, 3, 4, 3]  # 8 chapters, 28 scenes (~13 min)
    elif mins <= 14.5:
        scene_counts = [4, 3, 3, 4, 3, 3, 4, 3, 3]  # 9 chapters, 30 scenes (~14 min)
    else:
        scene_counts = [4, 3, 3, 3, 3, 3, 4, 3, 3, 3]  # 10 chapters, 32 scenes (~15 min)

    w_min = max(45, int(scene_words_min))
    w_max = max(w_min + 10, int(scene_words_max))
    return {
        "num_chapters": len(scene_counts),
        "scene_counts": scene_counts,
        "total_scenes": sum(scene_counts),
        "min_scenes_per_chapter": 3,
        "max_scenes_per_chapter": 4,
        "scene_words_min": w_min,
        "scene_words_max": w_max,
        "target_words": int(round(mins * max(100, int(wpm)))),
    }


def summarize_chapter_for_rolling_memory(
    *,
    chapter_index: int,
    chapter_title: str,
    phase_name: str,
    chapter_summary: str,
    scene_texts: list[str],
) -> str:
    """Build a compact anti-repetition memory entry (`covered_points`) from a completed chapter."""
    combined_text = " ".join(str(t or "").strip() for t in scene_texts if str(t or "").strip())
    motifs: list[str] = []
    seen_low: set[str] = set()
    for m in _BIBLICAL_MEMORY_MOTIF_RE.finditer(combined_text):
        tok = re.sub(r"\s+", " ", m.group(0)).strip()
        low = tok.lower()
        if low not in seen_low:
            seen_low.add(low)
            motifs.append(tok)
        if len(motifs) >= 8:
            break

    first_sent = ""
    last_sent = ""
    if scene_texts:
        first_parts = re.split(r"(?<=[.!?])\s+", scene_texts[0].strip())
        if first_parts:
            first_sent = first_parts[0][:110]
        last_parts = re.split(r"(?<=[.!?])\s+", scene_texts[-1].strip())
        if last_parts:
            last_sent = last_parts[-1][:110]

    motif_str = ", ".join(motifs) if motifs else "general devotional reflection"
    sum_snip = re.sub(r"\s+", " ", chapter_summary).strip()[:135]
    return (
        f"- Chapter {chapter_index} (\"{chapter_title}\" | {phase_name}): {sum_snip} | "
        f"Scripture/metaphors already used: [{motif_str}] | "
        f"Opened: \"{first_sent}\" -> Closed: \"{last_sent}\""
    )


def format_rolling_chapter_memory_block(
    covered_points: list[str],
    *,
    next_phase_name: str,
    next_phase_goal: str,
) -> str:
    """Format the `[ROLLING CHAPTER MEMORY]` anti-repetition prompt block for Step 1B."""
    if not covered_points:
        return (
            f"\nCURRENT SPIRITUAL ARC PHASE: **{next_phase_name}**\n"
            f"- Phase Mission: {next_phase_goal}\n"
        )
    joined_points = "\n".join(covered_points)
    return (
        f"\nCURRENT SPIRITUAL ARC PHASE: **{next_phase_name}**\n"
        f"- Phase Mission: {next_phase_goal}\n"
        "\n[ROLLING CHAPTER MEMORY — ALREADY COVERED IN PRIOR CHAPTERS]\n"
        f"{joined_points}\n"
        "CRITICAL ANTI-REPETITION RULE: Do NOT repeat metaphors, Bible verses, parables, opening hooks, or points already covered in earlier chapters above; progress the spiritual arc forward into this chapter's distinct phase.\n"
    )


def normalize_idea_format_mode(raw: Optional[str]) -> IdeaFormatMode:
    """Normalize user/button format string into `'MIXED'`, `'SHORTS'`, or `'LONG_FORM'`."""
    val = (raw or "MIXED").strip().upper().replace("-", "_")
    if val in ("SHORTS", "SHORT"):
        return "SHORTS"
    if val in ("LONG_FORM", "LONGFORM", "LONG"):
        return "LONG_FORM"
    return "MIXED"


async def _respect_llm_pacing(min_delay_sec: float) -> None:
    """Enforce `LLM_MIN_DELAY_SEC` spacing between consecutive LLM API requests."""
    global _LAST_LLM_CALL_TS
    if min_delay_sec <= 0:
        return
    async with _LLM_PACING_LOCK:
        now = time.monotonic()
        if _LAST_LLM_CALL_TS > 0.0:
            elapsed = now - _LAST_LLM_CALL_TS
            if elapsed < min_delay_sec:
                await asyncio.sleep(min_delay_sec - elapsed)
        _LAST_LLM_CALL_TS = time.monotonic()


def _mark_llm_call_completed() -> None:
    """Record completion timestamp so the next call waits full `LLM_MIN_DELAY_SEC`."""
    global _LAST_LLM_CALL_TS
    _LAST_LLM_CALL_TS = max(_LAST_LLM_CALL_TS, time.monotonic())


def _extract_balanced_json_object(raw_text: str) -> str:
    """Strip markdown code fences and isolate the outermost JSON object if needed."""
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw_text.strip(),
        flags=re.IGNORECASE,
    ).strip()
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class LLMClientError(RuntimeError):
    """Raised when LLM configuration is missing or generation fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        raw_payload: Optional[str] = None,
        headers: Optional[Mapping[str, Any]] = None,
        api_name: str = "LLM API",
        endpoint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.raw_payload = raw_payload
        self.headers = headers
        self.api_name = api_name
        self.endpoint = endpoint


class LLMClient:
    """Unified async text/JSON generator over Google Gemini and OpenAI."""

    def __init__(
        self,
        *,
        provider: Optional[Literal["gemini", "openai"]] = None,
        model: Optional[str] = None,
        settings: Optional[Settings] = None,
        on_wait: Optional[WaitCallback] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.on_wait = on_wait
        self.provider: Literal["gemini", "openai"] = (
            provider or self.settings.llm_provider
        )
        self.last_model_used: str = ""
        self.total_rate_limit_retries: int = 0

        if self.provider == "gemini":
            self.model = (model or self.settings.gemini_model).strip()
            self._api_key = self.settings.gemini_api_key.strip()
        elif self.provider == "openai":
            self.model = (model or self.settings.openai_model).strip()
            self._api_key = self.settings.openai_api_key.strip()
        else:
            raise LLMClientError(
                f"Unsupported LLM_PROVIDER '{self.provider}'. Expected 'gemini' or 'openai'."
            )

    def _require_api_key(self) -> str:
        if not self._api_key:
            env_name = (
                "GEMINI_API_KEY" if self.provider == "gemini" else "OPENAI_API_KEY"
            )
            raise LLMClientError(
                f"{env_name} is not set in .env (active LLM_PROVIDER={self.provider}).",
                status_code=401,
                api_name=f"{self.provider.upper()} LLM",
            )
        return self._api_key

    def _gemini_model_chain(self) -> list[str]:
        """Return deduplicated model fallback chain: primary -> gemini-3.5-flash-lite -> gemini-2.5-flash."""
        chain: list[str] = []
        for candidate in (self.model, *GEMINI_FALLBACK_MODELS):
            clean = candidate.replace("models/", "").strip()
            if clean and clean not in chain:
                chain.append(clean)
        return chain

    @staticmethod
    def _is_permanent_model_skip(status_code: Optional[int], combined_text: str) -> bool:
        """Detect errors where retrying the SAME model is futile (404 or hard 0-quota)."""
        if status_code in (400, 401, 403, 404):
            return True
        low = combined_text.lower()
        if status_code == 429 and ("limit: 0" in low or "plan and billing details" in low):
            return True
        return False

    async def _call_gemini_single_model(
        self,
        *,
        api_key: str,
        model_name: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        max_tokens: int,
        on_wait: Optional[WaitCallback],
    ) -> str:
        config = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        endpoint = (
            f"generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        )

        async def _once() -> str:
            await _respect_llm_pacing(self.settings.llm_min_delay_sec)
            try:
                try:
                    client = genai.Client(api_key=api_key)
                    response = await client.aio.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=config,
                    )
                except Exception as primary_exc:
                    if api_key.startswith("AQ.") and "API_KEY_INVALID" in str(primary_exc):
                        v_client = genai.Client(vertexai=True, api_key=api_key)
                        response = await v_client.aio.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=config,
                        )
                    else:
                        raise
            except Exception as exc:
                _mark_llm_call_completed()
                code, headers, _ = extract_exception_http_context(exc)
                raw_body = getattr(exc, "details", None) or getattr(exc, "body", None)
                payload_str = (
                    json.dumps(raw_body, ensure_ascii=False)
                    if isinstance(raw_body, (dict, list))
                    else (str(raw_body) if raw_body else str(exc))
                )
                raise LLMClientError(
                    f"GEMINI request failed ({model_name}): {exc}",
                    status_code=code,
                    raw_payload=payload_str,
                    headers=headers,
                    api_name=f"GEMINI ({model_name})",
                    endpoint=endpoint,
                ) from exc

            _mark_llm_call_completed()
            text = (response.text or "").strip()
            if not text:
                raise LLMClientError(
                    f"Gemini ({model_name}) returned an empty response.",
                    status_code=502,
                    api_name=f"GEMINI ({model_name})",
                    endpoint=endpoint,
                )
            return text

        def _should_retry(
            exc: BaseException,
            status_code: Optional[int],
            combined_text: str,
        ) -> bool:
            if self._is_permanent_model_skip(status_code, combined_text):
                return False
            if status_code in (429, 500, 502, 503, 504):
                return True
            low = combined_text.lower()
            return any(
                k in low
                for k in (
                    "resource_exhausted",
                    "too many requests",
                    "unavailable",
                    "timed out",
                    "timeout",
                    "connection",
                )
            )

        def _count_retry(_attempt: int, status_code: Optional[int], _reason: str) -> None:
            if status_code in (429, 402):
                self.total_rate_limit_retries += 1

        return await async_retry(
            _once,
            max_retries=4,
            base_delay=8.0,
            max_wait=47.0,
            backoff_delays=(8.0, 16.0, 32.0, 45.0),
            should_retry=_should_retry,
            on_wait=on_wait,
            on_retry_count=_count_retry,
            operation_name=f"Gemini ({model_name})",
        )

    async def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        on_wait: Optional[WaitCallback] = None,
    ) -> str:
        """Generate plain text completion asynchronously with pacing, retry & model fallback."""
        if not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        api_key = self._require_api_key()
        wait_cb = on_wait or self.on_wait

        if self.provider == "gemini":
            models = self._gemini_model_chain()
            last_error: Optional[LLMClientError] = None
            for idx, model_name in enumerate(models):
                try:
                    result = await self._call_gemini_single_model(
                        api_key=api_key,
                        model_name=model_name,
                        prompt=prompt,
                        system_instruction=system_instruction,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        on_wait=wait_cb,
                    )
                    self.last_model_used = model_name
                    return result
                except LLMClientError as exc:
                    last_error = exc
                    # Never cascade on invalid API key (401)
                    if exc.status_code == 401 or "api_key_invalid" in str(exc).lower():
                        raise
                    if idx < len(models) - 1:
                        next_model = models[idx + 1]
                        logger.warning(
                            "Gemini model '%s' failed after retries (HTTP %s) -> falling back to '%s'",
                            model_name,
                            exc.status_code,
                            next_model,
                        )
                        continue
                    raise
            assert last_error is not None
            raise last_error

        # OpenAI provider wrapped in pacing + async_retry
        endpoint = "api.openai.com/v1/chat/completions"

        async def _call_openai() -> str:
            await _respect_llm_pacing(self.settings.llm_min_delay_sec)
            try:
                async with AsyncOpenAI(api_key=api_key) as client:
                    messages: list[dict[str, str]] = []
                    if system_instruction:
                        messages.append({"role": "system", "content": system_instruction})
                    messages.append({"role": "user", "content": prompt})

                    completion = await client.chat.completions.create(
                        model=self.model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    choice = (
                        completion.choices[0].message.content
                        if completion.choices
                        else ""
                    )
                    text = (choice or "").strip()
                    if not text:
                        raise LLMClientError(
                            "OpenAI returned an empty response.",
                            status_code=502,
                            api_name=f"OPENAI ({self.model})",
                            endpoint=endpoint,
                        )
                    self.last_model_used = self.model
                    return text
            except LLMClientError:
                raise
            except Exception as exc:
                code, headers, _ = extract_exception_http_context(exc)
                raw_body = getattr(exc, "body", None)
                raise LLMClientError(
                    f"OPENAI request failed ({self.model}): {exc}",
                    status_code=code,
                    raw_payload=(
                        json.dumps(raw_body, ensure_ascii=False)
                        if isinstance(raw_body, (dict, list))
                        else (str(raw_body) if raw_body else str(exc))
                    ),
                    headers=headers,
                    api_name=f"OPENAI ({self.model})",
                    endpoint=endpoint,
                ) from exc
            finally:
                _mark_llm_call_completed()

        return await async_retry(
            _call_openai,
            max_retries=4,
            base_delay=8.0,
            max_wait=47.0,
            backoff_delays=(8.0, 16.0, 32.0, 45.0),
            on_wait=wait_cb,
            operation_name=f"OpenAI ({self.model})",
        )

    async def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        temperature: float = 0.4,
        max_tokens: int = 2048,
        on_wait: Optional[WaitCallback] = None,
    ) -> dict[str, Any]:
        """Generate and parse a structured JSON object response (with 1 self-repair retry on malformed JSON)."""
        json_instruction = (
            f"{system_instruction or ''}\n"
            "Respond strictly with a single valid JSON object without markdown code fences or commentary."
        ).strip()

        last_parse_err: Optional[Exception] = None
        for json_attempt in range(2):
            effective_prompt = (
                prompt
                if json_attempt == 0
                else (
                    f"{prompt}\n\n"
                    "IMPORTANT: Your previous output had a JSON syntax error. "
                    "Ensure every string is properly escaped and closed, and return ONLY valid JSON."
                )
            )
            raw = await self.generate_text(
                effective_prompt,
                system_instruction=json_instruction,
                temperature=max(0.2, temperature - 0.15 * json_attempt),
                max_tokens=max_tokens,
                on_wait=on_wait,
            )
            cleaned = _extract_balanced_json_object(raw)
            try:
                parsed = json.loads(cleaned)
                if not isinstance(parsed, dict):
                    raise LLMClientError("Expected top-level JSON object from LLM.")
                return parsed
            except (json.JSONDecodeError, LLMClientError) as exc:
                last_parse_err = exc
                if json_attempt == 0:
                    logger.warning(
                        "LLM JSON parse failed on attempt 1 (%s) — retrying once with stricter formatting...",
                        exc,
                    )
                    continue
        raise LLMClientError(f"LLM output was not valid JSON: {last_parse_err}") from last_parse_err

    async def generate_video_ideas(
        self,
        *,
        channel_name: str,
        channel_handle: str,
        existing_entries: list[str],
        winning_past_videos: Optional[list[str]] = None,
        channel_niche: Optional[str] = None,
        channel_persona: Optional[str] = None,
        excluded_ideas: Optional[list[str]] = None,
        count: int = 4,
        format_mode: IdeaFormatMode = "MIXED",
        focus: Optional[str] = None,
        channel_language: str = "en",
        is_regenerate: bool = False,
        on_wait: Optional[WaitCallback] = None,
    ) -> list[dict[str, Any]]:
        """Generate format-aware Christ-centered YouTube ideas (`SHORTS`, `LONG_FORM`, or `MIXED`)."""
        target_count = max(1, min(int(count), 4))
        mode = normalize_idea_format_mode(format_mode)
        strict_en = bool(self.settings.strict_english_only) or (
            str(channel_language or "en").strip().lower() != "vi"
        )
        require_faith = bool(self.settings.required_faith_anchor)
        resolved_niche = (
            (channel_niche or "").strip()
            or self.settings.channel_core_niche.strip()
        )
        resolved_persona = (channel_persona or "").strip()

        anchor_lines = list(winning_past_videos or [])
        if not anchor_lines and existing_entries:
            anchor_lines = list(existing_entries[:15])
        winning_anchors_str = (
            "\n".join(anchor_lines[:20])
            if anchor_lines
            else "(Channel newly linked — anchor strictly on Core Channel Niche below)"
        )

        existing_titles_str = (
            "\n".join(existing_entries)
            if existing_entries
            else "(No uploaded videos cached yet)"
        )
        focus_block = (
            f"\nOptional user focus/theme hint (keep strictly Christ-centered & translate concept to English if non-English): {focus}"
            if (focus and strict_en)
            else (f"\nOptional user focus/theme hint: {focus}" if focus else "")
        )

        clean_excluded = [s.strip() for s in (excluded_ideas or []) if s.strip()]
        regenerate_block = ""
        if is_regenerate or clean_excluded:
            prev_str = (
                "\n".join(f"- {p}" for p in clean_excluded[-28:])
                if clean_excluded
                else "(previous batch)"
            )
            regenerate_block = (
                f"\n\nUser clicked REGENERATE / FORMAT SWITCH. Generate {target_count} ENTIRELY NEW, "
                "completely different Christ-centered ideas from previous suggestions:\n"
                f"{prev_str}"
            )

        min_lf_m = int(self.settings.long_form_min_minutes)
        max_lf_m = int(self.settings.long_form_max_minutes)
        def_lf_m = int(self.settings.long_form_default_minutes)
        target_min_example = (
            f"~{def_lf_m} min" if strict_en else f"~{def_lf_m} phút"
        )
        outline_schema_example = (
            [
                "Chapter 1: Opening Hook — Bringing your silent exhaustion into the presence of Jesus",
                "Chapter 2: Biblical Narrative — What happened when Jesus met weary disciples on the stormy Sea of Galilee",
                "Chapter 3: Scripture Deep-Dive — Hidden lessons from the Psalms on waiting in God's timing",
                "Chapter 4: Gospel Promise — Why Christ's Cross anchors your identity when everything shakes",
                "Chapter 5: Daily Surrender — Practical steps to release tomorrow's anxiety into the Lord's hands",
                "Chapter 6: Extended Guided Prayer — Unhurried closing prayer and blessing in Jesus's name",
            ]
            if strict_en
            else [
                "Chương 1: Mở đầu — Mang nỗi mệt mỏi thầm lặng đến trước sự hiện diện của Chúa Giê-xu",
                "Chương 2: Câu chuyện Kinh Thánh — Khi Chúa Giê-xu bước đi trên biển hồ Ga-li-lê giữa bão tố",
                "Chương 3: Suy ngẫm Thi Thiên — Quyền năng ẩn giấu của Chúa trong những mùa chờ đợi",
                "Chương 4: Lời hứa Phúc Âm — Thập tự giá Đấng Christ giữ vững linh hồn bạn thế nào",
                "Chương 5: Đầu phục mỗi ngày — Thực hành trao phó gánh nặng ngày mai cho Chúa",
                "Chương 6: Cầu nguyện dẫn dắt — Lời cầu nguyện bình an và chúc phước trong danh Chúa Giê-xu",
            ]
        )

        if mode == "SHORTS":
            shorts_quota = target_count
            long_quota = 0
            distribution_spec = (
                f"- FORMAT RULE (`SHORTS` ONLY): ALL {target_count} ideas MUST have `\"format\": \"SHORTS\"`.\n"
                "- Design every idea specifically for a vertical 9:16 Christian YouTube Short (30–55s scope): "
                "punchy 3-second spoken opening hook, heartfelt prayer/Gospel message, and Christ-centered hashtags in `title` (e.g. `#jesus #god #faith #shorts` or `#prayer #amen #shorts`).\n"
                "- Set `\"target_minutes\": \"\"` and `\"chapter_outline\": []` on SHORTS items."
            )
        elif mode == "LONG_FORM":
            shorts_quota = 0
            long_quota = target_count
            distribution_spec = (
                f"- FORMAT RULE (`LONG_FORM` ONLY): ALL {target_count} ideas MUST have `\"format\": \"LONG_FORM\"`.\n"
                f"- Design every idea for a deep-dive widescreen 16:9 Christian faith & Biblical wisdom video (**{min_lf_m}–{max_lf_m} minutes**): "
                "compelling Christ-centered devotional & Biblical storytelling arc (Opening Hook & Struggle -> Biblical Narrative/Parable -> Gospel Truth & Promise -> Practical Surrender -> Extended Guided Closing Prayer).\n"
                "- Do NOT include `#Shorts` in LONG_FORM titles.\n"
                "- EVERY item MUST include:\n"
                f"  * `\"target_minutes\"`: realistic duration distributed across `{min_lf_m}–{max_lf_m} min` depending on topic depth (e.g. `\"~8 min\"`, `\"~10 min\"`, `\"~12 min\"`, `\"~14 min\"` — vary across ideas!)\n"
                "  * `\"chapter_outline\"`: array of **5 to 8 concise English bullet strings** outlining the progressive Christ-centered chapters."
            )
        else:
            shorts_quota = (target_count + 1) // 2
            long_quota = target_count - shorts_quota
            distribution_spec = (
                f"- FORMAT RULE (`MIXED` SPLIT): Generate EXACTLY {shorts_quota} `\"SHORTS\"` idea(s) FIRST, "
                f"followed by EXACTLY {long_quota} `\"LONG_FORM\"` idea(s) ({target_count} total).\n"
                "- For `\"SHORTS\"` items: punchy 3-second spoken hook, 30–55s prayer/Gospel encouragement with Christ-centered hashtags (e.g. `#jesus #amen #shorts`), "
                "(`\"target_minutes\": \"\"`, `\"chapter_outline\": []`).\n"
                f"- For `\"LONG_FORM\"` items: deep-dive widescreen 16:9 Christ-centered Biblical message (**{min_lf_m}–{max_lf_m} minutes**, NO `#Shorts` in title), "
                "with realistic `\"target_minutes\"` distributed across `7–15 min` (e.g. `\"~8 min\"`, `\"~10 min\"`, `\"~12 min\"`, `\"~14 min\"`) AND "
                "`\"chapter_outline\"` (**5 to 8 concise chapter angle bullets** anchored in Jesus, Scripture narratives, practical surrender, and guided closing prayer)."
            )

        language_mandate = (
            "\nSTRICT BILINGUAL FIELD SEPARATION (`STRICT_ENGLISH_ONLY=true`):\n"
            "- YOUTUBE / PIPELINE FIELDS (`angle`, `title`, `hook`, `target_minutes`, and every `chapter_outline` bullet) "
            "MUST be written in **100% natural, idiomatic ENGLISH** with ZERO Vietnamese words or diacritics.\n"
            "- DISCORD REVIEW FIELDS (`title_vi` and `summary_vi` ONLY) MUST be written in **clear, natural VIETNAMESE** with full diacritics so the Vietnamese producer can review ideas instantly on Discord:\n"
            "  * `title_vi`: Concise, natural Vietnamese translation of `title` (omit `#Shorts` tags).\n"
            "  * `summary_vi`: 1–2 clear Vietnamese sentences explaining the core Biblical/Christ-centered message of the video.\n"
            if strict_en
            else (
                "\nBILINGUAL REVIEW FIELDS:\n"
                "- Include `title_vi` (natural Vietnamese title) and `summary_vi` (1–2 Vietnamese sentences summarizing the core angle).\n"
            )
        )

        faith_rules_block = (
            "\nHARD CHRIST-CENTERED NICHE RULES (`REQUIRED_FAITH_ANCHOR=true`):\n"
            f"- Core Channel Niche: {resolved_niche}\n"
            + (f"- Channel Persona: {resolved_persona}\n" if resolved_persona else "")
            + "- Every single idea (`SHORTS` and `LONG_FORM`) MUST explicitly center on **Jesus Christ, God, Christian prayer, God's promises, or Biblical teachings** "
            "(e.g., Jesus's promises in dark times, trusting God's timing, praying when overwhelmed, finding your identity in Christ, lessons from Scripture/Psalms/Gospels).\n"
            "- FORBIDDEN DRIFT: NEVER generate generic secular psychology, stoicism, or vague 'universe / energy / rebuilding self-worth' topics that omit God and Jesus Christ.\n"
            "- MANDATORY FAITH ANCHOR: At least 1 explicit faith anchor (`Jesus`, `Christ`, `God`, `Lord`, `Bible`, `Scripture`, `Prayer`, `Psalm`, or `Gospel`) MUST appear naturally in EACH idea's `title` AND core `angle`.\n"
            "- For `SHORTS`, include Christ-centered hashtags (e.g., `#jesus #faith #shorts` or `#prayer #amen #shorts`).\n"
            if require_faith
            else f"\nChannel Niche: {resolved_niche}\n"
        )

        variation_seed = uuid.uuid4().hex[:8]
        outline_json_lines = ",\n        ".join(
            json.dumps(line, ensure_ascii=False) for line in outline_schema_example
        )
        prompt = f"""You are a dedicated Christian YouTube content strategist for the channel '{channel_name}' ({channel_handle}).

[CHANNEL IDENTITY & WINNING PAST VIDEOS — STAY IN THIS EXACT NICHE]
{winning_anchors_str}
Analyze the exact spiritual niche, audience, and phrasing of these published videos. Every new idea MUST stay strictly aligned with this Christ-centered niche while offering a fresh angle.

[ALREADY COVERED — DO NOT DUPLICATE]
Here are the videos & drafts already on this channel (last 50 youtube_videos + recent video_jobs):
{existing_titles_str}
CRITICAL ANTI-DUPLICATION: DO NOT repeat or closely paraphrase any existing titles above.{focus_block}{regenerate_block}
{faith_rules_block}{language_mandate}
SPOKEN-ONLY `hook` RULE:
- Keep the `"hook"` field **STRICTLY SPOKEN WORDS ONLY** (the exact opening spoken line a narrator says aloud).
- Do NOT mix visual, camera, B-roll, or music stage directions (such as `"set against a vast golden sunset..."`, `"[Visual: ...]"`, or `"(Audio: ...)"`) inside `"hook"`.

FORMAT DISTRIBUTION REQUIREMENTS:
{distribution_spec}

Creative variation seed: {variation_seed}
Propose EXACTLY {target_count} distinct Christ-centered ideas. Return ONLY a valid JSON object matching this exact schema:
{{
  "ideas": [
    {{
      "angle": "Distinct Christ-centered / Biblical thematic angle in English",
      "title": "Fresh, high-retention English YouTube title explicitly anchored in Jesus / God / Prayer / Scripture",
      "title_vi": "Bản dịch tiếng Việt tự nhiên, ngắn gọn của tiêu đề (chỉ hiển thị trên Discord)",
      "summary_vi": "1–2 câu tiếng Việt tóm tắt rõ thông điệp đức tin Cơ Đốc và sự khích lệ từ Chúa trong ý tưởng này.",
      "format": "SHORTS or LONG_FORM",
      "hook": "Compelling 1-sentence spoken opening hook in English (spoken words ONLY, zero camera or music directions)",
      "target_minutes": "{target_min_example} (required for LONG_FORM, empty string for SHORTS)",
      "chapter_outline": [
        {outline_json_lines}
      ]
    }}
  ]
}}"""

        idea_sys_inst = (
            "You are a Christ-centered Christian YouTube strategist. "
            "Every single idea MUST center on Jesus Christ, God's promises, Christian prayer, or Biblical Scripture — NEVER generic secular self-help. "
            "Keep `angle`, `title`, `hook` (spoken words only), `target_minutes`, and `chapter_outline` in 100% pure English, "
            "and write `title_vi` and `summary_vi` in natural Vietnamese."
            if strict_en
            else None
        )
        data = await self.generate_json(
            prompt,
            system_instruction=idea_sys_inst,
            temperature=0.85 if is_regenerate else 0.80,
            max_tokens=2600,
            on_wait=on_wait,
        )

        # Post-generation Vietnamese leak guard on ENGLISH pipeline fields ONLY (never touch title_vi / summary_vi!)
        vi_re = re.compile(
            r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
            re.IGNORECASE,
        )

        def _english_idea_fields_have_vi(payload: dict[str, Any]) -> bool:
            for it in payload.get("ideas") or []:
                if not isinstance(it, dict):
                    continue
                en_chunks: list[str] = [
                    str(it.get("angle") or ""),
                    str(it.get("title") or ""),
                    str(it.get("hook") or ""),
                    str(it.get("target_minutes") or ""),
                ]
                ch_out = it.get("chapter_outline")
                if isinstance(ch_out, list):
                    en_chunks.extend(str(x) for x in ch_out)
                elif isinstance(ch_out, str):
                    en_chunks.append(ch_out)
                if vi_re.search(" ".join(en_chunks)):
                    return True
            return False

        if strict_en and _english_idea_fields_have_vi(data):
            logger.warning(
                "Detected Vietnamese characters in English pipeline fields of /suggest-ideas; repairing English fields while preserving title_vi/summary_vi..."
            )
            repair_prompt = (
                "Fix language separation in the JSON object below (`STRICT_ENGLISH_ONLY=true`):\n"
                "1. Rewrite `angle`, `title`, `hook` (spoken words ONLY), `target_minutes`, and `chapter_outline` into 100% natural ENGLISH (ZERO Vietnamese words or diacritics).\n"
                "2. Keep `title_vi` and `summary_vi` in natural VIETNAMESE with full diacritics.\n"
                "3. Preserve the exact JSON schema, Christ-centered faith anchors, and `format` values:\n\n"
                f"{json.dumps(data, ensure_ascii=False, indent=2)}"
            )
            data = await self.generate_json(
                repair_prompt,
                system_instruction=idea_sys_inst,
                temperature=0.25,
                max_tokens=2600,
                on_wait=on_wait,
            )

        # Automatic Niche Relevance Gate (Post-LLM Check): catch any generic secular self-help drift
        def _find_secular_drifted_indices(payload: dict[str, Any]) -> list[int]:
            drifted: list[int] = []
            for idx, it in enumerate((payload.get("ideas") or [])[:target_count]):
                if not isinstance(it, dict):
                    continue
                t_str = str(it.get("title") or "")
                a_str = str(it.get("angle") or "")
                h_str = str(it.get("hook") or "")
                # Require explicit faith anchor in (title + angle + hook) AND in (title + angle)
                if not (
                    has_faith_anchor(f"{t_str} {a_str} {h_str}")
                    and has_faith_anchor(f"{t_str} {a_str}")
                ):
                    drifted.append(idx)
            return drifted

        if require_faith:
            drifted_idxs = _find_secular_drifted_indices(data)
            if drifted_idxs:
                logger.warning(
                    "Automatic Niche Relevance Gate caught secular drift in idea index(es) %s; refocusing onto Jesus Christ / God / Scripture...",
                    drifted_idxs,
                )
                refocus_prompt = (
                    f"NICHE RELEVANCE GATE REPAIR: Idea index(es) {drifted_idxs} in the JSON below drifted into generic secular self-help "
                    "without an explicit Christ-centered faith anchor.\n"
                    f"Core Channel Niche: {resolved_niche}\n"
                    "Rewrite any drifted idea(s) so EVERY idea in `ideas` explicitly centers on **Jesus Christ, God's promises, Christian prayer, or Biblical Scripture/Psalms** "
                    "(including explicit faith keywords like `Jesus`, `Christ`, `God`, `Lord`, `Prayer`, `Scripture`, or `Bible` naturally in `title` and `angle`).\n"
                    "- Keep `title`, `angle`, `hook` (STRICTLY spoken words only — no camera/visual/music instructions), `target_minutes`, and `chapter_outline` in 100% pure ENGLISH.\n"
                    "- Update `title_vi` and `summary_vi` in natural VIETNAMESE to match.\n"
                    "- Do NOT duplicate any title in:\n"
                    f"{existing_titles_str}\n\n"
                    f"Input JSON to refocus:\n{json.dumps(data, ensure_ascii=False, indent=2)}"
                )
                data = await self.generate_json(
                    refocus_prompt,
                    system_instruction=idea_sys_inst,
                    temperature=0.35,
                    max_tokens=2600,
                    on_wait=on_wait,
                )

        raw_list = [
            item
            for item in (data.get("ideas") or [])
            if isinstance(item, dict) and str(item.get("title") or "").strip()
        ][:target_count]
        if not raw_list:
            raise LLMClientError("LLM did not return valid video ideas.")

        # Enforce exact format distribution & sanitize LONG_FORM / SHORTS metadata
        expected_formats: list[Literal["SHORTS", "LONG_FORM"]] = []
        if mode == "SHORTS":
            expected_formats = ["SHORTS"] * len(raw_list)
        elif mode == "LONG_FORM":
            expected_formats = ["LONG_FORM"] * len(raw_list)
        else:
            # Sort items so LLM's natural SHORTS come first and LONG_FORM come second, then enforce exact split
            raw_list.sort(
                key=lambda x: 1
                if "LONG" in str(x.get("format") or "").upper()
                else 0
            )
            eff_shorts = min(shorts_quota, len(raw_list))
            eff_long = len(raw_list) - eff_shorts
            expected_formats = (["SHORTS"] * eff_shorts) + (["LONG_FORM"] * eff_long)

        normalized_ideas: list[dict[str, Any]] = []
        for item, forced_fmt in zip(raw_list, expected_formats):
            title = str(item.get("title") or "").strip()
            if forced_fmt == "LONG_FORM":
                title = re.sub(r"\s*#shorts\b", "", title, flags=re.IGNORECASE).strip()
            elif require_faith:
                # Ensure SHORTS titles carry Christ-centered hashtags when room permits
                low_t = title.lower()
                if not any(tag in low_t for tag in ("#jesus", "#god", "#faith", "#prayer", "#amen", "#christian")):
                    suffix_tags = "#jesus #amen #shorts" if "#shorts" not in low_t else "#jesus #amen"
                    if len(title) + 1 + len(suffix_tags) <= 95:
                        title = f"{title} {suffix_tags}".strip()

            title_vi = str(item.get("title_vi") or "").strip()
            title_vi = re.sub(r"\s*#\w+\b", "", title_vi, flags=re.IGNORECASE).strip()
            summary_vi = str(item.get("summary_vi") or "").strip()

            angle = str(item.get("angle") or "").strip()
            hook = sanitize_spoken_hook_only(str(item.get("hook") or ""))
            raw_target_min = str(item.get("target_minutes") or "").strip()
            if strict_en and raw_target_min:
                raw_target_min = re.sub(
                    r"\b(?:phút|phut)\b", "minutes", raw_target_min, flags=re.IGNORECASE
                )

            raw_outline = item.get("chapter_outline")
            outline_bullets: list[str] = []
            if isinstance(raw_outline, list):
                outline_bullets = [
                    re.sub(r"^[\s•\-*]+", "", str(b)).strip()
                    for b in raw_outline
                    if str(b).strip()
                ][:8]
            elif isinstance(raw_outline, str) and raw_outline.strip():
                outline_bullets = [
                    re.sub(r"^[\s•\-*]+", "", line).strip()
                    for line in re.split(r"[\n;]+", raw_outline)
                    if line.strip()
                ][:8]

            if forced_fmt == "LONG_FORM":
                is_vi = (not strict_en) and bool(
                    vi_re.search(f"{title} {hook}")
                )
                unit_lbl = "phút" if is_vi else "min"
                num_matches = [
                    float(x) for x in re.findall(r"\d+(?:\.\d+)?", raw_target_min)
                ]
                if num_matches:
                    avg_m = sum(num_matches[:2]) / len(num_matches[:2])
                    clamped_m = int(round(max(float(min_lf_m), min(float(max_lf_m), avg_m))))
                    if avg_m < min_lf_m or avg_m > max_lf_m:
                        raw_target_min = f"~{clamped_m} {unit_lbl}"
                else:
                    raw_target_min = f"~{def_lf_m} {unit_lbl}"
                if not outline_bullets:
                    outline_bullets = (
                        [
                            "Chương 1: Mở đầu — Đối diện nỗi trăn trở và đến gần Chúa Giê-xu",
                            "Chương 2: Câu chuyện Kinh Thánh — Bài học đức tin sống động từ Lời Chúa",
                            "Chương 3: Lẽ thật Phúc Âm — Quyền năng và lời hứa thành tín của Đấng Christ",
                            "Chương 4: Ứng dụng mỗi ngày — Thực hành đầu phục và bước đi trong ân điển",
                            "Chương 5: Lời cầu nguyện kết thúc — Cầu nguyện bình an trong danh Chúa Giê-xu",
                        ]
                        if is_vi
                        else [
                            "Chapter 1: Opening Hook — Bringing your silent burden before Jesus Christ",
                            "Chapter 2: Biblical Narrative — Walking through Scripture's living example of faith",
                            "Chapter 3: Gospel Truth — Resting in Jesus's unshakable promise and grace",
                            "Chapter 4: Daily Surrender — Practical ways to trust God's timing each morning",
                            "Chapter 5: Extended Guided Prayer — Closing prayer and blessing in Jesus's name",
                        ]
                    )
            else:
                raw_target_min = ""
                outline_bullets = []

            normalized_ideas.append(
                {
                    "angle": angle,
                    "title": title,
                    "title_vi": title_vi,
                    "summary_vi": summary_vi,
                    "format": forced_fmt,
                    "hook": hook,
                    "target_minutes": raw_target_min,
                    "chapter_outline": outline_bullets,
                }
            )

        return normalized_ideas

    async def generate_vietnamese_summary(
        self,
        storyboard: dict[str, Any],
        *,
        on_wait: Optional[WaitCallback] = None,
    ) -> dict[str, Any]:
        """Generate Vietnamese Discord review metadata (`title_vi`, `overview_vi`, `outline_vi`) from finalized English storyboard.

        Never mutates the English `title`, `description`, `tags`, `chapters`, or `scenes[*]["text"]`.
        Respects `LLM_MIN_DELAY_SEC` pacing and `retry_utils.py` anti-429 backoff via `generate_json`.
        """
        en_title = str(storyboard.get("title") or "Untitled Video").strip()
        clean_en_title_for_translation = re.sub(
            r"\s*#\w+\b", "", en_title, flags=re.IGNORECASE
        ).strip() or en_title
        chapters: list[dict[str, Any]] = [
            c for c in (storyboard.get("chapters") or []) if isinstance(c, dict)
        ]
        scenes: list[dict[str, Any]] = [
            s for s in (storyboard.get("scenes") or []) if isinstance(s, dict)
        ]
        is_long_form = bool(chapters) or len(scenes) > 8

        if is_long_form and chapters:
            chapter_blocks: list[str] = []
            for ch in chapters:
                c_idx = int(ch.get("chapter_index") or (len(chapter_blocks) + 1))
                c_title = str(ch.get("chapter_title") or f"Chapter {c_idx}").strip()
                c_sum = str(ch.get("summary") or "").strip()
                ch_scenes = [
                    str(s.get("text") or "").strip()
                    for s in scenes
                    if int(s.get("chapter_index") or 0) == c_idx
                ]
                spoken_excerpt = " ".join(ch_scenes)[:360]
                chapter_blocks.append(
                    f"Chapter {c_idx} ({c_title}): {c_sum} | Spoken excerpt: {spoken_excerpt}"
                )
            script_digest = "\n".join(chapter_blocks)
            outline_instruction = (
                f"- `\"outline_vi\"`: Array of EXACTLY {len(chapters)} concise Vietnamese strings "
                "(1 bullet per chapter, formatted `\"Chương X — <tóm tắt ngắn gọn nội dung chương X>\"`)."
            )
        else:
            scene_lines = [
                f"Scene {idx + 1}: {str(s.get('text') or '').strip()}"
                for idx, s in enumerate(scenes[:8])
            ]
            script_digest = "\n".join(scene_lines)
            beat_target = min(4, max(3, len(scenes) or 3))
            outline_instruction = (
                f"- `\"outline_vi\"`: Array of {beat_target} concise Vietnamese strings "
                "summarizing the progression of beats from opening hook to closing takeaway."
            )

        prompt = f"""Translate the video title and summarize the finalized English YouTube script below into natural, clear **VIETNAMESE** (with full Vietnamese diacritics) strictly for the producer's Discord review card.

Final English Video Title: "{clean_en_title_for_translation}"
Video Format: {"LONG_FORM (Chaptered 16:9)" if is_long_form else "SHORTS (Vertical 9:16)"}

Finalized English Script Digest:
{script_digest}

Requirements:
- `"title_vi"`: Accurate, natural, emotionally resonant Vietnamese translation of Final English Video Title (no `#Shorts` or hashtags).
- `"overview_vi"`: 2–3 clear Vietnamese sentences summarizing the core message, insights, and emotional arc of the finished video.
{outline_instruction}

Return ONLY a valid JSON object matching this exact schema:
{{
  "title_vi": "Tiêu đề tiếng Việt tự nhiên, sát nghĩa",
  "overview_vi": "2–3 câu tiếng Việt tóm tắt thông điệp cốt lõi và mạch cảm xúc của toàn bộ video.",
  "outline_vi": [
    "Ý chính / Chương 1 bằng tiếng Việt ngắn gọn, dễ nắm bắt"
  ]
}}"""

        raw = await self.generate_json(
            prompt,
            system_instruction=(
                "You are a bilingual English-to-Vietnamese editorial reviewer. "
                "Write natural, fluent Vietnamese with full diacritics across `title_vi`, `overview_vi`, and `outline_vi`."
            ),
            temperature=0.35,
            max_tokens=1400,
            on_wait=on_wait,
        )

        title_vi = str(
            raw.get("title_vi") or storyboard.get("title_vi") or ""
        ).strip()
        title_vi = re.sub(r"\s*#shorts\b", "", title_vi, flags=re.IGNORECASE).strip()
        overview_vi = str(raw.get("overview_vi") or "").strip()

        raw_outline_vi = raw.get("outline_vi")
        outline_vi: list[str] = []
        if isinstance(raw_outline_vi, list):
            outline_vi = [
                re.sub(r"^[\s•\-*]+", "", str(line)).strip()
                for line in raw_outline_vi
                if str(line).strip()
            ][:12]
        elif isinstance(raw_outline_vi, str) and raw_outline_vi.strip():
            outline_vi = [
                re.sub(r"^[\s•\-*]+", "", line).strip()
                for line in raw_outline_vi.splitlines()
                if line.strip()
            ][:12]

        return {
            "title_vi": title_vi,
            "overview_vi": overview_vi,
            "outline_vi": outline_vi,
        }

    async def health_check(self) -> dict[str, Any]:
        """Send a lightweight ping completion to verify API key & network reachability."""
        start = time.perf_counter()
        try:
            reply = await self.generate_text(
                "Reply with the single word: OK",
                temperature=0.0,
                max_tokens=128,
            )
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            snippet = reply.splitlines()[0][:40]
            used_model = self.last_model_used or self.model
            return {
                "ok": True,
                "provider": self.provider,
                "model": used_model,
                "detail": f"{self.provider}/{used_model} responded '{snippet}' ({elapsed_ms} ms)",
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": self.provider,
                "model": self.model,
                "detail": str(exc),
            }


async def generate_vietnamese_summary(
    storyboard: dict[str, Any],
    *,
    settings: Optional[Settings] = None,
    on_wait: Optional[WaitCallback] = None,
) -> dict[str, Any]:
    """Convenience helper generating `{'title_vi', 'overview_vi', 'outline_vi'}` via `LLMClient`."""
    client = LLMClient(settings=settings, on_wait=on_wait)
    return await client.generate_vietnamese_summary(storyboard, on_wait=on_wait)

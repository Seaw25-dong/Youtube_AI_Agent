"""Application configuration loaded and validated via Pydantic Settings."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized runtime settings for Mobile-Lite v1.2 on Android Termux."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Discord Control Interface
    discord_bot_token: str = Field(default="", description="Discord Bot token")
    discord_guild_id: Optional[int] = Field(
        default=None,
        description="Optional Discord Guild ID for instant slash command sync",
    )

    # Fernet Encryption
    fernet_master_key: str = Field(
        default="",
        description="32-byte URL-safe base64-encoded Fernet master key",
    )

    # Google OAuth 2.0 (YouTube Data API v3 + Google Drive API v3)
    google_client_secrets_file: Path = Field(
        default=Path("./data/client_secret.json"),
        description="Path to Google OAuth 2.0 Client Secrets JSON",
    )
    google_oauth_host: str = Field(
        default="127.0.0.1",
        description="Local bind host for aiohttp OAuth 2.0 callback server",
    )
    google_oauth_port: int = Field(
        default=8080,
        description="Local bind port for aiohttp OAuth 2.0 callback server",
    )
    google_oauth_redirect_uri: str = Field(
        default="http://localhost:8080/oauth/callback",
        description="Authorized Google OAuth 2.0 redirect URI",
    )
    gdrive_root_folder_name: str = Field(
        default="YT_Agent",
        description="Google Drive root folder name for video drafts & previews",
    )

    # Pluggable LLM
    llm_provider: Literal["gemini", "openai"] = Field(
        default="gemini",
        description="Active LLM provider ('gemini' or 'openai')",
    )
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Default Gemini model name",
    )
    llm_min_delay_sec: float = Field(
        default=3.0,
        ge=0.0,
        description="Minimum pacing delay in seconds between consecutive LLM calls",
    )
    strict_english_only: bool = Field(
        default=True,
        description="Enforce 100% English output across /suggest-ideas, outlines, titles, descriptions, and all scenes[0..N]",
    )
    channel_core_niche: str = Field(
        default="Jesus Christ, Christian faith, God's promises, daily prayers, Gospel encouragement, and Biblical wisdom",
        description="Hard-locked spiritual/content niche enforced across /suggest-ideas and Stage 1 storyboards",
    )
    required_faith_anchor: bool = Field(
        default=True,
        description="Require explicit Christ-centered faith anchors (Jesus, God, Christ, Lord, Scripture, Prayer) in every idea and script",
    )
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="Default OpenAI model name",
    )

    # Pluggable TTS
    tts_provider: Literal["edge", "elevenlabs"] = Field(
        default="edge",
        description="Active TTS provider ('edge' or 'elevenlabs')",
    )
    edge_tts_voice: str = Field(
        default="en-US-ChristopherNeural",
        description="Default free Microsoft Edge neural TTS voice",
    )
    tts_scene_delay_sec: float = Field(
        default=1.0,
        ge=0.0,
        description="Pacing delay in seconds between consecutive scene TTS requests (prevents 4G IP rate-limit)",
    )
    elevenlabs_api_key: str = Field(default="", description="ElevenLabs API key")
    elevenlabs_voice_id: str = Field(
        default="JBFqnCBsd6RMkjVDRZzb",
        description="Default ElevenLabs voice ID",
    )
    elevenlabs_model_id: str = Field(
        default="eleven_multilingual_v2",
        description="Default ElevenLabs synthesis model ID",
    )

    # Cinematic AI Visuals, Multi-Provider Resilience & Background Music
    visual_mode: Literal["ai_image", "stock", "hybrid"] = Field(
        default="ai_image",
        description="Stage 3 visual generation mode ('ai_image', 'stock', or 'hybrid')",
    )
    image_provider_order: str = Field(
        default="cloudflare,fal,pollinations,stock",
        description="Ordered comma-separated visual provider cascade (skips unconfigured keys)",
    )
    gemini_image_enabled: bool = Field(
        default=False,
        description="Whether to attempt Gemini Image API (keep false on Free Tier where image quota=0)",
    )
    gemini_image_model: str = Field(
        default="gemini-3.1-flash-image",
        description="Primary Gemini image generation model for scenes",
    )
    gemini_image_fallback_model: str = Field(
        default="gemini-3.1-flash-lite-image",
        description="Fallback Gemini image generation model for scenes",
    )
    gemini_thumbnail_model: str = Field(
        default="gemini-3-pro-image",
        description="High-detail Gemini image model for cover thumbnails",
    )
    cloudflare_account_id: str = Field(
        default="",
        description="Cloudflare Account ID for Workers AI image generation",
    )
    cloudflare_api_token: str = Field(
        default="",
        description="Cloudflare API Bearer token with Workers AI Read/Run permission",
    )
    cloudflare_image_model: str = Field(
        default="@cf/black-forest-labs/flux-1-schnell",
        description="Cloudflare Workers AI image generation model ID",
    )
    fal_key: str = Field(
        default="",
        description="Optional fal.ai API key for FLUX.1 [schnell] image generation",
    )
    pollinations_delay_sec: float = Field(
        default=16.5,
        ge=0.0,
        description="Global pacing delay in seconds between Pollinations anonymous requests (avoids 402 FREE_LIMIT)",
    )
    image_min_sharpness: float = Field(
        default=12.0,
        ge=0.0,
        le=100.0,
        description="Minimum Pillow FIND_EDGES stddev score on 320x180 grayscale before 1 sharp-landscape retry",
    )
    ai_image_free_fallback: bool = Field(
        default=True,
        description="Fallback to free Flux AI image generator if primary image providers are unavailable",
    )
    local_bgm_dir: Path = Field(
        default=Path("/sdcard/YT_Agent/bgm"),
        description="Local folder containing optional royalty-free .mp3/.wav BGM tracks",
    )
    local_bgm_long_dir: Path = Field(
        default=Path("/sdcard/YT_Agent/bgm_long"),
        description="Local folder containing royalty-free BGM tracks tailored for LONG_FORM videos",
    )
    local_overlay_dir: Path = Field(
        default=Path("/sdcard/YT_Agent/overlays"),
        description="Local folder containing optional subtle .mp4 overlays (e.g. dust.mp4) for LONG_FORM",
    )
    long_form_burn_subs: bool = Field(
        default=True,
        description="Burn cinematic lower-third subtitles into LONG_FORM MP4 while also saving .srt for Drive/YouTube CC",
    )
    local_preview_port: int = Field(
        default=8081,
        ge=1024,
        le=65535,
        description="Local 127.0.0.1 bind port for HTTP Range MP4 preview server",
    )

    # Full HD 1080p Rendering Profile (Termux RAM-Safe Chunked Pipeline)
    long_form_width: int = Field(
        default=1920,
        ge=640,
        le=3840,
        description="Output video width in pixels for LONG_FORM (16:9 Full HD default 1920)",
    )
    long_form_height: int = Field(
        default=1080,
        ge=360,
        le=2160,
        description="Output video height in pixels for LONG_FORM (16:9 Full HD default 1080)",
    )
    long_form_fps: int = Field(
        default=24,
        ge=15,
        le=60,
        description="Output video frame rate for LONG_FORM (cinematic 24 fps default)",
    )
    long_form_wpm: int = Field(
        default=142,
        ge=100,
        le=200,
        description="Calibrated spoken words-per-minute for LONG_FORM duration budgeting (Edge-TTS + pauses)",
    )
    long_form_min_minutes: int = Field(
        default=7,
        ge=3,
        le=30,
        description="Minimum target duration in minutes for LONG_FORM videos",
    )
    long_form_max_minutes: int = Field(
        default=15,
        ge=5,
        le=45,
        description="Maximum target duration in minutes for LONG_FORM videos",
    )
    long_form_default_minutes: int = Field(
        default=10,
        ge=3,
        le=45,
        description="Default target duration in minutes for LONG_FORM when not specified",
    )
    long_form_scene_target_words_min: int = Field(
        default=65,
        ge=30,
        le=140,
        description="Minimum spoken word count per LONG_FORM scene (~27-35s calm pacing)",
    )
    long_form_scene_target_words_max: int = Field(
        default=85,
        ge=40,
        le=180,
        description="Maximum spoken word count per LONG_FORM scene (~27-35s calm pacing)",
    )
    long_form_crf: int = Field(
        default=21,
        ge=15,
        le=35,
        description="libx264 CRF for 7-15 min 1080p LONG_FORM (crisp detail, ~20% lighter for 4G upload)",
    )
    shorts_width: int = Field(
        default=1080,
        ge=360,
        le=2160,
        description="Output video width in pixels for SHORTS (9:16 Full HD default 1080)",
    )
    shorts_height: int = Field(
        default=1920,
        ge=640,
        le=3840,
        description="Output video height in pixels for SHORTS (9:16 Full HD default 1920)",
    )
    shorts_fps: int = Field(
        default=30,
        ge=15,
        le=60,
        description="Output video frame rate for SHORTS (30 fps default)",
    )
    video_crf: int = Field(
        default=20,
        ge=15,
        le=35,
        description="libx264 Constant Rate Factor (20 for sharp Full HD YouTube detail)",
    )

    # Stock Media (Pixabay default, Pexels optional)
    stock_provider: Literal["pixabay", "pexels"] = Field(
        default="pixabay",
        description="Active stock video provider ('pixabay' or 'pexels')",
    )
    pixabay_api_key: str = Field(default="", description="Pixabay API key")
    pexels_api_key: str = Field(default="", description="Pexels API key")

    # Local Scratch & SQLite Storage
    local_tmp_dir: Path = Field(
        default=Path("/sdcard/YT_Agent/tmp"),
        description="Android shared storage scratch directory for transient media",
    )
    database_path: Path = Field(
        default=Path("./data/agent.db"),
        description="Main SQLite database file path",
    )
    checkpoints_db_path: Path = Field(
        default=Path("./data/checkpoints.db"),
        description="LangGraph SQLite checkpoint database file path",
    )
    log_level: str = Field(default="INFO", description="Python logging level")

    # Timezone, Manual Quick-Schedule Preset Hours & Autonomous Autopilot Mode
    timezone: str = Field(
        default="Asia/Ho_Chi_Minh",
        description="IANA timezone for schedule tags, 24-48h Autopilot buffer, and VN display",
    )
    manual_preset_hours: str = Field(
        default="7,9,11,13,15,17,19,21,23",
        description="Comma-separated VN preset hours (0-23) for /schedule-vid and QuickScheduleView",
    )
    autopilot_enabled_default: bool = Field(
        default=False,
        description="Default initial Autopilot state on fresh database (False = OFF by default)",
    )
    autopilot_buffer_min_hours: int = Field(
        default=24,
        ge=1,
        le=168,
        description="Start of rolling Autopilot lookahead buffer in hours (default 24h)",
    )
    autopilot_buffer_max_hours: int = Field(
        default=48,
        ge=2,
        le=336,
        description="End of rolling Autopilot lookahead buffer in hours (default 48h)",
    )
    autopilot_short_hours: str = Field(
        default="7,19",
        description="Comma-separated daily VN publish hours for Autopilot SHORTS (default 07:00 & 19:00)",
    )
    autopilot_long_hour: int = Field(
        default=21,
        ge=0,
        le=23,
        description="VN publish hour for Autopilot LONG_FORM every N days (default 21:00)",
    )
    autopilot_long_interval_days: int = Field(
        default=2,
        ge=1,
        le=14,
        description="Day interval between Autopilot LONG_FORM slots (default every 2 days)",
    )
    autopilot_tick_minutes: int = Field(
        default=30,
        ge=1,
        le=360,
        description="APScheduler scan interval in minutes for Autopilot buffer maintenance",
    )
    autopilot_cooldown_minutes: int = Field(
        default=6,
        ge=0,
        le=180,
        description="Thermal/network cooldown rest in minutes between consecutive Autopilot renders",
    )
    autopilot_min_battery_pct: int = Field(
        default=25,
        ge=0,
        le=95,
        description="Minimum Android battery percentage required when unplugged before Autopilot runs",
    )
    autopilot_max_consecutive_fails: int = Field(
        default=2,
        ge=1,
        le=10,
        description="Consecutive Autopilot failures before circuit-breaker auto-pauses",
    )

    # YouTube Monetization Policy Watcher & YPP Progress Tracker
    policy_check_hour_vn: int = Field(
        default=8,
        ge=0,
        le=23,
        description="Daily hour in Asia/Ho_Chi_Minh to poll official YouTube monetization/AI policy announcements",
    )
    ypp_auto_report_hour_vn: int = Field(
        default=20,
        ge=0,
        le=23,
        description="Daily hour in Asia/Ho_Chi_Minh to post YPP progress check-in to #📊│thong-ke-kenh",
    )
    ypp_daily_report_enabled: bool = Field(
        default=True,
        description="Enable automatic daily YPP progress snapshot report in #📊│thong-ke-kenh",
    )
    policy_channel_name: str = Field(
        default="📜│chinh-sach-yt",
        description="Discord text channel name for official YouTube policy & monetization updates",
    )

    # Quota-Safe Trending Niches & Breakout Sub-Niche Radar
    trend_channel_name: str = Field(
        default="🔥│ngach-trending",
        description="Discord text channel name for YouTube Trending Niches & Breakout Sub-Niche Radar",
    )
    trend_schedule_days: str = Field(
        default="mon,thu",
        description="APScheduler day_of_week cron expression for twice-weekly Trend Radar scans (default mon,thu)",
    )
    trend_schedule_hour_vn: int = Field(
        default=9,
        ge=0,
        le=23,
        description="Hour in Asia/Ho_Chi_Minh for scheduled Trend Radar scans (default 09:00)",
    )
    trend_max_api_searches: int = Field(
        default=3,
        ge=0,
        le=4,
        description="Hard cap on YouTube search.list calls per Trend scan (max 3 = <=300 search units, <=400 total)",
    )
    trend_min_remaining_quota: int = Field(
        default=2500,
        ge=0,
        le=10000,
        description="Minimum remaining daily YouTube quota required before using search.list (falls back to 0-quota Autocomplete/RSS below this)",
    )
    autopilot_use_trending_signals: bool = Field(
        default=True,
        description="Inject recent (<=7d) breakout IN_NICHE sub-niches into Autopilot idea generation & AI Critic",
    )

    # Growth Charts, Viral Spike Alert & Automated Competitor Tag-Radar
    competitor_channel_name: str = Field(
        default="🕵️│soi-doi-thu",
        description="Discord text channel name for automated 5-video tag-matched Competitor Radar",
    )
    competitor_scan_hour_vn: int = Field(
        default=10,
        ge=0,
        le=23,
        description="Daily hour in Asia/Ho_Chi_Minh for automated Competitor Tag-Radar scan (default 10)",
    )
    competitor_scan_minute_vn: int = Field(
        default=30,
        ge=0,
        le=59,
        description="Daily minute in Asia/Ho_Chi_Minh for automated Competitor Tag-Radar scan (default 30)",
    )
    competitor_scan_limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of newest tag-matched competitor videos analyzed per scan (default 5)",
    )
    competitor_lookback_hours: int = Field(
        default=72,
        ge=6,
        le=336,
        description="Published-after lookback window in hours for discovering new competitor uploads (default 72h)",
    )
    competitor_min_remaining_quota: int = Field(
        default=2000,
        ge=0,
        le=10000,
        description="Minimum remaining daily YouTube quota required before running Competitor Tag-Radar (~102u)",
    )
    spike_check_interval_hours: int = Field(
        default=3,
        ge=1,
        le=24,
        description="Interval in hours between automated Viral Spike checks on newly published channel videos",
    )
    spike_multiplier: float = Field(
        default=2.5,
        ge=1.1,
        le=20.0,
        description="Minimum multiple above format median views required to flag a Viral Spike (default 2.5x)",
    )
    spike_min_views_shorts: int = Field(
        default=300,
        ge=1,
        description="Anti-noise minimum view floor for SHORTS before flagging a Viral Spike (default 300)",
    )
    spike_min_views_long: int = Field(
        default=100,
        ge=1,
        description="Anti-noise minimum view floor for LONG_FORM before flagging a Viral Spike (default 100)",
    )

    # Zero-Quota Channel Watchlist, Pre-Publish YPP Guard & Multi-Episode Series Engine
    watchlist_max_channels: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of active competitor channels pinned in Watchlist RSS monitor (default 5)",
    )
    watchlist_poll_interval_hours: int = Field(
        default=2,
        ge=1,
        le=24,
        description="APScheduler interval in hours for 0-quota Watchlist RSS polling (default 2h)",
    )
    policy_guard_enabled: bool = Field(
        default=True,
        description="Enable mandatory Pre-Publish YPP & Demonetization Guard before TTS/render and upload",
    )
    policy_guard_auto_rewrite: bool = Field(
        default=True,
        description="Automatically sanitize moderate YPP/demonetization risks while preserving reverent tone",
    )
    policy_guard_max_similarity: float = Field(
        default=0.78,
        ge=0.4,
        le=1.0,
        description="Maximum SequenceMatcher similarity ratio allowed against recent 15 video titles/hooks",
    )
    series_autopilot_priority: bool = Field(
        default=True,
        description="Prioritize planned episodes from active autopilot-enabled Series before standalone topics",
    )
    daily_quota_guard_limit: int = Field(
        default=9500,
        ge=1000,
        le=10000,
        description="Daily YouTube Data API v3 Quota Guard ceiling (default 9,500 / 10,000 units)",
    )
    youtube_quota_timezone: str = Field(
        default="America/Los_Angeles",
        description="IANA timezone matching Google's official YouTube daily quota midnight reset (America/Los_Angeles)",
    )

    @field_validator("discord_guild_id", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            return int(stripped)
        if isinstance(value, int):
            return value
        return int(str(value))

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_llm_provider(cls, value: object) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
        return "gemini"

    @field_validator("tts_provider", mode="before")
    @classmethod
    def _normalize_tts_provider(cls, value: object) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
        return "edge"

    @field_validator("stock_provider", mode="before")
    @classmethod
    def _normalize_stock_provider(cls, value: object) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
        return "pixabay"

    @field_validator("visual_mode", mode="before")
    @classmethod
    def _normalize_visual_mode(cls, value: object) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
        return "ai_image"

    @property
    def parsed_image_provider_order(self) -> list[str]:
        """Return normalized ordered list of visual providers from IMAGE_PROVIDER_ORDER."""
        aliases = {
            "cf": "cloudflare",
            "workers_ai": "cloudflare",
            "fal.ai": "fal",
            "fal_ai": "fal",
            "flux-ai-free": "pollinations",
            "flux_free": "pollinations",
            "pixabay": "stock",
            "pexels": "stock",
        }
        ordered: list[str] = []
        for raw_token in (self.image_provider_order or "").split(","):
            tok = raw_token.strip().lower()
            if not tok:
                continue
            canonical = aliases.get(tok, tok)
            if canonical not in ordered:
                ordered.append(canonical)
        if not ordered:
            ordered = ["cloudflare", "fal", "pollinations", "stock"]
        if self.gemini_image_enabled and "gemini" not in ordered:
            if "stock" in ordered:
                ordered.insert(ordered.index("stock"), "gemini")
            else:
                ordered.append("gemini")
        return ordered

    @property
    def resolved_tz(self) -> ZoneInfo:
        """Return configured ZoneInfo (defaults cleanly to Asia/Ho_Chi_Minh)."""
        try:
            return ZoneInfo((self.timezone or "Asia/Ho_Chi_Minh").strip())
        except Exception:
            return ZoneInfo("Asia/Ho_Chi_Minh")

    @property
    def parsed_manual_preset_hours(self) -> list[int]:
        """Return sorted unique valid hours (0..23) from MANUAL_PRESET_HOURS."""
        hrs: list[int] = []
        for tok in (self.manual_preset_hours or "").split(","):
            s = tok.strip()
            if s.isdigit():
                val = int(s)
                if 0 <= val <= 23 and val not in hrs:
                    hrs.append(val)
        return sorted(hrs) if hrs else [7, 9, 11, 13, 15, 17, 19, 21, 23]

    @property
    def parsed_autopilot_short_hours(self) -> list[int]:
        """Return sorted unique valid hours (0..23) from AUTOPILOT_SHORT_HOURS."""
        hrs: list[int] = []
        for tok in (self.autopilot_short_hours or "").split(","):
            s = tok.strip()
            if s.isdigit():
                val = int(s)
                if 0 <= val <= 23 and val not in hrs:
                    hrs.append(val)
        return sorted(hrs) if hrs else [7, 19]

    def resolve_project_path(self, path_value: Path) -> Path:
        """Resolve relative paths against the project root directory."""
        if path_value.is_absolute():
            return path_value
        return (PROJECT_ROOT / path_value).resolve()

    @property
    def resolved_database_path(self) -> Path:
        return self.resolve_project_path(self.database_path)

    @property
    def resolved_checkpoints_db_path(self) -> Path:
        return self.resolve_project_path(self.checkpoints_db_path)

    @property
    def resolved_client_secrets_file(self) -> Path:
        return self.resolve_project_path(self.google_client_secrets_file)

    def ensure_scratch_dir(self) -> Path:
        """Ensure LOCAL_TMP_DIR (/sdcard/YT_Agent/tmp) exists and is writable.

        Falls back to ./data/tmp if /sdcard is not yet mounted via termux-setup-storage.
        """
        target = self.resolve_project_path(self.local_tmp_dir)
        try:
            target.mkdir(parents=True, exist_ok=True)
            probe = target / ".write_probe"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return target
        except OSError as exc:
            fallback = PROJECT_ROOT / "data" / "tmp"
            fallback.mkdir(parents=True, exist_ok=True)
            logger.warning(
                "Unable to write to LOCAL_TMP_DIR '%s' (%s). "
                "Run 'termux-setup-storage' in Termux if needed. Falling back to '%s'.",
                target,
                exc,
                fallback,
            )
            return fallback

    def ensure_data_dir(self) -> Path:
        """Ensure the local data/ directory exists."""
        data_dir = self.resolved_database_path.parent
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached global Settings instance."""
    return Settings()


settings = get_settings()

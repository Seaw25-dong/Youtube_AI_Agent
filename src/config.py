"""Application configuration loaded and validated via Pydantic Settings."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized runtime settings for Mobile-Lite v1.1 on Android Termux."""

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
    elevenlabs_api_key: str = Field(default="", description="ElevenLabs API key")
    elevenlabs_voice_id: str = Field(
        default="JBFqnCBsd6RMkjVDRZzb",
        description="Default ElevenLabs voice ID",
    )
    elevenlabs_model_id: str = Field(
        default="eleven_multilingual_v2",
        description="Default ElevenLabs synthesis model ID",
    )

    # Cinematic AI Visuals & Background Music
    visual_mode: Literal["ai_image", "stock", "hybrid"] = Field(
        default="ai_image",
        description="Stage 3 visual generation mode ('ai_image', 'stock', or 'hybrid')",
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
    ai_image_free_fallback: bool = Field(
        default=True,
        description="Fallback to free Flux AI image generator if Gemini API key is on Free Tier (0 image quota)",
    )
    local_bgm_dir: Path = Field(
        default=Path("/sdcard/YT_Agent/bgm"),
        description="Local folder containing optional royalty-free .mp3/.wav BGM tracks",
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

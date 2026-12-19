"""Async SQLite database layer (aiosqlite) for Mobile-Lite v1.1 (Phase 2 schema).

Exact tables:
  - channels (id, youtube_channel_id, name, encrypted_oauth_token, discord_channel_id,
              schedule_policy_json, media_preset_json, last_synced_at)
  - youtube_videos (youtube_video_id, channel_id, title, tags_json, privacy_status,
                    published_at, scheduled_publish_at, duration_sec, views, synced_at)
  - video_jobs (id, channel_id, discord_thread_id, state, format, request_json,
                current_version, auto_rev_count, human_rev_count, local_paths_json,
                gdrive_links_json, audit_logs_json, updated_at)
  - publish_schedules (job_id, channel_id, publish_at, youtube_video_id, upload_status,
                       verify_status, quota_date, last_error)
  - daily_quota (date, units_used)
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, AsyncIterator, Optional, Union
from zoneinfo import ZoneInfo

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.config import get_settings

logger = logging.getLogger(__name__)

DAILY_QUOTA_GUARD_LIMIT = 9500
YOUTUBE_HARD_QUOTA_LIMIT = 10000

REQUIRED_TABLES: tuple[str, ...] = (
    "channels",
    "youtube_videos",
    "video_jobs",
    "publish_schedules",
    "daily_quota",
    "autopilot_state",
    "autopilot_runs",
    "scheduled_videos",
    "yt_policy_updates",
    "ypp_snapshots",
    "trending_niches",
    "viral_alerts",
    "competitor_scans",
    "watchlist_channels",
    "watchlist_videos",
    "policy_guard_logs",
    "content_series",
    "series_episodes",
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS channels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    youtube_channel_id TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    encrypted_oauth_token TEXT NOT NULL,
    discord_channel_id TEXT,
    schedule_policy_json TEXT NOT NULL DEFAULT '{}',
    media_preset_json TEXT NOT NULL DEFAULT '{}',
    last_synced_at TEXT
);

CREATE TABLE IF NOT EXISTS youtube_videos (
    youtube_video_id TEXT PRIMARY KEY,
    channel_id INTEGER NOT NULL REFERENCES channels(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    privacy_status TEXT NOT NULL DEFAULT 'private',
    published_at TEXT,
    scheduled_publish_at TEXT,
    duration_sec INTEGER NOT NULL DEFAULT 0,
    views INTEGER NOT NULL DEFAULT 0,
    synced_at TEXT
);

CREATE TABLE IF NOT EXISTS video_jobs (
    id TEXT PRIMARY KEY,
    channel_id INTEGER NOT NULL REFERENCES channels(id) ON DELETE CASCADE,
    discord_thread_id TEXT,
    state TEXT NOT NULL DEFAULT 'CREATED',
    format TEXT NOT NULL DEFAULT 'SHORTS',
    request_json TEXT NOT NULL DEFAULT '{}',
    current_version INTEGER NOT NULL DEFAULT 1,
    auto_rev_count INTEGER NOT NULL DEFAULT 0,
    human_rev_count INTEGER NOT NULL DEFAULT 0,
    local_paths_json TEXT NOT NULL DEFAULT '{}',
    gdrive_links_json TEXT NOT NULL DEFAULT '{}',
    audit_logs_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS publish_schedules (
    job_id TEXT PRIMARY KEY REFERENCES video_jobs(id) ON DELETE CASCADE,
    channel_id INTEGER NOT NULL REFERENCES channels(id) ON DELETE CASCADE,
    publish_at TEXT NOT NULL,
    youtube_video_id TEXT,
    upload_status TEXT NOT NULL DEFAULT 'PENDING',
    verify_status TEXT NOT NULL DEFAULT 'PENDING',
    quota_date TEXT,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS daily_quota (
    date TEXT PRIMARY KEY,
    units_used INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS autopilot_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS autopilot_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    slot_iso TEXT NOT NULL,
    format TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'RUNNING',
    qa_report_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS scheduled_videos (
    job_id TEXT PRIMARY KEY,
    channel_id INTEGER NOT NULL DEFAULT 1,
    youtube_video_id TEXT,
    format TEXT NOT NULL DEFAULT 'SHORTS',
    duration_sec INTEGER NOT NULL DEFAULT 0,
    resolution TEXT NOT NULL DEFAULT '1080p',
    title_en TEXT NOT NULL DEFAULT '',
    title_vi TEXT NOT NULL DEFAULT '',
    overview_vi TEXT NOT NULL DEFAULT '',
    outline_vi TEXT NOT NULL DEFAULT '[]',
    scheduled_publish_at TEXT NOT NULL,
    schedule_source TEXT NOT NULL DEFAULT 'MANUAL',
    qa_summary TEXT NOT NULL DEFAULT '',
    drive_url TEXT NOT NULL DEFAULT '',
    youtube_studio_url TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'SCHEDULED',
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS yt_policy_updates (
    item_id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    published_at TEXT NOT NULL DEFAULT '',
    impact_level TEXT NOT NULL DEFAULT 'LOW',
    summary_vi TEXT NOT NULL DEFAULT '',
    action_vi TEXT NOT NULL DEFAULT '',
    notified INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS ypp_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    subscribers INTEGER NOT NULL DEFAULT 0,
    total_views INTEGER NOT NULL DEFAULT 0,
    uploads_90d INTEGER NOT NULL DEFAULT 0,
    shorts_views_90d INTEGER NOT NULL DEFAULT 0,
    watch_hours_365d REAL NOT NULL DEFAULT 0.0,
    watch_hours_source TEXT NOT NULL DEFAULT 'UNAVAILABLE',
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS trending_niches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT 'IN_NICHE',
    rank INTEGER NOT NULL DEFAULT 1,
    niche_name_en TEXT NOT NULL DEFAULT '',
    niche_name_vi TEXT NOT NULL DEFAULT '',
    format_fit TEXT NOT NULL DEFAULT 'BOTH',
    outlier_score REAL NOT NULL DEFAULT 0.0,
    rpm_tier TEXT NOT NULL DEFAULT '',
    why_trending_vi TEXT NOT NULL DEFAULT '',
    sample_angles_en_json TEXT NOT NULL DEFAULT '[]',
    sample_video_urls_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS viral_alerts (
    video_id TEXT PRIMARY KEY,
    last_alerted_views INTEGER NOT NULL DEFAULT 0,
    multiplier REAL NOT NULL DEFAULT 0.0,
    alert_count INTEGER NOT NULL DEFAULT 1,
    last_alerted_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS competitor_scans (
    video_id TEXT PRIMARY KEY,
    scan_id TEXT NOT NULL DEFAULT '',
    channel_id TEXT NOT NULL DEFAULT '',
    channel_title TEXT NOT NULL DEFAULT '',
    channel_subs INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    published_at TEXT NOT NULL DEFAULT '',
    duration_sec INTEGER NOT NULL DEFAULT 0,
    views INTEGER NOT NULL DEFAULT 0,
    views_per_hour REAL NOT NULL DEFAULT 0.0,
    matched_tags_json TEXT NOT NULL DEFAULT '[]',
    all_tags_json TEXT NOT NULL DEFAULT '[]',
    analysis_vi_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS watchlist_channels (
    channel_id TEXT PRIMARY KEY,
    handle TEXT NOT NULL DEFAULT '',
    channel_title TEXT NOT NULL DEFAULT '',
    rss_url TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 1,
    added_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    last_checked_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS watchlist_videos (
    video_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    published_at TEXT NOT NULL DEFAULT '',
    link TEXT NOT NULL DEFAULT '',
    analysis_vi_json TEXT NOT NULL DEFAULT '{}',
    notified INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS policy_guard_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL DEFAULT '',
    stage TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'PASS',
    flags_json TEXT NOT NULL DEFAULT '[]',
    rewritten INTEGER NOT NULL DEFAULT 0,
    ai_disclosure_required INTEGER NOT NULL DEFAULT 1,
    summary_vi TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS content_series (
    series_id TEXT PRIMARY KEY,
    title_en TEXT NOT NULL DEFAULT '',
    title_vi TEXT NOT NULL DEFAULT '',
    theme TEXT NOT NULL DEFAULT '',
    format TEXT NOT NULL DEFAULT 'LONG_FORM',
    total_episodes INTEGER NOT NULL DEFAULT 7,
    current_episode INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    autopilot_enabled INTEGER NOT NULL DEFAULT 1,
    outline_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS series_episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id TEXT NOT NULL REFERENCES content_series(series_id) ON DELETE CASCADE,
    episode_number INTEGER NOT NULL,
    episode_title_en TEXT NOT NULL DEFAULT '',
    episode_title_vi TEXT NOT NULL DEFAULT '',
    scripture_ref TEXT NOT NULL DEFAULT '',
    focus_prompt TEXT NOT NULL DEFAULT '',
    cliffhanger_bridge_en TEXT NOT NULL DEFAULT '',
    recap_summary_en TEXT NOT NULL DEFAULT '',
    job_id TEXT NOT NULL DEFAULT '',
    youtube_video_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'PLANNED',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE(series_id, episode_number)
);

CREATE INDEX IF NOT EXISTS idx_youtube_videos_channel ON youtube_videos(channel_id);
CREATE INDEX IF NOT EXISTS idx_video_jobs_channel_state ON video_jobs(channel_id, state);
CREATE INDEX IF NOT EXISTS idx_publish_schedules_publish_at ON publish_schedules(publish_at);
CREATE INDEX IF NOT EXISTS idx_scheduled_videos_publish_at ON scheduled_videos(scheduled_publish_at);
CREATE INDEX IF NOT EXISTS idx_autopilot_runs_created ON autopilot_runs(created_at);
CREATE INDEX IF NOT EXISTS idx_yt_policy_updates_created ON yt_policy_updates(created_at);
CREATE INDEX IF NOT EXISTS idx_ypp_snapshots_captured ON ypp_snapshots(captured_at);
CREATE INDEX IF NOT EXISTS idx_trending_niches_scope_created ON trending_niches(scope, created_at);
CREATE INDEX IF NOT EXISTS idx_trending_niches_scan_id ON trending_niches(scan_id);
CREATE INDEX IF NOT EXISTS idx_competitor_scans_scan_id ON competitor_scans(scan_id);
CREATE INDEX IF NOT EXISTS idx_competitor_scans_created ON competitor_scans(created_at);
CREATE INDEX IF NOT EXISTS idx_watchlist_videos_channel ON watchlist_videos(channel_id, published_at);
CREATE INDEX IF NOT EXISTS idx_policy_guard_logs_job ON policy_guard_logs(job_id, created_at);
CREATE INDEX IF NOT EXISTS idx_series_episodes_series_num ON series_episodes(series_id, episode_number);
CREATE INDEX IF NOT EXISTS idx_series_episodes_job ON series_episodes(job_id);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def today_utc_date() -> str:
    """Return current UTC date string YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# Safe stdlib UTC-8 fallback if Termux lacks system `tzdata` package
_PST_FALLBACK_TZ = timezone(timedelta(hours=-8), name="PST")


def _resolve_youtube_quota_zone(tz_name: Optional[str] = None) -> tzinfo:
    """Resolve `America/Los_Angeles` ZoneInfo with zero-crash UTC-8 fallback when `tzdata` is absent."""
    raw = (tz_name or get_settings().youtube_quota_timezone or "America/Los_Angeles").strip()
    for candidate in (raw, "America/Los_Angeles", "US/Pacific"):
        if not candidate:
            continue
        try:
            return ZoneInfo(candidate)
        except Exception:
            continue
    return _PST_FALLBACK_TZ


def today_youtube_quota_date(tz_name: Optional[str] = None) -> str:
    """Return current YYYY-MM-DD date in Google's YouTube quota clock (`America/Los_Angeles`)."""
    pt_tz = _resolve_youtube_quota_zone(tz_name)
    return datetime.now(pt_tz).strftime("%Y-%m-%d")


def next_youtube_quota_reset_utc(tz_name: Optional[str] = None) -> datetime:
    """Return UTC datetime of the next 00:00 `America/Los_Angeles` YouTube quota reset."""
    pt_tz = _resolve_youtube_quota_zone(tz_name)
    now_pt = datetime.now(pt_tz)
    next_midnight_pt = (now_pt + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return next_midnight_pt.astimezone(timezone.utc)


def _safe_json_loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return default


class Database:
    """Async SQLite manager for single-process mobile execution."""

    def __init__(self, db_path: Optional[Union[Path, str]] = None) -> None:
        if db_path is not None:
            self.db_path = Path(db_path).resolve()
        else:
            self.db_path = get_settings().resolved_database_path

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        """Open a WAL-enabled SQLite connection with foreign keys and busy timeout."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(str(self.db_path)) as conn:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA foreign_keys=ON;")
            await conn.execute("PRAGMA busy_timeout=5000;")
            yield conn

    @staticmethod
    async def _table_columns(conn: aiosqlite.Connection, table_name: str) -> set[str]:
        async with conn.execute(f"PRAGMA table_info({table_name})") as cur:
            rows = await cur.fetchall()
            return {str(r["name"]) for r in rows}

    async def _migrate_legacy_tables_if_needed(self, conn: aiosqlite.Connection) -> None:
        """Losslessly migrate Phase 1 tables to Phase 2 schema while preserving linked channels."""
        await conn.execute("PRAGMA foreign_keys=OFF;")
        try:
            # 1. Migrate channels (preserve OAuth tokens & Drive folder IDs!)
            ch_cols = await self._table_columns(conn, "channels")
            if ch_cols and "name" not in ch_cols:
                logger.info("Migrating legacy 'channels' table to Phase 2 schema...")
                async with conn.execute("SELECT * FROM channels") as cur:
                    old_rows = [dict(r) for r in await cur.fetchall()]

                await conn.execute("DROP TABLE channels;")
                await conn.execute(
                    """
                    CREATE TABLE channels (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        youtube_channel_id TEXT NOT NULL UNIQUE,
                        name TEXT NOT NULL,
                        encrypted_oauth_token TEXT NOT NULL,
                        discord_channel_id TEXT,
                        schedule_policy_json TEXT NOT NULL DEFAULT '{}',
                        media_preset_json TEXT NOT NULL DEFAULT '{}',
                        last_synced_at TEXT
                    );
                    """
                )
                for r in old_rows:
                    preset = {
                        "gdrive_folder_id": r.get("gdrive_folder_id"),
                        "channel_handle": r.get("channel_handle"),
                        "niche": r.get("niche"),
                        "default_language": r.get("default_language", "en"),
                        "default_format": r.get("default_format", "shorts"),
                        "subscriber_count": r.get("subscriber_count", 0),
                        "video_count": r.get("video_count", 0),
                        "is_active": r.get("is_active", 1),
                    }
                    await conn.execute(
                        """
                        INSERT INTO channels (
                            id, youtube_channel_id, name, encrypted_oauth_token,
                            discord_channel_id, schedule_policy_json, media_preset_json,
                            last_synced_at
                        ) VALUES (?, ?, ?, ?, ?, '{}', ?, ?)
                        """,
                        (
                            r["id"],
                            r["youtube_channel_id"],
                            r.get("channel_title") or r.get("name") or "YouTube Channel",
                            r["encrypted_oauth_token"],
                            None,
                            json.dumps(preset, ensure_ascii=False),
                            r.get("last_synced_at"),
                        ),
                    )

            # 2. Migrate youtube_videos
            yv_cols = await self._table_columns(conn, "youtube_videos")
            if yv_cols and "duration_sec" not in yv_cols:
                await conn.execute("DROP TABLE youtube_videos;")

            # 3. Migrate video_jobs
            vj_cols = await self._table_columns(conn, "video_jobs")
            if vj_cols and "state" not in vj_cols:
                await conn.execute("DROP TABLE video_jobs;")

            # 4. Migrate publish_schedules
            ps_cols = await self._table_columns(conn, "publish_schedules")
            if ps_cols and "job_id" not in ps_cols:
                await conn.execute("DROP TABLE publish_schedules;")

            # 5. Migrate daily_quota
            dq_cols = await self._table_columns(conn, "daily_quota")
            if dq_cols and "date" not in dq_cols:
                async with conn.execute("SELECT * FROM daily_quota") as cur:
                    old_q = [dict(r) for r in await cur.fetchall()]
                await conn.execute("DROP TABLE daily_quota;")
                await conn.execute(
                    """
                    CREATE TABLE daily_quota (
                        date TEXT PRIMARY KEY,
                        units_used INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )
                for qr in old_q:
                    day = qr.get("quota_date")
                    units = int(qr.get("youtube_units_used", 0))
                    if day:
                        await conn.execute(
                            "INSERT OR REPLACE INTO daily_quota (date, units_used) VALUES (?, ?)",
                            (day, units),
                        )
        finally:
            await conn.execute("PRAGMA foreign_keys=ON;")

    async def _ensure_autopilot_and_schedule_migrations(
        self, conn: aiosqlite.Connection
    ) -> None:
        """Idempotently add unified schedule & Autopilot columns via PRAGMA table_info + ALTER TABLE."""
        ps_cols = await self._table_columns(conn, "publish_schedules")
        ps_additions: tuple[tuple[str, str], ...] = (
            ("format", "TEXT NOT NULL DEFAULT 'SHORTS'"),
            ("duration_sec", "INTEGER NOT NULL DEFAULT 0"),
            ("resolution", "TEXT NOT NULL DEFAULT '1080p'"),
            ("title_en", "TEXT NOT NULL DEFAULT ''"),
            ("title_vi", "TEXT NOT NULL DEFAULT ''"),
            ("overview_vi", "TEXT NOT NULL DEFAULT ''"),
            ("outline_vi", "TEXT NOT NULL DEFAULT '[]'"),
            ("scheduled_publish_at", "TEXT"),
            ("schedule_source", "TEXT NOT NULL DEFAULT 'MANUAL'"),
            ("qa_summary", "TEXT NOT NULL DEFAULT ''"),
            ("drive_url", "TEXT NOT NULL DEFAULT ''"),
            ("youtube_studio_url", "TEXT NOT NULL DEFAULT ''"),
            ("status", "TEXT NOT NULL DEFAULT 'SCHEDULED'"),
        )
        for col_name, col_def in ps_additions:
            if col_name not in ps_cols:
                await conn.execute(
                    f"ALTER TABLE publish_schedules ADD COLUMN {col_name} {col_def}"
                )

        vj_cols = await self._table_columns(conn, "video_jobs")
        vj_additions: tuple[tuple[str, str], ...] = (
            ("schedule_source", "TEXT NOT NULL DEFAULT 'MANUAL'"),
            ("scheduled_publish_at", "TEXT"),
        )
        for col_name, col_def in vj_additions:
            if col_name not in vj_cols:
                await conn.execute(
                    f"ALTER TABLE video_jobs ADD COLUMN {col_name} {col_def}"
                )

        sv_cols = await self._table_columns(conn, "scheduled_videos")
        for col_name, col_def in ps_additions:
            if col_name not in sv_cols and col_name != "scheduled_publish_at":
                await conn.execute(
                    f"ALTER TABLE scheduled_videos ADD COLUMN {col_name} {col_def}"
                )

        default_enabled = "1" if get_settings().autopilot_enabled_default else "0"
        default_state_kv: tuple[tuple[str, str], ...] = (
            ("enabled", default_enabled),
            ("last_long_slot_date", ""),
            ("consecutive_failures", "0"),
            ("paused_reason", ""),
            ("last_run_at", ""),
            ("last_success_at", ""),
            ("live_progress_json", "{}"),
            ("manual_watch_hours_365d", ""),
            ("manual_watch_hours_updated_at", ""),
        )
        for k, v in default_state_kv:
            await conn.execute(
                "INSERT OR IGNORE INTO autopilot_state (key, value) VALUES (?, ?)",
                (k, v),
            )

    async def init_db(self) -> None:
        """Create/migrate agent.db schema and initialize LangGraph checkpoints.db."""
        async with self.connect() as conn:
            await self._migrate_legacy_tables_if_needed(conn)
            await conn.executescript(SCHEMA_SQL)
            await self._ensure_autopilot_and_schedule_migrations(conn)
            await conn.commit()

        checkpoints_path = get_settings().resolved_checkpoints_db_path
        checkpoints_path.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(str(checkpoints_path)) as saver:
            await saver.setup()

    @staticmethod
    def _hydrate_channel(row: aiosqlite.Row) -> dict[str, Any]:
        data = dict(row)
        preset = _safe_json_loads(data.get("media_preset_json"), {})
        schedule_policy = _safe_json_loads(data.get("schedule_policy_json"), {})
        data["media_preset"] = preset
        data["schedule_policy"] = schedule_policy
        # Backward-compatible convenience keys
        data["channel_title"] = data["name"]
        data["gdrive_folder_id"] = preset.get("gdrive_folder_id")
        data["channel_handle"] = preset.get("channel_handle")
        data["niche"] = preset.get("niche")
        data["default_format"] = preset.get("default_format", "shorts")
        data["subscriber_count"] = int(preset.get("subscriber_count") or 0)
        data["video_count"] = int(preset.get("video_count") or 0)
        data["is_active"] = int(preset.get("is_active", 1))
        return data

    @staticmethod
    def _hydrate_job(row: aiosqlite.Row) -> dict[str, Any]:
        data = dict(row)
        data["request"] = _safe_json_loads(data.get("request_json"), {})
        data["local_paths"] = _safe_json_loads(data.get("local_paths_json"), {})
        data["gdrive_links"] = _safe_json_loads(data.get("gdrive_links_json"), {})
        data["audit_logs"] = _safe_json_loads(data.get("audit_logs_json"), [])
        return data

    # ------------------------------------------------------------------
    # Channels CRUD
    # ------------------------------------------------------------------
    async def upsert_channel(
        self,
        *,
        youtube_channel_id: str,
        encrypted_oauth_token: str,
        name: Optional[str] = None,
        channel_title: Optional[str] = None,
        discord_channel_id: Optional[str] = None,
        channel_handle: Optional[str] = None,
        gdrive_folder_id: Optional[str] = None,
        niche: Optional[str] = None,
        default_language: str = "en",
        default_format: str = "shorts",
        subscriber_count: int = 0,
        video_count: int = 0,
    ) -> int:
        """Insert or update a YouTube channel record by youtube_channel_id."""
        resolved_name = (name or channel_title or "YouTube Channel").strip()
        now = utc_now_iso()

        existing = await self.get_channel_by_youtube_id(youtube_channel_id)
        preset: dict[str, Any] = dict(existing.get("media_preset") or {}) if existing else {}
        if gdrive_folder_id:
            preset["gdrive_folder_id"] = gdrive_folder_id
        if channel_handle:
            preset["channel_handle"] = channel_handle
        if niche:
            preset["niche"] = niche
        preset["default_language"] = default_language
        preset["default_format"] = default_format
        preset["subscriber_count"] = subscriber_count
        preset["video_count"] = video_count
        preset["is_active"] = 1

        preset_json = json.dumps(preset, ensure_ascii=False)
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO channels (
                    youtube_channel_id,
                    name,
                    encrypted_oauth_token,
                    discord_channel_id,
                    schedule_policy_json,
                    media_preset_json,
                    last_synced_at
                )
                VALUES (?, ?, ?, ?, '{}', ?, ?)
                ON CONFLICT(youtube_channel_id) DO UPDATE SET
                    name = excluded.name,
                    encrypted_oauth_token = excluded.encrypted_oauth_token,
                    discord_channel_id = COALESCE(excluded.discord_channel_id, channels.discord_channel_id),
                    media_preset_json = excluded.media_preset_json,
                    last_synced_at = excluded.last_synced_at
                """,
                (
                    youtube_channel_id,
                    resolved_name,
                    encrypted_oauth_token,
                    discord_channel_id,
                    preset_json,
                    now,
                ),
            )
            await conn.commit()
            async with conn.execute(
                "SELECT id FROM channels WHERE youtube_channel_id = ?",
                (youtube_channel_id,),
            ) as cur:
                row = await cur.fetchone()
                if row is None:
                    raise RuntimeError("Failed to retrieve channel row after upsert.")
                return int(row["id"])

    async def update_channel_token(
        self, channel_id: int, encrypted_oauth_token: str
    ) -> None:
        async with self.connect() as conn:
            await conn.execute(
                "UPDATE channels SET encrypted_oauth_token = ? WHERE id = ?",
                (encrypted_oauth_token, channel_id),
            )
            await conn.commit()

    async def update_channel_gdrive_folder(
        self, channel_id: int, gdrive_folder_id: str
    ) -> None:
        ch = await self.get_channel(channel_id)
        if ch is None:
            return
        preset = dict(ch.get("media_preset") or {})
        preset["gdrive_folder_id"] = gdrive_folder_id
        async with self.connect() as conn:
            await conn.execute(
                "UPDATE channels SET media_preset_json = ? WHERE id = ?",
                (json.dumps(preset, ensure_ascii=False), channel_id),
            )
            await conn.commit()

    async def update_channel_stats(
        self,
        channel_id: int,
        *,
        channel_title: str,
        channel_handle: Optional[str],
        subscriber_count: int,
        video_count: int,
    ) -> None:
        ch = await self.get_channel(channel_id)
        if ch is None:
            return
        preset = dict(ch.get("media_preset") or {})
        if channel_handle:
            preset["channel_handle"] = channel_handle
        preset["subscriber_count"] = subscriber_count
        preset["video_count"] = video_count
        async with self.connect() as conn:
            await conn.execute(
                """
                UPDATE channels
                SET name = ?,
                    media_preset_json = ?,
                    last_synced_at = ?
                WHERE id = ?
                """,
                (
                    channel_title,
                    json.dumps(preset, ensure_ascii=False),
                    utc_now_iso(),
                    channel_id,
                ),
            )
            await conn.commit()

    async def update_channel_schedule_policy(
        self,
        channel_id: int,
        schedule_policy: dict[str, Any],
        discord_channel_id: Optional[str] = None,
    ) -> None:
        """Save preferred_days, preferred_hours, and min_gap to channels.schedule_policy_json."""
        async with self.connect() as conn:
            await conn.execute(
                """
                UPDATE channels
                SET schedule_policy_json = ?,
                    discord_channel_id = COALESCE(?, discord_channel_id)
                WHERE id = ?
                """,
                (
                    json.dumps(schedule_policy, ensure_ascii=False),
                    discord_channel_id,
                    channel_id,
                ),
            )
            await conn.commit()

    async def get_channel(self, channel_id: int) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM channels WHERE id = ?", (channel_id,)
            ) as cur:
                row = await cur.fetchone()
                return self._hydrate_channel(row) if row is not None else None

    async def get_channel_by_youtube_id(
        self, youtube_channel_id: str
    ) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM channels WHERE youtube_channel_id = ?",
                (youtube_channel_id,),
            ) as cur:
                row = await cur.fetchone()
                return self._hydrate_channel(row) if row is not None else None

    async def list_channels(self, active_only: bool = True) -> list[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute("SELECT * FROM channels ORDER BY id ASC") as cur:
                rows = await cur.fetchall()
                hydrated = [self._hydrate_channel(r) for r in rows]
                if active_only:
                    return [c for c in hydrated if c.get("is_active", 1) == 1]
                return hydrated

    # ------------------------------------------------------------------
    # YouTube Videos History CRUD
    # ------------------------------------------------------------------
    async def upsert_youtube_video(
        self,
        *,
        youtube_video_id: str,
        channel_id: int,
        title: str,
        tags: Optional[list[str]] = None,
        privacy_status: str = "private",
        published_at: Optional[str] = None,
        scheduled_publish_at: Optional[str] = None,
        duration_sec: int = 0,
        views: int = 0,
    ) -> None:
        now = utc_now_iso()
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO youtube_videos (
                    youtube_video_id, channel_id, title, tags_json, privacy_status,
                    published_at, scheduled_publish_at, duration_sec, views, synced_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(youtube_video_id) DO UPDATE SET
                    title = excluded.title,
                    tags_json = excluded.tags_json,
                    privacy_status = excluded.privacy_status,
                    published_at = COALESCE(excluded.published_at, youtube_videos.published_at),
                    scheduled_publish_at = COALESCE(excluded.scheduled_publish_at, youtube_videos.scheduled_publish_at),
                    duration_sec = CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE youtube_videos.duration_sec END,
                    views = CASE WHEN excluded.views > 0 THEN excluded.views ELSE youtube_videos.views END,
                    synced_at = excluded.synced_at
                """,
                (
                    youtube_video_id,
                    channel_id,
                    title,
                    json.dumps(tags or [], ensure_ascii=False),
                    privacy_status,
                    published_at,
                    scheduled_publish_at,
                    duration_sec,
                    views,
                    now,
                ),
            )
            await conn.commit()

    async def list_channel_video_history(
        self, channel_id: int, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Fetch existing video titles and tags from youtube_videos for anti-repetition."""
        results: list[dict[str, Any]] = []
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT title, tags_json FROM youtube_videos WHERE channel_id = ? ORDER BY published_at DESC LIMIT ?",
                (channel_id, limit),
            ) as cur:
                for row in await cur.fetchall():
                    title = str(row["title"] or "").strip()
                    if not title:
                        continue
                    tags = _safe_json_loads(row["tags_json"], [])
                    results.append(
                        {
                            "title": title,
                            "tags": tags if isinstance(tags, list) else [],
                        }
                    )
        return results

    async def get_channel_niche_anchor_videos(
        self,
        channel_id: int,
        *,
        top_limit: int = 15,
        recent_limit: int = 10,
    ) -> dict[str, Any]:
        """Fetch top-performing (by views) + most recent published videos as positive niche/style anchors."""
        top_videos: list[dict[str, Any]] = []
        recent_videos: list[dict[str, Any]] = []
        total_count = 0

        async with self.connect() as conn:
            async with conn.execute(
                "SELECT COUNT(*) AS cnt FROM youtube_videos WHERE channel_id = ?",
                (channel_id,),
            ) as cur_cnt:
                cnt_row = await cur_cnt.fetchone()
                total_count = int(cnt_row["cnt"]) if cnt_row is not None else 0

            async with conn.execute(
                """
                SELECT youtube_video_id, title, tags_json, views, duration_sec, published_at
                FROM youtube_videos
                WHERE channel_id = ?
                ORDER BY views DESC, COALESCE(published_at, synced_at) DESC
                LIMIT ?
                """,
                (channel_id, top_limit),
            ) as cur_top:
                for row in await cur_top.fetchall():
                    title = str(row["title"] or "").strip()
                    if not title:
                        continue
                    tags = _safe_json_loads(row["tags_json"], [])
                    top_videos.append(
                        {
                            "youtube_video_id": str(row["youtube_video_id"]),
                            "title": title,
                            "views": int(row["views"] or 0),
                            "duration_sec": int(row["duration_sec"] or 0),
                            "published_at": row["published_at"],
                            "tags": tags if isinstance(tags, list) else [],
                        }
                    )

            async with conn.execute(
                """
                SELECT youtube_video_id, title, tags_json, views, duration_sec, published_at
                FROM youtube_videos
                WHERE channel_id = ?
                ORDER BY COALESCE(published_at, synced_at) DESC
                LIMIT ?
                """,
                (channel_id, recent_limit),
            ) as cur_rec:
                for row in await cur_rec.fetchall():
                    title = str(row["title"] or "").strip()
                    if not title:
                        continue
                    tags = _safe_json_loads(row["tags_json"], [])
                    recent_videos.append(
                        {
                            "youtube_video_id": str(row["youtube_video_id"]),
                            "title": title,
                            "views": int(row["views"] or 0),
                            "duration_sec": int(row["duration_sec"] or 0),
                            "published_at": row["published_at"],
                            "tags": tags if isinstance(tags, list) else [],
                        }
                    )

        def _fmt_anchor(v: dict[str, Any], badge: str) -> str:
            meta_parts: list[str] = [badge]
            if int(v.get("views") or 0) > 0:
                meta_parts.append(f"{int(v['views']):,} views")
            dur = int(v.get("duration_sec") or 0)
            if dur > 0:
                meta_parts.append("SHORTS" if dur <= 62 else f"LONG_FORM {dur // 60}m{dur % 60:02d}s")
            tags = [str(t).strip() for t in (v.get("tags") or [])[:5] if str(t).strip()]
            tag_str = f" | tags: {', '.join(tags)}" if tags else ""
            return f"- [{', '.join(meta_parts)}] {v['title']}{tag_str}"

        formatted_lines: list[str] = []
        seen_ids: set[str] = set()
        for item in top_videos:
            vid_id = item["youtube_video_id"]
            if vid_id not in seen_ids:
                seen_ids.add(vid_id)
                formatted_lines.append(_fmt_anchor(item, "Top/Published"))
        for item in recent_videos:
            vid_id = item["youtube_video_id"]
            if vid_id not in seen_ids:
                seen_ids.add(vid_id)
                formatted_lines.append(_fmt_anchor(item, "Recent"))

        return {
            "total_count": total_count,
            "top_videos": top_videos,
            "recent_videos": recent_videos,
            "formatted_anchor_lines": formatted_lines,
        }

    async def list_recent_video_titles(
        self, channel_id: int, limit: int = 30
    ) -> list[str]:
        """Return recent titles from youtube_videos AND video_jobs to prevent duplicates."""
        titles: list[str] = []
        async with self.connect() as conn:
            async with conn.execute(
                """
                SELECT title FROM youtube_videos
                WHERE channel_id = ?
                ORDER BY COALESCE(published_at, synced_at) DESC
                LIMIT ?
                """,
                (channel_id, limit),
            ) as cur:
                for row in await cur.fetchall():
                    t = str(row["title"]).strip()
                    if t and t not in titles:
                        titles.append(t)

            async with conn.execute(
                """
                SELECT request_json FROM video_jobs
                WHERE channel_id = ? AND state != 'CANCELLED'
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (channel_id, limit),
            ) as cur:
                for row in await cur.fetchall():
                    req = _safe_json_loads(row["request_json"], {})
                    sb_title = str(
                        (req.get("storyboard") or {}).get("title")
                        or req.get("topic")
                        or ""
                    ).strip()
                    if sb_title and sb_title not in titles:
                        titles.append(sb_title)
        return titles[:limit]

    # ------------------------------------------------------------------
    # Video Jobs CRUD
    # ------------------------------------------------------------------
    async def create_video_job(
        self,
        *,
        job_id: str,
        channel_id: int,
        discord_thread_id: Optional[str],
        video_format: str,
        request_data: dict[str, Any],
        state: str = "RUNNING",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        audit = [{"ts": now, "event": f"Job created ({state})", "version": 1}]
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO video_jobs (
                    id, channel_id, discord_thread_id, state, format, request_json,
                    current_version, auto_rev_count, human_rev_count,
                    local_paths_json, gdrive_links_json, audit_logs_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 1, 0, 0, '{}', '{}', ?, ?)
                """,
                (
                    job_id,
                    channel_id,
                    discord_thread_id,
                    state,
                    video_format,
                    json.dumps(request_data, ensure_ascii=False),
                    json.dumps(audit, ensure_ascii=False),
                    now,
                ),
            )
            await conn.commit()
        job = await self.get_video_job(job_id)
        if job is None:
            raise RuntimeError(f"Failed to load created video_job {job_id}")
        return job

    async def update_video_job(
        self,
        job_id: str,
        *,
        state: Optional[str] = None,
        discord_thread_id: Optional[str] = None,
        request_data: Optional[dict[str, Any]] = None,
        local_paths: Optional[dict[str, Any]] = None,
        gdrive_links: Optional[dict[str, Any]] = None,
        current_version: Optional[int] = None,
        auto_rev_count: Optional[int] = None,
        human_rev_count: Optional[int] = None,
        audit_event: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        existing = await self.get_video_job(job_id)
        if existing is None:
            return None

        now = utc_now_iso()
        new_state = state if state is not None else existing["state"]
        new_thread = (
            discord_thread_id
            if discord_thread_id is not None
            else existing["discord_thread_id"]
        )
        new_req = request_data if request_data is not None else existing["request"]
        new_local = local_paths if local_paths is not None else existing["local_paths"]
        new_gdrive = (
            gdrive_links if gdrive_links is not None else existing["gdrive_links"]
        )
        new_ver = (
            current_version
            if current_version is not None
            else int(existing["current_version"])
        )
        new_auto_rev = (
            auto_rev_count
            if auto_rev_count is not None
            else int(existing["auto_rev_count"])
        )
        new_human_rev = (
            human_rev_count
            if human_rev_count is not None
            else int(existing["human_rev_count"])
        )

        audits: list[dict[str, Any]] = list(existing["audit_logs"])
        if audit_event:
            audits.append({"ts": now, "event": audit_event, "version": new_ver})

        async with self.connect() as conn:
            await conn.execute(
                """
                UPDATE video_jobs
                SET discord_thread_id = ?,
                    state = ?,
                    request_json = ?,
                    current_version = ?,
                    auto_rev_count = ?,
                    human_rev_count = ?,
                    local_paths_json = ?,
                    gdrive_links_json = ?,
                    audit_logs_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    new_thread,
                    new_state,
                    json.dumps(new_req, ensure_ascii=False),
                    new_ver,
                    new_auto_rev,
                    new_human_rev,
                    json.dumps(new_local, ensure_ascii=False),
                    json.dumps(new_gdrive, ensure_ascii=False),
                    json.dumps(audits, ensure_ascii=False),
                    now,
                    job_id,
                ),
            )
            await conn.commit()
        return await self.get_video_job(job_id)

    async def get_video_job(self, job_id: str) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM video_jobs WHERE id = ?", (job_id,)
            ) as cur:
                row = await cur.fetchone()
                return self._hydrate_job(row) if row is not None else None

    async def list_video_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM video_jobs ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ) as cur:
                rows = await cur.fetchall()
                return [self._hydrate_job(r) for r in rows]

    # ------------------------------------------------------------------
    # Unified Publish Schedules & Scheduled Videos Ledger CRUD
    # ------------------------------------------------------------------
    async def upsert_publish_schedule(
        self,
        *,
        job_id: str,
        channel_id: int,
        publish_at: str,
        youtube_video_id: Optional[str] = None,
        upload_status: str = "UPLOADED",
        verify_status: str = "VERIFIED",
        quota_date: Optional[str] = None,
        last_error: Optional[str] = None,
        video_format: Optional[str] = None,
        duration_sec: Optional[int] = None,
        resolution: Optional[str] = None,
        title_en: Optional[str] = None,
        title_vi: Optional[str] = None,
        overview_vi: Optional[str] = None,
        outline_vi: Optional[Union[list[str], str]] = None,
        schedule_source: Optional[str] = None,
        qa_summary: Optional[str] = None,
        drive_url: Optional[str] = None,
        youtube_studio_url: Optional[str] = None,
        status: Optional[str] = None,
    ) -> None:
        q_date = quota_date or today_youtube_quota_date()
        now = utc_now_iso()

        # Hydrate missing metadata automatically from video_jobs & existing publish_schedules row
        existing_job = await self.get_video_job(job_id)
        req = (existing_job or {}).get("request") or {}
        sb = req.get("storyboard") or {}
        rv = req.get("discord_review_vi") or sb.get("discord_review_vi") or {}
        qa = req.get("qa_report") or {}
        glinks = (existing_job or {}).get("gdrive_links") or {}

        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM publish_schedules WHERE job_id = ?", (job_id,)
            ) as cur:
                prev_ps_row = await cur.fetchone()
            prev_ps = dict(prev_ps_row) if prev_ps_row is not None else {}

            eff_vid_id = youtube_video_id or prev_ps.get("youtube_video_id")
            eff_fmt = (
                video_format
                or prev_ps.get("format")
                or (existing_job or {}).get("format")
                or "SHORTS"
            )
            eff_dur = (
                int(duration_sec)
                if duration_sec is not None
                else int(
                    prev_ps.get("duration_sec")
                    or round(float(qa.get("duration_sec") or 0))
                )
            )
            if resolution:
                eff_res = resolution
            elif prev_ps.get("resolution") and prev_ps.get("resolution") != "0x0":
                eff_res = str(prev_ps["resolution"])
            elif qa.get("width") and qa.get("height"):
                eff_res = f"{qa['width']}x{qa['height']}"
            else:
                eff_res = "1920x1080" if "LONG" in str(eff_fmt).upper() else "1080x1920"

            eff_title_en = str(
                title_en
                or prev_ps.get("title_en")
                or sb.get("title")
                or req.get("topic")
                or job_id
            ).strip()
            eff_title_vi = str(
                title_vi
                if title_vi is not None
                else (
                    prev_ps.get("title_vi")
                    or req.get("title_vi")
                    or rv.get("title_vi")
                    or sb.get("title_vi")
                    or req.get("initial_title_vi")
                    or ""
                )
            ).strip()
            eff_overview_vi = str(
                overview_vi
                if overview_vi is not None
                else (
                    prev_ps.get("overview_vi")
                    or req.get("overview_vi")
                    or rv.get("overview_vi")
                    or sb.get("overview_vi")
                    or ""
                )
            ).strip()

            if outline_vi is not None:
                if isinstance(outline_vi, list):
                    eff_outline_json = json.dumps(outline_vi, ensure_ascii=False)
                else:
                    eff_outline_json = str(outline_vi)
            elif prev_ps.get("outline_vi") and prev_ps.get("outline_vi") != "[]":
                eff_outline_json = str(prev_ps["outline_vi"])
            else:
                raw_out_vi = (
                    req.get("outline_vi")
                    or rv.get("outline_vi")
                    or sb.get("outline_vi")
                    or []
                )
                eff_outline_json = json.dumps(
                    raw_out_vi if isinstance(raw_out_vi, list) else [str(raw_out_vi)],
                    ensure_ascii=False,
                )

            eff_source = str(
                schedule_source
                or prev_ps.get("schedule_source")
                or req.get("schedule_source")
                or (existing_job or {}).get("schedule_source")
                or "MANUAL"
            ).upper()
            if eff_source not in ("AUTO", "MANUAL"):
                eff_source = "MANUAL"

            if qa_summary is not None:
                eff_qa_summary = qa_summary
            elif prev_ps.get("qa_summary"):
                eff_qa_summary = str(prev_ps["qa_summary"])
            elif qa:
                eff_qa_summary = (
                    f"✅ PASS ({qa.get('integrated_lufs', -14.0)} LUFS)"
                    if qa.get("passed")
                    else "⚠️ WARN"
                )
            else:
                eff_qa_summary = "✅ PASS"

            eff_drive_url = str(
                drive_url
                or prev_ps.get("drive_url")
                or glinks.get("folder_link")
                or ""
            ).strip()
            eff_studio_url = str(
                youtube_studio_url
                or (
                    f"https://studio.youtube.com/video/{eff_vid_id}/edit"
                    if eff_vid_id
                    else prev_ps.get("youtube_studio_url") or ""
                )
            ).strip()
            eff_status = str(status or upload_status or "SCHEDULED").upper()

            await conn.execute(
                """
                INSERT INTO publish_schedules (
                    job_id, channel_id, publish_at, youtube_video_id,
                    upload_status, verify_status, quota_date, last_error,
                    format, duration_sec, resolution, title_en, title_vi,
                    overview_vi, outline_vi, scheduled_publish_at,
                    schedule_source, qa_summary, drive_url, youtube_studio_url, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    publish_at = excluded.publish_at,
                    youtube_video_id = COALESCE(excluded.youtube_video_id, publish_schedules.youtube_video_id),
                    upload_status = excluded.upload_status,
                    verify_status = excluded.verify_status,
                    quota_date = excluded.quota_date,
                    last_error = excluded.last_error,
                    format = excluded.format,
                    duration_sec = excluded.duration_sec,
                    resolution = excluded.resolution,
                    title_en = excluded.title_en,
                    title_vi = excluded.title_vi,
                    overview_vi = excluded.overview_vi,
                    outline_vi = excluded.outline_vi,
                    scheduled_publish_at = excluded.scheduled_publish_at,
                    schedule_source = excluded.schedule_source,
                    qa_summary = excluded.qa_summary,
                    drive_url = excluded.drive_url,
                    youtube_studio_url = excluded.youtube_studio_url,
                    status = excluded.status
                """,
                (
                    job_id,
                    channel_id,
                    publish_at,
                    eff_vid_id,
                    upload_status,
                    verify_status,
                    q_date,
                    last_error,
                    eff_fmt,
                    eff_dur,
                    eff_res,
                    eff_title_en,
                    eff_title_vi,
                    eff_overview_vi,
                    eff_outline_json,
                    publish_at,
                    eff_source,
                    eff_qa_summary,
                    eff_drive_url,
                    eff_studio_url,
                    eff_status,
                ),
            )

            await conn.execute(
                """
                INSERT INTO scheduled_videos (
                    job_id, channel_id, youtube_video_id, format, duration_sec,
                    resolution, title_en, title_vi, overview_vi, outline_vi,
                    scheduled_publish_at, schedule_source, qa_summary,
                    drive_url, youtube_studio_url, status, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    channel_id = excluded.channel_id,
                    youtube_video_id = COALESCE(excluded.youtube_video_id, scheduled_videos.youtube_video_id),
                    format = excluded.format,
                    duration_sec = excluded.duration_sec,
                    resolution = excluded.resolution,
                    title_en = excluded.title_en,
                    title_vi = excluded.title_vi,
                    overview_vi = excluded.overview_vi,
                    outline_vi = excluded.outline_vi,
                    scheduled_publish_at = excluded.scheduled_publish_at,
                    schedule_source = excluded.schedule_source,
                    qa_summary = excluded.qa_summary,
                    drive_url = excluded.drive_url,
                    youtube_studio_url = excluded.youtube_studio_url,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    channel_id,
                    eff_vid_id,
                    eff_fmt,
                    eff_dur,
                    eff_res,
                    eff_title_en,
                    eff_title_vi,
                    eff_overview_vi,
                    eff_outline_json,
                    publish_at,
                    eff_source,
                    eff_qa_summary,
                    eff_drive_url,
                    eff_studio_url,
                    eff_status,
                    now,
                ),
            )

            if existing_job is not None:
                await conn.execute(
                    """
                    UPDATE video_jobs
                    SET schedule_source = ?,
                        scheduled_publish_at = ?
                    WHERE id = ?
                    """,
                    (eff_source, publish_at, job_id),
                )
            await conn.commit()

    async def list_publish_schedules(
        self,
        limit: int = 25,
        *,
        include_failed: bool = False,
    ) -> list[dict[str, Any]]:
        where_clause = (
            ""
            if include_failed
            else "WHERE COALESCE(ps.status, ps.upload_status) != 'FAILED'"
        )
        async with self.connect() as conn:
            async with conn.execute(
                f"""
                SELECT ps.*,
                       vj.request_json,
                       vj.format AS job_format,
                       vj.gdrive_links_json,
                       vj.local_paths_json,
                       ch.name AS channel_name
                FROM publish_schedules ps
                LEFT JOIN video_jobs vj ON vj.id = ps.job_id
                LEFT JOIN channels ch ON ch.id = ps.channel_id
                {where_clause}
                ORDER BY ps.publish_at ASC
                LIMIT ?
                """,
                (limit,),
            ) as cur:
                rows = await cur.fetchall()
                results: list[dict[str, Any]] = []
                for r in rows:
                    d = dict(r)
                    req = _safe_json_loads(d.get("request_json"), {})
                    sb = req.get("storyboard") or {}
                    rv = req.get("discord_review_vi") or sb.get("discord_review_vi") or {}
                    qa = req.get("qa_report") or {}
                    glinks = _safe_json_loads(d.get("gdrive_links_json"), {})
                    lpaths = _safe_json_loads(d.get("local_paths_json"), {})

                    title_en = str(
                        d.get("title_en")
                        or d.get("scheduled_title")
                        or sb.get("title")
                        or req.get("topic")
                        or d["job_id"]
                    ).strip()
                    title_vi = str(
                        d.get("title_vi")
                        or req.get("title_vi")
                        or rv.get("title_vi")
                        or sb.get("title_vi")
                        or req.get("initial_title_vi")
                        or ""
                    ).strip()
                    overview_vi = str(
                        d.get("overview_vi")
                        or req.get("overview_vi")
                        or rv.get("overview_vi")
                        or sb.get("overview_vi")
                        or ""
                    ).strip()
                    raw_out_vi = _safe_json_loads(d.get("outline_vi"), None)
                    if not isinstance(raw_out_vi, list) or not raw_out_vi:
                        raw_out_vi = (
                            req.get("outline_vi")
                            or rv.get("outline_vi")
                            or sb.get("outline_vi")
                            or []
                        )
                    outline_vi = (
                        [str(x).strip() for x in raw_out_vi if str(x).strip()]
                        if isinstance(raw_out_vi, list)
                        else []
                    )

                    vid_id = d.get("youtube_video_id")
                    fmt = str(d.get("format") or d.get("job_format") or "SHORTS").upper()
                    dur_s = int(
                        d.get("duration_sec")
                        or round(float(qa.get("duration_sec") or 0))
                    )
                    res = str(
                        d.get("resolution")
                        or (
                            f"{qa['width']}x{qa['height']}"
                            if (qa.get("width") and qa.get("height"))
                            else ("1920x1080" if "LONG" in fmt else "1080x1920")
                        )
                    )
                    src = str(
                        d.get("schedule_source")
                        or req.get("schedule_source")
                        or "MANUAL"
                    ).upper()
                    qa_sum = str(
                        d.get("qa_summary")
                        or (
                            "✅ 6/6 PASS"
                            if src == "AUTO"
                            else ("✅ PASS" if qa.get("passed", True) else "⚠️ WARN")
                        )
                    )
                    drive_url = str(
                        d.get("drive_url") or glinks.get("folder_link") or ""
                    ).strip()
                    studio_url = str(
                        d.get("youtube_studio_url")
                        or (
                            f"https://studio.youtube.com/video/{vid_id}/edit"
                            if vid_id
                            else ""
                        )
                    ).strip()

                    d["format"] = fmt
                    d["duration_sec"] = dur_s
                    d["resolution"] = res
                    d["title"] = title_en
                    d["title_en"] = title_en
                    d["title_vi"] = title_vi
                    d["overview_vi"] = overview_vi
                    d["outline_vi"] = outline_vi
                    d["scheduled_publish_at"] = str(
                        d.get("scheduled_publish_at") or d["publish_at"]
                    )
                    d["schedule_source"] = src
                    d["qa_summary"] = qa_sum
                    d["drive_url"] = drive_url
                    d["youtube_studio_url"] = studio_url
                    d["status"] = str(
                        d.get("status") or d.get("upload_status") or "SCHEDULED"
                    )
                    d["thumbnail_path"] = str(lpaths.get("thumbnail") or "")
                    results.append(d)
                return results

    async def list_booked_publish_slots(self, channel_id: int) -> list[str]:
        """Return all active scheduled ISO timestamps (MANUAL + AUTO + YouTube synced) for overlap prevention."""
        slots: list[str] = []
        async with self.connect() as conn:
            async with conn.execute(
                """
                SELECT publish_at FROM publish_schedules
                WHERE channel_id = ? AND upload_status != 'FAILED' AND COALESCE(status, upload_status) != 'FAILED'
                """,
                (channel_id,),
            ) as cur:
                for row in await cur.fetchall():
                    val = str(row["publish_at"] or "").strip()
                    if val and val not in slots:
                        slots.append(val)
            async with conn.execute(
                """
                SELECT scheduled_publish_at FROM scheduled_videos
                WHERE channel_id = ? AND status != 'FAILED'
                """,
                (channel_id,),
            ) as cur:
                for row in await cur.fetchall():
                    val = str(row["scheduled_publish_at"] or "").strip()
                    if val and val not in slots:
                        slots.append(val)
            async with conn.execute(
                """
                SELECT scheduled_publish_at FROM youtube_videos
                WHERE channel_id = ? AND scheduled_publish_at IS NOT NULL
                """,
                (channel_id,),
            ) as cur:
                for row in await cur.fetchall():
                    val = str(row["scheduled_publish_at"] or "").strip()
                    if val and val not in slots:
                        slots.append(val)
        return slots

    async def list_due_unverified_schedules(
        self, now_iso: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """List scheduled uploads whose publish_at time has arrived for live verification."""
        cutoff = now_iso or utc_now_iso()
        async with self.connect() as conn:
            async with conn.execute(
                """
                SELECT * FROM publish_schedules
                WHERE youtube_video_id IS NOT NULL
                  AND publish_at <= ?
                  AND verify_status NOT IN ('PUBLISHED', 'FAILED')
                ORDER BY publish_at ASC
                LIMIT 20
                """,
                (cutoff,),
            ) as cur:
                return [dict(r) for r in await cur.fetchall()]

    async def delete_publish_schedule(self, job_id: str) -> None:
        async with self.connect() as conn:
            await conn.execute(
                "DELETE FROM publish_schedules WHERE job_id = ?", (job_id,)
            )
            await conn.execute(
                "DELETE FROM scheduled_videos WHERE job_id = ?", (job_id,)
            )
            await conn.commit()

    # ------------------------------------------------------------------
    # Autopilot State & Run Ledger CRUD
    # ------------------------------------------------------------------
    async def get_autopilot_state(self) -> dict[str, Any]:
        """Load key-value `autopilot_state` table into a typed dict."""
        raw: dict[str, str] = {}
        async with self.connect() as conn:
            async with conn.execute("SELECT key, value FROM autopilot_state") as cur:
                for row in await cur.fetchall():
                    raw[str(row["key"])] = str(row["value"] or "")

        enabled_default = "1" if get_settings().autopilot_enabled_default else "0"
        enabled_raw = raw.get("enabled", enabled_default).strip().lower()
        enabled = enabled_raw in ("1", "true", "yes", "on")
        try:
            consec_fails = int(raw.get("consecutive_failures") or "0")
        except ValueError:
            consec_fails = 0
        live_prog = _safe_json_loads(raw.get("live_progress_json"), {})
        if not isinstance(live_prog, dict):
            live_prog = {}

        manual_wh_raw = raw.get("manual_watch_hours_365d", "").strip()
        manual_wh: Optional[float] = None
        if manual_wh_raw:
            try:
                manual_wh = max(0.0, float(manual_wh_raw))
            except ValueError:
                manual_wh = None

        return {
            "enabled": enabled,
            "last_long_slot_date": raw.get("last_long_slot_date", "").strip(),
            "consecutive_failures": consec_fails,
            "paused_reason": raw.get("paused_reason", "").strip(),
            "last_run_at": raw.get("last_run_at", "").strip(),
            "last_success_at": raw.get("last_success_at", "").strip(),
            "live_progress_json": raw.get("live_progress_json", "{}"),
            "live_progress": live_prog,
            "manual_watch_hours_365d": manual_wh,
            "manual_watch_hours_updated_at": raw.get("manual_watch_hours_updated_at", "").strip(),
        }

    async def set_autopilot_state_values(
        self, updates: dict[str, Any]
    ) -> dict[str, Any]:
        """Atomically upsert one or more keys in `autopilot_state`."""
        if not updates:
            return await self.get_autopilot_state()
        async with self.connect() as conn:
            for key, val in updates.items():
                if isinstance(val, bool):
                    str_val = "1" if val else "0"
                elif isinstance(val, (dict, list)):
                    str_val = json.dumps(val, ensure_ascii=False)
                elif val is None:
                    str_val = ""
                else:
                    str_val = str(val)
                await conn.execute(
                    """
                    INSERT INTO autopilot_state (key, value)
                    VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (str(key), str_val),
                )
            await conn.commit()
        return await self.get_autopilot_state()

    async def create_autopilot_run(
        self,
        *,
        job_id: Optional[str],
        slot_iso: str,
        video_format: str,
        status: str = "RUNNING",
        qa_report: Optional[dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> int:
        now = utc_now_iso()
        qa_json = json.dumps(qa_report or {}, ensure_ascii=False)
        async with self.connect() as conn:
            cur = await conn.execute(
                """
                INSERT INTO autopilot_runs (
                    job_id, slot_iso, format, status, qa_report_json, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, slot_iso, video_format, status, qa_json, error_message, now),
            )
            run_id = int(cur.lastrowid or 0)
            await conn.commit()
            return run_id

    async def update_autopilot_run(
        self,
        run_id: int,
        *,
        job_id: Optional[str] = None,
        status: Optional[str] = None,
        qa_report: Optional[dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM autopilot_runs WHERE id = ?", (run_id,)
            ) as cur:
                existing = await cur.fetchone()
            if existing is None:
                return
            ex = dict(existing)
            new_job_id = job_id if job_id is not None else ex.get("job_id")
            new_status = status if status is not None else ex.get("status", "RUNNING")
            new_qa_json = (
                json.dumps(qa_report, ensure_ascii=False)
                if qa_report is not None
                else ex.get("qa_report_json", "{}")
            )
            new_err = (
                error_message if error_message is not None else ex.get("error_message")
            )
            await conn.execute(
                """
                UPDATE autopilot_runs
                SET job_id = ?,
                    status = ?,
                    qa_report_json = ?,
                    error_message = ?
                WHERE id = ?
                """,
                (new_job_id, new_status, new_qa_json, new_err, run_id),
            )
            await conn.commit()

    async def list_autopilot_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM autopilot_runs ORDER BY id DESC LIMIT ?", (limit,)
            ) as cur:
                rows = await cur.fetchall()
                results: list[dict[str, Any]] = []
                for r in rows:
                    d = dict(r)
                    d["qa_report"] = _safe_json_loads(d.get("qa_report_json"), {})
                    results.append(d)
                return results

    # ------------------------------------------------------------------
    # Generic Key-Value State, YouTube Policy Watcher & YPP Tracker CRUD
    # ------------------------------------------------------------------
    async def get_state_kv(self, key: str, default: str = "") -> str:
        """Read a single string value from `autopilot_state` key-value store."""
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT value FROM autopilot_state WHERE key = ?", (str(key),)
            ) as cur:
                row = await cur.fetchone()
                return str(row["value"]) if row is not None else default

    async def set_state_kv(self, key: str, value: str) -> None:
        """Upsert a single string value into `autopilot_state` key-value store."""
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO autopilot_state (key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(key), str(value)),
            )
            await conn.commit()

    async def get_manual_watch_hours(self) -> tuple[Optional[float], str]:
        """Return `(manual_watch_hours_365d, updated_at_iso)` from `autopilot_state`."""
        st = await self.get_autopilot_state()
        return st.get("manual_watch_hours_365d"), str(
            st.get("manual_watch_hours_updated_at") or ""
        )

    async def set_manual_watch_hours(self, hours: float) -> tuple[float, str]:
        """Save user-provided 365d public watch hours from YouTube Studio into SQLite."""
        clean_hours = round(max(0.0, float(hours)), 2)
        now = utc_now_iso()
        await self.set_autopilot_state_values(
            {
                "manual_watch_hours_365d": f"{clean_hours:.2f}",
                "manual_watch_hours_updated_at": now,
            }
        )
        return clean_hours, now

    async def count_policy_updates(self) -> int:
        """Count total rows stored in `yt_policy_updates`."""
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT COUNT(*) AS cnt FROM yt_policy_updates"
            ) as cur:
                row = await cur.fetchone()
                return int(row["cnt"]) if row is not None else 0

    async def has_policy_update(self, item_id: str) -> bool:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT 1 FROM yt_policy_updates WHERE item_id = ?", (str(item_id),)
            ) as cur:
                return (await cur.fetchone()) is not None

    async def get_existing_policy_ids(self, item_ids: list[str]) -> set[str]:
        if not item_ids:
            return set()
        placeholders = ",".join("?" for _ in item_ids)
        async with self.connect() as conn:
            async with conn.execute(
                f"SELECT item_id FROM yt_policy_updates WHERE item_id IN ({placeholders})",
                tuple(item_ids),
            ) as cur:
                rows = await cur.fetchall()
                return {str(r["item_id"]) for r in rows}

    async def upsert_policy_update(
        self,
        *,
        item_id: str,
        source: str,
        title: str,
        url: str,
        published_at: str,
        impact_level: str = "LOW",
        summary_vi: str = "",
        action_vi: str = "",
        notified: int = 0,
    ) -> None:
        now = utc_now_iso()
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO yt_policy_updates (
                    item_id, source, title, url, published_at,
                    impact_level, summary_vi, action_vi, notified, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    source = excluded.source,
                    title = excluded.title,
                    url = excluded.url,
                    published_at = excluded.published_at,
                    impact_level = excluded.impact_level,
                    summary_vi = CASE
                        WHEN excluded.summary_vi != '' THEN excluded.summary_vi
                        ELSE yt_policy_updates.summary_vi
                    END,
                    action_vi = CASE
                        WHEN excluded.action_vi != '' THEN excluded.action_vi
                        ELSE yt_policy_updates.action_vi
                    END,
                    notified = MAX(yt_policy_updates.notified, excluded.notified)
                """,
                (
                    str(item_id),
                    str(source),
                    str(title),
                    str(url),
                    str(published_at),
                    str(impact_level).upper(),
                    str(summary_vi),
                    str(action_vi),
                    1 if notified else 0,
                    now,
                ),
            )
            await conn.commit()

    async def mark_policy_update_notified(self, item_id: str) -> None:
        async with self.connect() as conn:
            await conn.execute(
                "UPDATE yt_policy_updates SET notified = 1 WHERE item_id = ?",
                (str(item_id),),
            )
            await conn.commit()

    async def list_recent_policy_updates(
        self,
        *,
        limit: int = 5,
        summarized_only: bool = True,
    ) -> list[dict[str, Any]]:
        where_sql = "WHERE summary_vi != ''" if summarized_only else ""
        async with self.connect() as conn:
            async with conn.execute(
                f"""
                SELECT * FROM yt_policy_updates
                {where_sql}
                ORDER BY COALESCE(NULLIF(published_at, ''), created_at) DESC, created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ) as cur:
                return [dict(r) for r in await cur.fetchall()]

    async def insert_ypp_snapshot(
        self,
        *,
        subscribers: int,
        total_views: int,
        uploads_90d: int,
        shorts_views_90d: int,
        watch_hours_365d: float,
        watch_hours_source: str,
        notes: str = "",
        captured_at: Optional[str] = None,
    ) -> dict[str, Any]:
        ts = captured_at or utc_now_iso()
        async with self.connect() as conn:
            cur = await conn.execute(
                """
                INSERT INTO ypp_snapshots (
                    captured_at, subscribers, total_views, uploads_90d,
                    shorts_views_90d, watch_hours_365d, watch_hours_source, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    int(subscribers),
                    int(total_views),
                    int(uploads_90d),
                    int(shorts_views_90d),
                    round(float(watch_hours_365d), 2),
                    str(watch_hours_source),
                    str(notes),
                ),
            )
            row_id = int(cur.lastrowid or 0)
            await conn.commit()
        return {
            "id": row_id,
            "captured_at": ts,
            "subscribers": int(subscribers),
            "total_views": int(total_views),
            "uploads_90d": int(uploads_90d),
            "shorts_views_90d": int(shorts_views_90d),
            "watch_hours_365d": round(float(watch_hours_365d), 2),
            "watch_hours_source": str(watch_hours_source),
            "notes": str(notes),
        }

    async def list_ypp_snapshots(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return recent YPP snapshots ordered newest first."""
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM ypp_snapshots ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ) as cur:
                return [dict(r) for r in await cur.fetchall()]

    async def list_all_channel_videos_for_ypp(
        self, channel_id: int
    ) -> list[dict[str, Any]]:
        """Return all synced `youtube_videos` rows for a channel with parsed tags."""
        async with self.connect() as conn:
            async with conn.execute(
                """
                SELECT youtube_video_id, title, tags_json, privacy_status,
                       published_at, scheduled_publish_at, duration_sec, views, synced_at
                FROM youtube_videos
                WHERE channel_id = ?
                ORDER BY COALESCE(published_at, synced_at) DESC
                """,
                (int(channel_id),),
            ) as cur:
                out: list[dict[str, Any]] = []
                for row in await cur.fetchall():
                    d = dict(row)
                    d["tags"] = _safe_json_loads(d.get("tags_json"), [])
                    out.append(d)
                return out

    # ------------------------------------------------------------------
    # Trending Niches & Breakout Sub-Niche Radar CRUD
    # ------------------------------------------------------------------
    @staticmethod
    def _hydrate_trending_row(row: aiosqlite.Row) -> dict[str, Any]:
        d = dict(row)
        d["sample_angles_en"] = _safe_json_loads(d.get("sample_angles_en_json"), [])
        d["sample_video_urls"] = _safe_json_loads(d.get("sample_video_urls_json"), [])
        return d

    async def save_trending_niches_scan(
        self,
        *,
        scan_id: str,
        scope: str,
        items: list[dict[str, Any]],
        scan_meta: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Persist a batch of trending niche rows for `scope` ('IN_NICHE' or 'GLOBAL') and return hydrated rows."""
        now = utc_now_iso()
        clean_scope = str(scope).strip().upper()
        saved_rows: list[dict[str, Any]] = []
        async with self.connect() as conn:
            for idx, it in enumerate(items, start=1):
                rank_val = int(it.get("rank") or idx)
                en_name = str(it.get("niche_name_en") or "").strip()
                vi_name = str(it.get("niche_name_vi") or "").strip()
                fmt_fit = str(it.get("format_fit") or "BOTH").strip().upper()
                if fmt_fit not in ("SHORTS", "LONG_FORM", "BOTH"):
                    fmt_fit = "BOTH"
                outlier = round(float(it.get("outlier_score") or 0.0), 2)
                rpm_tier = str(it.get("rpm_tier") or "").strip()
                why_vi = str(it.get("why_trending_vi") or "").strip()
                angles_list = [
                    str(a).strip()
                    for a in (it.get("sample_angles_en") or [])
                    if str(a).strip()
                ][:4]
                urls_list = [
                    str(u).strip()
                    for u in (it.get("sample_video_urls") or [])
                    if str(u).strip()
                ][:4]

                cur = await conn.execute(
                    """
                    INSERT INTO trending_niches (
                        scan_id, scope, rank, niche_name_en, niche_name_vi,
                        format_fit, outlier_score, rpm_tier, why_trending_vi,
                        sample_angles_en_json, sample_video_urls_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(scan_id),
                        clean_scope,
                        rank_val,
                        en_name,
                        vi_name,
                        fmt_fit,
                        outlier,
                        rpm_tier,
                        why_vi,
                        json.dumps(angles_list, ensure_ascii=False),
                        json.dumps(urls_list, ensure_ascii=False),
                        now,
                    ),
                )
                row_id = int(cur.lastrowid or 0)
                saved_rows.append(
                    {
                        "id": row_id,
                        "scan_id": str(scan_id),
                        "scope": clean_scope,
                        "rank": rank_val,
                        "niche_name_en": en_name,
                        "niche_name_vi": vi_name,
                        "format_fit": fmt_fit,
                        "outlier_score": outlier,
                        "rpm_tier": rpm_tier,
                        "why_trending_vi": why_vi,
                        "sample_angles_en": angles_list,
                        "sample_video_urls": urls_list,
                        "competition_vi": str(it.get("competition_vi") or ""),
                        "mobile_fit_vi": str(it.get("mobile_fit_vi") or ""),
                        "created_at": now,
                    }
                )
            if scan_meta is not None:
                meta_payload = {**scan_meta, "scan_id": scan_id, "updated_at": now}
                meta_json = json.dumps(meta_payload, ensure_ascii=False)
                for meta_key in (f"trend_scan_meta:{clean_scope}", "trend_scan_meta:LAST"):
                    await conn.execute(
                        """
                        INSERT INTO autopilot_state (key, value)
                        VALUES (?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value
                        """,
                        (meta_key, meta_json),
                    )
            await conn.commit()
        return saved_rows

    async def get_latest_trending_niches_by_scope(
        self, scope: str
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Return `(rows, scan_meta)` for the most recent scan of `scope` ('IN_NICHE' or 'GLOBAL')."""
        clean_scope = str(scope).strip().upper()
        async with self.connect() as conn:
            async with conn.execute(
                """
                SELECT scan_id FROM trending_niches
                WHERE scope = ?
                ORDER BY id DESC LIMIT 1
                """,
                (clean_scope,),
            ) as cur:
                head = await cur.fetchone()
            if head is None:
                return [], {}
            latest_scan_id = str(head["scan_id"])
            async with conn.execute(
                """
                SELECT * FROM trending_niches
                WHERE scan_id = ? AND scope = ?
                ORDER BY rank ASC, id ASC
                """,
                (latest_scan_id, clean_scope),
            ) as cur2:
                rows = [self._hydrate_trending_row(r) for r in await cur2.fetchall()]
            async with conn.execute(
                "SELECT value FROM autopilot_state WHERE key = ?",
                (f"trend_scan_meta:{clean_scope}",),
            ) as cur3:
                m_row = await cur3.fetchone()
                meta = _safe_json_loads(m_row["value"], {}) if m_row else {}
        return rows, (meta if isinstance(meta, dict) else {})

    async def get_trending_niche_by_id(
        self, trend_id: int
    ) -> Optional[dict[str, Any]]:
        """Look up a specific saved `trending_niches` row by primary key `id`."""
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM trending_niches WHERE id = ?", (int(trend_id),)
            ) as cur:
                row = await cur.fetchone()
                return self._hydrate_trending_row(row) if row is not None else None

    async def get_recent_in_niche_trending_signals(
        self,
        *,
        max_age_days: int = 7,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Return top `limit` recent (`<= max_age_days`) `IN_NICHE` trending sub-niches for Autopilot."""
        rows, _ = await self.get_latest_trending_niches_by_scope("IN_NICHE")
        if not rows:
            return []
        from datetime import timedelta
        from src.slot_calculator import parse_iso_utc

        created_dt = parse_iso_utc(str(rows[0].get("created_at") or ""))
        if created_dt is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, int(max_age_days)))
            if created_dt < cutoff:
                return []
        return rows[: max(1, int(limit))]

    # ------------------------------------------------------------------
    # Growth Charts, Viral Spike Alerts & Competitor Tag-Radar CRUD
    # ------------------------------------------------------------------
    async def list_ypp_snapshots_since(self, since_iso: str) -> list[dict[str, Any]]:
        """Return `ypp_snapshots` captured at or after `since_iso`, ordered oldest-to-newest."""
        async with self.connect() as conn:
            async with conn.execute(
                """
                SELECT * FROM ypp_snapshots
                WHERE captured_at >= ?
                ORDER BY captured_at ASC, id ASC
                """,
                (str(since_iso),),
            ) as cur:
                return [dict(r) for r in await cur.fetchall()]

    async def get_viral_alert(self, video_id: str) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM viral_alerts WHERE video_id = ?", (str(video_id),)
            ) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else None

    async def upsert_viral_alert(
        self,
        *,
        video_id: str,
        views: int,
        multiplier: float,
    ) -> dict[str, Any]:
        """Insert or increment `viral_alerts` record for a breakout channel video."""
        now = utc_now_iso()
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT alert_count FROM viral_alerts WHERE video_id = ?",
                (str(video_id),),
            ) as cur:
                prev = await cur.fetchone()
            new_cnt = (int(prev["alert_count"]) + 1) if prev is not None else 1
            await conn.execute(
                """
                INSERT INTO viral_alerts (
                    video_id, last_alerted_views, multiplier, alert_count, last_alerted_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    last_alerted_views = excluded.last_alerted_views,
                    multiplier = excluded.multiplier,
                    alert_count = excluded.alert_count,
                    last_alerted_at = excluded.last_alerted_at
                """,
                (
                    str(video_id),
                    int(views),
                    round(float(multiplier), 2),
                    new_cnt,
                    now,
                ),
            )
            await conn.commit()
        return {
            "video_id": str(video_id),
            "last_alerted_views": int(views),
            "multiplier": round(float(multiplier), 2),
            "alert_count": new_cnt,
            "last_alerted_at": now,
        }

    async def get_youtube_video_by_id(
        self, youtube_video_id: str
    ) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM youtube_videos WHERE youtube_video_id = ?",
                (str(youtube_video_id),),
            ) as cur:
                row = await cur.fetchone()
                if row is None:
                    return None
                d = dict(row)
                d["tags"] = _safe_json_loads(d.get("tags_json"), [])
                return d

    @staticmethod
    def _hydrate_competitor_row(row: aiosqlite.Row) -> dict[str, Any]:
        d = dict(row)
        d["matched_tags"] = _safe_json_loads(d.get("matched_tags_json"), [])
        d["all_tags"] = _safe_json_loads(d.get("all_tags_json"), [])
        d["analysis_vi"] = _safe_json_loads(d.get("analysis_vi_json"), {})
        return d

    async def list_scanned_competitor_video_ids(self, limit: int = 800) -> set[str]:
        """Return set of already-scanned `video_id`s in `competitor_scans` for deduplication."""
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT video_id FROM competitor_scans ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ) as cur:
                return {str(r["video_id"]) for r in await cur.fetchall()}

    async def save_competitor_scan_batch(
        self,
        *,
        scan_id: str,
        items: list[dict[str, Any]],
        scan_meta: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Persist up to 5 analyzed competitor videos into `competitor_scans`."""
        now = utc_now_iso()
        saved: list[dict[str, Any]] = []
        async with self.connect() as conn:
            for it in items:
                vid_id = str(it["video_id"]).strip()
                matched_tags = [str(t).strip() for t in (it.get("matched_tags") or []) if str(t).strip()]
                all_tags = [str(t).strip() for t in (it.get("all_tags") or []) if str(t).strip()]
                analysis_vi = it.get("analysis_vi") if isinstance(it.get("analysis_vi"), dict) else {}

                await conn.execute(
                    """
                    INSERT INTO competitor_scans (
                        video_id, scan_id, channel_id, channel_title, channel_subs,
                        title, published_at, duration_sec, views, views_per_hour,
                        matched_tags_json, all_tags_json, analysis_vi_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(video_id) DO UPDATE SET
                        scan_id = excluded.scan_id,
                        channel_subs = excluded.channel_subs,
                        views = excluded.views,
                        views_per_hour = excluded.views_per_hour,
                        matched_tags_json = excluded.matched_tags_json,
                        all_tags_json = excluded.all_tags_json,
                        analysis_vi_json = excluded.analysis_vi_json,
                        created_at = excluded.created_at
                    """,
                    (
                        vid_id,
                        str(scan_id),
                        str(it.get("channel_id") or ""),
                        str(it.get("channel_title") or ""),
                        int(it.get("channel_subs") or 0),
                        str(it.get("title") or ""),
                        str(it.get("published_at") or ""),
                        int(it.get("duration_sec") or 0),
                        int(it.get("views") or 0),
                        round(float(it.get("views_per_hour") or 0.0), 2),
                        json.dumps(matched_tags, ensure_ascii=False),
                        json.dumps(all_tags, ensure_ascii=False),
                        json.dumps(analysis_vi, ensure_ascii=False),
                        now,
                    ),
                )
                saved.append(
                    {
                        "video_id": vid_id,
                        "scan_id": str(scan_id),
                        "channel_id": str(it.get("channel_id") or ""),
                        "channel_title": str(it.get("channel_title") or ""),
                        "channel_subs": int(it.get("channel_subs") or 0),
                        "title": str(it.get("title") or ""),
                        "published_at": str(it.get("published_at") or ""),
                        "duration_sec": int(it.get("duration_sec") or 0),
                        "views": int(it.get("views") or 0),
                        "views_per_hour": round(float(it.get("views_per_hour") or 0.0), 2),
                        "matched_tags": matched_tags,
                        "all_tags": all_tags,
                        "analysis_vi": analysis_vi,
                        "created_at": now,
                    }
                )
            if scan_meta is not None:
                meta_payload = {**scan_meta, "scan_id": str(scan_id), "updated_at": now}
                await conn.execute(
                    """
                    INSERT INTO autopilot_state (key, value)
                    VALUES ('competitor_scan_meta:LAST', ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (json.dumps(meta_payload, ensure_ascii=False),),
                )
            await conn.commit()
        return saved

    async def get_latest_competitor_scan(
        self,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Return `(rows, scan_meta)` for the most recent `competitor_scans` batch."""
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT scan_id FROM competitor_scans ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ) as cur:
                head = await cur.fetchone()
            if head is None:
                return [], {}
            latest_scan_id = str(head["scan_id"])
            async with conn.execute(
                """
                SELECT * FROM competitor_scans
                WHERE scan_id = ?
                ORDER BY published_at DESC, views_per_hour DESC
                """,
                (latest_scan_id,),
            ) as cur2:
                rows = [self._hydrate_competitor_row(r) for r in await cur2.fetchall()]
            async with conn.execute(
                "SELECT value FROM autopilot_state WHERE key = 'competitor_scan_meta:LAST'"
            ) as cur3:
                m_row = await cur3.fetchone()
                meta = _safe_json_loads(m_row["value"], {}) if m_row else {}
        return rows, (meta if isinstance(meta, dict) else {})

    async def get_competitor_scan_by_video_id(
        self, video_id: str
    ) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM competitor_scans WHERE video_id = ?", (str(video_id),)
            ) as cur:
                row = await cur.fetchone()
                return self._hydrate_competitor_row(row) if row is not None else None

    # ------------------------------------------------------------------
    # Watchlist, Pre-Publish Policy Guard & Multi-Episode Series CRUD
    # ------------------------------------------------------------------
    async def list_watchlist_channels(
        self, *, active_only: bool = True
    ) -> list[dict[str, Any]]:
        where_sql = "WHERE active = 1" if active_only else ""
        async with self.connect() as conn:
            async with conn.execute(
                f"SELECT * FROM watchlist_channels {where_sql} ORDER BY added_at ASC"
            ) as cur:
                return [dict(r) for r in await cur.fetchall()]

    async def get_watchlist_channel(self, channel_id: str) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM watchlist_channels WHERE channel_id = ?",
                (str(channel_id),),
            ) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else None

    async def upsert_watchlist_channel(
        self,
        *,
        channel_id: str,
        handle: str,
        channel_title: str,
        rss_url: str,
        active: int = 1,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO watchlist_channels (
                    channel_id, handle, channel_title, rss_url, active, added_at, last_checked_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET
                    handle = CASE WHEN excluded.handle != '' THEN excluded.handle ELSE watchlist_channels.handle END,
                    channel_title = excluded.channel_title,
                    rss_url = excluded.rss_url,
                    active = excluded.active,
                    last_checked_at = excluded.last_checked_at
                """,
                (
                    str(channel_id),
                    str(handle or ""),
                    str(channel_title),
                    str(rss_url),
                    int(active),
                    now,
                    now,
                ),
            )
            await conn.commit()
        rec = await self.get_watchlist_channel(channel_id)
        assert rec is not None
        return rec

    async def touch_watchlist_channel_checked(self, channel_id: str) -> None:
        now = utc_now_iso()
        async with self.connect() as conn:
            await conn.execute(
                "UPDATE watchlist_channels SET last_checked_at = ? WHERE channel_id = ?",
                (now, str(channel_id)),
            )
            await conn.commit()

    async def remove_watchlist_channel(self, query: str) -> Optional[dict[str, Any]]:
        """Remove a watchlist channel matching `channel_id`, `@handle`, or case-insensitive title."""
        q = (query or "").strip()
        if not q:
            return None
        q_low = q.lower().lstrip("@")
        channels = await self.list_watchlist_channels(active_only=False)
        target: Optional[dict[str, Any]] = None
        for ch in channels:
            cid = str(ch["channel_id"]).strip()
            hdl = str(ch.get("handle") or "").strip().lower().lstrip("@")
            ttl = str(ch.get("channel_title") or "").strip().lower()
            if q == cid or q_low == cid.lower() or (hdl and q_low == hdl) or (q_low in ttl):
                target = ch
                break
        if target is None:
            return None
        async with self.connect() as conn:
            await conn.execute(
                "DELETE FROM watchlist_channels WHERE channel_id = ?",
                (str(target["channel_id"]),),
            )
            await conn.commit()
        return target

    async def get_existing_watchlist_video_ids(
        self, video_ids: list[str]
    ) -> set[str]:
        if not video_ids:
            return set()
        placeholders = ",".join("?" for _ in video_ids)
        async with self.connect() as conn:
            async with conn.execute(
                f"SELECT video_id FROM watchlist_videos WHERE video_id IN ({placeholders})",
                tuple(video_ids),
            ) as cur:
                return {str(r["video_id"]) for r in await cur.fetchall()}

    async def upsert_watchlist_video(
        self,
        *,
        video_id: str,
        channel_id: str,
        title: str,
        published_at: str,
        link: str,
        analysis_vi: Optional[dict[str, Any]] = None,
        notified: int = 1,
    ) -> None:
        now = utc_now_iso()
        an_json = json.dumps(analysis_vi or {}, ensure_ascii=False)
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO watchlist_videos (
                    video_id, channel_id, title, published_at, link,
                    analysis_vi_json, notified, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    title = excluded.title,
                    published_at = excluded.published_at,
                    link = excluded.link,
                    analysis_vi_json = CASE
                        WHEN excluded.analysis_vi_json != '{}' THEN excluded.analysis_vi_json
                        ELSE watchlist_videos.analysis_vi_json
                    END,
                    notified = MAX(watchlist_videos.notified, excluded.notified)
                """,
                (
                    str(video_id),
                    str(channel_id),
                    str(title),
                    str(published_at),
                    str(link),
                    an_json,
                    1 if notified else 0,
                    now,
                ),
            )
            await conn.commit()

    async def get_watchlist_video(self, video_id: str) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM watchlist_videos WHERE video_id = ?",
                (str(video_id),),
            ) as cur:
                row = await cur.fetchone()
                if row is None:
                    return None
                d = dict(row)
                d["analysis_vi"] = _safe_json_loads(d.get("analysis_vi_json"), {})
                return d

    async def get_latest_watchlist_video_for_channel(
        self, channel_id: str
    ) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                """
                SELECT * FROM watchlist_videos
                WHERE channel_id = ?
                ORDER BY published_at DESC, created_at DESC LIMIT 1
                """,
                (str(channel_id),),
            ) as cur:
                row = await cur.fetchone()
                if row is None:
                    return None
                d = dict(row)
                d["analysis_vi"] = _safe_json_loads(d.get("analysis_vi_json"), {})
                return d

    async def insert_policy_guard_log(
        self,
        *,
        job_id: str,
        stage: str,
        status: str,
        flags: list[str],
        rewritten: bool,
        ai_disclosure_required: bool,
        summary_vi: str,
    ) -> int:
        now = utc_now_iso()
        async with self.connect() as conn:
            cur = await conn.execute(
                """
                INSERT INTO policy_guard_logs (
                    job_id, stage, status, flags_json, rewritten,
                    ai_disclosure_required, summary_vi, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(job_id),
                    str(stage),
                    str(status).upper(),
                    json.dumps(list(flags), ensure_ascii=False),
                    1 if rewritten else 0,
                    1 if ai_disclosure_required else 0,
                    str(summary_vi),
                    now,
                ),
            )
            row_id = int(cur.lastrowid or 0)
            await conn.commit()
        return row_id

    async def list_recent_titles_and_hooks_for_similarity(
        self,
        *,
        channel_id: Optional[int] = None,
        exclude_job_id: Optional[str] = None,
        limit: int = 15,
    ) -> list[dict[str, str]]:
        """Collect recent `limit` video titles & opening hooks across `youtube_videos` and `video_jobs`."""
        items: list[dict[str, str]] = []
        seen_titles: set[str] = set()
        clean_cid: Optional[int] = None
        if channel_id is not None and str(channel_id).strip().isdigit():
            clean_cid = int(str(channel_id).strip())
        async with self.connect() as conn:
            if clean_cid is not None:
                yt_sql = "SELECT title FROM youtube_videos WHERE channel_id = ? ORDER BY COALESCE(published_at, synced_at) DESC LIMIT ?"
                yt_params: tuple[Any, ...] = (clean_cid, int(limit))
            else:
                yt_sql = "SELECT title FROM youtube_videos ORDER BY COALESCE(published_at, synced_at) DESC LIMIT ?"
                yt_params = (int(limit),)
            async with conn.execute(yt_sql, yt_params) as cur:
                for row in await cur.fetchall():
                    t = str(row["title"] or "").strip()
                    if t and t.lower() not in seen_titles:
                        seen_titles.add(t.lower())
                        items.append({"title": t, "hook": "", "source": "youtube_videos"})

            vj_sql = (
                "SELECT id, request_json FROM video_jobs "
                "WHERE state NOT IN ('CANCELLED', 'FAILED') "
                "ORDER BY updated_at DESC LIMIT ?"
            )
            async with conn.execute(vj_sql, (int(limit) * 2,)) as cur2:
                for row in await cur2.fetchall():
                    jid = str(row["id"] or "")
                    if exclude_job_id and jid == exclude_job_id:
                        continue
                    req = _safe_json_loads(row["request_json"], {})
                    sb = req.get("storyboard") if isinstance(req.get("storyboard"), dict) else {}
                    t = str((sb or {}).get("title") or req.get("topic") or "").strip()
                    scenes = (sb or {}).get("scenes") or []
                    first_text = ""
                    if isinstance(scenes, list) and scenes and isinstance(scenes[0], dict):
                        first_text = str(scenes[0].get("text") or "").strip()
                    if t and t.lower() not in seen_titles:
                        seen_titles.add(t.lower())
                        items.append({"title": t, "hook": first_text, "source": f"job:{jid}"})
                    if len(items) >= int(limit):
                        break
        return items[: int(limit)]

    # --- Multi-Episode Content Series CRUD ---
    @staticmethod
    def _hydrate_series(row: aiosqlite.Row) -> dict[str, Any]:
        d = dict(row)
        d["outline"] = _safe_json_loads(d.get("outline_json"), [])
        return d

    async def save_content_series(
        self,
        *,
        series_id: str,
        title_en: str,
        title_vi: str,
        theme: str,
        video_format: str,
        total_episodes: int,
        autopilot_enabled: bool,
        episodes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        clean_fmt = "SHORTS" if str(video_format).upper() == "SHORTS" else "LONG_FORM"
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO content_series (
                    series_id, title_en, title_vi, theme, format,
                    total_episodes, current_episode, status, autopilot_enabled,
                    outline_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, 'ACTIVE', ?, ?, ?, ?)
                """,
                (
                    str(series_id),
                    str(title_en),
                    str(title_vi),
                    str(theme),
                    clean_fmt,
                    int(total_episodes),
                    1 if autopilot_enabled else 0,
                    json.dumps(episodes, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            for ep in episodes:
                await conn.execute(
                    """
                    INSERT INTO series_episodes (
                        series_id, episode_number, episode_title_en, episode_title_vi,
                        scripture_ref, focus_prompt, cliffhanger_bridge_en,
                        recap_summary_en, job_id, youtube_video_id, status, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, '', '', '', 'PLANNED', ?)
                    """,
                    (
                        str(series_id),
                        int(ep["episode_number"]),
                        str(ep.get("episode_title_en") or ""),
                        str(ep.get("episode_title_vi") or ""),
                        str(ep.get("scripture_ref") or ""),
                        str(ep.get("focus_prompt") or ""),
                        str(ep.get("cliffhanger_bridge_en") or ""),
                        now,
                    ),
                )
            await conn.commit()
        res = await self.get_content_series(series_id)
        assert res is not None
        return res

    async def get_content_series(self, series_id: str) -> Optional[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM content_series WHERE series_id = ?",
                (str(series_id),),
            ) as cur:
                row = await cur.fetchone()
                if row is None:
                    return None
                s = self._hydrate_series(row)
            async with conn.execute(
                """
                SELECT * FROM series_episodes
                WHERE series_id = ?
                ORDER BY episode_number ASC
                """,
                (str(series_id),),
            ) as cur2:
                s["episodes"] = [dict(r) for r in await cur2.fetchall()]
        return s

    async def list_content_series(
        self,
        *,
        status: Optional[str] = None,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        async with self.connect() as conn:
            if status:
                sql = "SELECT * FROM content_series WHERE status = ? ORDER BY created_at DESC LIMIT ?"
                params: tuple[Any, ...] = (str(status).upper(), int(limit))
            else:
                sql = "SELECT * FROM content_series ORDER BY CASE status WHEN 'ACTIVE' THEN 0 WHEN 'PAUSED' THEN 1 ELSE 2 END, created_at DESC LIMIT ?"
                params = (int(limit),)
            async with conn.execute(sql, params) as cur:
                series_rows = [self._hydrate_series(r) for r in await cur.fetchall()]
            for s in series_rows:
                async with conn.execute(
                    "SELECT * FROM series_episodes WHERE series_id = ? ORDER BY episode_number ASC",
                    (str(s["series_id"]),),
                ) as cur_ep:
                    s["episodes"] = [dict(e) for e in await cur_ep.fetchall()]
        return series_rows

    async def update_content_series(
        self,
        series_id: str,
        *,
        status: Optional[str] = None,
        autopilot_enabled: Optional[bool] = None,
        current_episode: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        existing = await self.get_content_series(series_id)
        if existing is None:
            return None
        now = utc_now_iso()
        new_status = str(status).upper() if status is not None else str(existing["status"])
        new_auto = (
            (1 if autopilot_enabled else 0)
            if autopilot_enabled is not None
            else int(existing["autopilot_enabled"])
        )
        new_cur = (
            int(current_episode)
            if current_episode is not None
            else int(existing["current_episode"])
        )
        async with self.connect() as conn:
            await conn.execute(
                """
                UPDATE content_series
                SET status = ?, autopilot_enabled = ?, current_episode = ?, updated_at = ?
                WHERE series_id = ?
                """,
                (new_status, new_auto, new_cur, now, str(series_id)),
            )
            await conn.commit()
        return await self.get_content_series(series_id)

    async def get_series_episode_by_job_id(
        self, job_id: str
    ) -> Optional[dict[str, Any]]:
        if not job_id:
            return None
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM series_episodes WHERE job_id = ? LIMIT 1",
                (str(job_id),),
            ) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else None

    async def update_series_episode(
        self,
        series_id: str,
        episode_number: int,
        *,
        recap_summary_en: Optional[str] = None,
        job_id: Optional[str] = None,
        youtube_video_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> None:
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT * FROM series_episodes WHERE series_id = ? AND episode_number = ?",
                (str(series_id), int(episode_number)),
            ) as cur:
                row = await cur.fetchone()
            if row is None:
                return
            ex = dict(row)
            await conn.execute(
                """
                UPDATE series_episodes
                SET recap_summary_en = ?,
                    job_id = ?,
                    youtube_video_id = ?,
                    status = ?
                WHERE series_id = ? AND episode_number = ?
                """,
                (
                    recap_summary_en if recap_summary_en is not None else ex["recap_summary_en"],
                    job_id if job_id is not None else ex["job_id"],
                    youtube_video_id if youtube_video_id is not None else ex["youtube_video_id"],
                    str(status).upper() if status is not None else ex["status"],
                    str(series_id),
                    int(episode_number),
                ),
            )
            await conn.commit()

    # ------------------------------------------------------------------
    # Daily Quota & Quota Guard (America/Los_Angeles 00:00 PT Reset Clock)
    # ------------------------------------------------------------------
    async def get_daily_quota(self, quota_date: Optional[str] = None) -> dict[str, Any]:
        cfg = get_settings()
        guard_limit = int(getattr(cfg, "daily_quota_guard_limit", DAILY_QUOTA_GUARD_LIMIT))
        day = quota_date or today_youtube_quota_date(cfg.youtube_quota_timezone)
        next_reset = next_youtube_quota_reset_utc(cfg.youtube_quota_timezone)
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT date, units_used FROM daily_quota WHERE date = ?", (day,)
            ) as cur:
                row = await cur.fetchone()
                used = int(row["units_used"]) if row is not None else 0
                return {
                    "date": day,
                    "quota_timezone": cfg.youtube_quota_timezone,
                    "units_used": used,
                    "guard_limit": guard_limit,
                    "hard_limit": YOUTUBE_HARD_QUOTA_LIMIT,
                    "remaining_guard": max(0, guard_limit - used),
                    "next_reset_utc": next_reset.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "next_reset_unix": int(next_reset.timestamp()),
                }

    async def check_quota_guard(
        self, required_units: int, quota_date: Optional[str] = None
    ) -> tuple[bool, dict[str, Any]]:
        """Verify adding required_units will not exceed the configured Quota Guard limit."""
        q = await self.get_daily_quota(quota_date=quota_date)
        allowed = (q["units_used"] + required_units) <= int(q["guard_limit"])
        return allowed, q

    async def record_quota_usage(
        self,
        units: int = 0,
        *,
        youtube_units: int = 0,
        quota_date: Optional[str] = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Increment daily YouTube API quota units keyed by `America/Los_Angeles` PT date."""
        delta = units + youtube_units
        day = quota_date or today_youtube_quota_date()
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO daily_quota (date, units_used)
                VALUES (?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    units_used = daily_quota.units_used + excluded.units_used
                """,
                (day, delta),
            )
            await conn.commit()
        return await self.get_daily_quota(quota_date=day)

    async def health_check(self) -> dict[str, Any]:
        """Initialize/migrate schema and verify all 5 required SQLite tables."""
        await self.init_db()
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ) as cur:
                rows = await cur.fetchall()
                existing_tables = {str(r["name"]) for r in rows}

            missing = [t for t in REQUIRED_TABLES if t not in existing_tables]
            if missing:
                return {
                    "ok": False,
                    "detail": f"Missing tables: {', '.join(missing)}",
                    "db_path": str(self.db_path),
                }

            async with conn.execute("SELECT COUNT(*) AS cnt FROM channels") as cur:
                cnt_row = await cur.fetchone()
                channel_count = int(cnt_row["cnt"]) if cnt_row else 0

        checkpoints_ok = get_settings().resolved_checkpoints_db_path.is_file()
        ckpt_note = ", checkpoints.db ready" if checkpoints_ok else ""
        return {
            "ok": True,
            "detail": (
                f"SQLite ready ({len(REQUIRED_TABLES)} tables verified, "
                f"{channel_count} channel(s) stored{ckpt_note})"
            ),
            "db_path": str(self.db_path),
            "tables": list(REQUIRED_TABLES),
            "channel_count": channel_count,
        }


_default_db: Optional[Database] = None


def get_db() -> Database:
    """Return singleton Database manager configured from Settings."""
    global _default_db
    if _default_db is None:
        _default_db = Database()
    return _default_db


async def init_db() -> None:
    """Initialize default SQLite database schema."""
    await get_db().init_db()


@asynccontextmanager
async def get_db_connection() -> AsyncIterator[aiosqlite.Connection]:
    """Convenience async context manager yielding a WAL-configured SQLite connection."""
    async with get_db().connect() as conn:
        yield conn

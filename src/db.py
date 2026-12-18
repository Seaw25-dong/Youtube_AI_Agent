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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Optional, Union

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.config import get_settings

logger = logging.getLogger(__name__)

DAILY_QUOTA_GUARD_LIMIT = 9000
YOUTUBE_HARD_QUOTA_LIMIT = 10000

REQUIRED_TABLES: tuple[str, ...] = (
    "channels",
    "youtube_videos",
    "video_jobs",
    "publish_schedules",
    "daily_quota",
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

CREATE INDEX IF NOT EXISTS idx_youtube_videos_channel ON youtube_videos(channel_id);
CREATE INDEX IF NOT EXISTS idx_video_jobs_channel_state ON video_jobs(channel_id, state);
CREATE INDEX IF NOT EXISTS idx_publish_schedules_publish_at ON publish_schedules(publish_at);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def today_utc_date() -> str:
    """Return current UTC date string YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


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

    async def init_db(self) -> None:
        """Create/migrate agent.db schema and initialize LangGraph checkpoints.db."""
        async with self.connect() as conn:
            await self._migrate_legacy_tables_if_needed(conn)
            await conn.executescript(SCHEMA_SQL)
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
    # Publish Schedules CRUD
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
    ) -> None:
        q_date = quota_date or today_utc_date()
        async with self.connect() as conn:
            await conn.execute(
                """
                INSERT INTO publish_schedules (
                    job_id, channel_id, publish_at, youtube_video_id,
                    upload_status, verify_status, quota_date, last_error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    publish_at = excluded.publish_at,
                    youtube_video_id = COALESCE(excluded.youtube_video_id, publish_schedules.youtube_video_id),
                    upload_status = excluded.upload_status,
                    verify_status = excluded.verify_status,
                    quota_date = excluded.quota_date,
                    last_error = excluded.last_error
                """,
                (
                    job_id,
                    channel_id,
                    publish_at,
                    youtube_video_id,
                    upload_status,
                    verify_status,
                    q_date,
                    last_error,
                ),
            )
            await conn.commit()

    async def list_publish_schedules(self, limit: int = 20) -> list[dict[str, Any]]:
        async with self.connect() as conn:
            async with conn.execute(
                """
                SELECT ps.*, vj.request_json, vj.format, ch.name AS channel_name
                FROM publish_schedules ps
                LEFT JOIN video_jobs vj ON vj.id = ps.job_id
                LEFT JOIN channels ch ON ch.id = ps.channel_id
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
                    d["title"] = (
                        d.get("scheduled_title")
                        or (req.get("storyboard") or {}).get("title")
                        or req.get("topic")
                        or d["job_id"]
                    )
                    results.append(d)
                return results

    async def list_booked_publish_slots(self, channel_id: int) -> list[str]:
        """Return all active scheduled ISO timestamps for overlap prevention."""
        slots: list[str] = []
        async with self.connect() as conn:
            async with conn.execute(
                """
                SELECT publish_at FROM publish_schedules
                WHERE channel_id = ? AND upload_status != 'FAILED'
                """,
                (channel_id,),
            ) as cur:
                for row in await cur.fetchall():
                    if row["publish_at"]:
                        slots.append(str(row["publish_at"]))
            async with conn.execute(
                """
                SELECT scheduled_publish_at FROM youtube_videos
                WHERE channel_id = ? AND scheduled_publish_at IS NOT NULL
                """,
                (channel_id,),
            ) as cur:
                for row in await cur.fetchall():
                    val = str(row["scheduled_publish_at"] or "")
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
            await conn.commit()

    # ------------------------------------------------------------------
    # Daily Quota & Quota Guard (max 9,000 units)
    # ------------------------------------------------------------------
    async def get_daily_quota(self, quota_date: Optional[str] = None) -> dict[str, Any]:
        day = quota_date or today_utc_date()
        async with self.connect() as conn:
            async with conn.execute(
                "SELECT date, units_used FROM daily_quota WHERE date = ?", (day,)
            ) as cur:
                row = await cur.fetchone()
                used = int(row["units_used"]) if row is not None else 0
                return {
                    "date": day,
                    "units_used": used,
                    "guard_limit": DAILY_QUOTA_GUARD_LIMIT,
                    "hard_limit": YOUTUBE_HARD_QUOTA_LIMIT,
                    "remaining_guard": max(0, DAILY_QUOTA_GUARD_LIMIT - used),
                }

    async def check_quota_guard(
        self, required_units: int, quota_date: Optional[str] = None
    ) -> tuple[bool, dict[str, Any]]:
        """Verify adding required_units will not exceed the 9,000-unit Quota Guard."""
        q = await self.get_daily_quota(quota_date=quota_date)
        allowed = (q["units_used"] + required_units) <= DAILY_QUOTA_GUARD_LIMIT
        return allowed, q

    async def record_quota_usage(
        self,
        units: int = 0,
        *,
        youtube_units: int = 0,
        quota_date: Optional[str] = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Increment daily YouTube API quota units in daily_quota(date, units_used)."""
        delta = units + youtube_units
        day = quota_date or today_utc_date()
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

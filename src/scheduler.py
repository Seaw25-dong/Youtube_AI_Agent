"""Unified single-process background scheduler (APScheduler AsyncIOScheduler).

Runs inside the same asyncio event loop as the Discord Bot on Android Termux:
  1. Verifies scheduled YouTube videos once their publishAt time arrives.
  2. Periodically syncs channel metadata & youtube_videos history (quota-guarded).
  3. Cleans up old temporary media folders in /sdcard/YT_Agent/tmp/ for completed/cancelled jobs.
"""

from __future__ import annotations

import logging
import shutil
import time
from collections import defaultdict
from datetime import timezone
from typing import Any, Awaitable, Callable, Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

from src.config import Settings, get_settings
from src.db import Database, get_db
from src.integrations.youtube_client import YouTubeClient

logger = logging.getLogger(__name__)


class AgentBackgroundScheduler:
    """APScheduler AsyncIOScheduler wrapper for Mobile-Lite v1.1 background tasks."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or get_db()
        self._scheduler = AsyncIOScheduler(timezone=timezone.utc)
        self._started = False
        self._on_publication_verified: Optional[
            Callable[[dict[str, Any]], Awaitable[None]]
        ] = None
        self._on_channel_synced: Optional[
            Callable[[dict[str, Any]], Awaitable[None]]
        ] = None

    def set_studio_callbacks(
        self,
        *,
        on_publication_verified: Optional[
            Callable[[dict[str, Any]], Awaitable[None]]
        ] = None,
        on_channel_synced: Optional[
            Callable[[dict[str, Any]], Awaitable[None]]
        ] = None,
    ) -> None:
        """Attach optional Discord Studio channel notification callbacks."""
        self._on_publication_verified = on_publication_verified
        self._on_channel_synced = on_channel_synced

    @property
    def is_running(self) -> bool:
        return self._started and self._scheduler.running

    @property
    def job_count(self) -> int:
        return len(self._scheduler.get_jobs())

    def start(self) -> None:
        """Register recurring jobs and start AsyncIOScheduler on the active event loop."""
        if self._started:
            return

        self._scheduler.add_job(
            self.verify_due_publications,
            trigger=IntervalTrigger(minutes=15),
            id="verify_due_publications",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=900,
        )
        self._scheduler.add_job(
            self.periodic_channel_sync,
            trigger=IntervalTrigger(hours=6),
            id="periodic_channel_sync",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=3600,
        )
        self._scheduler.add_job(
            self.cleanup_stale_scratch_dirs,
            trigger=IntervalTrigger(hours=6),
            id="cleanup_stale_scratch_dirs",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=3600,
        )
        self._scheduler.start()
        self._started = True
        logger.info(
            "Background AsyncIOScheduler started (%d maintenance jobs registered)",
            self.job_count,
        )

    def shutdown(self) -> None:
        """Gracefully stop background scheduler without blocking shutdown."""
        if self._started and self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            logger.info("Background AsyncIOScheduler stopped")
        self._started = False

    async def verify_due_publications(self) -> None:
        """Check YouTube videos whose publishAt timestamp has passed."""
        try:
            due_rows = await self.db.list_due_unverified_schedules()
            if not due_rows:
                return

            by_channel: dict[int, list[dict]] = defaultdict(list)
            for row in due_rows:
                by_channel[int(row["channel_id"])].append(row)

            for channel_id, items in by_channel.items():
                vid_ids = [
                    str(it["youtube_video_id"])
                    for it in items
                    if it.get("youtube_video_id")
                ]
                yt = YouTubeClient(
                    channel_id=channel_id, settings=self.settings, db=self.db
                )
                statuses = await yt.verify_videos_status(vid_ids)
                for it in items:
                    vid_id = str(it.get("youtube_video_id") or "")
                    live = statuses.get(vid_id)
                    if not live:
                        continue
                    if live["privacy_status"] == "public":
                        await self.db.upsert_publish_schedule(
                            job_id=str(it["job_id"]),
                            channel_id=channel_id,
                            publish_at=str(it["publish_at"]),
                            youtube_video_id=vid_id,
                            upload_status="PUBLISHED",
                            verify_status="PUBLISHED",
                        )
                        logger.info(
                            "Verified scheduled video %s (job %s) is now PUBLIC on YouTube",
                            vid_id,
                            it["job_id"],
                        )
                        if self._on_publication_verified is not None:
                            try:
                                await self._on_publication_verified(
                                    {
                                        "job_id": str(it["job_id"]),
                                        "channel_id": channel_id,
                                        "youtube_video_id": vid_id,
                                        "publish_at": str(it["publish_at"]),
                                        "views": int(live.get("views") or 0),
                                    }
                                )
                            except Exception as cb_exc:
                                logger.debug(
                                    "Studio publication callback notice: %s", cb_exc
                                )
        except Exception as exc:
            logger.warning("verify_due_publications background notice: %s", exc)

    async def periodic_channel_sync(self) -> None:
        """Refresh youtube_videos titles, views & scheduled statuses if quota permits."""
        try:
            quota = await self.db.get_daily_quota()
            if int(quota["remaining_guard"]) < 2000:
                return
            channels = await self.db.list_channels(active_only=True)
            for ch in channels:
                yt = YouTubeClient(
                    channel_id=int(ch["id"]), settings=self.settings, db=self.db
                )
                sync_res = await yt.full_channel_sync(max_results=20)
                if self._on_channel_synced is not None:
                    try:
                        await self._on_channel_synced(sync_res)
                    except Exception as cb_exc:
                        logger.debug("Studio channel sync callback notice: %s", cb_exc)
        except Exception as exc:
            logger.warning("periodic_channel_sync background notice: %s", exc)

    async def cleanup_stale_scratch_dirs(self, max_age_hours: float = 24.0) -> int:
        """Remove scratch folders >24h old for CANCELLED, FAILED, or SCHEDULED jobs."""
        removed = 0
        try:
            scratch_dir = self.settings.ensure_scratch_dir()
            cutoff = time.time() - (max_age_hours * 3600.0)
            for entry in scratch_dir.iterdir():
                if not entry.is_dir() or not entry.name.startswith("vid_"):
                    continue
                if entry.stat().st_mtime > cutoff:
                    continue
                job_id = entry.name.split("_v")[0]
                job = await self.db.get_video_job(job_id)
                if job is None or job["state"] in ("CANCELLED", "FAILED", "SCHEDULED"):
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
            if removed:
                logger.info("Cleaned up %d stale scratch directorie(s)", removed)
        except Exception as exc:
            logger.warning("cleanup_stale_scratch_dirs notice: %s", exc)
        return removed

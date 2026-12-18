"""Async-friendly YouTube Data API v3 wrapper (channel sync, video history & scheduled upload)."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional, Union

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from src.config import Settings, get_settings
from src.db import DAILY_QUOTA_GUARD_LIMIT, Database, get_db

logger = logging.getLogger(__name__)

QUOTA_COST_LIST = 1
QUOTA_COST_VIDEO_INSERT = 1600
QUOTA_COST_THUMBNAIL_SET = 50

_ISO_DURATION_RE = re.compile(
    r"^PT(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?$"
)


def parse_iso8601_duration(raw: Optional[str]) -> int:
    """Convert YouTube ISO-8601 duration (e.g., 'PT48S', 'PT1M15S') to seconds."""
    if not raw:
        return 0
    match = _ISO_DURATION_RE.match(raw.strip())
    if not match:
        return 0
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return hours * 3600 + minutes * 60 + seconds


class YouTubeAPIError(RuntimeError):
    """Raised when a YouTube Data API v3 call fails."""

    api_name = "YouTube Data API v3"
    endpoint = "https://www.googleapis.com/youtube/v3"


class YouTubeQuotaExceededError(YouTubeAPIError):
    """Raised when daily YouTube API usage would breach the 9,000-unit Quota Guard."""

    status_code = 403


class YouTubeClient:
    """Async wrapper around YouTube Data API v3."""

    def __init__(
        self,
        *,
        credentials: Optional[Credentials] = None,
        channel_id: Optional[int] = None,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
    ) -> None:
        self._credentials = credentials
        self._channel_id = channel_id
        self.settings = settings or get_settings()
        self.db = db or get_db()

    async def _resolve_credentials(self) -> tuple[Credentials, Optional[int]]:
        """Resolve Google OAuth 2.0 credentials from memory or SQLite."""
        if self._credentials is not None:
            return self._credentials, self._channel_id

        from src.integrations.google_oauth import GoogleOAuthManager

        oauth_mgr = GoogleOAuthManager(settings=self.settings, db=self.db)
        target_id = self._channel_id
        if target_id is None:
            channels = await self.db.list_channels(active_only=True)
            if not channels:
                raise YouTubeAPIError(
                    "No active YouTube channels linked in SQLite. Use Discord /channel-add first."
                )
            target_id = int(channels[0]["id"])

        creds = await oauth_mgr.load_channel_credentials(target_id)
        return creds, target_id

    @staticmethod
    def _build_service(credentials: Credentials) -> Any:
        return build("youtube", "v3", credentials=credentials, cache_discovery=False)

    async def get_my_channel_info(self) -> dict[str, Any]:
        """Fetch authenticated channel snippet, statistics, and uploads playlist ID."""
        creds, _ = await self._resolve_credentials()

        def _fetch() -> dict[str, Any]:
            service = self._build_service(creds)
            return (
                service.channels()
                .list(part="snippet,statistics,contentDetails", mine=True)
                .execute()
            )

        try:
            response = await asyncio.to_thread(_fetch)
        except HttpError as exc:
            raise YouTubeAPIError(
                f"YouTube API HTTP {exc.resp.status}: {exc._get_reason()}"
            ) from exc
        except Exception as exc:
            raise YouTubeAPIError(f"YouTube API request failed: {exc}") from exc

        await self.db.record_quota_usage(youtube_units=QUOTA_COST_LIST)

        items = response.get("items") or []
        if not items:
            raise YouTubeAPIError(
                "No YouTube channel found on the authorized Google account."
            )

        item = items[0]
        snippet = item.get("snippet", {})
        stats = item.get("statistics", {})
        playlists = item.get("contentDetails", {}).get("relatedPlaylists", {})

        return {
            "youtube_channel_id": item["id"],
            "title": snippet.get("title", "Untitled Channel"),
            "handle": snippet.get("customUrl"),
            "description": snippet.get("description", ""),
            "subscriber_count": int(stats.get("subscriberCount", 0)),
            "video_count": int(stats.get("videoCount", 0)),
            "view_count": int(stats.get("viewCount", 0)),
            "uploads_playlist_id": playlists.get("uploads"),
        }

    async def sync_channel_info(
        self, channel_id: Optional[int] = None
    ) -> dict[str, Any]:
        """Sync YouTube channel info from YouTube Data API v3 into SQLite."""
        if channel_id is not None:
            self._channel_id = channel_id
            self._credentials = None

        _, resolved_id = await self._resolve_credentials()
        info = await self.get_my_channel_info()

        if resolved_id is not None:
            await self.db.update_channel_stats(
                resolved_id,
                channel_title=info["title"],
                channel_handle=info.get("handle"),
                subscriber_count=info["subscriber_count"],
                video_count=info["video_count"],
            )
        return info

    async def list_recent_videos(self, max_results: int = 15) -> list[dict[str, Any]]:
        """List recent uploaded videos from the channel's uploads playlist."""
        creds, _ = await self._resolve_credentials()
        channel_info = await self.get_my_channel_info()
        uploads_playlist_id = channel_info.get("uploads_playlist_id")
        if not uploads_playlist_id:
            return []

        def _fetch_playlist() -> dict[str, Any]:
            service = self._build_service(creds)
            return (
                service.playlistItems()
                .list(
                    part="snippet,contentDetails,status",
                    playlistId=uploads_playlist_id,
                    maxResults=max(1, min(max_results, 50)),
                )
                .execute()
            )

        try:
            response = await asyncio.to_thread(_fetch_playlist)
        except HttpError as exc:
            raise YouTubeAPIError(
                f"YouTube playlistItems.list HTTP {exc.resp.status}: {exc._get_reason()}"
            ) from exc

        await self.db.record_quota_usage(youtube_units=QUOTA_COST_LIST)

        videos: list[dict[str, Any]] = []
        for entry in response.get("items", []):
            snippet = entry.get("snippet", {})
            content = entry.get("contentDetails", {})
            status_obj = entry.get("status", {})
            vid_id = content.get("videoId")
            if not vid_id:
                continue
            videos.append(
                {
                    "youtube_video_id": str(vid_id),
                    "title": str(snippet.get("title", "")),
                    "description": str(snippet.get("description", "")),
                    "privacy_status": str(status_obj.get("privacyStatus", "public")),
                    "published_at": content.get("videoPublishedAt")
                    or snippet.get("publishedAt"),
                }
            )
        return videos

    async def sync_recent_videos_to_db(
        self, max_results: int = 25
    ) -> list[dict[str, Any]]:
        """Sync channel video titles, tags, views, durations, and scheduled statuses into youtube_videos."""
        creds, resolved_id = await self._resolve_credentials()
        if resolved_id is None:
            return []
        allowed, _ = await self.db.check_quota_guard(QUOTA_COST_LIST * 3)
        if not allowed:
            return []

        playlist_videos = await self.list_recent_videos(max_results=max_results)
        video_ids = [v["youtube_video_id"] for v in playlist_videos if v.get("youtube_video_id")]
        if not video_ids:
            return []

        def _fetch_video_details() -> dict[str, Any]:
            service = self._build_service(creds)
            return (
                service.videos()
                .list(
                    part="snippet,contentDetails,statistics,status",
                    id=",".join(video_ids[:50]),
                )
                .execute()
            )

        detailed_map: dict[str, dict[str, Any]] = {}
        try:
            details_resp = await asyncio.to_thread(_fetch_video_details)
            await self.db.record_quota_usage(youtube_units=QUOTA_COST_LIST)
            for item in details_resp.get("items", []):
                detailed_map[str(item["id"])] = item
        except Exception as exc:
            logger.warning("videos.list enrichment warning: %s", exc)

        synced_items: list[dict[str, Any]] = []
        for base in playlist_videos:
            vid_id = base["youtube_video_id"]
            rich = detailed_map.get(vid_id) or {}
            snippet = rich.get("snippet") or {}
            stats = rich.get("statistics") or {}
            content = rich.get("contentDetails") or {}
            status_obj = rich.get("status") or {}

            title = str(snippet.get("title") or base["title"])
            tags = snippet.get("tags") if isinstance(snippet.get("tags"), list) else []
            privacy = str(status_obj.get("privacyStatus") or base.get("privacy_status", "public"))
            published_at = snippet.get("publishedAt") or base.get("published_at")
            scheduled_at = status_obj.get("publishAt")
            duration_sec = parse_iso8601_duration(content.get("duration"))
            views = int(stats.get("viewCount") or 0)

            await self.db.upsert_youtube_video(
                youtube_video_id=vid_id,
                channel_id=resolved_id,
                title=title,
                tags=tags,
                privacy_status=privacy,
                published_at=published_at,
                scheduled_publish_at=scheduled_at,
                duration_sec=duration_sec,
                views=views,
            )
            synced_items.append(
                {
                    "youtube_video_id": vid_id,
                    "title": title,
                    "views": views,
                    "duration_sec": duration_sec,
                    "privacy_status": privacy,
                    "scheduled_publish_at": scheduled_at,
                }
            )
        return synced_items

    async def full_channel_sync(self, max_results: int = 30) -> dict[str, Any]:
        """Full /sync-yt workflow: sync channel stats + video titles, views, and scheduled statuses."""
        channel_info = await self.sync_channel_info()
        videos = await self.sync_recent_videos_to_db(max_results=max_results)
        scheduled_cnt = sum(1 for v in videos if v.get("scheduled_publish_at"))
        return {
            "channel": channel_info,
            "videos_synced": len(videos),
            "scheduled_videos": scheduled_cnt,
            "recent_videos": videos[:5],
        }

    async def verify_videos_status(
        self, video_ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Query live privacyStatus & viewCount for scheduled post verification."""
        clean_ids = [v.strip() for v in video_ids if v.strip()][:50]
        if not clean_ids:
            return {}
        allowed, _ = await self.db.check_quota_guard(QUOTA_COST_LIST)
        if not allowed:
            return {}

        creds, _ = await self._resolve_credentials()

        def _query() -> dict[str, Any]:
            service = self._build_service(creds)
            return (
                service.videos()
                .list(part="status,statistics", id=",".join(clean_ids))
                .execute()
            )

        resp = await asyncio.to_thread(_query)
        await self.db.record_quota_usage(youtube_units=QUOTA_COST_LIST)
        out: dict[str, dict[str, Any]] = {}
        for item in resp.get("items", []):
            vid_id = str(item["id"])
            st = item.get("status") or {}
            stats = item.get("statistics") or {}
            out[vid_id] = {
                "privacy_status": str(st.get("privacyStatus") or "private"),
                "publish_at": st.get("publishAt"),
                "views": int(stats.get("viewCount") or 0),
            }
        return out

    async def upload_scheduled_video(
        self,
        *,
        video_path: Union[Path, str],
        title: str,
        description: str,
        publish_at_iso: str,
        tags: Optional[list[str]] = None,
        thumbnail_path: Optional[Union[Path, str]] = None,
        duration_sec: int = 0,
        category_id: str = "22",
    ) -> dict[str, Any]:
        """Resumable upload of an APPROVED video as private + publishAt + custom thumbnail."""
        v_path = Path(video_path)
        if not v_path.is_file():
            raise YouTubeAPIError(f"Local video file not found: {v_path}")

        t_path = Path(thumbnail_path) if thumbnail_path else None
        has_thumb = t_path is not None and t_path.is_file()
        estimated_cost = QUOTA_COST_VIDEO_INSERT + (
            QUOTA_COST_THUMBNAIL_SET if has_thumb else 0
        )

        allowed, quota_info = await self.db.check_quota_guard(estimated_cost)
        if not allowed:
            raise YouTubeQuotaExceededError(
                f"Quota Guard blocked upload: {quota_info['units_used']}/{DAILY_QUOTA_GUARD_LIMIT} "
                f"units used today (upload requires ~{estimated_cost} units)."
            )

        creds, resolved_channel_id = await self._resolve_credentials()
        clean_title = (title.strip() or "Untitled Video")[:100]
        clean_desc = (description or "").strip()[:5000]
        clean_tags = [t.strip() for t in (tags or []) if t.strip()][:15]

        body: dict[str, Any] = {
            "snippet": {
                "title": clean_title,
                "description": clean_desc,
                "tags": clean_tags,
                "categoryId": category_id,
            },
            "status": {
                "privacyStatus": "private",
                "publishAt": publish_at_iso,
                "selfDeclaredMadeForKids": False,
            },
        }

        def _resumable_upload() -> dict[str, Any]:
            service = self._build_service(creds)
            media = MediaFileUpload(
                str(v_path),
                mimetype="video/mp4",
                chunksize=4 * 1024 * 1024,
                resumable=True,
            )
            request = service.videos().insert(
                part="snippet,status",
                body=body,
                media_body=media,
            )
            response = None
            retries = 0
            while response is None:
                try:
                    _, response = request.next_chunk()
                except HttpError as exc:
                    if exc.resp.status in (500, 502, 503, 504) and retries < 3:
                        retries += 1
                        time.sleep(2**retries)
                        continue
                    raise
            return response

        try:
            upload_resp = await asyncio.to_thread(_resumable_upload)
        except HttpError as exc:
            raise YouTubeAPIError(
                f"YouTube videos.insert HTTP {exc.resp.status}: {exc._get_reason()}"
            ) from exc
        except Exception as exc:
            raise YouTubeAPIError(f"YouTube resumable upload failed: {exc}") from exc

        youtube_video_id = str(upload_resp["id"])
        quota_spent = QUOTA_COST_VIDEO_INSERT
        await self.db.record_quota_usage(youtube_units=QUOTA_COST_VIDEO_INSERT)

        thumbnail_status = "not_provided"
        if has_thumb and t_path is not None:
            def _upload_thumb() -> None:
                service = self._build_service(creds)
                thumb_media = MediaFileUpload(
                    str(t_path),
                    mimetype="image/jpeg",
                    resumable=False,
                )
                service.thumbnails().set(
                    videoId=youtube_video_id,
                    media_body=thumb_media,
                ).execute()

            try:
                await asyncio.to_thread(_upload_thumb)
                await self.db.record_quota_usage(youtube_units=QUOTA_COST_THUMBNAIL_SET)
                quota_spent += QUOTA_COST_THUMBNAIL_SET
                thumbnail_status = "uploaded"
            except HttpError as exc:
                logger.warning(
                    "Custom thumbnail upload warning for video %s: %s",
                    youtube_video_id,
                    exc,
                )
                thumbnail_status = f"skipped (HTTP {exc.resp.status}: verify phone in YouTube Studio if 403)"
            except Exception as exc:
                logger.warning("Custom thumbnail upload warning: %s", exc)
                thumbnail_status = f"skipped ({exc})"

        if resolved_channel_id is not None:
            await self.db.upsert_youtube_video(
                youtube_video_id=youtube_video_id,
                channel_id=resolved_channel_id,
                title=clean_title,
                tags=clean_tags,
                privacy_status="private",
                scheduled_publish_at=publish_at_iso,
                duration_sec=duration_sec,
            )

        return {
            "youtube_video_id": youtube_video_id,
            "studio_url": f"https://studio.youtube.com/video/{youtube_video_id}/edit",
            "watch_url": f"https://youtu.be/{youtube_video_id}",
            "publish_at": publish_at_iso,
            "thumbnail_status": thumbnail_status,
            "quota_spent": quota_spent,
        }

    async def health_check(self) -> dict[str, Any]:
        """Verify YouTube Data API v3 connectivity and channel sync."""
        try:
            info = await self.sync_channel_info()
            return {
                "ok": True,
                "detail": (
                    f"Channel '{info['title']}' ({info['youtube_channel_id']}) | "
                    f"subs={info['subscriber_count']}, videos={info['video_count']}"
                ),
                "channel": info,
            }
        except Exception as exc:
            return {
                "ok": False,
                "detail": str(exc),
            }

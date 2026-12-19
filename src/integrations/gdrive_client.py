"""Async-friendly Google Drive API v3 wrapper for post-approval draft archival."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import uuid
from pathlib import Path
from typing import Any, Optional, Union

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from src.config import Settings, get_settings
from src.db import Database, get_db

logger = logging.getLogger(__name__)

FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"


class GDriveAPIError(RuntimeError):
    """Raised when a Google Drive API v3 operation fails."""

    api_name = "Google Drive API v3"
    endpoint = "https://www.googleapis.com/drive/v3"


class GDriveClient:
    """Google Drive API v3 wrapper sharing OAuth 2.0 credentials with YouTube."""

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

    @property
    def channel_id(self) -> Optional[int]:
        """Safe public accessor for `self._channel_id`."""
        return self._channel_id

    @channel_id.setter
    def channel_id(self, value: Optional[int]) -> None:
        self._channel_id = value

    async def _resolve_credentials(self) -> tuple[Credentials, Optional[int]]:
        """Load Google OAuth 2.0 credentials from memory or SQLite."""
        if self._credentials is not None:
            return self._credentials, self._channel_id

        from src.integrations.google_oauth import GoogleOAuthManager

        oauth_mgr = GoogleOAuthManager(settings=self.settings, db=self.db)
        target_id = self._channel_id
        if target_id is None:
            channels = await self.db.list_channels(active_only=True)
            if not channels:
                raise GDriveAPIError(
                    "No active Google/YouTube channels linked in SQLite. Use /channel-add first."
                )
            target_id = int(channels[0]["id"])
            self._channel_id = target_id

        creds = await oauth_mgr.load_channel_credentials(target_id)
        return creds, target_id

    @staticmethod
    def _build_service(credentials: Credentials) -> Any:
        return build("drive", "v3", credentials=credentials, cache_discovery=False)

    async def ensure_folder(
        self,
        folder_name: Optional[str] = None,
        parent_id: Optional[str] = None,
    ) -> dict[str, str]:
        """Find or create a folder on Google Drive."""
        target_name = folder_name or self.settings.gdrive_root_folder_name
        escaped_name = target_name.replace("\\", "\\\\").replace("'", "\\'")
        creds, resolved_channel_id = await self._resolve_credentials()

        query_parts = [
            f"mimeType = '{FOLDER_MIME_TYPE}'",
            "trashed = false",
            f"name = '{escaped_name}'",
        ]
        if parent_id:
            escaped_parent = parent_id.replace("'", "\\'")
            query_parts.append(f"'{escaped_parent}' in parents")
        query_str = " and ".join(query_parts)

        def _find_or_create() -> dict[str, str]:
            service = self._build_service(creds)
            existing = (
                service.files()
                .list(
                    q=query_str,
                    spaces="drive",
                    fields="files(id, name, webViewLink)",
                    pageSize=1,
                )
                .execute()
            )
            files = existing.get("files") or []
            if files:
                folder = files[0]
                fid = str(folder["id"])
                return {
                    "id": fid,
                    "name": str(folder["name"]),
                    "webViewLink": str(
                        folder.get("webViewLink")
                        or f"https://drive.google.com/drive/folders/{fid}"
                    ),
                }

            metadata: dict[str, Any] = {
                "name": target_name,
                "mimeType": FOLDER_MIME_TYPE,
            }
            if parent_id:
                metadata["parents"] = [parent_id]

            created = (
                service.files()
                .create(body=metadata, fields="id, name, webViewLink")
                .execute()
            )
            fid = str(created["id"])
            return {
                "id": fid,
                "name": str(created["name"]),
                "webViewLink": str(
                    created.get("webViewLink")
                    or f"https://drive.google.com/drive/folders/{fid}"
                ),
            }

        try:
            folder_info = await asyncio.to_thread(_find_or_create)
        except HttpError as exc:
            raise GDriveAPIError(
                f"Google Drive folder setup HTTP {exc.resp.status}: {exc._get_reason()}"
            ) from exc
        except Exception as exc:
            raise GDriveAPIError(f"Google Drive folder setup failed: {exc}") from exc

        if (
            resolved_channel_id is not None
            and parent_id is None
            and target_name == self.settings.gdrive_root_folder_name
        ):
            await self.db.update_channel_gdrive_folder(
                resolved_channel_id, folder_info["id"]
            )

        return folder_info

    async def upload_file(
        self,
        local_path: Union[Path, str],
        *,
        folder_id: Optional[str] = None,
        remote_name: Optional[str] = None,
        mime_type: Optional[str] = None,
    ) -> dict[str, Any]:
        """Upload a local file (e.g., from /sdcard/YT_Agent/tmp/) to Google Drive."""
        file_path = Path(local_path)
        if not file_path.is_file():
            raise GDriveAPIError(f"Local file does not exist: {file_path}")

        creds, _ = await self._resolve_credentials()
        target_folder_id = folder_id
        if target_folder_id is None:
            folder = await self.ensure_folder(self.settings.gdrive_root_folder_name)
            target_folder_id = folder["id"]

        guessed_mime, _ = mimetypes.guess_type(str(file_path))
        resolved_mime = mime_type or guessed_mime or "application/octet-stream"
        file_size = file_path.stat().st_size
        use_resumable = file_size > 256 * 1024

        def _upload() -> dict[str, Any]:
            service = self._build_service(creds)
            body: dict[str, Any] = {
                "name": remote_name or file_path.name,
                "parents": [target_folder_id],
            }
            media = MediaFileUpload(
                str(file_path),
                mimetype=resolved_mime,
                resumable=use_resumable,
            )
            return (
                service.files()
                .create(
                    body=body,
                    media_body=media,
                    fields="id, name, size, webViewLink, webContentLink",
                )
                .execute()
            )

        try:
            uploaded = await asyncio.to_thread(_upload)
        except HttpError as exc:
            raise GDriveAPIError(
                f"Google Drive upload HTTP {exc.resp.status}: {exc._get_reason()}"
            ) from exc
        except Exception as exc:
            raise GDriveAPIError(f"Google Drive upload failed: {exc}") from exc

        fid = str(uploaded["id"])
        return {
            "id": fid,
            "name": str(uploaded.get("name", file_path.name)),
            "size": int(uploaded.get("size", file_size)),
            "webViewLink": uploaded.get("webViewLink")
            or f"https://drive.google.com/file/d/{fid}/view",
            "webContentLink": uploaded.get("webContentLink"),
        }

    async def upload_job_artifacts(
        self,
        job_id: str,
        local_paths: dict[str, str],
    ) -> dict[str, Any]:
        """Upload approved job artifacts (video.mp4, thumbnail.jpg, subtitles.srt, storyboard.json)."""
        root_folder = await self.ensure_folder(self.settings.gdrive_root_folder_name)
        job_folder = await self.ensure_folder(job_id, parent_id=root_folder["id"])

        artifact_specs = [
            ("video", "video.mp4", "video/mp4"),
            ("thumbnail", "thumbnail.jpg", "image/jpeg"),
            ("contact_sheet", "contact_sheet.jpg", "image/jpeg"),
            ("subtitles", "subtitles.srt", "application/x-subrip"),
            ("storyboard", "storyboard.json", "application/json"),
        ]

        uploaded_files: dict[str, dict[str, Any]] = {}
        for key, remote_name, mime in artifact_specs:
            raw_path = local_paths.get(key)
            if not raw_path:
                continue
            p = Path(raw_path)
            if not p.is_file():
                continue
            res = await self.upload_file(
                p,
                folder_id=job_folder["id"],
                remote_name=remote_name,
                mime_type=mime,
            )
            uploaded_files[key] = {
                "id": res["id"],
                "name": res["name"],
                "link": res["webViewLink"],
            }

        return {
            "root_folder_id": root_folder["id"],
            "folder_id": job_folder["id"],
            "folder_link": job_folder["webViewLink"],
            "files": uploaded_files,
        }

    async def delete_file(self, file_id: str) -> None:
        """Delete a file on Google Drive by file ID."""
        creds, _ = await self._resolve_credentials()

        def _delete() -> None:
            service = self._build_service(creds)
            service.files().delete(fileId=file_id).execute()

        try:
            await asyncio.to_thread(_delete)
        except HttpError as exc:
            raise GDriveAPIError(
                f"Google Drive delete HTTP {exc.resp.status}: {exc._get_reason()}"
            ) from exc

    async def upload_test_file(
        self,
        *,
        folder_id: Optional[str] = None,
        cleanup: bool = True,
    ) -> dict[str, Any]:
        """Write a scratch probe in LOCAL_TMP_DIR and test uploading to YT_Agent folder."""
        scratch_dir = self.settings.ensure_scratch_dir()
        probe_path = scratch_dir / f"gdrive_probe_{uuid.uuid4().hex[:8]}.txt"
        probe_path.write_text(
            "YouTube Video Automation Agent (Mobile-Lite v1.1) Drive connectivity test.\n",
            encoding="utf-8",
        )
        try:
            uploaded = await self.upload_file(
                probe_path,
                folder_id=folder_id,
                mime_type="text/plain",
            )
            if cleanup:
                await self.delete_file(uploaded["id"])
            return uploaded
        finally:
            probe_path.unlink(missing_ok=True)

    async def health_check(self, test_upload: bool = False) -> dict[str, Any]:
        """Verify YT_Agent folder access (and optional test file upload) on Google Drive."""
        try:
            folder = await self.ensure_folder(self.settings.gdrive_root_folder_name)
            detail = f"Drive folder '{folder['name']}' ready (id={folder['id']})"
            if test_upload:
                uploaded = await self.upload_test_file(
                    folder_id=folder["id"], cleanup=True
                )
                detail += f", upload probe OK ({uploaded['name']})"
            return {
                "ok": True,
                "detail": detail,
                "folder_id": folder["id"],
            }
        except Exception as exc:
            return {
                "ok": False,
                "detail": str(exc),
            }

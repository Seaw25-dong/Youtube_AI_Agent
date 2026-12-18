"""Local Google OAuth 2.0 callback server (aiohttp on localhost:8080).

Combines YouTube Data API v3 + Google Drive API v3 scopes in a single consent flow,
encrypts the resulting OAuth token JSON with Fernet (src/security.py), and persists
the channel record in SQLite (src/db.py).
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from aiohttp import web
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow

from src.config import Settings, get_settings
from src.db import Database, get_db
from src.security import TokenCipher, decrypt_oauth_token, encrypt_oauth_token

logger = logging.getLogger(__name__)

# Relax strict scope-order comparisons when Google includes previously granted scopes
os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

GOOGLE_OAUTH_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/drive.file",
)


class OAuthFlowError(RuntimeError):
    """Raised when Google OAuth configuration, authorization, or callback fails."""


@dataclass(frozen=True)
class OAuthFlowResult:
    """Result returned once a user completes the browser OAuth 2.0 callback."""

    channel_db_id: int
    youtube_channel_id: str
    channel_title: str
    channel_handle: Optional[str]
    subscriber_count: int
    video_count: int
    gdrive_folder_id: Optional[str]


class OAuthSession:
    """Handle for an active local aiohttp OAuth 2.0 callback session."""

    def __init__(
        self,
        *,
        authorization_url: str,
        state: str,
        future: asyncio.Future[OAuthFlowResult],
        cleanup_cb: Any,
    ) -> None:
        self.authorization_url = authorization_url
        self.state = state
        self._future = future
        self._cleanup_cb = cleanup_cb

    async def wait(self, timeout: float = 300.0) -> OAuthFlowResult:
        """Wait for the user to authorize in their browser, then shut down server."""
        try:
            return await asyncio.wait_for(self._future, timeout=timeout)
        finally:
            await self._cleanup_cb()

    async def cancel(self) -> None:
        """Cancel the pending OAuth session and stop the temporary HTTP server."""
        if not self._future.done():
            self._future.cancel()
        await self._cleanup_cb()


def _render_html_page(title: str, heading: str, body: str, success: bool = True) -> str:
    accent = "#22c55e" if success else "#ef4444"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a; color: #f8fafc; margin: 0; padding: 24px;
      display: flex; align-items: center; justify-content: center; min-height: 85vh;
    }}
    .card {{
      max-width: 440px; width: 100%; background: #1e293b; border-radius: 16px;
      padding: 28px; border-top: 4px solid {accent};
      box-shadow: 0 10px 25px rgba(0, 0, 0, 0.35);
    }}
    h1 {{ font-size: 1.25rem; margin: 0 0 12px; color: {accent}; }}
    p {{ line-height: 1.5; color: #cbd5e1; margin: 0; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>{html.escape(heading)}</h1>
    <p>{html.escape(body)}</p>
  </div>
</body>
</html>"""


class GoogleOAuthManager:
    """Manages local OAuth 2.0 authorization and encrypted token persistence."""

    _server_lock = asyncio.Lock()

    def __init__(
        self,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or get_db()

    @property
    def client_secrets_path(self) -> Path:
        return self.settings.resolved_client_secrets_file

    def validate_prerequisites(self) -> TokenCipher:
        """Ensure client_secret.json exists and FERNET_MASTER_KEY is valid."""
        cipher = TokenCipher(self.settings.fernet_master_key)
        secrets_path = self.client_secrets_path
        if not secrets_path.is_file():
            raise OAuthFlowError(
                f"Google OAuth client secrets file not found at '{secrets_path}'. "
                "Download your OAuth 2.0 Client JSON from Google Cloud Console and "
                "place it at ./data/client_secret.json."
            )
        return cipher

    async def start_local_oauth_session(
        self,
        *,
        niche: Optional[str] = None,
        default_format: str = "shorts",
    ) -> OAuthSession:
        """Start aiohttp callback server on http://localhost:8080/oauth/callback."""
        if self._server_lock.locked():
            raise OAuthFlowError(
                "Another Google OAuth session is already listening on port "
                f"{self.settings.google_oauth_port}. Please complete or wait for it."
            )

        cipher = self.validate_prerequisites()
        await self.db.init_db()

        await self._server_lock.acquire()
        loop = asyncio.get_running_loop()
        result_future: asyncio.Future[OAuthFlowResult] = loop.create_future()
        runner_holder: dict[str, Optional[web.AppRunner]] = {"runner": None}
        cleaned_up = False

        async def _cleanup() -> None:
            nonlocal cleaned_up
            if cleaned_up:
                return
            cleaned_up = True
            runner = runner_holder.get("runner")
            if runner is not None:
                try:
                    await runner.cleanup()
                except Exception as exc:  # pragma: no cover - defensive cleanup
                    logger.debug("OAuth server cleanup notice: %s", exc)
            if self._server_lock.locked():
                self._server_lock.release()

        try:
            flow = Flow.from_client_secrets_file(
                str(self.client_secrets_path),
                scopes=list(GOOGLE_OAUTH_SCOPES),
                redirect_uri=self.settings.google_oauth_redirect_uri,
            )
            auth_url, expected_state = flow.authorization_url(
                access_type="offline",
                prompt="consent",
                include_granted_scopes="true",
            )

            async def handle_callback(request: web.Request) -> web.Response:
                oauth_error = request.query.get("error")
                if oauth_error:
                    msg = f"Google OAuth authorization denied: {oauth_error}"
                    if not result_future.done():
                        result_future.set_exception(OAuthFlowError(msg))
                    return web.Response(
                        status=400,
                        content_type="text/html",
                        text=_render_html_page(
                            "Authorization Failed",
                            "Google OAuth Cancelled",
                            msg,
                            success=False,
                        ),
                    )

                returned_state = request.query.get("state", "")
                code = request.query.get("code", "")
                if not code or returned_state != expected_state:
                    msg = "Invalid OAuth callback parameters or CSRF state mismatch."
                    if not result_future.done():
                        result_future.set_exception(OAuthFlowError(msg))
                    return web.Response(
                        status=400,
                        content_type="text/html",
                        text=_render_html_page(
                            "Invalid Callback",
                            "Verification Error",
                            msg,
                            success=False,
                        ),
                    )

                try:
                    await asyncio.to_thread(flow.fetch_token, code=code)
                    creds: Credentials = flow.credentials
                    oauth_result = await self._finalize_authorized_channel(
                        creds=creds,
                        cipher=cipher,
                        niche=niche,
                        default_format=default_format,
                    )
                    if not result_future.done():
                        result_future.set_result(oauth_result)
                    return web.Response(
                        status=200,
                        content_type="text/html",
                        text=_render_html_page(
                            "YouTube Channel Linked",
                            "Channel Connected Successfully!",
                            f'Linked "{oauth_result.channel_title}" '
                            f"({oauth_result.youtube_channel_id}). "
                            "You can close this tab and return to Discord.",
                            success=True,
                        ),
                    )
                except Exception as exc:
                    logger.exception("Error finalizing Google OAuth callback")
                    if not result_future.done():
                        result_future.set_exception(
                            exc
                            if isinstance(exc, OAuthFlowError)
                            else OAuthFlowError(str(exc))
                        )
                    return web.Response(
                        status=500,
                        content_type="text/html",
                        text=_render_html_page(
                            "OAuth Setup Error",
                            "Failed to Link Channel",
                            str(exc),
                            success=False,
                        ),
                    )

            app = web.Application()
            app.router.add_get("/oauth/callback", handle_callback)
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            runner_holder["runner"] = runner

            site = web.TCPSite(
                runner,
                host=self.settings.google_oauth_host,
                port=self.settings.google_oauth_port,
                reuse_address=True,
            )
            await site.start()
            logger.info(
                "Google OAuth callback server listening at %s",
                self.settings.google_oauth_redirect_uri,
            )

            return OAuthSession(
                authorization_url=auth_url,
                state=expected_state,
                future=result_future,
                cleanup_cb=_cleanup,
            )
        except Exception:
            await _cleanup()
            raise

    async def _finalize_authorized_channel(
        self,
        *,
        creds: Credentials,
        cipher: TokenCipher,
        niche: Optional[str],
        default_format: str,
    ) -> OAuthFlowResult:
        """Fetch YouTube channel details, prepare Drive folder, and store encrypted token."""
        from src.integrations.gdrive_client import GDriveClient
        from src.integrations.youtube_client import YouTubeClient

        yt_client = YouTubeClient(credentials=creds, db=self.db)
        channel_info = await yt_client.get_my_channel_info()

        # Preserve existing refresh_token if user re-linked without Google issuing a new one
        token_payload = json.loads(creds.to_json())
        if not token_payload.get("refresh_token"):
            existing = await self.db.get_channel_by_youtube_id(
                channel_info["youtube_channel_id"]
            )
            if existing:
                try:
                    prev_payload = cipher.decrypt_json(
                        existing["encrypted_oauth_token"]
                    )
                    if prev_payload.get("refresh_token"):
                        token_payload["refresh_token"] = prev_payload["refresh_token"]
                except Exception:
                    pass

        gdrive_folder_id: Optional[str] = None
        try:
            drive_client = GDriveClient(
                credentials=creds, settings=self.settings, db=self.db
            )
            folder = await drive_client.ensure_folder(
                self.settings.gdrive_root_folder_name
            )
            gdrive_folder_id = folder["id"]
        except Exception as exc:
            logger.warning(
                "Authorized YouTube channel, but Drive folder creation deferred: %s",
                exc,
            )

        encrypted_token = cipher.encrypt_json(token_payload)
        channel_db_id = await self.db.upsert_channel(
            youtube_channel_id=channel_info["youtube_channel_id"],
            channel_title=channel_info["title"],
            channel_handle=channel_info.get("handle"),
            encrypted_oauth_token=encrypted_token,
            gdrive_folder_id=gdrive_folder_id,
            niche=niche,
            default_format=default_format,
            subscriber_count=channel_info.get("subscriber_count", 0),
            video_count=channel_info.get("video_count", 0),
        )

        return OAuthFlowResult(
            channel_db_id=channel_db_id,
            youtube_channel_id=channel_info["youtube_channel_id"],
            channel_title=channel_info["title"],
            channel_handle=channel_info.get("handle"),
            subscriber_count=channel_info.get("subscriber_count", 0),
            video_count=channel_info.get("video_count", 0),
            gdrive_folder_id=gdrive_folder_id,
        )

    async def load_channel_credentials(self, channel_id: int) -> Credentials:
        """Decrypt OAuth credentials from SQLite and auto-refresh if expired."""
        channel = await self.db.get_channel(channel_id)
        if channel is None:
            raise OAuthFlowError(f"Channel ID {channel_id} was not found in SQLite.")

        token_info = decrypt_oauth_token(
            channel["encrypted_oauth_token"],
            master_key=self.settings.fernet_master_key,
        )
        creds = Credentials.from_authorized_user_info(
            token_info,
            scopes=list(GOOGLE_OAUTH_SCOPES),
        )

        if creds.expired and creds.refresh_token:
            logger.info("Refreshing expired Google OAuth token for channel_id=%s", channel_id)
            await asyncio.to_thread(creds.refresh, GoogleAuthRequest())
            refreshed_encrypted = encrypt_oauth_token(
                creds.to_json(),
                master_key=self.settings.fernet_master_key,
            )
            await self.db.update_channel_token(channel_id, refreshed_encrypted)

        return creds


async def run_interactive_oauth_cli() -> OAuthFlowResult:
    """Convenience helper to run the localhost:8080 OAuth flow directly from Termux CLI."""
    manager = GoogleOAuthManager()
    session = await manager.start_local_oauth_session()
    print("\nOpen this URL in your Android browser to connect YouTube + Google Drive:\n")
    print(f"  {session.authorization_url}\n")
    print("Waiting up to 5 minutes for http://localhost:8080/oauth/callback ...")
    return await session.wait(timeout=300.0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    res = asyncio.run(run_interactive_oauth_cli())
    print(
        f"\n[OK] Linked channel '{res.channel_title}' "
        f"(DB id={res.channel_db_id}, YT id={res.youtube_channel_id}, "
        f"Drive folder={res.gdrive_folder_id})"
    )

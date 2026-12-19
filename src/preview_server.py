"""Local-only (127.0.0.1) HTTP Range MP4 Preview Server for Mobile-Lite v1.2.

Allows mobile Chrome / Android video player on the same phone running Termux to
stream and scrub large `LONG_FORM` `.mp4` drafts in full HD (`http://127.0.0.1:8081/preview/{job_id}.mp4`)
without crushing videos to 9 MB for Discord or consuming Google Drive / 4G bandwidth.

Security & Memory Guarantees:
  - Bound strictly to `127.0.0.1:{LOCAL_PREVIEW_PORT}` (never exposed to LAN/WAN).
  - Strict regex validation on `{job_id}` + SQLite lookup + allowed-directory boundary check
    (rejects path traversal and unknown job IDs with HTTP 404).
  - Streams `.mp4` slices in 64 KB chunks with RFC 9110 `206 Partial Content` & `Accept-Ranges: bytes`
    so even 250 MB files scrub smoothly with near-zero RAM footprint.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Optional

from aiohttp import web

from src.config import PROJECT_ROOT, Settings, get_settings
from src.db import Database, get_db

logger = logging.getLogger(__name__)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,48}$")
_BYTE_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_STREAM_CHUNK_SIZE = 64 * 1024  # 64 KB


def parse_http_byte_range(range_header: str, file_size: int) -> Optional[tuple[int, int]]:
    """Parse an HTTP `Range: bytes=...` header into inclusive `(start, end)` byte offsets.

    Returns `None` when the range syntax is invalid or unsatisfiable for `file_size`.
    """
    if file_size <= 0:
        return None

    m = _BYTE_RANGE_RE.match(range_header.strip())
    if not m:
        return None

    start_str, end_str = m.group(1), m.group(2)
    if not start_str and not end_str:
        return None

    if not start_str:
        # Suffix byte-range-spec: "bytes=-500" (last N bytes)
        suffix_len = int(end_str)
        if suffix_len <= 0:
            return None
        start = max(0, file_size - suffix_len)
        end = file_size - 1
        return start, end

    start = int(start_str)
    if start >= file_size:
        return None

    if end_str:
        end = min(int(end_str), file_size - 1)
        if end < start:
            return None
    else:
        end = file_size - 1

    return start, end


def _read_file_chunk(file_path: Path, offset: int, length: int) -> bytes:
    with file_path.open("rb") as fh:
        fh.seek(offset)
        return fh.read(length)


class LocalPreviewServer:
    """Lightweight `aiohttp.web` HTTP Range server bound strictly to `127.0.0.1`."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or get_db()
        self.host = host
        self.port = int(port if port is not None else self.settings.local_preview_port)
        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None
        self._bound_port: int = self.port

    @property
    def is_running(self) -> bool:
        return self._site is not None

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def build_preview_url(self, job_id: str) -> str:
        return f"http://127.0.0.1:{self._bound_port}/preview/{job_id}.mp4"

    def _allowed_roots(self) -> list[Path]:
        roots: list[Path] = []
        for candidate in (
            self.settings.resolve_project_path(self.settings.local_tmp_dir),
            self.settings.ensure_scratch_dir(),
            PROJECT_ROOT / "data" / "tmp",
        ):
            try:
                resolved = candidate.resolve()
                if resolved not in roots:
                    roots.append(resolved)
            except Exception:
                continue
        return roots

    def _is_safe_video_path(self, candidate: Path) -> bool:
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError):
            return False

        if not resolved.is_file() or resolved.suffix.lower() != ".mp4":
            return False

        for root in self._allowed_roots():
            if resolved.is_relative_to(root):
                return True
        return False

    async def handle_health(self, _request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def handle_preview_mp4(self, request: web.Request) -> web.StreamResponse:
        raw_job_id = request.match_info.get("job_id", "")
        if not _SAFE_JOB_ID_RE.fullmatch(raw_job_id):
            raise web.HTTPNotFound(text="Not Found")

        job = await self.db.get_video_job(raw_job_id)
        if job is None:
            raise web.HTTPNotFound(text="Job Not Found")

        local_paths = job.get("local_paths") or {}
        raw_video = local_paths.get("video")
        if not raw_video or not isinstance(raw_video, str):
            raise web.HTTPNotFound(text="Video Artifact Not Found")

        video_path = Path(raw_video)
        if not self._is_safe_video_path(video_path):
            logger.warning(
                "Rejected preview access for job '%s' (path outside scratch root or missing): %s",
                raw_job_id,
                raw_video,
            )
            raise web.HTTPNotFound(text="Video File Not Available")

        resolved_path = video_path.resolve()
        file_size = resolved_path.stat().st_size
        if file_size <= 0:
            raise web.HTTPNotFound(text="Empty Video File")

        common_headers = {
            "Content-Type": "video/mp4",
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-store",
            "Content-Disposition": f'inline; filename="{raw_job_id}.mp4"',
        }

        range_header = request.headers.get("Range") or request.headers.get("range")
        if range_header:
            parsed = parse_http_byte_range(range_header, file_size)
            if parsed is None:
                return web.Response(
                    status=416,
                    headers={
                        "Content-Range": f"bytes */{file_size}",
                        "Accept-Ranges": "bytes",
                    },
                    text="Requested Range Not Satisfiable",
                )
            start, end = parsed
            status_code = 206
            content_length = end - start + 1
            resp_headers = {
                **common_headers,
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(content_length),
            }
        else:
            start, end = 0, file_size - 1
            status_code = 200
            content_length = file_size
            resp_headers = {
                **common_headers,
                "Content-Length": str(content_length),
            }

        if request.method == "HEAD":
            return web.Response(status=status_code, headers=resp_headers)

        stream = web.StreamResponse(status=status_code, headers=resp_headers)
        await stream.prepare(request)

        cursor = start
        remaining = content_length
        try:
            while remaining > 0:
                to_read = min(_STREAM_CHUNK_SIZE, remaining)
                chunk = await asyncio.to_thread(
                    _read_file_chunk, resolved_path, cursor, to_read
                )
                if not chunk:
                    break
                await stream.write(chunk)
                read_len = len(chunk)
                cursor += read_len
                remaining -= read_len
            await stream.write_eof()
        except (
            ConnectionResetError,
            BrokenPipeError,
            asyncio.CancelledError,
        ):
            # Expected whenever mobile browser seeks/scrubs to a new byte range
            pass
        except Exception as exc:
            logger.debug("Preview stream interrupted for %s: %s", raw_job_id, exc)

        return stream

    def create_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/health", self.handle_health)
        app.router.add_get("/preview/{job_id}.mp4", self.handle_preview_mp4)
        return app

    async def start(self) -> None:
        """Start the local HTTP Range preview server on `127.0.0.1:{port}`."""
        if self._site is not None:
            return

        self._app = self.create_app()
        self._runner = web.AppRunner(self._app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(
            self._runner,
            host=self.host,
            port=self.port,
            reuse_address=True,
        )
        await self._site.start()

        # Record actual bound port (useful when port=0 in unit tests)
        server = getattr(self._site, "_server", None)
        sockets = getattr(server, "sockets", None) if server else None
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])
        else:
            self._bound_port = self.port

        logger.info(
            "Local HTTP Range Preview Server active at http://%s:%d",
            self.host,
            self._bound_port,
        )

    async def stop(self) -> None:
        """Gracefully shut down the preview HTTP server."""
        if self._runner is not None:
            try:
                await self._runner.cleanup()
            except Exception as exc:
                logger.debug("Preview server cleanup notice: %s", exc)
        self._site = None
        self._runner = None
        self._app = None
        logger.info("Local HTTP Range Preview Server stopped")

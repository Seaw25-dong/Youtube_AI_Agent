"""Pluggable async Stock Video API wrapper supporting Pixabay (default) and Pexels.

Searches and stream-downloads 9:16 (Shorts) and 16:9 (Landscape) stock clips
into LOCAL_TMP_DIR (/sdcard/YT_Agent/tmp/) with mobile-safe resolution selection.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Optional, Union

import httpx

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

PIXABAY_VIDEOS_SEARCH_URL = "https://pixabay.com/api/videos/"
PEXELS_VIDEOS_SEARCH_URL = "https://api.pexels.com/videos/search"

AspectRatio = Literal["9:16", "16:9", "1:1"]
StockProvider = Literal["pixabay", "pexels"]

_PEXELS_ORIENTATION_MAP: dict[str, str] = {
    "9:16": "portrait",
    "16:9": "landscape",
    "1:1": "square",
}


class StockClientError(RuntimeError):
    """Raised when Stock Video API configuration or requests fail."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        raw_payload: Optional[str] = None,
        api_name: str = "Stock Video API",
        endpoint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.raw_payload = raw_payload
        self.api_name = api_name
        self.endpoint = endpoint


class StockClient:
    """Async stock video client (Pixabay / Pexels) optimized for mobile Termux."""

    def __init__(
        self,
        *,
        provider: Optional[StockProvider] = None,
        api_key: Optional[str] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        if provider is not None:
            self.provider: StockProvider = provider
        elif self.settings.pixabay_api_key.strip() or self.settings.stock_provider == "pixabay":
            self.provider = "pixabay"
        else:
            self.provider = self.settings.stock_provider

        if api_key is not None:
            self._api_key = api_key.strip()
        elif self.provider == "pixabay":
            self._api_key = self.settings.pixabay_api_key.strip()
        else:
            self._api_key = self.settings.pexels_api_key.strip()

    def _require_api_key(self) -> str:
        if not self._api_key:
            env_name = (
                "PIXABAY_API_KEY" if self.provider == "pixabay" else "PEXELS_API_KEY"
            )
            raise StockClientError(
                f"{env_name} is not set in .env (active STOCK_PROVIDER={self.provider})."
            )
        return self._api_key

    @staticmethod
    def _pick_best_pixabay_stream(
        videos_dict: dict[str, Any],
        aspect_ratio: AspectRatio,
    ) -> Optional[dict[str, Any]]:
        """Choose optimal MP4 stream from Pixabay's {large, medium, small, tiny} variants."""
        # Prefer medium (1280x720 / 720x1280) or large (1920x1080 / 1080x1920) for mobile FFmpeg
        candidates: list[tuple[str, dict[str, Any]]] = []
        for tier in ("medium", "large", "small", "tiny"):
            stream = videos_dict.get(tier)
            if isinstance(stream, dict) and stream.get("url"):
                candidates.append((tier, stream))

        if not candidates:
            return None

        target_height = 1280 if aspect_ratio == "9:16" else 720

        def _score(item: tuple[str, dict[str, Any]]) -> tuple[int, int]:
            tier, s = item
            w = int(s.get("width") or 0)
            h = int(s.get("height") or 0)
            orientation_match = 0
            if aspect_ratio == "9:16" and h > w:
                orientation_match = 1
            elif aspect_ratio == "16:9" and w >= h:
                orientation_match = 1
            elif aspect_ratio == "1:1" and w == h:
                orientation_match = 1

            uhd_penalty = 2000 if max(w, h) > 1920 else 0
            distance = abs((h if h else target_height) - target_height) + uhd_penalty
            return (-orientation_match, distance)

        candidates.sort(key=_score)
        best_tier, best_stream = candidates[0]
        return {
            "quality": best_tier,
            "width": best_stream.get("width"),
            "height": best_stream.get("height"),
            "link": best_stream["url"],
        }

    @staticmethod
    def _pick_best_pexels_file(
        video_files: list[dict[str, Any]],
        aspect_ratio: AspectRatio,
    ) -> Optional[dict[str, Any]]:
        """Choose an MP4 stream matching orientation near 720p-1080p from Pexels."""
        mp4_files = [
            vf
            for vf in video_files
            if str(vf.get("file_type", "")).lower() == "video/mp4" and vf.get("link")
        ]
        if not mp4_files:
            return None

        target_height = 1280 if aspect_ratio == "9:16" else 720

        def _score(vf: dict[str, Any]) -> tuple[int, int]:
            w = int(vf.get("width") or 0)
            h = int(vf.get("height") or 0)
            orientation_match = 0
            if aspect_ratio == "9:16" and h > w:
                orientation_match = 1
            elif aspect_ratio == "16:9" and w > h:
                orientation_match = 1
            elif aspect_ratio == "1:1" and w == h:
                orientation_match = 1

            uhd_penalty = 2000 if max(w, h) > 1920 else 0
            distance = abs((h if h else target_height) - target_height) + uhd_penalty
            return (-orientation_match, distance)

        mp4_files.sort(key=_score)
        return mp4_files[0]

    async def search_videos(
        self,
        query: str,
        *,
        aspect_ratio: AspectRatio = "9:16",
        per_page: int = 5,
        min_duration: int = 3,
        max_duration: int = 60,
    ) -> list[dict[str, Any]]:
        """Search Pixabay or Pexels stock videos by keyword and 9:16 / 16:9 aspect ratio."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query must not be empty.")

        api_key = self._require_api_key()
        if self.provider == "pixabay":
            return await self._search_pixabay(
                cleaned_query,
                api_key=api_key,
                aspect_ratio=aspect_ratio,
                per_page=per_page,
                min_duration=min_duration,
                max_duration=max_duration,
            )
        return await self._search_pexels(
            cleaned_query,
            api_key=api_key,
            aspect_ratio=aspect_ratio,
            per_page=per_page,
            min_duration=min_duration,
            max_duration=max_duration,
        )

    async def _search_pixabay(
        self,
        query: str,
        *,
        api_key: str,
        aspect_ratio: AspectRatio,
        per_page: int,
        min_duration: int,
        max_duration: int,
    ) -> list[dict[str, Any]]:
        # Note: Pixabay API requires per_page in [3, 200]
        pixabay_per_page = max(3, min(max(per_page * 2, 10), 50))
        params: dict[str, Union[str, int]] = {
            "key": api_key,
            "q": query[:100],
            "video_type": "film",
            "safesearch": "true",
            "per_page": pixabay_per_page,
        }

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(PIXABAY_VIDEOS_SEARCH_URL, params=params)
                if resp.status_code >= 400:
                    body_snippet = resp.text[:200]
                    if "Just a moment..." in body_snippet or "cf-chl" in resp.text[:1000]:
                        raise StockClientError(
                            f"Pixabay API HTTP {resp.status_code}: Blocked by Cloudflare anti-bot challenge on current IP/network.",
                            status_code=resp.status_code,
                            raw_payload='{"error": "Cloudflare HTTP 429 anti-bot challenge on pixabay.com"}',
                            api_name="Pixabay Video API",
                            endpoint=PIXABAY_VIDEOS_SEARCH_URL,
                        )
                    raise StockClientError(
                        f"Pixabay API HTTP {resp.status_code}: {body_snippet}",
                        status_code=resp.status_code,
                        raw_payload=resp.text[:1000],
                        api_name="Pixabay Video API",
                        endpoint=PIXABAY_VIDEOS_SEARCH_URL,
                    )
                payload = resp.json()
        except StockClientError:
            raise
        except Exception as exc:
            raise StockClientError(f"Pixabay search request failed: {exc}") from exc

        results: list[dict[str, Any]] = []
        for hit in payload.get("hits", []):
            duration = int(hit.get("duration") or 0)
            if duration < min_duration or duration > max_duration:
                continue
            chosen = self._pick_best_pixabay_stream(
                hit.get("videos") or {},
                aspect_ratio=aspect_ratio,
            )
            if chosen is None:
                continue
            results.append(
                {
                    "id": hit.get("id"),
                    "provider": "pixabay",
                    "duration": duration,
                    "url": hit.get("pageURL"),
                    "author": hit.get("user", "Pixabay"),
                    "width": chosen.get("width"),
                    "height": chosen.get("height"),
                    "quality": chosen.get("quality"),
                    "download_url": chosen["link"],
                }
            )

        # Sort hits matching target aspect ratio first (e.g., vertical clips first for 9:16)
        if aspect_ratio == "9:16":
            results.sort(
                key=lambda r: 0 if (r["height"] or 0) > (r["width"] or 0) else 1
            )
        elif aspect_ratio == "16:9":
            results.sort(
                key=lambda r: 0 if (r["width"] or 0) >= (r["height"] or 0) else 1
            )
        return results[:per_page]

    async def _search_pexels(
        self,
        query: str,
        *,
        api_key: str,
        aspect_ratio: AspectRatio,
        per_page: int,
        min_duration: int,
        max_duration: int,
    ) -> list[dict[str, Any]]:
        orientation = _PEXELS_ORIENTATION_MAP.get(aspect_ratio, "portrait")
        params: dict[str, Union[str, int]] = {
            "query": query,
            "orientation": orientation,
            "size": "medium",
            "per_page": max(1, min(per_page, 30)),
        }

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(
                    PEXELS_VIDEOS_SEARCH_URL,
                    headers={"Authorization": api_key},
                    params=params,
                )
                if resp.status_code >= 400:
                    raise StockClientError(
                        f"Pexels API HTTP {resp.status_code}: {resp.text[:200]}",
                        status_code=resp.status_code,
                        raw_payload=resp.text[:1000],
                        api_name="Pexels Video API",
                        endpoint=PEXELS_VIDEOS_SEARCH_URL,
                    )
                payload = resp.json()
        except StockClientError:
            raise
        except Exception as exc:
            raise StockClientError(f"Pexels search request failed: {exc}") from exc

        results: list[dict[str, Any]] = []
        for video in payload.get("videos", []):
            duration = int(video.get("duration") or 0)
            if duration < min_duration or duration > max_duration:
                continue
            chosen = self._pick_best_pexels_file(
                video.get("video_files") or [],
                aspect_ratio=aspect_ratio,
            )
            if chosen is None:
                continue
            results.append(
                {
                    "id": video.get("id"),
                    "provider": "pexels",
                    "duration": duration,
                    "url": video.get("url"),
                    "author": (video.get("user") or {}).get("name", "Pexels"),
                    "width": chosen.get("width"),
                    "height": chosen.get("height"),
                    "quality": chosen.get("quality"),
                    "download_url": chosen["link"],
                }
            )
        return results

    async def download_clip(
        self,
        download_url: str,
        *,
        output_path: Optional[Union[Path, str]] = None,
    ) -> Path:
        """Stream-download a stock MP4 clip to /sdcard/YT_Agent/tmp/."""
        if not download_url:
            raise ValueError("download_url must not be empty.")

        if output_path is not None:
            target_path = Path(output_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            scratch_dir = self.settings.ensure_scratch_dir()
            target_path = scratch_dir / f"stock_{self.provider}_{uuid.uuid4().hex[:10]}.mp4"

        try:
            async with httpx.AsyncClient(
                timeout=60.0, follow_redirects=True
            ) as client:
                async with client.stream("GET", download_url) as resp:
                    if resp.status_code >= 400:
                        raise StockClientError(
                            f"Clip download HTTP {resp.status_code}"
                        )
                    with target_path.open("wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=65536):
                            fh.write(chunk)
        except Exception as exc:
            target_path.unlink(missing_ok=True)
            if isinstance(exc, StockClientError):
                raise
            raise StockClientError(f"Failed to download stock clip: {exc}") from exc

        if not target_path.is_file() or target_path.stat().st_size == 0:
            target_path.unlink(missing_ok=True)
            raise StockClientError("Downloaded stock clip is empty.")

        return target_path

    async def search_and_download(
        self,
        query: str,
        *,
        aspect_ratio: AspectRatio = "9:16",
        max_clips: int = 1,
    ) -> list[Path]:
        """Search stock videos and download top matches to scratch dir."""
        matches = await self.search_videos(
            query,
            aspect_ratio=aspect_ratio,
            per_page=max(5, max_clips * 2),
        )
        downloaded: list[Path] = []
        for match in matches[:max_clips]:
            clip_path = await self.download_clip(match["download_url"])
            downloaded.append(clip_path)
        return downloaded

    async def health_check(self) -> dict[str, Any]:
        """Execute a lightweight search query to verify Stock API key & reachability."""
        start = time.perf_counter()
        try:
            clips = await self.search_videos(
                "nature",
                aspect_ratio="9:16",
                per_page=3,
                min_duration=1,
                max_duration=120,
            )
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return {
                "ok": True,
                "provider": self.provider,
                "detail": (
                    f"{self.provider.capitalize()} search OK "
                    f"({len(clips)} clip(s) matched in {elapsed_ms} ms)"
                ),
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": self.provider,
                "detail": str(exc),
            }

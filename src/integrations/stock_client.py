"""Pluggable async Stock Video API wrapper supporting Pixabay (default) and Pexels.

Hardened for Mobile-Lite v1.2:
  - Realistic browser `User-Agent` header and `2.5s` pacing between Pixabay calls.
  - Retries `HTTP 429` once after `10s` backoff via `retry_utils.async_retry`.
  - Trips a **per-job Pixabay circuit breaker ONLY** (`self.pixabay_circuit_open`)
    if Cloudflare blocks the IP (`429` / HTML challenge), never disabling AI image providers.
  - Automatically simplifies 0-hit queries to the first 2 concrete words and retries once.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Optional, Union

import httpx

from src.config import Settings, get_settings
from src.integrations.retry_utils import WaitCallback, async_retry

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

_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "from",
        "by",
        "into",
        "over",
        "under",
        "through",
        "very",
        "wide",
        "shot",
        "slow",
        "motion",
        "cinematic",
        "scene",
        "view",
    }
)

_PIXABAY_PACING_LOCK = asyncio.Lock()
_LAST_PIXABAY_CALL_TS: float = 0.0
_PIXABAY_MIN_DELAY_SEC: float = 2.5


async def _respect_pixabay_pacing() -> None:
    """Enforce `2.5s` global spacing between consecutive Pixabay API calls."""
    global _LAST_PIXABAY_CALL_TS
    async with _PIXABAY_PACING_LOCK:
        now = time.monotonic()
        if _LAST_PIXABAY_CALL_TS > 0.0:
            elapsed = now - _LAST_PIXABAY_CALL_TS
            if elapsed < _PIXABAY_MIN_DELAY_SEC:
                await asyncio.sleep(_PIXABAY_MIN_DELAY_SEC - elapsed)
        _LAST_PIXABAY_CALL_TS = time.monotonic()


def _mark_pixabay_completed() -> None:
    global _LAST_PIXABAY_CALL_TS
    _LAST_PIXABAY_CALL_TS = max(_LAST_PIXABAY_CALL_TS, time.monotonic())


def simplify_query_to_two_concrete_words(query: str) -> Optional[str]:
    """Extract the first 2 concrete words from `query` if different from original."""
    tokens = [
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]+", query)
        if len(w) >= 2
    ]
    concrete = [w for w in tokens if w not in _QUERY_STOPWORDS and len(w) >= 3]
    chosen = concrete[:2] if len(concrete) >= 2 else (concrete or tokens[:2])
    if not chosen:
        return None
    simplified = " ".join(chosen).strip()
    orig_norm = " ".join(tokens).strip()
    if not simplified or simplified == orig_norm:
        return None
    return simplified


class StockClientError(RuntimeError):
    """Raised when Stock Video API configuration or requests fail."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        raw_payload: Optional[str] = None,
        headers: Optional[Mapping[str, Any]] = None,
        api_name: str = "Stock Video API",
        endpoint: Optional[str] = None,
        is_cloudflare_block: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.raw_payload = raw_payload
        self.headers = headers
        self.api_name = api_name
        self.endpoint = endpoint
        self.is_cloudflare_block = is_cloudflare_block


class StockClient:
    """Async stock video client (Pixabay / Pexels) with per-job circuit breaker & anti-429."""

    def __init__(
        self,
        *,
        provider: Optional[StockProvider] = None,
        api_key: Optional[str] = None,
        settings: Optional[Settings] = None,
        on_wait: Optional[WaitCallback] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.on_wait = on_wait
        # Per-job (per-instance) Pixabay circuit breaker ONLY — never disables AI image providers
        self.pixabay_circuit_open: bool = False
        self.rate_limit_retries: int = 0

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

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key)

    def _require_api_key(self) -> str:
        if not self._api_key:
            env_name = (
                "PIXABAY_API_KEY" if self.provider == "pixabay" else "PEXELS_API_KEY"
            )
            raise StockClientError(
                f"{env_name} is not set in .env (active STOCK_PROVIDER={self.provider}).",
                status_code=401,
                api_name=f"{self.provider.capitalize()} Video API",
            )
        return self._api_key

    @staticmethod
    def _pick_best_pixabay_stream(
        videos_dict: dict[str, Any],
        aspect_ratio: AspectRatio,
    ) -> Optional[dict[str, Any]]:
        """Choose optimal MP4 stream from Pixabay's {large, medium, small, tiny} variants."""
        candidates: list[tuple[str, dict[str, Any]]] = []
        for tier in ("large", "medium", "small", "tiny"):
            stream = videos_dict.get(tier)
            if isinstance(stream, dict) and stream.get("url"):
                candidates.append((tier, stream))

        if not candidates:
            return None

        target_height = 1920 if aspect_ratio == "9:16" else 1080

        def _score(item: tuple[str, dict[str, Any]]) -> tuple[int, int]:
            _tier, s = item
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

        target_height = 1920 if aspect_ratio == "9:16" else 1080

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
        on_wait: Optional[WaitCallback] = None,
    ) -> list[dict[str, Any]]:
        """Search Pixabay or Pexels stock videos; auto-simplifies to 2 concrete words on 0 hits."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query must not be empty.")

        api_key = self._require_api_key()
        wait_cb = on_wait or self.on_wait

        if self.provider == "pixabay":
            if self.pixabay_circuit_open:
                raise StockClientError(
                    "Per-job Pixabay circuit breaker is open due to prior Cloudflare/429 block.",
                    status_code=429,
                    api_name="Pixabay Video API",
                    endpoint=PIXABAY_VIDEOS_SEARCH_URL,
                    is_cloudflare_block=True,
                )
            hits = await self._search_pixabay(
                cleaned_query,
                api_key=api_key,
                aspect_ratio=aspect_ratio,
                per_page=per_page,
                min_duration=min_duration,
                max_duration=max_duration,
                on_wait=wait_cb,
            )
            if not hits and not self.pixabay_circuit_open:
                simplified = simplify_query_to_two_concrete_words(cleaned_query)
                if simplified:
                    logger.info(
                        "Pixabay returned 0 hits for '%s' -> retrying once with simplified query '%s'",
                        cleaned_query,
                        simplified,
                    )
                    hits = await self._search_pixabay(
                        simplified,
                        api_key=api_key,
                        aspect_ratio=aspect_ratio,
                        per_page=per_page,
                        min_duration=min_duration,
                        max_duration=max_duration,
                        on_wait=wait_cb,
                    )
            return hits

        hits = await self._search_pexels(
            cleaned_query,
            api_key=api_key,
            aspect_ratio=aspect_ratio,
            per_page=per_page,
            min_duration=min_duration,
            max_duration=max_duration,
            on_wait=wait_cb,
        )
        if not hits:
            simplified = simplify_query_to_two_concrete_words(cleaned_query)
            if simplified:
                hits = await self._search_pexels(
                    simplified,
                    api_key=api_key,
                    aspect_ratio=aspect_ratio,
                    per_page=per_page,
                    min_duration=min_duration,
                    max_duration=max_duration,
                    on_wait=wait_cb,
                )
        return hits

    async def _search_pixabay(
        self,
        query: str,
        *,
        api_key: str,
        aspect_ratio: AspectRatio,
        per_page: int,
        min_duration: int,
        max_duration: int,
        on_wait: Optional[WaitCallback] = None,
    ) -> list[dict[str, Any]]:
        pixabay_per_page = max(3, min(max(per_page * 2, 10), 50))
        params: dict[str, Union[str, int]] = {
            "key": api_key,
            "q": query[:100],
            "video_type": "film",
            "safesearch": "true",
            "per_page": pixabay_per_page,
        }

        async def _once() -> dict[str, Any]:
            await _respect_pixabay_pacing()
            try:
                async with httpx.AsyncClient(
                    timeout=20.0,
                    headers=_BROWSER_HEADERS,
                ) as client:
                    resp = await client.get(PIXABAY_VIDEOS_SEARCH_URL, params=params)
                    resp_headers = dict(resp.headers)
                    content_type = resp.headers.get("content-type", "").lower()
                    body_text = resp.text

                    is_cf_challenge = (
                        "Just a moment..." in body_text[:400]
                        or "cf-chl" in body_text[:1200]
                        or (
                            resp.status_code in (403, 429, 503)
                            and "text/html" in content_type
                        )
                    )
                    if resp.status_code >= 400 or is_cf_challenge:
                        if is_cf_challenge:
                            raise StockClientError(
                                f"Pixabay API HTTP {resp.status_code}: Blocked by Cloudflare anti-bot challenge.",
                                status_code=resp.status_code if resp.status_code >= 400 else 429,
                                raw_payload='{"error": "Cloudflare HTTP 429/HTML anti-bot challenge on pixabay.com"}',
                                headers=resp_headers,
                                api_name="Pixabay Video API",
                                endpoint=PIXABAY_VIDEOS_SEARCH_URL,
                                is_cloudflare_block=True,
                            )
                        raise StockClientError(
                            f"Pixabay API HTTP {resp.status_code}: {body_text[:200]}",
                            status_code=resp.status_code,
                            raw_payload=body_text[:1000],
                            headers=resp_headers,
                            api_name="Pixabay Video API",
                            endpoint=PIXABAY_VIDEOS_SEARCH_URL,
                        )
                    return resp.json()
            except StockClientError:
                raise
            except Exception as exc:
                raise StockClientError(
                    f"Pixabay search request failed: {exc}",
                    api_name="Pixabay Video API",
                    endpoint=PIXABAY_VIDEOS_SEARCH_URL,
                ) from exc
            finally:
                _mark_pixabay_completed()

        def _should_retry(
            exc: BaseException,
            status_code: Optional[int],
            combined_text: str,
        ) -> bool:
            # If Cloudflare HTML anti-bot challenge is active, trip circuit breaker right after 1 retry on 429
            if isinstance(exc, StockClientError) and exc.is_cloudflare_block and status_code == 403:
                return False
            if status_code in (429, 500, 502, 503, 504):
                return True
            return "timeout" in combined_text.lower() or "timed out" in combined_text.lower()

        def _on_retry(_attempt: int, status_code: Optional[int], _reason: str) -> None:
            if status_code == 429:
                self.rate_limit_retries += 1

        try:
            payload = await async_retry(
                _once,
                max_retries=1,
                base_delay=10.0,
                max_wait=15.0,
                backoff_delays=(10.0,),
                jitter=False,
                should_retry=_should_retry,
                on_wait=on_wait,
                on_retry_count=_on_retry,
                operation_name="Pixabay Video API",
            )
        except StockClientError as exc:
            if exc.status_code == 429 or exc.is_cloudflare_block:
                self.pixabay_circuit_open = True
                logger.warning(
                    "Pixabay per-job circuit breaker tripped (HTTP %s, cloudflare=%s) — "
                    "AI image providers remain 100%% active.",
                    exc.status_code,
                    exc.is_cloudflare_block,
                )
            raise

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
        on_wait: Optional[WaitCallback] = None,
    ) -> list[dict[str, Any]]:
        orientation = _PEXELS_ORIENTATION_MAP.get(aspect_ratio, "portrait")
        params: dict[str, Union[str, int]] = {
            "query": query,
            "orientation": orientation,
            "size": "medium",
            "per_page": max(1, min(per_page, 30)),
        }
        req_headers = {**_BROWSER_HEADERS, "Authorization": api_key}

        async def _once() -> dict[str, Any]:
            try:
                async with httpx.AsyncClient(timeout=20.0) as client:
                    resp = await client.get(
                        PEXELS_VIDEOS_SEARCH_URL,
                        headers=req_headers,
                        params=params,
                    )
                    if resp.status_code >= 400:
                        raise StockClientError(
                            f"Pexels API HTTP {resp.status_code}: {resp.text[:200]}",
                            status_code=resp.status_code,
                            raw_payload=resp.text[:1000],
                            headers=dict(resp.headers),
                            api_name="Pexels Video API",
                            endpoint=PEXELS_VIDEOS_SEARCH_URL,
                        )
                    return resp.json()
            except StockClientError:
                raise
            except Exception as exc:
                raise StockClientError(f"Pexels search request failed: {exc}") from exc

        payload = await async_retry(
            _once,
            max_retries=1,
            base_delay=10.0,
            max_wait=15.0,
            backoff_delays=(10.0,),
            jitter=False,
            on_wait=on_wait,
            operation_name="Pexels Video API",
        )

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
            target_path = (
                scratch_dir / f"stock_{self.provider}_{uuid.uuid4().hex[:10]}.mp4"
            )

        try:
            async with httpx.AsyncClient(
                timeout=60.0,
                follow_redirects=True,
                headers={"User-Agent": _BROWSER_HEADERS["User-Agent"]},
            ) as client:
                async with client.stream("GET", download_url) as resp:
                    if resp.status_code >= 400:
                        raise StockClientError(
                            f"Clip download HTTP {resp.status_code}",
                            status_code=resp.status_code,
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

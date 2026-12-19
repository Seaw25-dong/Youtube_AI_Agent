"""Unified async Anti-429 / Anti-402 retry engine for LLM, Image, and Stock clients.

Features:
  - Handles HTTP 429 (Too Many Requests / RESOURCE_EXHAUSTED), 402 (Pollinations FREE_LIMIT),
    500, 502, 503, 504, and transient network timeouts / connection drops.
  - Parses exact server wait hints when available:
      * HTTP `Retry-After` header (numeric seconds or RFC-2822 HTTP-date)
      * Gemini JSON `retryDelay` (e.g. `"18s"`, `"24.5s"`, `"500ms"`, or `"Please retry in 18.2s"`)
  - Computes exponential backoff with random jitter when no server hint is present:
      `min(max_wait, base_delay * (2 ** attempt) + random.uniform(0.5, 2.0))`
    or follows an explicit `backoff_delays` schedule.
  - Supports an optional async `on_wait(wait_sec, reason, attempt, max_attempts)` callback
    so Discord Thread progress messages update live instead of appearing frozen.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import logging
import random
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import AbstractSet, Any, Optional, TypeVar

import aiohttp
import httpx

logger = logging.getLogger(__name__)

T = TypeVar("T")

WaitCallback = Callable[[float, str, int, int], Awaitable[None]]
ShouldRetryPredicate = Callable[[BaseException, Optional[int], str], bool]

RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({402, 429, 500, 502, 503, 504})

_HTTP_CODE_TEXT_RE = re.compile(
    r"\b(?:HTTP\s*|status[_ ]code[=:\s]*|code['\":\s]+)(402|429|500|502|503|504|4\d\d|5\d\d)\b",
    re.IGNORECASE,
)
_RETRY_DELAY_FIELD_RE = re.compile(
    r"""["']?retryDelay["']?\s*[:=]\s*["']([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?["']""",
    re.IGNORECASE,
)
_RETRY_IN_TEXT_RE = re.compile(
    r"""retry\s+(?:after|in)\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|milliseconds?|s|sec|secs|seconds?)\b""",
    re.IGNORECASE,
)


def format_retry_wait_message(
    wait_sec: float,
    reason: str,
    attempt: int,
    max_attempts: int,
) -> str:
    """Format a live Vietnamese wait notice suitable for Discord Thread progress updates."""
    clean_reason = reason.strip() or "429/402"
    return (
        f"⏳ Gặp giới hạn {clean_reason} — đang chờ {wait_sec:.1f}s "
        f"rồi tự thử lại (lần {attempt}/{max_attempts})..."
    )


def parse_retry_after_header(headers: Optional[Mapping[str, Any]]) -> Optional[float]:
    """Extract wait duration in seconds from HTTP `Retry-After` (or `x-ratelimit-reset-after`)."""
    if not headers:
        return None

    raw_val: Optional[str] = None
    for key in ("Retry-After", "retry-after", "x-ratelimit-reset-after", "Retry-After-Ms"):
        for h_key, h_val in headers.items():
            if str(h_key).lower() == key.lower() and h_val is not None:
                val_str = str(h_val).strip()
                if val_str:
                    if str(h_key).lower() == "retry-after-ms":
                        try:
                            return max(0.0, float(val_str) / 1000.0)
                        except ValueError:
                            continue
                    raw_val = val_str
                    break
        if raw_val is not None:
            break

    if not raw_val:
        return None

    # 1. Numeric seconds ("18" or "16.5")
    try:
        secs = float(raw_val)
        if secs >= 0:
            return secs
    except ValueError:
        pass

    # 2. HTTP-date format (e.g. "Fri, 18 Dec 2026 11:05:30 GMT")
    try:
        dt = email.utils.parsedate_to_datetime(raw_val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def _walk_for_retry_delay(node: Any) -> Optional[float]:
    """Recursively search decoded JSON objects/lists for Gemini `retryDelay`."""
    if isinstance(node, dict):
        if "retryDelay" in node:
            val = node["retryDelay"]
            if isinstance(val, (int, float)):
                return max(0.0, float(val))
            if isinstance(val, str):
                m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?\s*$", val, re.IGNORECASE)
                if m:
                    num = float(m.group(1))
                    unit = (m.group(2) or "s").lower()
                    return num / 1000.0 if unit == "ms" else num
            if isinstance(val, dict) and ("seconds" in val or "nanos" in val):
                secs = float(val.get("seconds") or 0.0)
                nanos = float(val.get("nanos") or 0.0)
                return max(0.0, secs + nanos / 1_000_000_000.0)
        for child in node.values():
            found = _walk_for_retry_delay(child)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _walk_for_retry_delay(item)
            if found is not None:
                return found
    return None


def parse_gemini_retry_delay(payload_or_text: Any) -> Optional[float]:
    """Parse Gemini JSON `retryDelay` (e.g. `'18s'`, `'24.5s'`) from structured dict or raw text."""
    if payload_or_text is None:
        return None

    if isinstance(payload_or_text, (dict, list)):
        direct = _walk_for_retry_delay(payload_or_text)
        if direct is not None:
            return direct
        text = json.dumps(payload_or_text, ensure_ascii=False)
    else:
        text = str(payload_or_text)

    if not text.strip():
        return None

    # Try decoding JSON if the text looks like JSON
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            decoded = json.loads(stripped)
            found = _walk_for_retry_delay(decoded)
            if found is not None:
                return found
        except Exception:
            pass

    m = _RETRY_DELAY_FIELD_RE.search(text)
    if m:
        num = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        return num / 1000.0 if unit == "ms" else num

    m2 = _RETRY_IN_TEXT_RE.search(text)
    if m2:
        num = float(m2.group(1))
        unit = (m2.group(2) or "s").lower()
        return num / 1000.0 if unit.startswith("ms") or unit.startswith("milli") else num

    return None


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    cur: Optional[BaseException] = exc
    while cur is not None and cur not in chain:
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__
    return chain


def extract_exception_http_context(
    exc: BaseException,
) -> tuple[Optional[int], Optional[Mapping[str, Any]], str]:
    """Return `(status_code, headers, combined_payload_text)` from an exception chain."""
    status_code: Optional[int] = None
    headers: Optional[Mapping[str, Any]] = None
    text_parts: list[str] = []

    for item in _iter_exception_chain(exc):
        msg = str(item).strip()
        if msg:
            text_parts.append(msg)

        for code_attr in ("status_code", "status", "code"):
            raw_code = getattr(item, code_attr, None)
            if raw_code is not None and status_code is None:
                try:
                    candidate = int(raw_code)
                    if 100 <= candidate <= 599:
                        status_code = candidate
                except (TypeError, ValueError):
                    pass

        item_headers = getattr(item, "headers", None)
        if isinstance(item_headers, Mapping) and headers is None:
            headers = item_headers

        for body_attr in ("raw_payload", "details", "body"):
            val = getattr(item, body_attr, None)
            if val is not None:
                if isinstance(val, (dict, list)):
                    try:
                        text_parts.append(json.dumps(val, ensure_ascii=False))
                    except Exception:
                        text_parts.append(str(val))
                else:
                    text_parts.append(str(val))

        response = getattr(item, "response", None)
        if response is not None:
            resp_code = getattr(response, "status_code", None) or getattr(
                response, "status", None
            )
            if resp_code is not None and status_code is None:
                try:
                    candidate = int(resp_code)
                    if 100 <= candidate <= 599:
                        status_code = candidate
                except (TypeError, ValueError):
                    pass
            resp_headers = getattr(response, "headers", None)
            if isinstance(resp_headers, Mapping) and headers is None:
                headers = resp_headers
            try:
                resp_text = getattr(response, "text", None)
                if isinstance(resp_text, str) and resp_text:
                    text_parts.append(resp_text[:1500])
            except Exception:
                pass

    combined_text = " | ".join(text_parts)

    if status_code is None:
        m = _HTTP_CODE_TEXT_RE.search(combined_text)
        if m:
            status_code = int(m.group(1))
        else:
            upper = combined_text.upper()
            if "RESOURCE_EXHAUSTED" in upper or "TOO MANY REQUESTS" in upper:
                status_code = 429
            elif "FREE_LIMIT" in upper or "PAYMENT REQUIRED" in upper:
                status_code = 402
            elif "SERVICE UNAVAILABLE" in upper:
                status_code = 503
            elif "GATEWAY TIMEOUT" in upper:
                status_code = 504

    return status_code, headers, combined_text


def extract_server_wait_hint(
    exc: BaseException,
    *,
    headers: Optional[Mapping[str, Any]] = None,
    raw_text: Optional[str] = None,
) -> Optional[float]:
    """Extract server-recommended wait duration (seconds) from `Retry-After` or `retryDelay`."""
    _, exc_headers, exc_text = extract_exception_http_context(exc)
    resolved_headers = headers if headers is not None else exc_headers

    header_wait = parse_retry_after_header(resolved_headers)
    if header_wait is not None and header_wait > 0:
        return header_wait

    for item in _iter_exception_chain(exc):
        for attr in ("details", "body", "raw_payload"):
            val = getattr(item, attr, None)
            if val is not None:
                hint = parse_gemini_retry_delay(val)
                if hint is not None and hint > 0:
                    return hint

    combined = f"{raw_text or ''} {exc_text}".strip()
    hint = parse_gemini_retry_delay(combined)
    if hint is not None and hint > 0:
        return hint

    return None


def is_timeout_or_network_error(exc: BaseException) -> bool:
    """Detect transient network timeouts, DNS hiccups, and reset connections."""
    transient_types = (
        asyncio.TimeoutError,
        TimeoutError,
        ConnectionError,
        aiohttp.ServerTimeoutError,
        aiohttp.ClientConnectionError,
        aiohttp.ClientPayloadError,
        httpx.TimeoutException,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
    )
    for item in _iter_exception_chain(exc):
        if isinstance(item, transient_types):
            return True
        low = str(item).lower()
        if any(
            tok in low
            for tok in (
                "timed out",
                "timeout",
                "connection reset",
                "server disconnected",
                "temporary failure in name resolution",
                "cannot connect to host",
                "network error",
            )
        ):
            return True
    return False


def compute_backoff_seconds(
    attempt: int,
    *,
    base_delay: float = 4.0,
    max_wait: float = 45.0,
    backoff_delays: Optional[Sequence[float]] = None,
    jitter: bool = True,
) -> float:
    """Compute backoff seconds for 0-indexed retry `attempt`.

    When `backoff_delays` is omitted, uses the exact Task 2 formula:
        `min(max_wait, base_delay * (2 ** attempt) + random.uniform(0.5, 2.0))`
    """
    if backoff_delays:
        idx = min(max(0, attempt), len(backoff_delays) - 1)
        raw = float(backoff_delays[idx])
        jitter_val = random.uniform(0.25, 1.25) if jitter else 0.0
        return min(max_wait, raw + jitter_val)

    jitter_val = random.uniform(0.5, 2.0) if jitter else 0.0
    return min(max_wait, float(base_delay) * (2**attempt) + jitter_val)


async def async_retry(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 4.0,
    max_wait: float = 45.0,
    max_server_hint_wait: float = 90.0,
    backoff_delays: Optional[Sequence[float]] = None,
    retryable_codes: AbstractSet[int] = RETRYABLE_HTTP_CODES,
    should_retry: Optional[ShouldRetryPredicate] = None,
    on_wait: Optional[WaitCallback] = None,
    on_retry_count: Optional[Callable[[int, Optional[int], str], None]] = None,
    jitter: bool = True,
    operation_name: str = "API",
) -> T:
    """Execute `operation()` with automatic anti-429/402/5xx/timeout retry & live wait callback."""
    attempt = 0
    while True:
        try:
            return await operation()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            status_code, headers, combined_text = extract_exception_http_context(exc)
            is_net_err = is_timeout_or_network_error(exc)

            retryable = False
            reason = f"{operation_name}"
            if status_code is not None and status_code in retryable_codes:
                retryable = True
                if status_code == 402:
                    reason = f"{operation_name} HTTP 402 FREE_LIMIT"
                elif status_code == 429:
                    reason = f"{operation_name} HTTP 429 Rate-Limit"
                else:
                    reason = f"{operation_name} HTTP {status_code}"
            elif is_net_err:
                retryable = True
                reason = f"{operation_name} Network/Timeout"

            if should_retry is not None:
                retryable = should_retry(exc, status_code, combined_text)

            if not retryable or attempt >= max_retries:
                raise

            server_hint = extract_server_wait_hint(
                exc, headers=headers, raw_text=combined_text
            )
            if server_hint is not None and server_hint > 0:
                # Add a 0.5s buffer so the rate-limit window has definitively rolled over
                wait_sec = min(max_server_hint_wait, max(0.5, server_hint + 0.5))
            else:
                wait_sec = compute_backoff_seconds(
                    attempt,
                    base_delay=base_delay,
                    max_wait=max_wait,
                    backoff_delays=backoff_delays,
                    jitter=jitter,
                )

            attempt += 1
            if on_retry_count is not None:
                try:
                    on_retry_count(attempt, status_code, reason)
                except Exception:
                    pass

            logger.warning(
                "[%s] Transient %s — waiting %.1fs before retry %d/%d",
                operation_name,
                reason,
                wait_sec,
                attempt,
                max_retries,
            )

            if on_wait is not None:
                try:
                    await on_wait(wait_sec, reason, attempt, max_retries)
                except Exception as cb_exc:
                    logger.debug("on_wait callback notice: %s", cb_exc)

            await asyncio.sleep(wait_sec)

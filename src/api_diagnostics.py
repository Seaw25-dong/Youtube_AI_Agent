"""Unified API error diagnostics, traceback capture, and real-time health checks.

Provides:
  - APIDiagnosticError: Structured exception carrying stage, file, line, function,
    HTTP status code, raw JSON/text payload, and full traceback.
  - capture_api_exception(): Extracts exact project source frame & HTTP metadata.
  - format_api_error_embed() / format_error_embed(): Red-bordered Discord diagnostic card.
  - DiagnosticActionView: Interactive [🔄 Thử lại], [🔍 Chạy Chẩn Đoán /check-apis],
    and [📋 Xem Log Traceback] buttons.
  - run_full_api_diagnostics() & format_diagnostics_report_embed(): Powers /check-apis.
"""

from __future__ import annotations

import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import aiohttp
import discord

from src.config import Settings, get_settings
from src.db import Database, get_db
from src.studio_utils import (
    STUDIO_COLOR_EMERALD,
    STUDIO_COLOR_GOLD,
    STUDIO_COLOR_RED,
    STUDIO_FOOTER_TEXT,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_SECRET_QUERY_RE = re.compile(r"([?&](?:key|api_key|token)=)([^&\s]+)", re.IGNORECASE)
_HTTP_CODE_RE = re.compile(r"\b(?:HTTP\s*|status[_ ]code[=:\s]*|code['\":\s]+)(4\d\d|5\d\d)\b", re.IGNORECASE)


def redact_secrets(text: Optional[str], settings: Optional[Settings] = None) -> str:
    """Mask API keys and bot tokens before displaying raw payloads in Discord."""
    if not text:
        return ""
    cfg = settings or get_settings()
    cleaned = _SECRET_QUERY_RE.sub(r"\1***REDACTED***", text)
    for secret in (
        cfg.discord_bot_token,
        cfg.gemini_api_key,
        cfg.openai_api_key,
        cfg.cloudflare_api_token,
        cfg.cloudflare_account_id,
        cfg.fal_key,
        cfg.pixabay_api_key,
        cfg.pexels_api_key,
        cfg.elevenlabs_api_key,
        cfg.fernet_master_key,
    ):
        val = (secret or "").strip()
        if len(val) >= 8 and val in cleaned:
            cleaned = cleaned.replace(val, "***REDACTED***")
    return cleaned


class APIDiagnosticError(RuntimeError):
    """Structured exception capturing full HTTP & source-code location diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        api_name: str = "System / API",
        endpoint: Optional[str] = None,
        file_path: str = "unknown.py",
        func_name: str = "unknown",
        line_no: int = 0,
        status_code: Optional[int] = None,
        raw_payload: Optional[str] = None,
        traceback_text: Optional[str] = None,
        original_error: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.api_name = api_name
        self.endpoint = redact_secrets(endpoint) if endpoint else None
        self.file_path = file_path
        self.func_name = func_name
        self.line_no = line_no
        self.status_code = status_code
        self.raw_payload = redact_secrets(raw_payload) if raw_payload else None
        self.traceback_text = redact_secrets(traceback_text) if traceback_text else ""
        self.original_error = original_error


def _extract_source_frame(exc: BaseException) -> tuple[str, str, int]:
    """Walk traceback to locate the deepest frame inside this project's codebase."""
    tb = exc.__traceback__
    frames = traceback.extract_tb(tb) if tb is not None else []
    project_prefix = str(PROJECT_ROOT)

    chosen = None
    for frame in reversed(frames):
        abs_fn = str(Path(frame.filename).resolve())
        if abs_fn.startswith(project_prefix) and not abs_fn.endswith("api_diagnostics.py"):
            chosen = frame
            break

    if chosen is None and frames:
        chosen = frames[-1]

    if chosen is not None:
        return chosen.filename, chosen.name, int(chosen.lineno or 0)

    # Fallback to caller frame via sys._getframe
    try:
        caller = sys._getframe(2)
        return caller.f_code.co_filename, caller.f_code.co_name, caller.f_lineno
    except Exception:
        return "unknown.py", "unknown", 0


def _extract_http_details(
    exc: BaseException,
) -> tuple[Optional[int], Optional[str], Optional[str], Optional[str]]:
    """Extract (status_code, raw_payload, api_name, endpoint) from exception chain."""
    chain: list[BaseException] = []
    cur: Optional[BaseException] = exc
    while cur is not None and cur not in chain:
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__

    status_code: Optional[int] = None
    raw_payload: Optional[str] = None
    api_name: Optional[str] = None
    endpoint: Optional[str] = None

    for item in chain:
        if isinstance(item, APIDiagnosticError):
            status_code = status_code or item.status_code
            raw_payload = raw_payload or item.raw_payload
            api_name = api_name or item.api_name
            endpoint = endpoint or item.endpoint
            continue

        # Custom enriched attributes on integration errors
        if getattr(item, "status_code", None) and status_code is None:
            try:
                status_code = int(getattr(item, "status_code"))
            except (ValueError, TypeError):
                pass
        if getattr(item, "code", None) and status_code is None:
            try:
                candidate_code = int(getattr(item, "code"))
                if 100 <= candidate_code <= 599:
                    status_code = candidate_code
            except (ValueError, TypeError):
                pass

        if getattr(item, "raw_payload", None) and not raw_payload:
            raw_payload = str(getattr(item, "raw_payload"))
        if getattr(item, "api_name", None) and not api_name:
            api_name = str(getattr(item, "api_name"))
        if getattr(item, "endpoint", None) and not endpoint:
            endpoint = str(getattr(item, "endpoint"))

        # googleapiclient.errors.HttpError
        resp = getattr(item, "resp", None)
        if resp is not None and hasattr(resp, "status") and status_code is None:
            try:
                status_code = int(resp.status)
            except (ValueError, TypeError):
                pass
        content = getattr(item, "content", None)
        if isinstance(content, (bytes, bytearray)) and not raw_payload:
            raw_payload = content.decode("utf-8", errors="replace")
        if getattr(item, "uri", None) and not endpoint:
            endpoint = str(getattr(item, "uri"))

        # google.genai.errors.APIError / openai.APIStatusError
        details = getattr(item, "details", None) or getattr(item, "body", None)
        if details and not raw_payload:
            raw_payload = str(details)

        # httpx.HTTPStatusError
        response = getattr(item, "response", None)
        if response is not None:
            if hasattr(response, "status_code") and status_code is None:
                try:
                    status_code = int(response.status_code)
                except (ValueError, TypeError):
                    pass
            if hasattr(response, "text") and not raw_payload:
                raw_payload = str(response.text)
            if hasattr(response, "url") and not endpoint:
                endpoint = str(response.url)

    if status_code is None:
        match = _HTTP_CODE_RE.search(f"{exc} {raw_payload or ''}")
        if match:
            status_code = int(match.group(1))

    return status_code, raw_payload, api_name, endpoint


def capture_api_exception(
    exc: BaseException,
    *,
    stage: str,
    default_api_name: str = "System / API",
    default_endpoint: Optional[str] = None,
) -> APIDiagnosticError:
    """Wrap any caught exception into a rich APIDiagnosticError with source location."""
    if isinstance(exc, APIDiagnosticError):
        return exc

    file_path, func_name, line_no = _extract_source_frame(exc)
    status_code, raw_payload, api_name, endpoint = _extract_http_details(exc)
    tb_full = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

    return APIDiagnosticError(
        str(exc),
        stage=stage,
        api_name=api_name or default_api_name,
        endpoint=endpoint or default_endpoint,
        file_path=file_path,
        func_name=func_name,
        line_no=line_no,
        status_code=status_code,
        raw_payload=raw_payload,
        traceback_text=tb_full,
        original_error=exc,
    )


def diagnose_cause_and_solution(
    error_text: str,
    status_code: Optional[int] = None,
    raw_payload: Optional[str] = None,
    *,
    stage: Optional[str] = None,
    api_name: Optional[str] = None,
    error_type: Optional[str] = None,
) -> tuple[str, str]:
    """Infer root cause and actionable fix in Vietnamese from service, status code & payload."""
    combined = (
        f"{stage or ''} {api_name or ''} {error_type or ''} {error_text} {raw_payload or ''}"
    ).lower()

    # 1. Edge-TTS / Neural Voice Synthesis errors (must precede generic 403/429/timeout checks!)
    if any(
        tok in combined
        for tok in (
            "ttsclienterror",
            "edge-tts",
            "edge_tts",
            "edge tts",
            "tts service",
            "close code 1006",
            "noaudioreceived",
            "wsserverhandshakeerror",
            "websocketerror",
            "speech.platform.bing.com",
            "stage 2: edge-tts",
        )
    ):
        return (
            "Kết nối WebSocket tới máy chủ giọng đọc Microsoft Edge-TTS bị ngắt hoặc bóp băng thông trên mạng 4G (`close code 1006` / `NoAudioReceived`).",
            "1. Bấm **[ 🔄 Thử lại ]** (hệ thống đã tự chia nhỏ đoạn dài >420 ký tự, giãn nhịp `1.0s` và đổi giọng dự phòng cùng ngôn ngữ).\n"
            "2. Nếu IP 4G hiện tại bị Microsoft giới hạn tạm thời, hãy bật **Chế độ Máy bay (Airplane Mode) trong 15 giây** rồi tắt để làm mới IP 4G.\n"
            "3. Kiểm tra `EDGE_TTS_VOICE` trong `.env` khớp ngôn ngữ kịch bản (`en-US-ChristopherNeural` cho tiếng Anh, `vi-VN-NamMinhNeural` cho tiếng Việt).",
        )

    if status_code == 401 or "401" in combined or "unauthorized" in combined or "api_key_invalid" in combined or "invalid_grant" in combined:
        return (
            "Xác thực thất bại (`401 Unauthorized` / Token hoặc API Key không hợp lệ).",
            "Kiểm tra lại khóa API tương ứng trong file `.env` (`GEMINI_API_KEY`, `PIXABAY_API_KEY`, ...) "
            "hoặc gõ `/channel-add` để cấp lại quyền Google OAuth nếu token đã bị thu hồi.",
        )
    if status_code == 403 or "403" in combined or "forbidden" in combined or "quota" in combined or "permission_denied" in combined:
        return (
            "Từ chối truy cập hoặc vượt hạn mức Quota (`403 Forbidden / Quota Exceeded`).",
            "Kiểm tra hạn mức bằng `/quota-status` hoặc vào Google Cloud Console xác nhận đã bật "
            "**YouTube Data API v3** & **Google Drive API** và còn hạn mức trong ngày.",
        )
    if status_code == 404 or "404" in combined or "not_found" in combined:
        return (
            "Không tìm thấy tài nguyên, model AI hoặc tệp đích (`404 Not Found`).",
            "Kiểm tra lại `GEMINI_MODEL` trong `.env` (khuyên dùng `gemini-3.5-flash-lite`) hoặc kiểm tra đường dẫn file/thư mục.",
        )
    if status_code == 402 or "402" in combined or "free_limit" in combined:
        return (
            "Chạm ngưỡng giới hạn miễn phí tạm thời (`402 FREE_LIMIT` trên Pollinations).",
            "Hệ thống đã tự động giãn nhịp `POLLINATIONS_DELAY_SEC=16.5s`. Bạn có thể cấu hình thêm "
            "`CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN` (miễn phí Workers AI FLUX) để tăng tốc gấp 10 lần.",
        )
    if status_code == 429 or "429" in combined or "rate limit" in combined or "too many requests" in combined or "cloudflare" in combined:
        return (
            "Bị giới hạn tần suất gửi yêu cầu (`429 Too Many Requests` / Cloudflare Anti-Bot).",
            "Chờ 1–2 phút rồi bấm **[ 🔄 Thử lại ]**, đổi mạng Wi-Fi/4G trên điện thoại, "
            "hoặc chuyển `STOCK_PROVIDER=pexels` trong `.env` nếu Pixabay chặn IP tạm thời.",
        )
    if any(k in combined for k in ("timeout", "timed out", "dns", "connecterror", "network", "clientconnectorerror")):
        return (
            "Mất kết nối mạng hoặc hết thời gian chờ phản hồi (`Network Timeout / DNS`).",
            "Kiểm tra sóng 4G/Wi-Fi trên thiết bị Android Termux, tắt chế độ tiết kiệm dữ liệu rồi bấm **[ 🔄 Thử lại ]**.",
        )
    if status_code and status_code >= 500:
        return (
            f"Máy chủ dịch vụ bên thứ ba đang gặp sự cố tạm thời (`HTTP {status_code}`).",
            "Đây là lỗi phía máy chủ đối tác. Hãy đợi khoảng 30–60 giây và bấm **[ 🔄 Thử lại ]**.",
        )
    if "ffmpeg" in combined or "ffprobe" in combined:
        return (
            "Lỗi xử lý đa phương tiện trong tiến trình `FFmpeg / FFprobe`.",
            "Kiểm tra dung lượng trống tại `/sdcard/YT_Agent/tmp` và đảm bảo `ffmpeg` hoạt động qua `/check-apis`.",
        )
    return (
        f"Phát sinh ngoại lệ trong lúc thực thi: `{error_text[:180]}`",
        "Bấm **[ 🔍 Chạy Chẩn Đoán /check-apis ]** để kiểm tra tình trạng từng API hoặc bấm **[ 📋 Xem Log Traceback ]** để xem chi tiết.",
    )


def format_api_error_embed(
    stage: str,
    error: BaseException,
    file_path: Optional[str] = None,
    func_name: Optional[str] = None,
    line_no: Optional[int] = None,
    status_code: Optional[int] = None,
    raw_payload: Optional[str] = None,
    api_name: Optional[str] = None,
    endpoint: Optional[str] = None,
) -> discord.Embed:
    """Build a red-bordered Discord Diagnostic Embed Card with full transparency."""
    diag = (
        error
        if isinstance(error, APIDiagnosticError)
        else capture_api_exception(
            error,
            stage=stage,
            default_api_name=api_name or "API Service",
            default_endpoint=endpoint,
        )
    )

    resolved_file = file_path or diag.file_path
    resolved_func = func_name or diag.func_name
    resolved_line = line_no if line_no is not None else diag.line_no
    resolved_code = status_code if status_code is not None else diag.status_code
    resolved_payload = redact_secrets(raw_payload) if raw_payload else diag.raw_payload
    resolved_api = api_name or diag.api_name
    resolved_endpoint = redact_secrets(endpoint) if endpoint else diag.endpoint

    embed = discord.Embed(
        title=f"❌ LỖI API TẠI [{stage.upper()}]",
        description=(
            f"🔴 **ERROR {resolved_code or 'EXCEPTION'}**: "
            f"Hệ thống phát hiện lỗi khi gọi **{resolved_api}**."
        ),
        color=discord.Color(STUDIO_COLOR_RED),
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(
        name="📍 Vị trí trong Code",
        value=f"`{os.path.basename(resolved_file)}:{resolved_line}` trong `{resolved_func}()`",
        inline=True,
    )
    embed.add_field(
        name="📡 HTTP Status Code",
        value=f"`{resolved_code if resolved_code is not None else 'N/A (Local/Network)'}`",
        inline=True,
    )
    if resolved_endpoint:
        embed.add_field(
            name="🌐 API & Endpoint",
            value=f"`{resolved_api}` ➔ `{resolved_endpoint[:140]}`",
            inline=False,
        )

    if resolved_payload:
        trimmed = (
            resolved_payload[:650] + "..."
            if len(resolved_payload) > 650
            else resolved_payload
        )
        embed.add_field(
            name="📦 Code / Raw Response Payload",
            value=f"```json\n{trimmed}\n```",
            inline=False,
        )
    else:
        tb_tail = (diag.traceback_text or str(error))[-500:]
        embed.add_field(
            name="📦 Chi tiết ngoại lệ",
            value=f"```py\n{tb_tail}\n```",
            inline=False,
        )

    orig_type = type(diag.original_error or error).__name__
    cause, solution = diagnose_cause_and_solution(
        str(error),
        status_code=resolved_code,
        raw_payload=resolved_payload,
        stage=stage,
        api_name=resolved_api,
        error_type=orig_type,
    )
    embed.add_field(name="🔍 Nguyên nhân & Chẩn đoán", value=cause, inline=False)
    embed.add_field(name="🛠️ Hướng khắc phục ngay", value=solution, inline=False)
    embed.set_footer(
        text=f"{STUDIO_FOOTER_TEXT} • Bấm [🔄 Thử lại], [🔍 /check-apis] hoặc [📋 Log Traceback]"
    )
    return embed


def format_error_embed(
    stage_name: str,
    error_obj: BaseException,
    file_path: Optional[str] = None,
    line_no: Optional[int] = None,
    raw_payload: Optional[str] = None,
) -> discord.Embed:
    """Compatibility alias matching Task 1 signature."""
    return format_api_error_embed(
        stage=stage_name,
        error=error_obj,
        file_path=file_path,
        line_no=line_no,
        raw_payload=raw_payload,
    )


async def run_full_api_diagnostics(
    *,
    settings: Optional[Settings] = None,
    db: Optional[Database] = None,
) -> dict[str, dict[str, Any]]:
    """Ping every subsystem in real time and return status, HTTP code, and latency."""
    cfg = settings or get_settings()
    database = db or get_db()
    results: dict[str, dict[str, Any]] = {}

    # 1. SQLite DB & LangGraph Checkpoints
    t0 = time.perf_counter()
    try:
        await database.init_db()
        async with database.connect() as conn:
            await conn.execute("SELECT 1")
        ms = int((time.perf_counter() - t0) * 1000)
        results["SQLite DB"] = {
            "status": "PASS",
            "code": 200,
            "latency": f"{ms}ms",
            "detail": "agent.db (5 tables) + checkpoints.db OK",
        }
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        results["SQLite DB"] = {
            "status": "FAIL",
            "code": 500,
            "latency": f"{ms}ms",
            "error": redact_secrets(str(exc), cfg),
        }

    # 2. Gemini LLM REST Ping (captures exact HTTP status & JSON payload)
    t0 = time.perf_counter()
    try:
        if not cfg.gemini_api_key.strip():
            results["Gemini LLM"] = {
                "status": "FAIL",
                "code": 401,
                "latency": "0ms",
                "error": "GEMINI_API_KEY chưa được cấu hình trong .env",
            }
        else:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{cfg.gemini_model}:generateContent?key={cfg.gemini_api_key.strip()}"
            )
            payload = {
                "contents": [{"parts": [{"text": "Reply OK"}]}],
                "generationConfig": {"maxOutputTokens": 64, "temperature": 0.0},
            }
            timeout = aiohttp.ClientTimeout(total=12)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload) as resp:
                    body_txt = await resp.text()
                    ms = int((time.perf_counter() - t0) * 1000)
                    if resp.status == 200:
                        results["Gemini LLM"] = {
                            "status": "PASS",
                            "code": 200,
                            "latency": f"{ms}ms",
                            "detail": f"Model {cfg.gemini_model} OK",
                        }
                    else:
                        results["Gemini LLM"] = {
                            "status": "FAIL",
                            "code": resp.status,
                            "latency": f"{ms}ms",
                            "error": redact_secrets(body_txt[:180], cfg),
                        }
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        results["Gemini LLM"] = {
            "status": "FAIL",
            "code": 0,
            "latency": f"{ms}ms",
            "error": redact_secrets(str(exc), cfg),
        }

    # 2b. Multi-Provider AI Image Pipeline Health Check
    try:
        from src.integrations.image_client import ImageClient

        img_client = ImageClient(settings=cfg)
        img_hc = await img_client.health_check()
        results["AI Image Pipeline"] = {
            "status": "PASS" if img_hc["ok"] else "FAIL",
            "code": img_hc.get("code", 200 if img_hc["ok"] else 0),
            "latency": f"{img_hc.get('latency_ms', 0)}ms",
            "detail": img_hc["detail"] if img_hc["ok"] else "",
            "error": "" if img_hc["ok"] else img_hc["detail"],
        }
    except Exception as exc:
        results["AI Image Pipeline"] = {
            "status": "FAIL",
            "code": 0,
            "latency": "0ms",
            "error": redact_secrets(str(exc), cfg),
        }

    # 3. Pixabay / Stock Video API Ping (note: Pixabay requires per_page >= 3)
    t0 = time.perf_counter()
    try:
        if cfg.stock_provider == "pixabay":
            if not cfg.pixabay_api_key.strip():
                results["Pixabay API"] = {
                    "status": "FAIL",
                    "code": 401,
                    "latency": "0ms",
                    "error": "PIXABAY_API_KEY chưa cấu hình trong .env",
                }
            else:
                url = (
                    f"https://pixabay.com/api/videos/?key={cfg.pixabay_api_key.strip()}"
                    f"&q=nature&per_page=3"
                )
                timeout = aiohttp.ClientTimeout(total=10)
                req_headers = {
                    "User-Agent": (
                        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36"
                    )
                }
                async with aiohttp.ClientSession(timeout=timeout, headers=req_headers) as session:
                    async with session.get(url) as resp:
                        body_txt = await resp.text()
                        ms = int((time.perf_counter() - t0) * 1000)
                        if resp.status == 200:
                            results["Pixabay API"] = {
                                "status": "PASS",
                                "code": 200,
                                "latency": f"{ms}ms",
                                "detail": "Pixabay Videos endpoint OK",
                            }
                        else:
                            err_note = (
                                "Cloudflare HTTP 429 rate-limit (pipeline sẽ tự dùng Ken Burns fallback)"
                                if resp.status == 429 and "Just a moment" in body_txt
                                else redact_secrets(body_txt[:160], cfg)
                            )
                            results["Pixabay API"] = {
                                "status": "FAIL",
                                "code": resp.status,
                                "latency": f"{ms}ms",
                                "error": err_note,
                            }
        else:
            from src.integrations.stock_client import StockClient

            sc = StockClient(settings=cfg)
            hc = await sc.health_check()
            ms = int((time.perf_counter() - t0) * 1000)
            results["Pexels API"] = {
                "status": "PASS" if hc["ok"] else "FAIL",
                "code": 200 if hc["ok"] else 400,
                "latency": f"{ms}ms",
                "detail": hc["detail"] if hc["ok"] else "",
                "error": "" if hc["ok"] else hc["detail"],
            }
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        results["Pixabay API"] = {
            "status": "FAIL",
            "code": 0,
            "latency": f"{ms}ms",
            "error": redact_secrets(str(exc), cfg),
        }

    # 4. Edge-TTS Synthesis Check
    t0 = time.perf_counter()
    try:
        from src.integrations.tts_client import TTSClient

        tts = TTSClient(provider="edge", settings=cfg)
        tts_hc = await tts.health_check(cleanup=True)
        ms = int((time.perf_counter() - t0) * 1000)
        results["Edge-TTS"] = {
            "status": "PASS" if tts_hc["ok"] else "FAIL",
            "code": 200 if tts_hc["ok"] else 500,
            "latency": f"{ms}ms",
            "detail": f"Voice {tts.voice} OK" if tts_hc["ok"] else "",
            "error": "" if tts_hc["ok"] else tts_hc["detail"],
        }
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        results["Edge-TTS"] = {
            "status": "FAIL",
            "code": 0,
            "latency": f"{ms}ms",
            "error": str(exc),
        }

    # 5. Google Drive API Check
    t0 = time.perf_counter()
    try:
        from src.integrations.gdrive_client import GDriveClient

        gd = GDriveClient(settings=cfg, db=database)
        folder = await gd.ensure_folder(cfg.gdrive_root_folder_name)
        ms = int((time.perf_counter() - t0) * 1000)
        results["Google Drive API"] = {
            "status": "PASS",
            "code": 200,
            "latency": f"{ms}ms",
            "detail": f"Folder '{folder['name']}' ({folder['id'][:12]}...)",
        }
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        code, _, _, _ = _extract_http_details(exc)
        results["Google Drive API"] = {
            "status": "FAIL",
            "code": code or 0,
            "latency": f"{ms}ms",
            "error": redact_secrets(str(exc), cfg)[:180],
        }

    # 6. YouTube Data API v3 & Daily Quota Guard
    t0 = time.perf_counter()
    try:
        from src.integrations.youtube_client import YouTubeClient

        yt = YouTubeClient(settings=cfg, db=database)
        info = await yt.get_my_channel_info()
        quota = await database.get_daily_quota()
        ms = int((time.perf_counter() - t0) * 1000)
        results["YouTube API & Quota"] = {
            "status": "PASS",
            "code": 200,
            "latency": f"{ms}ms",
            "detail": (
                f"{info['title']} | Quota: {quota['units_used']:,}/{quota['guard_limit']:,} units"
            ),
        }
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        code, _, _, _ = _extract_http_details(exc)
        results["YouTube API & Quota"] = {
            "status": "FAIL",
            "code": code or 0,
            "latency": f"{ms}ms",
            "error": redact_secrets(str(exc), cfg)[:180],
        }

    # 7. Local HTTP Range Preview Server (127.0.0.1:{LOCAL_PREVIEW_PORT}/health)
    t0 = time.perf_counter()
    preview_health_url = f"http://127.0.0.1:{cfg.local_preview_port}/health"
    try:
        timeout = aiohttp.ClientTimeout(total=3.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(preview_health_url) as resp:
                ms = int((time.perf_counter() - t0) * 1000)
                body_txt = await resp.text()
                if resp.status == 200:
                    results[f"Preview Server (:{cfg.local_preview_port})"] = {
                        "status": "PASS",
                        "code": 200,
                        "latency": f"{ms}ms",
                        "detail": f"{preview_health_url} -> {body_txt.strip()}",
                    }
                else:
                    results[f"Preview Server (:{cfg.local_preview_port})"] = {
                        "status": "FAIL",
                        "code": resp.status,
                        "latency": f"{ms}ms",
                        "error": f"HTTP {resp.status}: {body_txt[:120]}",
                    }
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        results[f"Preview Server (:{cfg.local_preview_port})"] = {
            "status": "FAIL",
            "code": 0,
            "latency": f"{ms}ms",
            "error": f"{preview_health_url} unreachable ({exc})",
        }

    return results


def format_diagnostics_report_embed(
    results: dict[str, dict[str, Any]],
) -> discord.Embed:
    """Render the real-time /check-apis green/red status report card."""
    total = len(results)
    passed = sum(1 for item in results.values() if item.get("status") == "PASS")
    all_ok = passed == total

    color = (
        discord.Color(STUDIO_COLOR_EMERALD)
        if all_ok
        else (
            discord.Color(STUDIO_COLOR_GOLD)
            if passed >= total - 1
            else discord.Color(STUDIO_COLOR_RED)
        )
    )
    embed = discord.Embed(
        title="🩺 Chẩn đoán Kết nối API Thời gian thực (/check-apis)",
        description=f"Kết quả kiểm tra trực tiếp: **`{passed}/{total}` dịch vụ hoạt động tốt**.",
        color=color,
        timestamp=datetime.now(timezone.utc),
    )

    for service_name, info in results.items():
        is_pass = info.get("status") == "PASS"
        icon = "🟢 PASS" if is_pass else "🔴 FAIL"
        code = info.get("code", 0)
        code_txt = f"HTTP {code}" if code else "ERR"
        latency = info.get("latency", "-")
        note = info.get("detail") if is_pass else info.get("error", "Unknown error")
        embed.add_field(
            name=f"{icon} — {service_name}",
            value=f"`{code_txt}` | `{latency}`\n{note or 'OK'}"[:1000],
            inline=False,
        )

    embed.set_footer(
        text=f"{STUDIO_FOOTER_TEXT} • Transparent Diagnostics v1.2"
    )
    return embed


class DiagnosticActionView(discord.ui.View):
    """Interactive buttons attached to red API Error Diagnostic Embed cards."""

    def __init__(
        self,
        *,
        traceback_text: str = "",
        retry_callback: Optional[Callable[[discord.Interaction], Awaitable[None]]] = None,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
    ) -> None:
        super().__init__(timeout=900.0)
        self._traceback_text = redact_secrets(traceback_text) or "Không có thêm dữ liệu traceback."
        self._retry_callback = retry_callback
        self._settings = settings
        self._db = db

        retry_btn = discord.ui.Button(
            label="🔄 Thử lại (Retry)",
            style=discord.ButtonStyle.primary,
        )
        retry_btn.callback = self._on_retry  # type: ignore[method-assign]
        if retry_callback is None:
            retry_btn.disabled = True
        self.add_item(retry_btn)

        diag_btn = discord.ui.Button(
            label="🔍 Chạy Chẩn Đoán /check-apis",
            style=discord.ButtonStyle.secondary,
        )
        diag_btn.callback = self._on_check_apis  # type: ignore[method-assign]
        self.add_item(diag_btn)

        tb_btn = discord.ui.Button(
            label="📋 Xem Log Traceback",
            style=discord.ButtonStyle.secondary,
        )
        tb_btn.callback = self._on_show_traceback  # type: ignore[method-assign]
        self.add_item(tb_btn)

    async def _on_retry(self, interaction: discord.Interaction) -> None:
        if self._retry_callback is None:
            await interaction.response.send_message(
                "ℹ️ Hãy gọi lại lệnh tương ứng để thử lại thao tác này.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(ephemeral=False)
        await self._retry_callback(interaction)

    async def _on_check_apis(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=True)
        results = await run_full_api_diagnostics(
            settings=self._settings, db=self._db
        )
        embed = format_diagnostics_report_embed(results)
        await interaction.followup.send(embed=embed, ephemeral=True)

    async def _on_show_traceback(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=True)
        snippet = self._traceback_text[-1850:]
        await interaction.followup.send(
            f"📋 **Chi tiết Python Traceback (đã ẩn khóa nhạy cảm):**\n```py\n{snippet}\n```",
            ephemeral=True,
        )

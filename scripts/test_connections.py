#!/usr/bin/env python3
"""End-to-end connectivity & environment verification for Mobile-Lite v1.1.

Tests:
  1. SQLite DB (data/agent.db + 5 tables + Fernet encryption check)
  2. FFmpeg & FFprobe binaries
  3. Discord Bot Token (REST /users/@me)
  4. Pluggable LLM API (Google Gemini or OpenAI)
  5. Edge-TTS synthesis (short .mp3 in LOCAL_TMP_DIR) [+ ElevenLabs if configured]
  6. Pexels Stock Video API (9:16 search test)
  7. Google OAuth 2.0 (YouTube channels.list + Google Drive YT_Agent folder)
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

# Ensure project root is importable regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx

import run as runner_module  # noqa: F401 - verifies run.py has no syntax/import errors
from src.api_diagnostics import (  # noqa: F401
    format_api_error_embed,
    run_full_api_diagnostics,
)
from src.bot import create_bot  # noqa: F401 - verifies bot.py imports cleanly
from src.config import Settings, get_settings
from src.db import Database, get_db
from src.integrations.gdrive_client import GDriveClient
from src.integrations.google_oauth import GOOGLE_OAUTH_SCOPES, GoogleOAuthManager
from src.integrations.image_client import ImageClient
from src.integrations.llm_client import LLMClient
from src.integrations.stock_client import StockClient
from src.integrations.tts_client import TTSClient
from src.integrations.youtube_client import YouTubeClient
from src.preview_server import LocalPreviewServer  # noqa: F401
from src.scheduler import AgentBackgroundScheduler  # noqa: F401
from src.security import TokenCipher, generate_master_key
from src.slot_calculator import calculate_next_slots, validate_slot_gap  # noqa: F401
from src.video_pipeline import VideoPipeline  # noqa: F401 - verifies video_pipeline imports cleanly


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


async def check_sqlite_and_security(settings: Settings, db: Database) -> CheckResult:
    try:
        db_res = await db.health_check()
        if not db_res["ok"]:
            return CheckResult("SQLite DB", False, db_res["detail"])

        # Verify Fernet cryptography engine works; report whether FERNET_MASTER_KEY is set
        configured_key = settings.fernet_master_key.strip()
        test_key = configured_key or generate_master_key()
        cipher = TokenCipher(master_key=test_key)
        encrypted = cipher.encrypt_json({"probe": "ok"})
        decrypted = cipher.decrypt_json(encrypted)
        if decrypted.get("probe") != "ok":
            return CheckResult("SQLite DB", False, "Fernet round-trip check failed.")

        key_note = (
            "FERNET_MASTER_KEY configured"
            if configured_key
            else "FERNET_MASTER_KEY not set in .env (cipher engine verified)"
        )
        return CheckResult("SQLite DB", True, f"{db_res['detail']} | {key_note}")
    except Exception as exc:
        return CheckResult("SQLite DB", False, str(exc))


async def _probe_binary_version(binary: str) -> tuple[bool, str]:
    resolved = shutil.which(binary)
    if not resolved:
        return False, f"'{binary}' not found in PATH"
    proc = await asyncio.create_subprocess_exec(
        resolved,
        "-version",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    output = (stdout or stderr).decode("utf-8", errors="replace").splitlines()
    first_line = output[0].strip() if output else binary
    return proc.returncode == 0, first_line


async def check_ffmpeg() -> CheckResult:
    try:
        ff_ok, ff_ver = await _probe_binary_version("ffmpeg")
        fp_ok, fp_ver = await _probe_binary_version("ffprobe")
        if ff_ok and fp_ok:
            short_ff = ff_ver.split("Copyright")[0].strip()
            return CheckResult("FFmpeg / FFprobe", True, f"{short_ff} & ffprobe OK")
        missing = []
        if not ff_ok:
            missing.append(ff_ver)
        if not fp_ok:
            missing.append(fp_ver)
        return CheckResult(
            "FFmpeg / FFprobe",
            False,
            f"{'; '.join(missing)} (run scripts/setup_termux.sh)",
        )
    except Exception as exc:
        return CheckResult("FFmpeg / FFprobe", False, str(exc))


async def check_discord_token(settings: Settings) -> CheckResult:
    token = settings.discord_bot_token.strip()
    if not token:
        return CheckResult(
            "Discord Bot Token",
            False,
            "DISCORD_BOT_TOKEN is not set in .env",
        )
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://discord.com/api/v10/users/@me",
                headers={"Authorization": f"Bot {token}"},
            )
            if resp.status_code == 200:
                user = resp.json()
                username = user.get("username", "unknown")
                bot_id = user.get("id", "unknown")
                return CheckResult(
                    "Discord Bot Token",
                    True,
                    f"Authenticated as @{username} (id={bot_id})",
                )
            return CheckResult(
                "Discord Bot Token",
                False,
                f"Discord API HTTP {resp.status_code}: {resp.text[:120]}",
            )
    except Exception as exc:
        return CheckResult("Discord Bot Token", False, f"Request error: {exc}")


async def check_llm(settings: Settings) -> CheckResult:
    client = LLMClient(settings=settings)
    res = await client.health_check()
    label = f"LLM ({client.provider.upper()})"
    return CheckResult(label, bool(res["ok"]), str(res["detail"]))


async def check_gemini_image(settings: Settings) -> CheckResult:
    client = ImageClient(settings=settings)
    res = await client.health_check()
    return CheckResult("AI Image Pipeline", bool(res["ok"]), str(res["detail"]))


async def check_edge_tts(settings: Settings) -> list[CheckResult]:
    results: list[CheckResult] = []
    edge_client = TTSClient(provider="edge", settings=settings)
    edge_res = await edge_client.health_check(cleanup=True)
    results.append(
        CheckResult("Edge-TTS (.mp3)", bool(edge_res["ok"]), str(edge_res["detail"]))
    )

    if settings.tts_provider == "elevenlabs":
        el_client = TTSClient(provider="elevenlabs", settings=settings)
        el_res = await el_client.health_check(cleanup=True)
        results.append(
            CheckResult(
                "ElevenLabs TTS", bool(el_res["ok"]), str(el_res["detail"])
            )
        )
    return results


async def check_pexels(settings: Settings) -> CheckResult:
    client = StockClient(settings=settings)
    res = await client.health_check()
    label = f"Stock API ({client.provider.upper()})"
    return CheckResult(label, bool(res["ok"]), str(res["detail"]))


async def check_local_preview_server(settings: Settings, db: Database) -> CheckResult:
    health_url = f"http://127.0.0.1:{settings.local_preview_port}/health"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(health_url)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return CheckResult(
                    "Local Preview (:8081)",
                    True,
                    f"Live {health_url} responded HTTP 200 (HTTP Range server active)",
                )
    except Exception:
        pass

    # If run.py daemon is not running yet, boot an ephemeral LocalPreviewServer on LOCAL_PREVIEW_PORT to verify binding & /health
    temp_server = LocalPreviewServer(
        host="127.0.0.1",
        port=settings.local_preview_port,
        settings=settings,
        db=db,
    )
    try:
        await temp_server.start()
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(health_url)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return CheckResult(
                    "Local Preview (:8081)",
                    True,
                    f"Verified {health_url} bind & HTTP 200 OK (starts automatically with run.py)",
                )
            return CheckResult(
                "Local Preview (:8081)",
                False,
                f"Unexpected HTTP {resp.status_code}: {resp.text[:80]}",
            )
    except Exception as exc:
        return CheckResult("Local Preview (:8081)", False, str(exc))
    finally:
        await temp_server.stop()


async def check_google_oauth(settings: Settings, db: Database) -> CheckResult:
    oauth_mgr = GoogleOAuthManager(settings=settings, db=db)
    secrets_exists = oauth_mgr.client_secrets_path.is_file()
    has_fernet = bool(settings.fernet_master_key.strip())

    channels = await db.list_channels(active_only=True)
    if not channels:
        prereq_notes = []
        if not secrets_exists:
            prereq_notes.append(f"missing {settings.google_client_secrets_file}")
        if not has_fernet:
            prereq_notes.append("missing FERNET_MASTER_KEY")
        prereq_notes.append(
            f"0 channels linked ({len(GOOGLE_OAUTH_SCOPES)} scopes ready; run /channel-add)"
        )
        return CheckResult("Google OAuth (YT+Drive)", False, ", ".join(prereq_notes))

    if not has_fernet:
        return CheckResult(
            "Google OAuth (YT+Drive)",
            False,
            "Channel exists in DB, but FERNET_MASTER_KEY is missing to decrypt token",
        )

    channel_id = int(channels[0]["id"])
    yt_client = YouTubeClient(channel_id=channel_id, settings=settings, db=db)
    drive_client = GDriveClient(channel_id=channel_id, settings=settings, db=db)

    yt_res, drive_res = await asyncio.gather(
        yt_client.health_check(),
        drive_client.health_check(test_upload=False),
    )

    if yt_res["ok"] and drive_res["ok"]:
        return CheckResult(
            "Google OAuth (YT+Drive)",
            True,
            f"{yt_res['detail']} | {drive_res['detail']}",
        )

    failures = []
    if not yt_res["ok"]:
        failures.append(f"YouTube: {yt_res['detail']}")
    if not drive_res["ok"]:
        failures.append(f"Drive: {drive_res['detail']}")
    return CheckResult("Google OAuth (YT+Drive)", False, " | ".join(failures))


def print_summary_table(results: list[CheckResult]) -> None:
    def _clean(text: str, limit: int = 110) -> str:
        single_line = " ".join(text.split())
        if len(single_line) <= limit:
            return single_line
        return single_line[: limit - 3] + "..."

    formatted = [(r.name, r.passed, _clean(r.detail)) for r in results]
    name_width = max(len("Component"), *(len(n) for n, _, _ in formatted))
    status_width = len("[PASS]")
    detail_width = max(len("Details"), *(len(d) for _, _, d in formatted))
    sep = f"+-{'-' * name_width}-+-{'-' * status_width}-+-{'-' * detail_width}-+"

    print("\nYouTube Video Automation Agent (Mobile-Lite v1.2) - Connection Summary")
    print(sep)
    print(
        f"| {'Component'.ljust(name_width)} | {'Status'.ljust(status_width)} | {'Details'.ljust(detail_width)} |"
    )
    print(sep)
    for name, passed, detail in formatted:
        badge = "[PASS]" if passed else "[FAIL]"
        print(
            f"| {name.ljust(name_width)} | {badge} | {detail.ljust(detail_width)} |"
        )
    print(sep)

    passed_count = sum(1 for r in results if r.passed)
    print(f"Summary: {passed_count}/{len(results)} checks passed.\n")


async def run_all_checks() -> list[CheckResult]:
    settings = get_settings()
    settings.ensure_data_dir()
    settings.ensure_scratch_dir()
    db = get_db()

    sqlite_res = await check_sqlite_and_security(settings, db)
    (
        ffmpeg_res,
        discord_res,
        llm_res,
        image_res,
        tts_list,
        pexels_res,
        preview_res,
        google_res,
    ) = await asyncio.gather(
        check_ffmpeg(),
        check_discord_token(settings),
        check_llm(settings),
        check_gemini_image(settings),
        check_edge_tts(settings),
        check_pexels(settings),
        check_local_preview_server(settings, db),
        check_google_oauth(settings, db),
    )

    return [
        sqlite_res,
        ffmpeg_res,
        discord_res,
        llm_res,
        image_res,
        *tts_list,
        pexels_res,
        preview_res,
        google_res,
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test third-party API connections for YouTube Video Automation Agent."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any third-party API check fails.",
    )
    args = parser.parse_args()

    results = asyncio.run(run_all_checks())
    print_summary_table(results)

    if args.strict and any(not r.passed for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Unified single-process entry point for YouTube Video Automation Agent (Mobile-Lite v1.1).

Launches:
  - SQLite databases (data/agent.db + data/checkpoints.db)
  - Background APScheduler AsyncIOScheduler (scheduled post verification, channel sync, tmp cleanup)
  - Discord Bot control interface (discord.py v2.x)
"""

from __future__ import annotations

import asyncio
import logging

from src.bot import create_bot
from src.config import get_settings
from src.db import get_db
from src.scheduler import AgentBackgroundScheduler


def configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


async def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("yt_agent.runner")

    settings.ensure_data_dir()
    scratch = settings.ensure_scratch_dir()
    db = get_db()
    await db.init_db()
    logger.info(
        "Initialized SQLite (%s), LangGraph checkpoints (%s), and scratch dir (%s)",
        settings.resolved_database_path,
        settings.resolved_checkpoints_db_path,
        scratch,
    )

    token = settings.discord_bot_token.strip()
    if not token:
        logger.error(
            "DISCORD_BOT_TOKEN is not configured in .env. "
            "Populate .env and run 'python scripts/test_connections.py' first."
        )
        return 1

    scheduler = AgentBackgroundScheduler(settings=settings, db=db)
    bot = create_bot(settings=settings, db=db, scheduler=scheduler)

    scheduler.start()
    try:
        async with bot:
            await bot.start(token)
    finally:
        scheduler.shutdown()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\nShutting down YouTube Video Automation Agent.")

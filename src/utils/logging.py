"""Logging helpers."""
from __future__ import annotations

import logging
from typing import Literal

from rich.console import Console
from rich.logging import RichHandler

LogLevel = Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"]


def configure_logging(level: LogLevel = "INFO", rich: bool = True) -> None:
    handlers = []
    if rich:
        handlers.append(
            RichHandler(
                console=Console(stderr=True),
                show_level=True,
                show_path=False,
                rich_tracebacks=True,
            )
        )
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        handlers=handlers or None,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

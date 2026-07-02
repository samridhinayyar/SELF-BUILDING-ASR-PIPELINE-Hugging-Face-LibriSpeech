"""
src/utils.py

Shared helpers used across the pipeline: colorized console logging,
directory setup, and JSON I/O.
"""

import json
import os
import sys

from src.config import RESULTS_DIR


class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    return sys.stdout.isatty()


_COLOR = _supports_color()


def paint(text: str, color: str) -> str:
    if not _COLOR:
        return text
    return f"{color}{text}{Colors.RESET}"


# Visible width of the "[TAG]" column, computed on the plain text before
# coloring - padding an already-colored string counts the invisible ANSI
# escape bytes toward the width and misaligns tags of different lengths.
TAG_WIDTH = 11


def _log(tag: str, color: str, message: str) -> None:
    plain = f"[{tag}]".rjust(TAG_WIDTH)
    print(f"{paint(plain, color)} {message}")


_LAST_SECTION = {"title": None, "start": None}


def section(title: str) -> None:
    import time as _time

    now = _time.perf_counter()
    if _LAST_SECTION["start"] is not None:
        elapsed = now - _LAST_SECTION["start"]
        print(paint(f"  ✓ {_LAST_SECTION['title']} — done in {elapsed:.2f}s", Colors.DIM))

    width = 78
    bar = "─" * width
    print()
    print(paint(bar, Colors.CYAN))
    print(paint(f"  {title}", Colors.CYAN + Colors.BOLD))
    print(paint(bar, Colors.CYAN))

    _LAST_SECTION["title"] = title
    _LAST_SECTION["start"] = now


def ok(message: str) -> None:
    _log("OK", Colors.GREEN + Colors.BOLD, message)


def info(message: str) -> None:
    _log("INFO", Colors.BLUE + Colors.BOLD, message)


def warn(message: str) -> None:
    _log("WARN", Colors.YELLOW + Colors.BOLD, message)


def fail(message: str) -> None:
    _log("ERROR", Colors.RED + Colors.BOLD, message)


def create_directories() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ok(f"Results directory ready: {RESULTS_DIR}")


def save_json(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=str)

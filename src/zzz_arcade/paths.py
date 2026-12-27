"""Resolves resource and runtime paths, both from source and in a frozen PyInstaller package."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def resource_root() -> Path:
    """Return the resource root: the PyInstaller unpack directory when frozen, or assets/ in the
    repository during development.
    """
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[2] / "assets"


def model_dir() -> Path:
    return resource_root() / "model"


def log_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return base / "zzz-arcade"

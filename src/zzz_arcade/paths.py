"""统一资源与运行路径解析，同时支持源码运行与 PyInstaller 冻结包。"""

from __future__ import annotations

import os
from pathlib import Path
import sys


def resource_root() -> Path:
    """返回资源根目录：冻结态为 PyInstaller 解包目录，开发态为仓库 assets/。"""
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

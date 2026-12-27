# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: builds the backend directory that the Electron client runs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

REPO_ROOT = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
APP_NAME = "zzz-arcade-backend"

datas: list[tuple[str, str]] = []
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    "cv2",
    "numpy",
    "onnxruntime",
    "onnxruntime.capi._pybind_state",
    "onnxruntime.capi.onnxruntime_pybind11_state",
    "win32gui",
    "win32con",
    "win32api",
    "dxcam",
    "comtypes",
    "comtypes.client",
    "comtypes.stream",
]


def _collect_package_static(pkg_name: str) -> None:
    """Collect every .py and .pyd statically without importing the package, because dxcam fails to
    initialize DXGI in sessions without a desktop.
    """
    spec = importlib.util.find_spec(pkg_name)
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(f"Build dependency not found: {pkg_name}")
    root = Path(next(iter(spec.submodule_search_locations)))
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        rel = path.relative_to(root)
        if path.suffix == ".py":
            parts = list(rel.with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            mod = ".".join([pkg_name, *parts]) if parts else pkg_name
            hiddenimports.append(mod)
        elif path.suffix in {".pyd", ".dll"}:
            target = Path(pkg_name) / rel.parent
            binaries.append((str(path), str(target)))


# 1. Bundle the local PP-OCRv6 recognition model and dictionary
model_root = REPO_ROOT / "assets" / "model"
for asset in sorted(model_root.iterdir()):
    if asset.is_file():
        datas.append((str(asset), "model"))

# 2. Collect native libraries and data files
for pkg in ("onnxruntime", "cv2"):
    binaries += collect_dynamic_libs(pkg)
    datas += collect_data_files(pkg)

# Rollout libraries of Snake Duel, Bizarre Brigade and Soul Hounds III, compiled by build_native.py
binaries.append((str(REPO_ROOT / "src/zzz_arcade/games/snake/rollout.dll"), "zzz_arcade/games/snake"))
binaries.append((str(REPO_ROOT / "src/zzz_arcade/games/brigade/beam.dll"), "zzz_arcade/games/brigade"))
binaries.append((str(REPO_ROOT / "src/zzz_arcade/games/hound/dig.dll"), "zzz_arcade/games/hound"))
# Block templates of Soul Hounds III
datas.append((str(REPO_ROOT / "src/zzz_arcade/games/hound/tiles.npz"), "zzz_arcade/games/hound"))

# 3. Collect dynamically imported submodules (comtypes, dxcam, game modules)
_collect_package_static("dxcam")
hiddenimports += collect_submodules(
    "comtypes",
    filter=lambda name: name != "comtypes.test" and not name.startswith("comtypes.test."),
)
hiddenimports += collect_submodules("zzz_arcade.games")

a = Analysis(
    [str(REPO_ROOT / "packaging" / "entry.py")],
    pathex=[str(REPO_ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "ruff",
        "matplotlib",
        "scipy",
        "pandas",
        "IPython",
        "jupyter",
        "notebook",
        "PyQt5",
        "PyQt6",
        "PySide6",
        "tkinter",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    uac_admin=False,  # Inherits the privileges of the Electron main process.
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)

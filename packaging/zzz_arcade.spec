# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包规格：生成供 Inno Setup 6 封装的 Windows 极简 TUI 目录。"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

REPO_ROOT = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
APP_NAME = "zzz-arcade"
# 默认申请管理员权限：国服《绝区零》以管理员运行时，原生 SendInput 与热键需要同级权限。
UAC_ADMIN = os.environ.get("ZZZ_BUILD_UAC", "1").strip().lower() in {"1", "true", "yes"}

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
    """不导入包本身（避免无桌面会话下 dxcam 初始化 DXGI 报错），静态收集全部 .py 与 .pyd。"""
    spec = importlib.util.find_spec(pkg_name)
    if spec is None or not spec.submodule_search_locations:
        return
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


# 1. 内置本地 PP-OCRv6 识别模型与字典
model_root = REPO_ROOT / "assets" / "model"
for asset in sorted(model_root.iterdir()):
    if asset.is_file():
        datas.append((str(asset), "model"))

# 2. 收集原生动态库与数据文件
for pkg in ("onnxruntime", "cv2", "textual"):
    binaries += collect_dynamic_libs(pkg)
    datas += collect_data_files(pkg)

# 3. 收集动态导入子模块（Rich Unicode 表、Textual 组件、comtypes、dxcam、电玩模块）
_collect_package_static("dxcam")
hiddenimports += collect_submodules(
    "comtypes",
    filter=lambda name: name != "comtypes.test" and not name.startswith("comtypes.test."),
)
for pkg in ("textual", "rich._unicode_data", "zzz_arcade.games"):
    hiddenimports += collect_submodules(pkg)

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
    uac_admin=UAC_ADMIN,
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

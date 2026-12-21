"""使用 PyInstaller 与 Inno Setup 6 构建「绝区零电玩店」Windows 安装包。"""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGING_DIR = REPO_ROOT / "packaging"
DIST_DIR = REPO_ROOT / "dist"
BUILD_DIR = REPO_ROOT / "build"
BUNDLE_NAME = "zzz-arcade"
INSTALLER_PREFIX = "ZZZ-Arcade-Setup"


def find_iscc() -> Path:
    import shutil

    on_path = shutil.which("ISCC.exe")
    if on_path:
        return Path(on_path)
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
        Path(os.environ.get("ProgramFiles(x86)", os.environ.get("ProgramFiles", "")))
        / "Inno Setup 6"
        / "ISCC.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Inno Setup 6" / "ISCC.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "未找到 Inno Setup 6 的 ISCC.exe。请运行 winget install -e --id JRSoftware.InnoSetup，"
        "或手动安装 Inno Setup 6 后重试。"
    )


def run_pyinstaller(*, uac: bool) -> Path:
    bundle_root = BUILD_DIR / "bundle"
    env = {**os.environ, "ZZZ_BUILD_UAC": "1" if uac else "0"}
    src_dir = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--workpath",
            str(BUILD_DIR / "pyinstaller"),
            "--distpath",
            str(bundle_root),
            str(PACKAGING_DIR / "zzz_arcade.spec"),
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )
    return bundle_root / BUNDLE_NAME


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建「绝区零电玩店」Windows 安装包")
    parser.add_argument("--skip-tests", action="store_true", help="跳过打包前单元测试")
    parser.add_argument("--skip-smoke", action="store_true", help="跳过冻结产物 --check 冒烟验收")
    parser.add_argument("--no-uac", action="store_true", help="调试用：不嵌入管理员 UAC 清单")
    args = parser.parse_args(argv)

    if sys.platform != "win32":
        parser.error("请在 Windows 上运行 build_exe.bat 或本脚本（PyInstaller 不支持跨平台编译）。")
    try:
        compiler = find_iscc()
    except FileNotFoundError as exc:
        parser.error(str(exc))

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"]

    if not args.skip_tests:
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
            check=True,
        )

    bundle = run_pyinstaller(uac=not args.no_uac)

    if not args.skip_smoke:
        if args.no_uac or bool(ctypes.windll.shell32.IsUserAnAdmin()):
            subprocess.run([str(bundle / f"{BUNDLE_NAME}.exe"), "--check"], cwd=bundle, check=True)
        else:
            print(
                "跳过冻结产物 --check 冒烟：产物含管理员 UAC 清单，当前非管理员终端无法直接拉起"
                "（请以管理员终端运行或安装后验证）。"
            )

    iscc_args = [
        str(compiler),
        f"/DAppVersion={version}",
        f"/DBundleDir={bundle}",
        f"/O{DIST_DIR}",
    ]
    if (compiler.parent / "Languages" / "ChineseSimplified.isl").is_file():
        iscc_args.append("/DUseZhCN=1")
    iscc_args.append(str(PACKAGING_DIR / "zzz_arcade.iss"))

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(iscc_args, cwd=REPO_ROOT, check=True)

    artifact = DIST_DIR / f"{INSTALLER_PREFIX}-{version}.exe"
    print(f"打包完成：{artifact} ({artifact.stat().st_size / 1048576:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

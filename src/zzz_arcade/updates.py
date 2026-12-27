"""Looks up and downloads client updates from GitHub Releases."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import urlopen

from zzz_arcade import BACKEND_EXE, __version__
from zzz_arcade.i18n import tr

REPOSITORY = "kaolenmea/zzz-arcade"
LATEST_RELEASE_URL = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
DOWNLOAD_URL = f"https://github.com/{REPOSITORY}/releases/download"
# Release assets use ASCII names only, because GitHub rewrites names with Chinese and other special
# characters
SETUP_PREFIX = "ZZZ-Arcade-Setup"
# Matches the fixed AppId in packaging/zzz_arcade.iss
INSTALL_REGISTRY_KEY = (
    r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{7E4A9D62-5C31-4B8F-9F1E-3A8D6B2C1094}_is1"
)

# A separate process waits until the client and backend have released their files, runs the
# installer and then deletes the download directory.
_INSTALL_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
try {
    $processes = Get-Process -Id ([int[]]($env:ZZZ_UPDATE_PIDS -split ',')) -ErrorAction SilentlyContinue
    if ($processes) { Wait-Process -InputObject $processes }
    $setup = Start-Process -FilePath $env:ZZZ_UPDATE_SETUP -ArgumentList $env:ZZZ_UPDATE_ARGS -PassThru
    $setup.WaitForExit()
    if ($setup.ExitCode -ne 0 -and $setup.ExitCode -ne 2) {
        throw "Setup exit code: $($setup.ExitCode)"
    }
} catch {
    Add-Type -AssemblyName System.Windows.Forms
    [void][System.Windows.Forms.MessageBox]::Show($_.Exception.Message, $env:ZZZ_UPDATE_FAILED)
} finally {
    Remove-Item -LiteralPath ([IO.Path]::GetDirectoryName($env:ZZZ_UPDATE_SETUP)) -Recurse -Force
}
"""


class UpdateError(Exception):
    """An update error that can be shown in the interface as is."""


@dataclass(frozen=True)
class ReleaseAsset:
    tag: str
    version: str
    name: str
    size: int
    digest: str

    @classmethod
    def from_metadata(cls, tag: str, version: str, asset: dict) -> ReleaseAsset:
        size, digest = asset.get("size"), asset.get("digest")
        if type(size) is not int or size <= 0:
            raise UpdateError(tr("发布附件缺少有效的文件大小"))
        if not isinstance(digest, str) or not re.fullmatch(r"sha256:[a-fA-F0-9]{64}", digest):
            raise UpdateError(tr("发布附件缺少有效的 SHA-256 摘要"))
        return cls(tag, version, asset["name"], size, digest.lower())


def setup_name(version: str) -> str:
    return f"{SETUP_PREFIX}-{version}.exe"


def _version_key(tag: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"v?([0-9]+)\.([0-9]+)\.([0-9]+)", tag)
    if match is None:
        raise ValueError(tr("发布标签必须使用 v主版本.次版本.修订版本 格式"))
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch)


def available_version(payload: bytes, *, installed: str = __version__) -> str | None:
    release = json.loads(payload)
    if not isinstance(release, dict) or not isinstance(release.get("tag_name"), str):
        raise ValueError(tr("发布信息缺少版本标签"))
    if release.get("draft") or release.get("prerelease"):
        return None
    tag = release["tag_name"]
    return tag.removeprefix("v") if _version_key(tag) > _version_key(installed) else None


def select_update(payload: bytes, *, installed: str = __version__) -> ReleaseAsset | None:
    version = available_version(payload, installed=installed)
    if version is None:
        return None
    release = json.loads(payload)
    name = setup_name(version)
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise UpdateError(tr("发布信息缺少附件列表"))
    for asset in assets:
        if isinstance(asset, dict) and asset.get("name") == name:
            return ReleaseAsset.from_metadata(release["tag_name"], version, asset)
    raise UpdateError(tr("发现新版本 v{version}，但发布中没有安装包 {name}", version=version, name=name))


def _fetch(url: str) -> Iterator[bytes]:
    """Read content from GitHub in chunks, turning network errors into UpdateError."""
    try:
        with urlopen(url, timeout=30) as response:
            while chunk := response.read(1 << 20):
                yield chunk
    except HTTPError as exc:
        # Without signing in, the GitHub API allows 60 requests per hour per IP
        if exc.code in (403, 429):
            raise UpdateError(tr("GitHub 限制了访问次数，请稍后再试（HTTP {code}）", code=exc.code)) from exc
        raise UpdateError(tr("GitHub 返回错误（HTTP {code}）", code=exc.code)) from exc
    except (OSError, HTTPException) as exc:
        raise UpdateError(tr("连接 GitHub 失败，请检查网络或代理（{error}）", error=exc)) from exc


def check_for_update() -> ReleaseAsset | None:
    return select_update(b"".join(_fetch(LATEST_RELEASE_URL)))


def verify_asset(path: Path, asset: ReleaseAsset) -> None:
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size != asset.size:
            raise UpdateError(tr("下载文件大小不一致（应为 {expected} 字节，实际 {actual} 字节）", expected=asset.size, actual=size))
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if f"sha256:{digest}" != asset.digest:
        raise UpdateError(tr("下载文件的 SHA-256 摘要不一致"))


def download_asset(asset: ReleaseAsset, directory: Path) -> Path:
    path = directory / asset.name
    with path.open("wb") as stream:
        stream.writelines(_fetch(f"{DOWNLOAD_URL}/{asset.tag}/{asset.name}"))
    verify_asset(path, asset)
    return path


def installed_app_directory() -> Path | None:
    """Return the install directory if this process is the installed version, or None when run from
    source or a portable directory.
    """
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return None
    import winreg

    executable = Path(sys.executable).resolve()
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, INSTALL_REGISTRY_KEY) as key:
            directory, _ = winreg.QueryValueEx(key, "InstallLocation")
    except FileNotFoundError:
        return None
    install_dir = Path(directory).resolve()
    if executable == install_dir / "resources" / "backend" / BACKEND_EXE:
        return install_dir
    return None


def installer_arguments(install_dir: Path) -> list[str]:
    return ["/SILENT", "/NORESTART", "/CLIENTUPDATE=1", f"/DIR={install_dir}"]


def launch_installer(installer: Path, install_dir: Path, client_pid: int | None) -> None:
    import ctypes

    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    pids = [os.getpid()]
    if client_pid is not None:
        pids.append(client_pid)
    script = base64.b64encode(_INSTALL_SCRIPT.encode("utf-16-le")).decode("ascii")
    bundle_dir = Path(sys._MEIPASS)
    path = os.pathsep.join(
        entry for entry in os.environ["PATH"].split(os.pathsep)
        if not Path(entry).is_relative_to(bundle_dir)
    )
    # Windows child processes inherit PyInstaller's DLL search directory, but the installer must not
    # hold files it is about to replace
    set_dll_directory = ctypes.WinDLL("kernel32", use_last_error=True).SetDllDirectoryW
    set_dll_directory.argtypes = [ctypes.c_wchar_p]
    if not set_dll_directory(None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        subprocess.Popen(
            [str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand", script],
            cwd=installer.parent.parent,
            env={
                **os.environ,
                "PATH": path,
                "PYINSTALLER_RESET_ENVIRONMENT": "1",
                "ZZZ_UPDATE_PIDS": ",".join(map(str, pids)),
                "ZZZ_UPDATE_SETUP": str(installer),
                "ZZZ_UPDATE_ARGS": subprocess.list2cmdline(installer_arguments(install_dir)),
                "ZZZ_UPDATE_FAILED": tr("绝区零电玩店更新失败"),
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    finally:
        if not set_dll_directory(str(bundle_dir)):
            raise ctypes.WinError(ctypes.get_last_error())

"""通过已登录的 GitHub CLI 查询和下载私有仓库发布的客户端更新。"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from zzz_arcade import APP_NAME, BACKEND_EXE, __version__

REPOSITORY = "kaolenmea/zzz-arcade"
# 发布附件名只用 ASCII，GitHub 会改写含中文等特殊字符的附件名
SETUP_PREFIX = "ZZZ-Arcade-Setup"
# 对应 packaging/zzz_arcade.iss 中固定的 AppId
INSTALL_REGISTRY_KEY = (
    r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{7E4A9D62-5C31-4B8F-9F1E-3A8D6B2C1094}_is1"
)

# 独立进程等客户端和后台都释放文件后运行安装包，再删掉下载目录。
_INSTALL_SCRIPT = rf"""
$ErrorActionPreference = 'Stop'
try {{
    $processes = Get-Process -Id ([int[]]($env:ZZZ_UPDATE_PIDS -split ',')) -ErrorAction SilentlyContinue
    if ($processes) {{ Wait-Process -InputObject $processes }}
    $setup = Start-Process -FilePath $env:ZZZ_UPDATE_SETUP -ArgumentList $env:ZZZ_UPDATE_ARGS -PassThru
    $setup.WaitForExit()
    if ($setup.ExitCode -ne 0 -and $setup.ExitCode -ne 2) {{
        throw "Setup exit code: $($setup.ExitCode)"
    }}
}} catch {{
    Add-Type -AssemblyName System.Windows.Forms
    [void][System.Windows.Forms.MessageBox]::Show($_.Exception.Message, '{APP_NAME}更新失败')
}} finally {{
    Remove-Item -LiteralPath ([IO.Path]::GetDirectoryName($env:ZZZ_UPDATE_SETUP)) -Recurse -Force
}}
"""


class UpdateError(Exception):
    """可直接显示在界面上的更新错误。"""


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
            raise UpdateError("发布附件缺少有效的文件大小")
        if not isinstance(digest, str) or not re.fullmatch(r"sha256:[a-fA-F0-9]{64}", digest):
            raise UpdateError("发布附件缺少有效的 SHA-256 摘要")
        return cls(tag, version, asset["name"], size, digest.lower())


def setup_name(version: str) -> str:
    return f"{SETUP_PREFIX}-{version}.exe"


def _version_key(tag: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"v?([0-9]+)\.([0-9]+)\.([0-9]+)", tag)
    if match is None:
        raise ValueError("发布标签必须使用 v主版本.次版本.修订版本 格式")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch)


def available_version(payload: bytes, *, installed: str = __version__) -> str | None:
    release = json.loads(payload)
    if not isinstance(release, dict) or not isinstance(release.get("tag_name"), str):
        raise ValueError("发布信息缺少版本标签")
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
        raise UpdateError("发布信息缺少附件列表")
    for asset in assets:
        if isinstance(asset, dict) and asset.get("name") == name:
            return ReleaseAsset.from_metadata(release["tag_name"], version, asset)
    raise UpdateError(f"发现新版本 v{version}，但发布中没有安装包 {name}")


def _run_gh(args: list[str], *, timeout: int) -> bytes:
    try:
        result = subprocess.run(
            ["gh", *args],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "GH_PROMPT_DISABLED": "1"},
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise UpdateError("未找到 GitHub CLI，请安装后运行 gh auth login") from exc
    except subprocess.TimeoutExpired as exc:
        raise UpdateError("GitHub CLI 请求超时") from exc
    if result.returncode:
        stderr = " ".join(result.stderr.decode("utf-8", errors="replace").split())
        detail = f"（gh：{stderr[:400]}）" if stderr else f"（退出码 {result.returncode}）"
        if result.returncode == 4 or "gh auth login" in stderr or "HTTP 401" in stderr:
            raise UpdateError(f"GitHub CLI 未登录或登录已失效，请重新运行 gh auth login{detail}")
        if "HTTP 403" in stderr or "HTTP 404" in stderr:
            raise UpdateError(f"GitHub CLI 无法访问私有仓库，请确认账号具有仓库访问权限{detail}")
        raise UpdateError(f"GitHub CLI 执行失败{detail}")
    return result.stdout


def check_for_update() -> ReleaseAsset | None:
    payload = _run_gh(["api", f"repos/{REPOSITORY}/releases/latest"], timeout=30)
    return select_update(payload)


def verify_asset(path: Path, asset: ReleaseAsset) -> None:
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size != asset.size:
            raise UpdateError(f"下载文件大小不一致（应为 {asset.size} 字节，实际 {size} 字节）")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if f"sha256:{digest}" != asset.digest:
        raise UpdateError("下载文件的 SHA-256 摘要不一致")


def download_asset(asset: ReleaseAsset, directory: Path) -> Path:
    _run_gh(
        ["release", "download", asset.tag, "--repo", REPOSITORY, "--pattern", asset.name,
         "--dir", str(directory)],
        timeout=600,
    )
    path = directory / asset.name
    verify_asset(path, asset)
    return path


def installed_app_directory() -> Path | None:
    """当前进程是安装版时返回安装目录；源码运行或便携目录运行返回 None。"""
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
    # Windows 子进程会继承 PyInstaller 的 DLL 搜索目录，安装进程不能占用要替换的文件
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
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    finally:
        if not set_dll_directory(str(bundle_dir)):
            raise ctypes.WinError(ctypes.get_last_error())

import base64
import ctypes
import hashlib
from http.client import IncompleteRead
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, call, patch
from urllib.error import HTTPError, URLError

from zzz_arcade import updates
from zzz_arcade.updates import available_version

REPO_ROOT = Path(__file__).resolve().parents[1]


def _release_payload(data: bytes) -> bytes:
    return json.dumps({
        "tag_name": "v99.0.0",
        "assets": [
            {"name": "zzz-arcade.exe"},
            {"name": "ZZZ-Arcade-Setup-98.0.0.exe"},
            {"name": "ZZZ-Arcade-Setup-99.0.0.exe", "size": len(data),
             "digest": f"sha256:{hashlib.sha256(data).hexdigest()}"},
        ],
    }).encode()


class ReleaseVersionTests(unittest.TestCase):
    def test_compares_stable_release_versions_numerically(self):
        self.assertEqual(available_version(b'{"tag_name":"v1.10.0"}', installed="1.9.9"), "1.10.0")
        self.assertIsNone(available_version(b'{"tag_name":"v1.9.9"}', installed="1.9.9"))
        self.assertIsNone(available_version(b'{"tag_name":"v1.8.9"}', installed="1.9.9"))
        self.assertIsNone(available_version(b'{"tag_name":"v2.0.0-rc.1","prerelease":true}'))
        self.assertIsNone(available_version(b'{"tag_name":"v2.0.0","draft":true}'))

    def test_rejects_invalid_release_metadata(self):
        for payload in (b"[]", b"{}", b'{"tag_name":"latest"}', b"Bad Gateway"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                available_version(payload)

    def test_selects_setup_for_exact_release_and_requires_verification_metadata(self):
        payload = _release_payload(b"setup")
        asset = updates.select_update(payload)
        self.assertEqual((asset.tag, asset.version, asset.name, asset.size),
                         ("v99.0.0", "99.0.0", "ZZZ-Arcade-Setup-99.0.0.exe", 5))
        self.assertIsNone(updates.select_update(payload, installed="99.0.0"))
        release = json.loads(payload)
        release["assets"][-1]["digest"] = None
        with self.assertRaisesRegex(updates.UpdateError, "缺少有效的 SHA-256"):
            updates.select_update(json.dumps(release).encode())
        release["assets"].pop()
        with self.assertRaisesRegex(updates.UpdateError, "没有安装包"):
            updates.select_update(json.dumps(release).encode())


class GitHubTests(unittest.TestCase):
    def test_check_reads_latest_release_without_login(self):
        with patch.object(updates, "urlopen", return_value=io.BytesIO(_release_payload(b"setup"))) as request:
            self.assertEqual(updates.check_for_update().version, "99.0.0")
        self.assertEqual(request.call_args.args,
                         ("https://api.github.com/repos/kaolenmea/zzz-arcade/releases/latest",))

    def test_network_failures_become_readable_errors(self):
        dropped = MagicMock()
        dropped.__enter__.return_value.read.side_effect = [b"{", IncompleteRead(b"")]
        for result, message in (
            (HTTPError("", 403, "rate limit exceeded", None, None), "限制了访问次数.*HTTP 403"),
            (HTTPError("", 429, "Too Many Requests", None, None), "限制了访问次数.*HTTP 429"),
            (HTTPError("", 404, "Not Found", None, None), "返回错误.*HTTP 404"),
            (URLError("getaddrinfo failed"), "连接 GitHub 失败.*getaddrinfo failed"),
            (TimeoutError("timed out"), "连接 GitHub 失败.*timed out"),
            (dropped, "连接 GitHub 失败.*IncompleteRead"),
        ):
            with self.subTest(message=message), patch.object(updates, "urlopen", side_effect=[result]), \
                    self.assertRaisesRegex(updates.UpdateError, message):
                updates.check_for_update()

    def test_download_verifies_size_and_digest(self):
        data = b"setup"
        asset = updates.select_update(_release_payload(data))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with patch.object(updates, "urlopen", return_value=io.BytesIO(data)) as request:
                path = updates.download_asset(asset, directory)
            self.assertEqual(path, directory / "ZZZ-Arcade-Setup-99.0.0.exe")
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(request.call_args.args, (
                "https://github.com/kaolenmea/zzz-arcade/releases/download/v99.0.0/ZZZ-Arcade-Setup-99.0.0.exe",
            ))
            for received, message in ((b"setup!", "大小不一致"), (b"SETUP", "SHA-256 摘要不一致")):
                with self.subTest(received=received), \
                        patch.object(updates, "urlopen", return_value=io.BytesIO(received)), \
                        self.assertRaisesRegex(updates.UpdateError, message):
                    updates.download_asset(asset, directory)

    def test_installer_arguments_use_silent_update_in_current_directory(self):
        install_dir = Path("C:/Users/me/AppData/Local/Programs/绝区零电玩店")
        self.assertEqual(updates.installer_arguments(install_dir), [
            "/SILENT", "/NORESTART", "/CLIENTUPDATE=1", f"/DIR={install_dir}",
        ])

    def test_source_run_is_not_an_installed_app(self):
        self.assertIsNone(updates.installed_app_directory())


class InstalledUpdateTests(unittest.TestCase):
    def test_only_backend_in_registered_installation_can_install(self):
        root = Path.cwd() / "绝区零电玩店"
        registry = MagicMock()
        registry.QueryValueEx.return_value = (str(root), 1)
        with (
            patch.dict(sys.modules, winreg=registry),
            patch.object(sys, "platform", "win32"),
            patch.object(sys, "frozen", True, create=True),
            patch.object(sys, "executable", str(root / "resources/backend/zzz-arcade-backend.exe")),
        ):
            self.assertEqual(updates.installed_app_directory(), root.resolve())
            registry.OpenKey.assert_called_once_with(registry.HKEY_CURRENT_USER, updates.INSTALL_REGISTRY_KEY)
            for other in (root / "zzz-arcade.exe", root / "zzz-arcade-backend.exe",
                          root.parent / "portable/resources/backend/zzz-arcade-backend.exe"):
                with self.subTest(other=other), patch.object(sys, "executable", str(other)):
                    self.assertIsNone(updates.installed_app_directory())
            registry.OpenKey.side_effect = FileNotFoundError
            self.assertIsNone(updates.installed_app_directory())

    def test_installer_waits_for_both_processes_and_restores_dll_directory(self):
        root = Path.cwd() / "绝区零电玩店"
        bundle = root / "resources/backend/_internal"
        installer = Path.cwd() / "update" / "setup.exe"
        system_bin = Path.cwd() / "bin"
        with (
            patch.object(sys, "_MEIPASS", str(bundle), create=True),
            patch.dict(os.environ, SystemRoot=str(system_bin), PATH=os.pathsep.join(map(str, [bundle, system_bin]))),
            patch.object(os, "getpid", return_value=4321),
            patch.object(ctypes, "WinDLL", create=True) as load,
            patch.object(subprocess, "CREATE_NO_WINDOW", 0x08000000, create=True),
            patch.object(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True),
            patch.object(subprocess, "Popen") as popen,
        ):
            updates.launch_installer(installer, root, 1234)
            env = popen.call_args.kwargs["env"]
            self.assertEqual(set(env["ZZZ_UPDATE_PIDS"].split(",")), {"1234", "4321"})
            self.assertEqual(env["ZZZ_UPDATE_SETUP"], str(installer))
            self.assertEqual(env["PATH"], str(system_bin))
            script = base64.b64decode(popen.call_args.args[0][-1]).decode("utf-16-le")
            self.assertIn("$env:ZZZ_UPDATE_PIDS", script)
            self.assertLess(script.index("Wait-Process"), script.index("Start-Process"))
            set_dll_dir = load.return_value.SetDllDirectoryW
            self.assertEqual(set_dll_dir.call_args_list, [call(None), call(str(bundle))])
            popen.side_effect = OSError("cannot start")
            with self.assertRaisesRegex(OSError, "cannot start"):
                updates.launch_installer(installer, root, 1234)
            self.assertEqual(set_dll_dir.call_args_list[-2:], [call(None), call(str(bundle))])


class PackagingConsistencyTests(unittest.TestCase):
    """The installer name and AppId the updater relies on must match the packaging scripts."""

    def test_installer_name_app_id_and_layout_match_updater(self):
        iss = (REPO_ROOT / "packaging" / "zzz_arcade.iss").read_text(encoding="utf-8")
        self.assertIn('#define AppExe "zzz-arcade.exe"', iss)
        self.assertIn('[InstallDelete]\nType: filesandordirs; Name: "{app}\\_internal"', iss)
        self.assertIn(f"OutputBaseFilename={updates.SETUP_PREFIX}-{{#AppVersion}}", iss)
        app_id = re.search(r"^AppId=\{(\{[0-9A-F-]+\})$", iss, re.MULTILINE).group(1)
        self.assertTrue(updates.INSTALL_REGISTRY_KEY.endswith(f"\\{app_id}_is1"))
        self.assertIn("/CLIENTUPDATE", " ".join(updates.installer_arguments(Path("C:/x"))))
        self.assertIn("{param:CLIENTUPDATE|0}", iss)
        self.assertRegex(iss, r"Flags: nowait shellexec skipifnotsilent; Check: IsClientUpdate")

        build = (REPO_ROOT / "packaging" / "build_exe.py").read_text(encoding="utf-8")
        self.assertIn(f'INSTALLER_PREFIX = "{updates.SETUP_PREFIX}"', build)


if __name__ == "__main__":
    unittest.main()

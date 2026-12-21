import base64
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, call, patch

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


class GhCliTests(unittest.TestCase):
    def test_gh_uses_latest_release_endpoint_and_reports_failures(self):
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(
            [], 0, stdout=_release_payload(b"setup"), stderr=b"",
        )) as run:
            self.assertEqual(updates.check_for_update().version, "99.0.0")
            self.assertEqual(run.call_args.args[0], ["gh", "api", "repos/kaolenmea/zzz-arcade/releases/latest"])
        with patch.object(subprocess, "run", side_effect=FileNotFoundError), self.assertRaisesRegex(
            updates.UpdateError, "未找到 GitHub CLI.*gh auth login",
        ):
            updates.check_for_update()
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("gh", 30)), \
                self.assertRaisesRegex(updates.UpdateError, "超时"):
            updates.check_for_update()
        for code, stderr, message in (
            (4, b"authentication required", "未登录.*authentication required"),
            (1, b"gh: Bad credentials (HTTP 401)", "重新运行.*Bad credentials"),
            (1, b"gh: Not Found (HTTP 404)", "仓库访问权限.*HTTP 404"),
            (1, b"network failed", "执行失败.*network failed"),
        ):
            with self.subTest(stderr=stderr), patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess([], code, stderr=stderr),
            ), self.assertRaisesRegex(updates.UpdateError, message):
                updates.check_for_update()

    def test_download_verifies_size_and_digest(self):
        data = b"setup"
        asset = updates.select_update(_release_payload(data))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)

            def fake_download(args, **_kwargs):
                (directory / asset.name).write_bytes(written)
                return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

            written = data
            with patch.object(subprocess, "run", side_effect=fake_download) as run:
                self.assertEqual(updates.download_asset(asset, directory), directory / asset.name)
            self.assertEqual(run.call_args.args[0], [
                "gh", "release", "download", "v99.0.0", "--repo", "kaolenmea/zzz-arcade",
                "--pattern", "ZZZ-Arcade-Setup-99.0.0.exe", "--dir", str(directory),
            ])
            for written, message in ((b"setup!", "大小不一致"), (b"SETUP", "SHA-256 摘要不一致")):
                with self.subTest(written=written), patch.object(subprocess, "run", side_effect=fake_download), \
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
            popen.side_effect = OSError("无法启动")
            with self.assertRaisesRegex(OSError, "无法启动"):
                updates.launch_installer(installer, root, 1234)
            self.assertEqual(set_dll_dir.call_args_list[-2:], [call(None), call(str(bundle))])


class PackagingConsistencyTests(unittest.TestCase):
    """更新器依赖的安装包命名与 AppId 必须和打包脚本保持一致。"""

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

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from zzz_arcade import __version__, updates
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


class PackagingConsistencyTests(unittest.TestCase):
    """更新器依赖的安装包命名、AppId 与版本号必须和打包脚本保持一致。"""

    def test_installer_name_app_id_and_version_match_updater(self):
        iss = (REPO_ROOT / "packaging" / "zzz_arcade.iss").read_text(encoding="utf-8")
        self.assertIn(f"OutputBaseFilename={updates.SETUP_PREFIX}-{{#AppVersion}}", iss)
        app_id = re.search(r"^AppId=\{(\{[0-9A-F-]+\})$", iss, re.MULTILINE).group(1)
        self.assertTrue(updates.INSTALL_REGISTRY_KEY.endswith(f"\\{app_id}_is1"))
        self.assertIn("/CLIENTUPDATE", " ".join(updates.installer_arguments(Path("C:/x"))))
        self.assertIn("{param:CLIENTUPDATE|0}", iss)
        self.assertRegex(iss, r"Flags: nowait shellexec skipifnotsilent; Check: IsClientUpdate")

        build = (REPO_ROOT / "packaging" / "build_exe.py").read_text(encoding="utf-8")
        self.assertIn(f'INSTALLER_PREFIX = "{updates.SETUP_PREFIX}"', build)

        project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(project["project"]["version"], __version__)


if __name__ == "__main__":
    unittest.main()

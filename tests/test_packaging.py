"""Checks the Windows build order and what is handed to Inno Setup, in a temporary directory."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from zzz_arcade import __version__, updates

ROOT = Path(__file__).resolve().parents[1]


class BuildTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("build_exe", ROOT / "packaging/build_exe.py")
        self.build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.build)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.build.BUILD_DIR = root / "build"
        self.build.DIST_DIR = root / "dist"
        self.bundle = self.build.BUILD_DIR / "client/win-unpacked"
        self.backend = self.bundle / "resources/backend/zzz-arcade-backend.exe"
        self.compiler = root / "ISCC.exe"
        self.enterContext(patch.object(sys, "platform", "win32"))
        self.enterContext(patch.object(self.build, "find_iscc", return_value=self.compiler))
        self.run_command = self.enterContext(patch.object(subprocess, "run"))

    def test_build_sequence_and_bundle_directory(self):
        self.backend.parent.mkdir(parents=True)
        self.backend.touch()
        (self.bundle / "zzz-arcade.exe").touch()
        self.build.DIST_DIR.mkdir()
        (self.build.DIST_DIR / updates.setup_name(__version__)).touch()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(self.build.main([]), 0)
        calls = self.run_command.call_args_list
        native, python, ci, test, freeze, smoke, dist, setup = (call.args[0] for call in calls)
        self.assertTrue(native[-1].endswith("build_native.py"))
        self.assertIn("unittest", python)
        self.assertEqual(ci, ["npm.cmd", "ci"])
        self.assertEqual(test, ["npm.cmd", "test"])
        self.assertIn("PyInstaller", freeze)
        self.assertEqual(freeze[freeze.index("--distpath") + 1], str(self.build.BUILD_DIR / "bundle"))
        backend = self.build.BUILD_DIR / "bundle/zzz-arcade-backend/zzz-arcade-backend.exe"
        self.assertEqual(smoke, [str(backend), "--check"])
        self.assertEqual(dist, ["npm.cmd", "run", "dist:dir"])
        for i in (2, 3, 6):
            self.assertEqual(calls[i].kwargs["cwd"], ROOT / "client")
        self.assertTrue(all(call.kwargs["check"] for call in calls))
        self.assertEqual(setup[0], str(self.compiler))
        self.assertIn(f"/DBundleDir={self.bundle}", setup)
        self.assertIn(f"/DAppVersion={__version__}", setup)

    def test_incomplete_bundle_stops_before_setup(self):
        self.bundle.mkdir(parents=True)
        for missing in (self.bundle / "zzz-arcade.exe", self.backend):
            with self.subTest(missing=missing), self.assertRaises(FileNotFoundError) as error:
                self.build.main([])
            self.assertIn(str(missing), str(error.exception))
            self.assertEqual(self.run_command.call_args.args[0], ["npm.cmd", "run", "dist:dir"])
            missing.parent.mkdir(parents=True, exist_ok=True)
            missing.touch()


if __name__ == "__main__":
    unittest.main()

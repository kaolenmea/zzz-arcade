from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from unittest.mock import Mock, patch

from zzz_arcade import __version__, paths, updates
from zzz_arcade.backend import main
from zzz_arcade.backend.app import Backend
from zzz_arcade.core.capture import WindowStatus
from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.core.runtime import RunState

ROOT = Path(__file__).resolve().parents[1]
WINDOW = WindowStatus(True, True, (0, 0, 1920, 1080), (1920, 1080), "已检测到《绝区零》")
MISSING = WindowStatus(False, False, None, (1920, 1080), "未检测到国服《绝区零》窗口")
UPDATE = updates.ReleaseAsset("v9.9.9", "9.9.9", updates.setup_name("9.9.9"), 5, "sha256:" + "0" * 64)


class TestGame(ArcadeGame):
    meta = GameMeta("demo", "Test game", "Subtitle", "Description", "Car select", 8, 2, 10)

    def __init__(self, play):
        self.play = play

    def run(self, ctx, rounds, reader):
        self.thread = threading.current_thread()
        self.arguments = (rounds, reader)
        ctx.set_status(RunState.RUNNING, "运行中")
        self.play(ctx)


class Client(io.BytesIO):
    """Sends commands through pipes and synchronizes the test steps with the event lines the backend
    really writes.
    """

    def __init__(self, commands):
        super().__init__()
        self.commands = commands
        self.events = queue.Queue()
        self.received = []

    def send(self, kind, **fields):
        self.commands.write((json.dumps({"type": kind, **fields}) + "\n").encode())
        self.commands.flush()

    def write(self, data):
        self.events.put(json.loads(data.decode("ascii")))
        return super().write(data)

    def wait(self, kind, **fields):
        while True:
            try:
                event = self.events.get(timeout=3)
            except queue.Empty:
                raise AssertionError(f"{kind} {fields} not received, got {self.received}") from None
            self.received.append(event)
            if event["type"] == kind and fields.items() <= event.items():
                return event


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(paths, "log_dir", return_value=self.directory))
        self.reader = object()
        self.env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "LOCALAPPDATA": str(self.directory),
                    "XDG_STATE_HOME": str(self.directory)}
        self.game = TestGame(lambda ctx: ctx.set_status(RunState.DONE, "完成"))
        self.options = dict(
            games=[self.game],
            reader_factory=lambda: self.reader,
            window_prober=lambda: WINDOW,
            admin_checker=lambda: True,
            update_checker=lambda: None,
            install_dir_finder=lambda: None,
            client_pid=1234,
        )

    @contextmanager
    def session(self, **overrides):
        read_fd, write_fd = os.pipe()
        with (
            os.fdopen(read_fd, "rb") as stdin,
            ThreadPoolExecutor(max_workers=1) as pool,
            os.fdopen(write_fd, "wb") as commands,
        ):
            client = Client(commands)
            backend = Backend(stdin=stdin, stdout=client, **(self.options | overrides))
            result = pool.submit(backend.run)
            yield client
            client.send("shutdown")
            self.assertEqual(result.result(timeout=3), 0)

    def test_handshake_and_session_log(self):
        session = self.directory / "session.log"
        session.write_text("previous run", encoding="utf-8")
        with self.session() as client:
            client.wait("checks", ocr={"state": "ok", "text": "PP-OCRv6 已加载"})
            hello, checks, run = client.received[:3]
            self.assertEqual(hello, {
                "type": "hello", "protocol": 1, "version": __version__, "logDir": str(self.directory),
                "games": [{
                    "id": "demo", "name": "Test game", "subtitle": "Subtitle", "description": "Description",
                    "supportedPages": "Car select", "defaultRounds": 8, "minRounds": 2, "maxRounds": 10,
                }],
            })
            self.assertEqual(checks, {
                "type": "checks", "admin": {"state": "ok", "text": "已获取"},
                "ocr": {"state": "loading", "text": "加载中"}, "window": {"state": "ok", "text": WINDOW.message},
            })
            self.assertEqual(run, {"type": "run", "state": "idle", "gameId": None, "summary": "等待启动"})
            client.send("stop")
        events = [json.loads(line) for line in client.getvalue().decode("ascii").splitlines()]
        self.assertEqual(sum(e["type"] == "hello" for e in events), 1)
        logs = [e for e in events if e["type"] == "log"]
        self.assertTrue(all(e["level"] == "info" for e in logs))
        self.assertEqual(session.read_text(encoding="utf-8").splitlines(),
                         [f"{e['time']} [{e['level']}] {e['message']}" for e in logs])

    def test_game_finishes_after_cleanup_and_allows_immediate_restart(self):
        release = threading.Event()

        def play(ctx):
            ctx.set_progress("成就", 12, 30)
            ctx.set_status(RunState.DONE, "已复核")
            ctx.log("cleaning up")
            release.wait(3)

        self.game.play = play
        with self.session() as client:
            client.send("start", gameId="demo", rounds=10)
            client.wait("log", message="cleaning up")
            self.assertTrue(self.game.thread.is_alive())
            self.assertEqual(self.game.arguments, (10, self.reader))
            run_events = [e for e in client.received if e["type"] in ("progress_reset", "progress", "run")]
            self.assertEqual([e.get("state", e["type"]) for e in run_events],
                             ["idle", "progress_reset", "armed", "running", "progress"])
            self.assertEqual(run_events[-1], {"type": "progress", "label": "成就", "done": 12, "total": 30})
            release.set()
            client.wait("run", state="done", gameId="demo", summary="已复核")
            self.assertFalse(self.game.thread.is_alive())
            client.send("start", gameId="demo", rounds=2)
            client.wait("progress_reset")
            client.wait("run", state="done")
            self.assertEqual(self.game.arguments, (2, self.reader))

    def test_stop_and_invalid_busy_commands(self):
        def play(ctx):
            ctx.stop_event.wait(3)
            ctx.check_stop()

        self.game.play = play
        with self.session() as client:
            client.send("start", gameId="demo", rounds=5)
            client.wait("run", state="running")
            client.send("start", gameId="demo", rounds=5)
            client.wait("log", level="warn")
            client.send("check_update")
            client.wait("log", level="warn")
            client.send("install_update")
            client.wait("log", level="warn")
            client.send("stop")
            client.wait("log", message="已请求停止，等待当前操作安全结束…")
            client.wait("run", state="stopped")
            self.assertFalse(self.game.thread.is_alive())

    def test_shutdown_requests_stop(self):
        stopped = threading.Event()

        def play(ctx):
            if ctx.stop_event.wait(3):
                stopped.set()
            ctx.check_stop()

        self.game.play = play
        with self.session() as client:
            client.send("start", gameId="demo", rounds=5)
            client.wait("run", state="running")
        self.assertTrue(stopped.is_set())
        self.assertFalse(self.game.thread.is_alive())

    def test_error_overrides_early_done(self):
        def play(ctx):
            ctx.set_status(RunState.DONE, "完成")
            raise RuntimeError("cleanup failed")

        self.game.play = play
        with self.session() as client:
            client.send("start", gameId="demo", rounds=5)
            error = client.wait("log", level="error")
            self.assertIn("cleanup failed", error["message"])
            client.wait("run", state="error", summary="RuntimeError: cleanup failed")
            self.assertFalse(self.game.thread.is_alive())
            self.assertFalse(any(e.get("state") == "done" for e in client.received))

    def test_bad_input_is_a_protocol_error(self):
        bad = [b"\xff", b"{", b"null", b"[]", b"{}", b'{"type":[]}', b'{"type":"unknown"}',
               b'{"type":"shutdown","value":NaN}',
               b'{"type":"start"}', b'{"type":"start","gameId":"demo"}',
               b'{"type":"start","gameId":"other","rounds":5}', b'{"type":"start","gameId":[],"rounds":5}']
        for value in (True, 1, 11, 2.0, "5", None):
            bad.append(json.dumps({"type": "start", "gameId": "demo", "rounds": value}).encode())
        for data in bad:
            with self.subTest(data=data):
                stderr = io.StringIO()
                backend = Backend(stdin=io.BytesIO(data + b"\n"), stdout=io.BytesIO(), stderr=stderr, **self.options)
                self.assertEqual(backend.run(), 2)
                self.assertIn("Protocol error", stderr.getvalue())
                self.assertFalse((self.directory / "crash.log").exists())

    def test_window_snapshots_only_on_change(self):
        window = WINDOW
        probes = queue.Queue()

        def probe():
            current = window
            probes.put(current)
            return current

        with self.session(window_prober=probe, window_poll_interval=0.01) as client:
            client.wait("checks", ocr={"state": "ok", "text": "PP-OCRv6 已加载"})
            for _ in range(3):
                self.assertEqual(probes.get(timeout=3), WINDOW)
            window = MISSING
            client.wait("checks", window={"state": "fail", "text": MISSING.message})
            window = WINDOW
            client.wait("checks", window={"state": "ok", "text": WINDOW.message})
            checks = [e for e in client.received if e["type"] == "checks"]
            self.assertEqual([e["window"]["state"] for e in checks], ["ok", "ok", "fail", "ok"])
            self.assertTrue(all(check["admin"]["state"] == "ok" for check in checks))

    def test_ocr_failure_is_reported_and_stops_game(self):
        with self.session(reader_factory=Mock(side_effect=RuntimeError("model is corrupt"))) as client:
            client.wait("checks", ocr={"state": "fail", "text": "加载失败：model is corrupt"})
            client.send("start", gameId="demo", rounds=5)
            stopped = client.wait("run", state="stopped")
            self.assertIn("model is corrupt", stopped["summary"])

    def test_check_update_again_after_latest_then_failure(self):
        checker = Mock(side_effect=[None, updates.UpdateError("连接 GitHub 失败")])
        with self.session(update_checker=checker) as client:
            client.wait("update", state="checking", version=None, canInstall=False)
            client.wait("update", state="latest", version=None, canInstall=False)
            client.send("check_update")
            client.wait("update", state="checking")
            log = client.wait("log", level="error")
            self.assertIn("连接 GitHub 失败", log["message"])
            client.wait("update", state="failed", version=None, canInstall=False)
            self.assertEqual(checker.call_count, 2)

    def test_update_in_progress_and_source_install_are_rejected(self):
        ready = threading.Event()

        def check():
            ready.wait(3)
            return UPDATE

        with self.session(update_checker=check) as client:
            client.wait("update", state="checking")
            client.send("check_update")
            client.wait("log", level="warn")
            ready.set()
            client.wait("update", state="available", version=UPDATE.version, canInstall=False)
            client.send("install_update")
            client.wait("log", level="warn")

    def test_download_then_install_with_client_pid(self):
        download_dir = self.directory / "download"
        installer = download_dir / UPDATE.name
        with (
            patch.object(tempfile, "mkdtemp", return_value=str(download_dir)),
            patch.object(updates, "download_asset", return_value=installer) as download,
            patch.object(updates, "launch_installer") as launch,
            self.session(update_checker=lambda: UPDATE, install_dir_finder=lambda: self.directory) as client,
        ):
            client.wait("update", state="available", version=UPDATE.version, canInstall=True)
            client.send("install_update")
            client.wait("update", state="downloading", version=UPDATE.version, canInstall=False)
            client.wait("update", state="installing", version=UPDATE.version, canInstall=False)
            download.assert_called_once_with(UPDATE, download_dir)
            launch.assert_called_once_with(installer, self.directory, 1234)

    def test_download_failure_cleans_temporary_directory_and_invalidates_offer(self):
        with (
            patch.object(updates, "download_asset", side_effect=updates.UpdateError("校验失败")) as download,
            self.session(update_checker=lambda: UPDATE, install_dir_finder=lambda: self.directory) as client,
        ):
            client.wait("update", state="available")
            client.send("install_update")
            client.wait("update", state="downloading")
            client.wait("log", level="error")
            client.wait("update", state="failed", version=UPDATE.version, canInstall=False)
            self.assertFalse(download.call_args.args[1].exists())
            client.send("install_update")
            client.wait("log", level="warn")
            download.assert_called_once()

    def test_unhandled_error_goes_to_stderr_and_crash_log(self):
        def fail():
            print("startup diagnostics")
            raise RuntimeError("cannot initialize")

        out, err = io.BytesIO(), io.BytesIO()
        with (
            patch.object(sys, "stdout", io.TextIOWrapper(out)),
            patch.object(sys, "stderr", io.TextIOWrapper(err)),
        ):
            self.assertEqual(main([], configure=fail), 1)
            sys.stderr.flush()
            self.assertEqual(out.getvalue(), b"")
            crash = (self.directory / "crash.log").read_text(encoding="utf-8")
            self.assertIn("Traceback", crash)
            self.assertIn("RuntimeError: cannot initialize", crash)
            self.assertEqual(err.getvalue().decode("utf-8").splitlines(), ["startup diagnostics", *crash.splitlines()])

    def test_real_subprocess_hello_and_eof(self):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "zzz_arcade.backend"],
            cwd=ROOT, env=self.env, input=b"", capture_output=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8"))
        events = [json.loads(line) for line in result.stdout.decode("ascii").splitlines()]
        self.assertEqual([e["type"] for e in events[:3]], ["hello", "checks", "run"])
        self.assertEqual([g["id"] for g in events[0]["games"]], ["mach25", "snake", "brigade", "hound"])

    def test_worker_crash_exits_even_with_stdin_open(self):
        code = """
from functools import partial
from zzz_arcade.backend import app, main

def fail():
    raise RuntimeError("update thread failed")

app.Backend = partial(app.Backend, update_checker=fail)
raise SystemExit(main())
"""
        with subprocess.Popen(
            [sys.executable, "-B", "-c", code], cwd=ROOT, env=self.env,
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        ) as process:
            self.assertEqual(process.wait(timeout=15), 1)
            diagnostics = process.stderr.read().decode("utf-8")
        self.assertIn("RuntimeError: update thread failed", diagnostics)
        crash = (self.directory / "zzz-arcade/crash.log").read_text(encoding="utf-8")
        self.assertEqual(crash.splitlines(), diagnostics.splitlines())

    def test_python_and_client_versions_match(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        client = json.loads((ROOT / "client/package.json").read_text(encoding="utf-8"))
        self.assertEqual(project["project"]["version"], __version__)
        self.assertEqual(client["version"], __version__)


if __name__ == "__main__":
    unittest.main()

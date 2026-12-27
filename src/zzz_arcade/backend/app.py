"""Handles client commands, pre-run checks, the game thread and client updates."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path
import queue
import shutil
import sys
import tempfile
import threading
from time import monotonic
from typing import BinaryIO, TextIO

from zzz_arcade import APP_NAME, __version__, paths, updates
from zzz_arcade.backend.protocol import EventWriter, ProtocolError, game_info, parse_command
from zzz_arcade.core.capture import WindowStatus, probe_game_window
from zzz_arcade.core.game_base import ArcadeGame
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.core.win32_input import is_admin
from zzz_arcade.games.registry import get_games
from zzz_arcade.i18n import tr


class Backend:
    """The main loop handles commands and thread callbacks in order; blocking pipe reads, model
    loading and updates run in the background.
    """

    def __init__(
        self,
        *,
        stdin: BinaryIO,
        stdout: BinaryIO,
        stderr: TextIO | None = None,
        games: list[ArcadeGame] | None = None,
        reader_factory: Callable[[], Reader] = Reader,
        window_prober: Callable[[], WindowStatus] = probe_game_window,
        admin_checker: Callable[[], bool] = is_admin,
        update_checker: Callable[[], updates.ReleaseAsset | None] = updates.check_for_update,
        install_dir_finder: Callable[[], Path | None] = updates.installed_app_directory,
        client_pid: int | None = None,
        window_poll_interval: float = 2.0,
    ):
        self._stdin = stdin
        self._send = EventWriter(stdout).send
        self._stderr = sys.stderr if stderr is None else stderr
        self._games = {g.meta.id: g for g in (get_games() if games is None else games)}
        self._reader_factory = reader_factory
        self._window_prober = window_prober
        self._admin_checker = admin_checker
        self._update_checker = update_checker
        self._install_dir = install_dir_finder()
        self._client_pid = client_pid
        self._window_poll_interval = window_poll_interval

        self._pending: queue.SimpleQueue[Callable[[], None] | Exception | None] = queue.SimpleQueue()
        self._checks: dict[str, dict[str, str]] = {}
        self._reader_ready = threading.Event()
        self._reader: Reader | None = None
        self._ctx: RunContext | None = None
        self._worker: threading.Thread | None = None
        self._update_busy = False
        self._asset: updates.ReleaseAsset | None = None

    def run(self) -> int:
        directory = paths.log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "session.log").open("w", encoding="utf-8", buffering=1) as self._session:
            self._send("hello", protocol=1, version=__version__, logDir=str(directory),
                       games=[game_info(g.meta) for g in self._games.values()])
            admin = self._admin_checker()
            self._checks["admin"] = {
                "state": "ok" if admin else "fail",
                "text": tr("已获取") if admin else tr("未获取，请右键以管理员身份运行"),
            }
            self._checks["ocr"] = {"state": "loading", "text": tr("加载中")}
            self._refresh_window()
            self._send("run", state="idle", gameId=None, summary=tr("等待启动"))
            self._log(tr("正在加载本地 OCR 模型（PP-OCRv6）…"))
            preload = self._spawn("ocr-preload", self._load_reader)
            try:
                self._check_update()
                self._spawn("commands", self._read_commands)
                self._loop()
            except ProtocolError as exc:
                print(f"Protocol error: {exc}", file=self._stderr, flush=True)
                return 2
            finally:
                deadline = monotonic() + 1.5
                if self._ctx is not None:
                    self._ctx.request_stop()
                    self._worker.join(timeout=1.5)
                # On an immediate EOF, ONNX Runtime may still be creating native threads. This
                # shares the shutdown deadline with the game.
                preload.join(timeout=max(0, deadline - monotonic()))
        return 0

    def _spawn(self, name: str, task: Callable[[], None]) -> threading.Thread:
        def run() -> None:
            try:
                task()
            except Exception as exc:
                # An unhandled thread exception must also make the process exit with 1 and save the
                # traceback.
                self._pending.put(exc)

        thread = threading.Thread(target=run, name=name, daemon=True)
        thread.start()
        return thread

    def _loop(self) -> None:
        deadline = monotonic() + self._window_poll_interval
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                self._refresh_window()
                deadline = monotonic() + self._window_poll_interval
                continue
            try:
                action = self._pending.get(timeout=remaining)
            except queue.Empty:
                continue
            if action is None:
                return
            if isinstance(action, Exception):
                raise action
            action()

    def _read_commands(self) -> None:
        for line in self._stdin:
            command = parse_command(line, self._games)
            if command["type"] == "shutdown":
                break
            self._pending.put(partial(self._handle, command))
        self._pending.put(None)

    def _handle(self, command: dict) -> None:
        kind = command["type"]
        if kind == "stop":
            if self._ctx is not None:
                self._ctx.request_stop()
                self._log(tr("已请求停止，等待当前操作安全结束…"))
        elif self._ctx is not None:
            self._log(tr("游戏正在运行，已忽略 {kind} 命令。", kind=kind), "warn")
        elif kind == "start":
            self._start(self._games[command["gameId"]], command["rounds"])
        elif self._update_busy:
            self._log(tr("更新任务正在进行中，请稍后再试。"), "warn")
        elif kind == "check_update":
            self._check_update()
        elif self._asset is None or self._install_dir is None:
            self._log(tr("当前没有可自动安装的更新。"), "warn")
        else:
            self._install_update(self._asset, self._install_dir)

    def _log(self, message: str, level: str = "info") -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self._session.write(f"{timestamp} [{level}] {message}\n")
        self._send("log", time=timestamp, level=level, message=message)

    def _refresh_window(self) -> None:
        status = self._window_prober()
        window = {"state": "ok" if status.valid else "fail", "text": status.message}
        if self._checks.get("window") != window:
            self._checks["window"] = window
            self._send("checks", **self._checks)

    def _load_reader(self) -> None:
        try:
            self._reader = self._reader_factory()
        except Exception as exc:
            self._pending.put(partial(self._reader_loaded, str(exc)))
        else:
            self._pending.put(partial(self._reader_loaded, None))

    def _reader_loaded(self, error: str | None) -> None:
        if error is None:
            self._checks["ocr"] = {"state": "ok", "text": tr("PP-OCRv6 已加载")}
            self._log(tr("本地 OCR 模型加载完成。"))
        else:
            self._checks["ocr"] = {"state": "fail", "text": tr("加载失败：{error}", error=error)}
            self._log(tr("本地 OCR 模型加载失败：{error}", error=error), "error")
        self._send("checks", **self._checks)
        self._reader_ready.set()

    def _start(self, game: ArcadeGame, rounds: int) -> None:
        game_id = game.meta.id
        terminal = (RunState.DONE, tr("运行结束"))

        def status(state: RunState, summary: str) -> None:
            nonlocal terminal
            if state in (RunState.DONE, RunState.STOPPED, RunState.ERROR):
                terminal = (state, summary)
            else:
                self._pending.put(partial(self._send, "run", state=state.name.lower(),
                                          gameId=game_id, summary=summary))

        ctx = RunContext(
            on_log=lambda msg: self._pending.put(partial(self._log, msg)),
            on_status=status,
            on_progress=lambda label, done, total: self._pending.put(
                partial(self._send, "progress", label=label, done=done, total=total)
            ),
        )

        def play() -> None:
            try:
                while not self._reader_ready.wait(0.05):
                    ctx.check_stop()
                ctx.check_stop()
                if self._reader is None:
                    raise Stop(tr("OCR 模型未就绪：{reason}", reason=self._checks["ocr"]["text"]))
                game.run(ctx, rounds, self._reader)
            except Stop as exc:
                self._pending.put(partial(self._log, tr("停止：{reason}", reason=exc), "warn"))
                status(RunState.STOPPED, str(exc))
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                self._pending.put(partial(self._log, tr("异常：{detail}", detail=detail), "error"))
                status(RunState.ERROR, detail)
            self._pending.put(partial(self._finish, game_id, *terminal))

        self._ctx = ctx
        self._send("progress_reset")
        self._send("run", state="armed", gameId=game_id,
                   summary=tr("准备启动 {game}（最多 {rounds} 局）…", game=tr(game.meta.name), rounds=rounds))
        self._worker = self._spawn(f"game-{game_id}", play)

    def _finish(self, game_id: str, state: RunState, summary: str) -> None:
        # A new run is allowed only after the final state. Even if the game reports completion
        # early, wait for cleanup and for the thread to exit.
        self._worker.join()
        self._worker = None
        self._ctx = None
        self._send("run", state=state.name.lower(), gameId=game_id, summary=summary)

    def _update(self, state: str, message: str, asset: updates.ReleaseAsset | None = None) -> None:
        self._update_busy = state in ("checking", "downloading", "installing")
        self._asset = asset if state == "available" else None
        self._send("update", state=state, message=message, version=asset.version if asset else None,
                   canInstall=self._asset is not None and self._install_dir is not None)

    def _check_update(self) -> None:
        def check() -> None:
            try:
                asset = self._update_checker()
            except (updates.UpdateError, ValueError) as exc:
                self._pending.put(partial(self._update_failed, tr("检查更新失败"), str(exc), None))
            else:
                self._pending.put(partial(self._checked, asset))

        self._update("checking", tr("正在检查更新…"))
        self._spawn("update-check", check)

    def _checked(self, asset: updates.ReleaseAsset | None) -> None:
        if asset is None:
            self._update("latest", tr("已是最新"))
            return
        message = tr("发现新版本 v{version}", version=asset.version)
        self._update("available", message, asset)
        if self._install_dir is None:
            self._log(tr("{message}，一键更新仅支持安装版。", message=message))
        else:
            self._log(tr("{message}，安装完成后会自动重启。", message=message))

    def _install_update(self, asset: updates.ReleaseAsset, install_dir: Path) -> None:
        def download() -> None:
            try:
                directory = Path(tempfile.mkdtemp(prefix="zzz-arcade-update-"))
                try:
                    installer = updates.download_asset(asset, directory)
                except Exception:
                    shutil.rmtree(directory)
                    raise
            except (updates.UpdateError, OSError) as exc:
                self._pending.put(partial(self._update_failed, tr("下载更新失败"), str(exc), asset))
            else:
                self._pending.put(partial(launch, installer))

        def launch(installer: Path) -> None:
            try:
                updates.launch_installer(installer, install_dir, self._client_pid)
            except (updates.UpdateError, OSError) as exc:
                shutil.rmtree(installer.parent)
                self._update_failed(tr("启动安装程序失败"), str(exc), asset)
                return
            self._log(tr("安装包校验通过，安装完成后会自动重启。"))
            self._update("installing", tr("正在安装更新…"), asset)

        self._update("downloading", tr("正在下载 v{version} 并校验 SHA-256…", version=asset.version), asset)
        self._spawn("update-download", download)

    def _update_failed(self, message: str, detail: str, asset: updates.ReleaseAsset | None) -> None:
        reason = tr("{message}：{detail}", message=message, detail=detail)
        self._log(reason, "error")
        summary = reason.partition("\n")[0]
        self._update("failed", summary if len(summary) <= 80 else summary[:79] + "…", asset)


def run_preflight_check(output: TextIO) -> int:
    """Check the model, segment table, rollout libraries, privileges and window detection; called by
    the build script.
    """
    from zzz_arcade.games.mach25.course import SEGMENTS
    from zzz_arcade.games.snake.planner import Planner

    Planner().close()
    reader = Reader()
    games = get_games()
    window = probe_game_window()
    print(f"{APP_NAME} v{__version__}", file=output)
    print(f"Registered games: {', '.join(g.meta.name for g in games)}", file=output)
    print(f"Local OCR: model loaded, {len(reader.alphabet)} characters in the dictionary", file=output)
    print(f"Mach 25 segment table: {len(SEGMENTS)} segments", file=output)
    print("Snake Duel rollout library: loaded", file=output)
    print(f"Window: {window.message}", file=output)
    print(f"Administrator rights: {'yes' if is_admin() else 'no'}", file=output)
    print(f"Install directory: {updates.installed_app_directory() or 'not an installed copy (no one-click updates)'}", file=output)
    return 0

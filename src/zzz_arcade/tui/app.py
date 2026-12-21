"""「绝区零电玩店」极简纯白浅色 TUI 主应用与命令行入口。"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
import shutil
import tempfile
import threading

from rich.cells import cell_len
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Button, Label, ListItem, ListView, RichLog, Static

from zzz_arcade import APP_NAME, __version__, updates
from zzz_arcade.core.capture import WindowStatus, probe_game_window
from zzz_arcade.core.game_base import ArcadeGame
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.core.win32_input import is_admin, set_dpi_aware
from zzz_arcade.games.registry import get_games
from zzz_arcade.tui.theme import (
    ACCENT,
    APP_CSS,
    ARCADE_LIGHT_THEME,
    ERROR,
    FAINT,
    HAIRLINE,
    INK,
    MUTED,
    SUCCESS,
    WARNING,
    WHITE,
)

WINDOW_POLL_SECONDS = 2.0
KEY_WIDTH = 10  # 与样式表「本次运行」卡片 .key 宽度一致
ROUNDS_STEP = 5

STATE_CLASSES = {
    RunState.IDLE: "-idle",
    RunState.ARMED: "-armed",
    RunState.RUNNING: "-running",
    RunState.DONE: "-done",
    RunState.STOPPED: "-stopped",
    RunState.ERROR: "-error",
}

STEPS = ("Enter 启动待命", "切到游戏按 F9", "F10 或切窗即停")

CHECK_MARKS = {
    "ok": ("✓", SUCCESS, INK),
    "fail": ("✗", ERROR, ERROR),
    "wait": ("…", WARNING, WARNING),
    "info": ("·", FAINT, MUTED),
}


class FlatButton(Button, can_focus=False):
    """只响应鼠标点击的扁平按钮；键盘操作统一走快捷键，Enter 不会落到按钮上。"""


class ProgressLine(Widget):
    """一行进度：标签 + 随宽度伸缩的进度条 + 计数。"""

    DEFAULT_CSS = "ProgressLine { height: 1; }"

    def __init__(self, label: str, done: int, total: int) -> None:
        super().__init__()
        self.label = label
        self.done = done
        self.total = total

    def set_value(self, done: int, total: int) -> None:
        self.done = done
        self.total = total
        self.refresh()

    def render(self) -> Text:
        count = f" {self.done}/{self.total}"
        bar_width = max(self.size.width - KEY_WIDTH - len(count), 1)
        filled = bar_width * self.done // self.total
        return Text.assemble(
            (self.label + " " * (KEY_WIDTH - cell_len(self.label)), MUTED),
            ("━" * filled, SUCCESS if self.done >= self.total else INK),
            ("━" * (bar_width - filled), HAIRLINE),
            (count, f"bold {INK}"),
        )


class StepGuide(Widget):
    """三步操作引导，高亮当前一步；宽度不足时只显示当前一步。"""

    DEFAULT_CSS = "StepGuide { height: 1; }"

    def __init__(self, *, id: str) -> None:
        super().__init__(id=id)
        self.active = 0

    def set_active(self, index: int) -> None:
        self.active = index
        self.refresh()

    def _chip(self, index: int) -> tuple[str, str]:
        if index == self.active:
            return f" {index + 1} {STEPS[index]} ", f"bold {WHITE} on {INK}"
        return f"{index + 1} {STEPS[index]}", FAINT

    def render(self) -> Text:
        full = Text()
        for index in range(len(STEPS)):
            if index:
                full.append("  ›  ", style=FAINT)
            full.append(*self._chip(index))
        if full.cell_len <= self.size.width:
            return full
        return Text.assemble(self._chip(self.active), (f"  第 {self.active + 1}/{len(STEPS)} 步", FAINT))


class ArcadeApp(App[None]):
    """绝区零电玩店 —— 极简纯白浅色终端界面。"""

    TITLE = APP_NAME
    CSS = APP_CSS
    ENABLE_COMMAND_PALETTE = False
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (120, "-wide")]
    BINDINGS = [
        # priority：Enter 在任何焦点下都只表示启动/停止，不会被列表或按钮截走
        Binding("enter", "toggle_run", "启动/停止", priority=True),
        Binding("escape", "stop_run", "停止"),
        Binding("plus,equals_sign", "inc_rounds", "增加局数"),
        Binding("minus", "dec_rounds", "减少局数"),
        Binding("u", "update", "检查更新"),
        Binding("q", "quit_app", "退出"),
    ]

    def __init__(
        self,
        *,
        games: list[ArcadeGame] | None = None,
        reader_factory: Callable[[], Reader] = Reader,
        window_prober: Callable[[], WindowStatus] = probe_game_window,
        admin_checker: Callable[[], bool] = is_admin,
        update_checker: Callable[[], updates.ReleaseAsset | None] = updates.check_for_update,
        install_dir_finder: Callable[[], Path | None] = updates.installed_app_directory,
        auto_load_ocr: bool = True,
    ):
        super().__init__()
        # 样式表引用了主题自定义变量，必须在解析 CSS 之前注册并启用主题
        self.register_theme(ARCADE_LIGHT_THEME)
        self.theme = ARCADE_LIGHT_THEME.name
        self.games = games if games is not None else get_games()
        self._reader_factory = reader_factory
        self._window_prober = window_prober
        self._admin_checker = admin_checker
        self._update_checker = update_checker
        self._install_dir = install_dir_finder()
        self._auto_load_ocr = auto_load_ocr

        self.selected_index = 0
        self.rounds_map: dict[str, int] = {g.meta.id: g.meta.default_rounds for g in self.games}
        self.state = RunState.IDLE
        self.status_summary = "等待启动"

        self._reader: Reader | None = None
        self._reader_error: str | None = None
        self._reader_ready = threading.Event()
        self._ctx: RunContext | None = None
        self._worker: threading.Thread | None = None
        self._task_running = False
        self._progress_lines: dict[str, ProgressLine] = {}

        self._update_job: str | None = None  # "check" | "download"
        self._update_asset: updates.ReleaseAsset | None = None
        self._update_note = Text("")

    @property
    def current_game(self) -> ArcadeGame:
        return self.games[self.selected_index]

    @property
    def task_running(self) -> bool:
        return self._task_running

    # ── 布局 ──────────────────────────────────────────────

    def compose(self) -> ComposeResult:
        with Horizontal(id="header"):
            yield Static(APP_NAME, id="brand")
            yield Static("", id="version")
        yield Static("", id="keybar")

        with Horizontal(id="body"):
            with Vertical(id="sidebar"):
                yield Static("电玩项目", classes="section-label")
                yield ListView(
                    *[ListItem(Label(g.meta.name), id=f"game-item-{g.meta.id}") for g in self.games],
                    id="game-list",
                )
                yield Static(f"共 {len(self.games)} 项", id="sidebar-count")

            with Vertical(id="main"):
                with Horizontal(id="title-row"):
                    yield Static("", id="game-title")
                    yield Static("", id="summary")
                    yield Static("", id="state-pill")
                yield Static("", id="game-subtitle")

                with Horizontal(id="cards"):
                    with Vertical(id="check-card", classes="card") as card:
                        card.border_title = "运行前检查"
                        yield self._check_row("admin", "管理员权限")
                        yield self._check_row("ocr", "OCR 模型")
                        yield self._check_row("window", "游戏窗口")
                        yield self._check_row("pages", "起始页面")
                    with Vertical(id="run-card", classes="card") as card:
                        card.border_title = "本次运行"
                        with Vertical(id="progress-box"):
                            yield Static("启动后显示进度", id="progress-empty")
                        with Horizontal(id="rounds-row"):
                            yield Static("局数上限", classes="key")
                            yield FlatButton("-", id="btn-dec", classes="flat mini")
                            yield Static("", id="rounds-value")
                            yield FlatButton("+", id="btn-inc", classes="flat mini")
                            yield Static("", id="rounds-range")

                with Horizontal(id="actions"):
                    yield FlatButton("", id="btn-toggle", classes="flat")
                    yield StepGuide(id="steps")

                log = RichLog(id="log-view", markup=False, wrap=True, max_lines=2000)
                log.border_title = "运行记录"
                yield log

    @staticmethod
    def _check_row(name: str, key: str) -> Horizontal:
        return Horizontal(
            Static("", id=f"{name}-mark", classes="mark"),
            Static(key, classes="key"),
            Static("", id=f"{name}-value", classes="val"),
            classes="row",
        )

    def on_mount(self) -> None:
        self.query_one("#game-list", ListView).index = 0
        self._render_game()
        self._render_state()
        self._render_checks()
        self._refresh_window()
        self.set_interval(WINDOW_POLL_SECONDS, self._refresh_window)
        self.append_log(f"{APP_NAME} v{__version__} 已就绪。")
        if self._auto_load_ocr:
            self._start_ocr_preload()
        else:
            self._reader_ready.set()
            self._render_checks()
        self._start_update_check()

    # ── 渲染 ──────────────────────────────────────────────

    def _render_game(self) -> None:
        meta = self.current_game.meta
        self.query_one("#game-title", Static).update(meta.name)
        self.query_one("#game-subtitle", Static).update(meta.subtitle)
        self._set_check("pages", "info", meta.supported_pages)
        self._render_rounds()

    def _render_rounds(self) -> None:
        meta = self.current_game.meta
        self.query_one("#rounds-value", Static).update(f"{self.rounds_map[meta.id]} 局")
        self.query_one("#rounds-range", Static).update(f"{meta.min_rounds}–{meta.max_rounds}")

    def _render_state(self) -> None:
        running = self.task_running
        pill = self.query_one("#state-pill", Static)
        pill.update(f"● {self.state.value}")
        pill.set_classes(STATE_CLASSES[self.state])
        self.query_one("#summary", Static).update(Text(self.status_summary))

        btn = self.query_one("#btn-toggle", Button)
        btn.label = "停止运行" if running else "启动待命"
        btn.set_class(running, "-stop")
        self.query_one("#btn-dec", Button).disabled = running
        self.query_one("#btn-inc", Button).disabled = running
        self.query_one("#game-list", ListView).disabled = running

        if not running:
            step = 0
        elif self.state == RunState.RUNNING:
            step = 2
        else:
            step = 1
        self.query_one("#steps", StepGuide).set_active(step)
        self._render_keybar()

    def _render_keybar(self) -> None:
        if self.task_running:
            items = [("Enter/Esc", "停止运行")]
        else:
            items = [("Enter", "启动待命"), ("+/-", "局数上限"), ("↑↓", "切换项目")]
            if self.check_action("update", ()):
                items.append(("U", "立即更新" if self._update_asset is not None else "检查更新"))
        items.append(("Q", "退出"))
        text = Text()
        for index, (key, desc) in enumerate(items):
            if index:
                text.append("    ")
            text.append(key, style=f"bold {INK}")
            text.append(f" {desc}", style=MUTED)
        self.query_one("#keybar", Static).update(text)

    def _render_header(self) -> None:
        text = Text(f"v{__version__}", style=FAINT)
        if self._update_note.plain:
            text.append("  ·  ", style=FAINT)
            text.append_text(self._update_note)
        self.query_one("#version", Static).update(text)

    def _set_check(self, name: str, mark: str, value: str) -> None:
        symbol, mark_color, value_color = CHECK_MARKS[mark]
        self.query_one(f"#{name}-mark", Static).update(Text(symbol, style=f"bold {mark_color}"))
        self.query_one(f"#{name}-value", Static).update(Text(value, style=value_color))

    def _render_checks(self) -> None:
        if self._admin_checker():
            self._set_check("admin", "ok", "已获取")
        else:
            self._set_check("admin", "fail", "未获取，请右键以管理员身份运行")
        if self._reader is not None:
            self._set_check("ocr", "ok", "PP-OCRv6 已加载")
        elif self._reader_error is not None:
            self._set_check("ocr", "fail", f"加载失败：{self._reader_error}")
        elif not self._reader_ready.is_set():
            self._set_check("ocr", "wait", "加载中")
        else:
            self._set_check("ocr", "info", "启动时加载")

    def _refresh_window(self) -> None:
        ws = self._window_prober()
        self._set_check("window", "ok" if ws.valid else "fail", ws.message)

    def append_log(self, message: str, color: str = INK) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.query_one("#log-view", RichLog).write(Text.assemble((ts, FAINT), "  ", (message, color)))

    def _set_status(self, state: RunState, summary: str) -> None:
        self.state = state
        self.status_summary = summary
        self._render_state()

    def _set_progress(self, label: str, done: int, total: int) -> None:
        line = self._progress_lines.get(label)
        if line is None:
            line = self._progress_lines[label] = ProgressLine(label, done, total)
            self.query_one("#progress-box", Vertical).mount(line)
            self.query_one("#progress-empty", Static).display = False
        else:
            line.set_value(done, total)

    def _reset_progress(self) -> None:
        for line in self._progress_lines.values():
            line.remove()
        self._progress_lines.clear()
        self.query_one("#progress-empty", Static).display = True

    # ── 后台任务 ──────────────────────────────────────────

    def _call_ui(self, fn, *args) -> None:
        try:
            self.call_from_thread(fn, *args)
        except RuntimeError:
            # 退出过程中后台线程仍可能回调，此时界面已不存在
            pass

    def _start_ocr_preload(self) -> None:
        self.append_log("正在加载本地 OCR 模型（PP-OCRv6）…")

        def loader() -> None:
            try:
                self._reader = self._reader_factory()
            except Exception as exc:
                self._reader_error = str(exc)
                self._call_ui(self.append_log, f"本地 OCR 模型加载失败：{exc}", ERROR)
            else:
                self._call_ui(self.append_log, "本地 OCR 模型加载完成。")
            finally:
                self._reader_ready.set()
                self._call_ui(self._render_checks)

        threading.Thread(target=loader, name="ocr-preload", daemon=True).start()

    def _start_selected_game(self) -> None:
        game = self.current_game
        rounds = self.rounds_map[game.meta.id]
        last_state = [RunState.ARMED]

        def on_status(st: RunState, text: str) -> None:
            last_state[0] = st
            self._call_ui(self._set_status, st, text)

        ctx = RunContext(
            on_log=lambda msg: self._call_ui(self.append_log, msg),
            on_status=on_status,
            on_progress=lambda label, done, total: self._call_ui(self._set_progress, label, done, total),
        )
        self._ctx = ctx
        self._task_running = True
        self._reset_progress()
        self._set_status(RunState.ARMED, f"准备启动 {game.meta.name}（最多 {rounds} 局）…")

        def runner() -> None:
            try:
                if not self._reader_ready.is_set():
                    ctx.set_status(RunState.ARMED, "等待本地 OCR 模型加载完成…")
                    self._reader_ready.wait()
                if self._reader is None:
                    if self._reader_error:
                        raise Stop(f"OCR 模型未就绪：{self._reader_error}")
                    self._reader = self._reader_factory()
                    self._call_ui(self._render_checks)
                game.run(ctx, rounds, self._reader)
                if last_state[0] != RunState.DONE:
                    ctx.set_status(RunState.DONE, "运行结束")
            except Stop as exc:
                self._call_ui(self.append_log, f"停止：{exc}", WARNING)
                ctx.set_status(RunState.STOPPED, str(exc))
            except Exception as exc:
                self._call_ui(self.append_log, f"异常：{type(exc).__name__}: {exc}", ERROR)
                ctx.set_status(RunState.ERROR, f"{type(exc).__name__}: {exc}")
            finally:
                self._call_ui(self._on_worker_finished)

        self._worker = threading.Thread(target=runner, name=f"game-{game.meta.id}", daemon=True)
        self._worker.start()

    def _on_worker_finished(self) -> None:
        self._task_running = False
        self._render_state()
        self._refresh_window()
        self.query_one("#game-list", ListView).focus()

    # ── 客户端更新 ────────────────────────────────────────

    def _set_update_note(self, message: str, color: str) -> None:
        self._update_note = Text(message, style=color)
        self._render_header()
        self._render_keybar()

    def _start_update_check(self) -> None:
        self._update_job = "check"
        self._update_asset = None
        self._set_update_note("正在检查更新…", FAINT)

        def job() -> None:
            try:
                asset = self._update_checker()
            except (updates.UpdateError, ValueError, OSError) as exc:
                self._call_ui(self._on_update_checked, None, str(exc))
            else:
                self._call_ui(self._on_update_checked, asset, None)

        threading.Thread(target=job, name="update-check", daemon=True).start()

    def _on_update_checked(self, asset: updates.ReleaseAsset | None, error: str | None) -> None:
        self._update_job = None
        self._update_asset = asset
        if error is not None:
            self._set_update_note("检查更新失败", WARNING)
            self.append_log(f"检查更新失败：{error}", WARNING)
        elif asset is None:
            self._set_update_note("已是最新", FAINT)
        elif self._install_dir is None:
            self._set_update_note(f"新版本 v{asset.version}", ACCENT)
            self.append_log(f"发现新版本 v{asset.version}；一键更新仅支持安装版，当前无法自动安装。", ACCENT)
        else:
            self._set_update_note(f"新版本 v{asset.version} · 按 U 更新", ACCENT)
            self.append_log(
                f"发现新版本 v{asset.version}：按 U 下载并安装，程序会先关闭，安装完成后自动重启。", ACCENT
            )

    def _start_update_install(self) -> None:
        asset = self._update_asset
        install_dir = self._install_dir
        try:
            temp = Path(tempfile.mkdtemp(prefix="zzz-arcade-update-"))
        except OSError as exc:
            self.append_log(f"无法创建更新下载目录：{exc}", ERROR)
            return
        self._update_job = "download"
        self._set_update_note(f"正在下载 v{asset.version}…", ACCENT)
        self.append_log(f"正在下载 v{asset.version} 安装包并校验 SHA-256…")

        def job() -> None:
            try:
                installer = updates.download_asset(asset, temp)
            except (updates.UpdateError, OSError) as exc:
                shutil.rmtree(temp)
                self._call_ui(self._on_update_failed, str(exc))
            else:
                self._call_ui(self._launch_installer, installer, install_dir)

        threading.Thread(target=job, name="update-download", daemon=True).start()

    def _launch_installer(self, installer: Path, install_dir: Path) -> None:
        try:
            updates.launch_installer(installer, install_dir)
        except (updates.UpdateError, OSError) as exc:
            shutil.rmtree(installer.parent)
            self._on_update_failed(str(exc))
            return
        self.append_log("安装包校验通过，正在关闭程序，安装完成后会自动重启。")
        self.exit()

    def _on_update_failed(self, error: str) -> None:
        self._update_job = None
        self._set_update_note("更新失败", ERROR)
        self.append_log(f"更新失败：{error}", ERROR)

    # ── 交互 ──────────────────────────────────────────────

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in ("inc_rounds", "dec_rounds"):
            return not self.task_running
        if action == "stop_run":
            return self.task_running
        if action == "update":
            if self.task_running or self._update_job is not None:
                return False
            return self._update_asset is None or self._install_dir is not None
        return True

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        self.selected_index = event.list_view.index
        self._render_game()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-toggle":
            self.action_toggle_run()
        elif bid == "btn-inc":
            self.action_inc_rounds()
        elif bid == "btn-dec":
            self.action_dec_rounds()

    def _adjust_rounds(self, delta: int) -> None:
        meta = self.current_game.meta
        cur = self.rounds_map[meta.id]
        self.rounds_map[meta.id] = max(meta.min_rounds, min(meta.max_rounds, cur + delta))
        self._render_rounds()

    def action_inc_rounds(self) -> None:
        self._adjust_rounds(ROUNDS_STEP)

    def action_dec_rounds(self) -> None:
        self._adjust_rounds(-ROUNDS_STEP)

    def action_toggle_run(self) -> None:
        if self.task_running:
            self.action_stop_run()
        else:
            self._start_selected_game()

    def action_stop_run(self) -> None:
        self._ctx.request_stop()
        self.append_log("已请求停止，等待当前操作安全结束…")

    def action_update(self) -> None:
        if self._update_asset is None:
            self._start_update_check()
        else:
            self._start_update_install()

    def action_quit_app(self) -> None:
        if self._ctx is not None:
            self._ctx.request_stop()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self.exit()


def run_preflight_check() -> int:
    """无交互预检：验证模型加载、25 马赫片段表、权限与窗口探测均可正常执行。"""
    from zzz_arcade.games.mach25.course import SEGMENTS

    reader = Reader()
    games = get_games()
    ws = probe_game_window()
    app = ArcadeApp(games=games, auto_load_ocr=False)
    print(f"{APP_NAME} v{__version__}")
    print(f"已注册游戏: {', '.join(g.meta.name for g in games)}")
    print(f"本地 OCR: 字典 {len(reader.alphabet)} 字，模型加载正常")
    print(f"25 马赫片段表: {len(SEGMENTS)} 段")
    print(f"TUI 主题: {ARCADE_LIGHT_THEME.name} (light={not ARCADE_LIGHT_THEME.dark}, bg={ARCADE_LIGHT_THEME.background})")
    print(f"窗口状态: {ws.message}")
    print(f"管理员权限: {'是' if is_admin() else '否'}")
    print(f"安装目录: {updates.installed_app_directory() or '未从安装版运行（不支持一键更新）'}")
    assert app.TITLE == APP_NAME
    return 0


def main(argv: list[str] | None = None) -> int:
    set_dpi_aware()
    parser = argparse.ArgumentParser(prog="zzz-arcade", description=f"{APP_NAME} Windows 极简 TUI")
    parser.add_argument("--version", action="store_true", help="输出版本号并退出")
    parser.add_argument("--check", action="store_true", help="执行环境与模型预检并退出")
    args = parser.parse_args(argv)
    if args.version:
        print(f"{APP_NAME} {__version__}")
        return 0
    if args.check:
        return run_preflight_check()
    ArcadeApp().run()
    return 0

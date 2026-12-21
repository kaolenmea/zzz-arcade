"""「绝区零电玩店」极简纯白浅色 TUI 主应用与命令行入口。"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime
import sys
import threading

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Label, ListItem, ListView, RichLog, Rule, Static

from zzz_arcade import APP_NAME, __version__
from zzz_arcade.core.capture import WindowStatus, probe_game_window
from zzz_arcade.core.game_base import ArcadeGame
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.core.win32_input import is_admin, set_dpi_aware
from zzz_arcade.games.registry import get_games
from zzz_arcade.tui.theme import APP_CSS, ARCADE_LIGHT_THEME, STATE_COLORS


class ArcadeApp(App[None]):
    """绝区零电玩店 —— 极简纯白浅色终端界面。"""

    TITLE = APP_NAME
    CSS = APP_CSS
    BINDINGS = [
        Binding("enter", "toggle_run", "启动/停止", show=False),
        Binding("escape", "stop_run", "停止", show=False),
        Binding("plus", "inc_rounds", "增加局数", show=False),
        Binding("equals_sign", "inc_rounds", "增加局数", show=False),
        Binding("minus", "dec_rounds", "减少局数", show=False),
        Binding("r", "refresh_window", "刷新窗口", show=False),
        Binding("q", "quit_app", "退出", show=False),
    ]

    def __init__(
        self,
        *,
        games: list[ArcadeGame] | None = None,
        reader_factory: Callable[[], Reader] = Reader,
        window_prober: Callable[[], WindowStatus] = probe_game_window,
        admin_checker: Callable[[], bool] = is_admin,
        auto_load_ocr: bool = True,
    ):
        super().__init__()
        self.games = games if games is not None else get_games()
        self._reader_factory = reader_factory
        self._window_prober = window_prober
        self._admin_checker = admin_checker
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

    @property
    def current_game(self) -> ArcadeGame:
        return self.games[self.selected_index]

    @property
    def task_running(self) -> bool:
        return self._task_running

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static(APP_NAME, id="brand")
            yield Static(self._meta_badge_text(), id="meta-badge")

        with Horizontal(id="body"):
            with Vertical(id="sidebar"):
                yield Static("电玩项目", classes="section-label")
                yield ListView(
                    *[
                        ListItem(
                            Label(self._sidebar_label(i, g)),
                            id=f"game-item-{g.meta.id}",
                        )
                        for i, g in enumerate(self.games)
                    ],
                    id="game-list",
                )
                yield Static(f"共 {len(self.games)} 项", id="sidebar-count")

            with Vertical(id="workspace"):
                yield Static("", id="game-title")
                yield Static("", id="game-subtitle")
                yield Rule(classes="hairline")

                with Horizontal(classes="kv-row"):
                    yield Static("状态", classes="kv-key")
                    yield Static("", id="status-value", classes="kv-val")
                with Horizontal(classes="kv-row"):
                    yield Static("游戏窗口", classes="kv-key")
                    yield Static("", id="window-value", classes="kv-val")
                with Horizontal(id="rounds-row"):
                    yield Static("局数上限", classes="kv-key")
                    yield Button("-", id="btn-dec", classes="mini-btn")
                    yield Static("", id="rounds-value")
                    yield Button("+", id="btn-inc", classes="mini-btn")
                    yield Static("", id="rounds-hint")
                with Horizontal(classes="kv-row"):
                    yield Static("热键控制", classes="kv-key")
                    yield Static("F9 开始 · F10 停止 · 切窗停止", classes="kv-val")
                with Horizontal(classes="kv-row"):
                    yield Static("支持页面", classes="kv-key")
                    yield Static("", id="pages-value", classes="kv-val")

                with Horizontal(id="actions"):
                    yield Button("启动待命", id="btn-toggle")
                    yield Button("刷新窗口", id="btn-refresh")

                yield Static("运行记录", id="log-header")
                yield Rule(classes="hairline")
                yield RichLog(id="log-view", highlight=False, markup=True, wrap=True, auto_scroll=True)

        yield Static(
            "↑↓ 切换   Enter 启动/停止   +/- 局数   R 检测窗口   Q 退出",
            id="footer-bar",
        )

    def on_mount(self) -> None:
        self.register_theme(ARCADE_LIGHT_THEME)
        self.theme = ARCADE_LIGHT_THEME.name
        game_list = self.query_one("#game-list", ListView)
        game_list.index = 0
        self._render_selected_game()
        self._render_status()
        self.action_refresh_window()
        self.append_log(f"{APP_NAME} v{__version__} 已就绪。")
        if self._auto_load_ocr:
            self._start_ocr_preload()
        else:
            self._reader_ready.set()

    def _meta_badge_text(self) -> str:
        if sys.platform != "win32":
            role = "预览模式"
        elif self._admin_checker():
            role = "管理员"
        else:
            role = "[#D97706]非管理员[/]"
        return f"v{__version__}  ·  {role}"

    def _sidebar_label(self, index: int, game: ArcadeGame) -> str:
        prefix = "> " if index == self.selected_index else "  "
        return f"{prefix}{game.meta.name}"

    def _refresh_sidebar_labels(self) -> None:
        for i, game in enumerate(self.games):
            item = self.query_one(f"#game-item-{game.meta.id}", ListItem)
            item.query_one(Label).update(self._sidebar_label(i, game))

    def _render_selected_game(self) -> None:
        meta = self.current_game.meta
        self.query_one("#game-title", Static).update(meta.name)
        self.query_one("#game-subtitle", Static).update(meta.subtitle)
        self.query_one("#pages-value", Static).update(meta.supported_pages)
        self._render_rounds()
        self._refresh_sidebar_labels()

    def _render_rounds(self) -> None:
        meta = self.current_game.meta
        val = self.rounds_map[meta.id]
        self.query_one("#rounds-value", Static).update(f"{val} 局")
        self.query_one("#rounds-hint", Static).update(f"({meta.min_rounds}–{meta.max_rounds}，+/- 每次 ±5)")

    def _render_status(self) -> None:
        color = STATE_COLORS.get(self.state.value, "#71717A")
        self.query_one("#status-value", Static).update(
            f"[{color}]• {self.state.value}[/]  ·  {self.status_summary}"
        )
        btn = self.query_one("#btn-toggle", Button)
        if self.task_running:
            btn.label = "停止运行"
            btn.add_class("active-run")
        else:
            btn.label = "启动待命"
            btn.remove_class("active-run")

    def append_log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        safe = message.replace("[", r"\[")
        self.query_one("#log-view", RichLog).write(f"[#A1A1AA]{ts}[/]  {safe}")

    def _set_status(self, state: RunState, summary: str) -> None:
        self.state = state
        self.status_summary = summary
        self._render_status()

    def _start_ocr_preload(self) -> None:
        self.append_log("正在加载本地 OCR 模型（PP-OCRv6）…")

        def loader() -> None:
            try:
                self._reader = self._reader_factory()
            except Exception as exc:
                self._reader_error = str(exc)
                self._call_ui(self.append_log, f"本地 OCR 模型加载失败：{exc}")
            else:
                self._call_ui(self.append_log, "本地 OCR 模型加载完成。")
            finally:
                self._reader_ready.set()

        threading.Thread(target=loader, name="ocr-preload", daemon=True).start()

    def _call_ui(self, fn, *args) -> None:
        try:
            self.call_from_thread(fn, *args)
        except RuntimeError:
            pass

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if self.task_running or event.list_view.index is None:
            return
        self.selected_index = event.list_view.index
        self._render_selected_game()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if not self.task_running and event.list_view.index is not None:
            self.selected_index = event.list_view.index
            self._render_selected_game()
        self.action_toggle_run()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-toggle":
            self.action_toggle_run()
        elif bid == "btn-refresh":
            self.action_refresh_window()
        elif bid == "btn-inc":
            self.action_inc_rounds()
        elif bid == "btn-dec":
            self.action_dec_rounds()

    def _adjust_rounds(self, delta: int) -> None:
        if self.task_running:
            return
        meta = self.current_game.meta
        cur = self.rounds_map[meta.id]
        nxt = max(meta.min_rounds, min(meta.max_rounds, cur + delta))
        self.rounds_map[meta.id] = nxt
        self._render_rounds()

    def action_inc_rounds(self) -> None:
        self._adjust_rounds(5)

    def action_dec_rounds(self) -> None:
        self._adjust_rounds(-5)

    def action_refresh_window(self) -> None:
        ws = self._window_prober()
        color = "#16A34A" if ws.valid else "#71717A"
        self.query_one("#window-value", Static).update(f"[{color}]{ws.message}[/]")

    def action_toggle_run(self) -> None:
        if self.task_running:
            self.action_stop_run()
        else:
            self._start_selected_game()

    def action_stop_run(self) -> None:
        if self._ctx is not None and self.task_running:
            self._ctx.request_stop()
            self.append_log("已请求停止，等待当前操作安全结束…")

    def action_quit_app(self) -> None:
        if self._ctx is not None:
            self._ctx.request_stop()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self.exit()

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
        )
        self._ctx = ctx
        self._task_running = True

        def runner() -> None:
            try:
                if not self._reader_ready.is_set():
                    ctx.set_status(RunState.ARMED, "等待本地 OCR 模型加载完成…")
                    self._reader_ready.wait()
                if self._reader is None:
                    if self._reader_error:
                        raise Stop(f"OCR 模型未就绪：{self._reader_error}")
                    self._reader = self._reader_factory()
                game.run(ctx, rounds, self._reader)
                if last_state[0] != RunState.DONE:
                    ctx.set_status(RunState.DONE, "运行结束")
            except Stop as exc:
                ctx.log(f"停止：{exc}")
                ctx.set_status(RunState.STOPPED, str(exc))
            except Exception as exc:
                ctx.log(f"异常：{type(exc).__name__}: {exc}")
                ctx.set_status(RunState.ERROR, f"{type(exc).__name__}: {exc}")
            finally:
                self._call_ui(self._on_worker_finished)

        self._worker = threading.Thread(target=runner, name=f"game-{game.meta.id}", daemon=True)
        self._worker.start()
        self._set_status(RunState.ARMED, f"准备启动 {game.meta.name}（最多 {rounds} 局）…")

    def _on_worker_finished(self) -> None:
        self._task_running = False
        self._render_status()
        self.action_refresh_window()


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

import asyncio
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from textual.widgets import Button, ListView, Static

from zzz_arcade import updates
from zzz_arcade.core.capture import WindowStatus
from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.core.runtime import RunContext, RunState
from zzz_arcade.tui.app import ArcadeApp, ProgressLine
from zzz_arcade.tui.theme import ARCADE_LIGHT_THEME

VALID_WINDOW = WindowStatus(True, True, (0, 0, 3840, 2160), (3840, 2160), "已检测到《绝区零》 3840×2160 · 主屏 16:9")
UPDATE = updates.ReleaseAsset("v9.9.9", "9.9.9", "ZZZ-Arcade-Setup-9.9.9.exe", 5, "sha256:" + "0" * 64)


class DummyGame(ArcadeGame):
    def __init__(self, *, mode="done", game_id="mach25", name="25 马赫"):
        self.mode = mode
        self.started = threading.Event()
        self.seen_rounds = None
        self._meta = GameMeta(
            id=game_id,
            name=name,
            subtitle="全成就自动游玩 · 5 车 30 项成就",
            description="测试用 25 马赫桩对象",
            supported_pages="电玩店卡带页 · 结算页",
            default_rounds=80,
            min_rounds=1,
            max_rounds=200,
        )

    @property
    def meta(self) -> GameMeta:
        return self._meta

    def run(self, ctx: RunContext, rounds: int, reader) -> None:
        self.seen_rounds = rounds
        self.started.set()
        ctx.set_status(RunState.RUNNING, f"模拟运行中（{rounds} 局）")
        ctx.log("模拟第 1 局开始")
        if self.mode == "wait_stop":
            while not ctx.stop_event.wait(0.02):
                pass
            ctx.check_stop()
        elif self.mode == "error":
            raise RuntimeError("模拟异常")
        elif self.mode == "progress":
            ctx.set_progress("成就", 12, 30)
            ctx.set_progress("局数", 1, rounds)
            ctx.set_progress("局数", 2, rounds)
        ctx.set_status(RunState.DONE, "已复核 30/30 全部完成")
        ctx.log("已复核 30/30。")


def make_app(games, **overrides) -> ArcadeApp:
    options = dict(
        games=games,
        reader_factory=lambda: object(),
        window_prober=lambda: VALID_WINDOW,
        admin_checker=lambda: True,
        update_checker=lambda: None,
        install_dir_finder=lambda: None,
        auto_load_ocr=False,
    )
    options.update(overrides)
    return ArcadeApp(**options)


async def wait_until(pilot, condition) -> None:
    for _ in range(100):
        await asyncio.sleep(0.02)
        await pilot.pause()
        if condition():
            return


def text_of(app: ArcadeApp, selector: str) -> str:
    return str(app.query_one(selector, Static).render())


class TuiTest(unittest.IsolatedAsyncioTestCase):
    async def test_light_minimal_theme_and_controls(self):
        game = DummyGame(mode="done")
        app = make_app([game])
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            self.assertEqual(app.theme, "arcade-light")
            self.assertFalse(ARCADE_LIGHT_THEME.dark)
            self.assertEqual(ARCADE_LIGHT_THEME.background, "#FFFFFF")
            self.assertEqual(text_of(app, "#game-title"), "25 马赫")
            self.assertEqual(text_of(app, "#window-value"), VALID_WINDOW.message)
            self.assertEqual(text_of(app, "#admin-value"), "已获取")
            self.assertEqual(text_of(app, "#ocr-value"), "启动时加载")
            self.assertEqual(app.rounds_map["mach25"], 80)

            await pilot.press("plus")
            self.assertEqual(app.rounds_map["mach25"], 85)
            await pilot.press("minus")
            await pilot.press("minus")
            self.assertEqual(app.rounds_map["mach25"], 75)
            self.assertEqual(text_of(app, "#rounds-value"), "75 局")

            await pilot.press("enter")
            await wait_until(pilot, lambda: not app.task_running and app.state == RunState.DONE)
            self.assertEqual(game.seen_rounds, 75)
            self.assertEqual(app.state, RunState.DONE)
            self.assertEqual(str(app.query_one("#btn-toggle", Button).label), "启动待命")
            self.assertTrue(app.query_one("#state-pill").has_class("-done"))
            self.assertEqual(text_of(app, "#summary"), "已复核 30/30 全部完成")
            # 运行时才加载的 OCR 模型要回写到检查卡片
            self.assertEqual(text_of(app, "#ocr-value"), "PP-OCRv6 已加载")

    async def test_stop_running_game_via_escape_and_lock_controls(self):
        game = DummyGame(mode="wait_stop")
        app = make_app([game])
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await wait_until(pilot, game.started.is_set)
            self.assertTrue(app.task_running)
            self.assertEqual(str(app.query_one("#btn-toggle", Button).label), "停止运行")
            self.assertTrue(app.query_one("#game-list", ListView).disabled)
            self.assertTrue(app.query_one("#btn-inc", Button).disabled)
            self.assertEqual(app.query_one("#steps").active, 2)

            await pilot.press("plus")
            self.assertEqual(app.rounds_map["mach25"], 80)

            await pilot.press("escape")
            await wait_until(pilot, lambda: not app.task_running and app.state == RunState.STOPPED)
            self.assertEqual(app.state, RunState.STOPPED)
            self.assertFalse(app.task_running)
            self.assertFalse(app.query_one("#game-list", ListView).disabled)
            self.assertEqual(app.query_one("#steps").active, 0)

    async def test_error_handling_keeps_tui_alive(self):
        game = DummyGame(mode="error")
        app = make_app([game])
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await wait_until(pilot, lambda: not app.task_running and app.state == RunState.ERROR)
            self.assertEqual(app.state, RunState.ERROR)
            self.assertIn("模拟异常", app.status_summary)
            self.assertTrue(app.query_one("#state-pill").has_class("-error"))

    async def test_progress_lines_follow_reports_and_reset_on_next_run(self):
        game = DummyGame(mode="progress")
        app = make_app([game])
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            self.assertTrue(app.query_one("#progress-empty").display)
            await pilot.press("enter")
            await wait_until(pilot, lambda: not app.task_running and app.state == RunState.DONE)
            lines = list(app.query(ProgressLine))
            self.assertEqual([(line.label, line.done, line.total) for line in lines], [("成就", 12, 30), ("局数", 2, 80)])
            self.assertFalse(app.query_one("#progress-empty").display)
            self.assertIn("12/30", lines[0].render().plain)

            game.mode = "done"
            await pilot.press("enter")
            await wait_until(pilot, lambda: not app.task_running and app.state == RunState.DONE)
            await pilot.pause()
            self.assertEqual(list(app.query(ProgressLine)), [])
            self.assertTrue(app.query_one("#progress-empty").display)

    async def test_clicking_game_only_selects_and_switches_details(self):
        first, second = DummyGame(), DummyGame(game_id="other", name="另一个电玩")
        app = make_app([first, second])
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            await pilot.click("#game-item-other")
            await pilot.pause()
            self.assertFalse(app.task_running)
            self.assertIsNone(second.seen_rounds)
            self.assertEqual(text_of(app, "#game-title"), "另一个电玩")
            await pilot.press("plus")
            self.assertEqual(app.rounds_map, {"mach25": 80, "other": 85})
            await pilot.press("up")
            self.assertEqual(text_of(app, "#game-title"), "25 马赫")

    async def test_failed_checks_are_reported(self):
        missing = WindowStatus(False, False, None, (1920, 1080), "未检测到国服《绝区零》窗口")
        app = make_app([DummyGame()], window_prober=lambda: missing, admin_checker=lambda: False)
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            self.assertEqual(text_of(app, "#admin-mark"), "✗")
            self.assertIn("管理员身份运行", text_of(app, "#admin-value"))
            self.assertEqual(text_of(app, "#window-mark"), "✗")
            self.assertEqual(text_of(app, "#window-value"), missing.message)

    async def test_layout_switches_between_narrow_and_wide(self):
        app = make_app([DummyGame()])
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            self.assertTrue(app.screen.has_class("-narrow"))
            log = app.query_one("#log-view")
            # 80×24 下运行记录也要完整留在屏幕内
            self.assertLessEqual(log.region.bottom, 23)
            self.assertGreaterEqual(log.region.height, 4)
            await pilot.resize_terminal(120, 30)
            await pilot.pause()
            self.assertTrue(app.screen.has_class("-wide"))
            check, run = app.query_one("#check-card").region, app.query_one("#run-card").region
            self.assertEqual(check.y, run.y)
            self.assertEqual(check.height, run.height)


class UpdateFlowTest(unittest.IsolatedAsyncioTestCase):
    async def test_update_is_announced_and_installed_with_u(self):
        install_dir = Path("C:/Users/me/AppData/Local/Programs/绝区零电玩店")
        app = make_app([DummyGame()], update_checker=lambda: UPDATE, install_dir_finder=lambda: install_dir)
        installer = Path("/tmp/zzz-arcade-update-x") / UPDATE.name
        with patch.object(updates, "download_asset", return_value=installer) as download, patch.object(
            updates, "launch_installer"
        ) as launch:
            async with app.run_test(size=(120, 30)) as pilot:
                await wait_until(pilot, lambda: app._update_job is None)
                self.assertIn("新版本 v9.9.9 · 按 U 更新", text_of(app, "#version"))
                self.assertIn("U 立即更新", text_of(app, "#keybar"))
                await pilot.press("u")
                await wait_until(pilot, lambda: launch.called)
        self.assertEqual(download.call_args.args[0], UPDATE)
        launch.assert_called_once_with(installer, install_dir)
        self.assertEqual(app.return_code, 0)
        download.call_args.args[1].rmdir()

    async def test_source_run_only_announces_update(self):
        app = make_app([DummyGame()], update_checker=lambda: UPDATE)
        with patch.object(updates, "download_asset") as download:
            async with app.run_test(size=(120, 30)) as pilot:
                await wait_until(pilot, lambda: app._update_job is None)
                self.assertIn("新版本 v9.9.9", text_of(app, "#version"))
                self.assertNotIn("U ", text_of(app, "#keybar"))
                await pilot.press("u")
                await pilot.pause()
        download.assert_not_called()

    async def test_update_disabled_while_running(self):
        game = DummyGame(mode="wait_stop")
        checks = []
        app = make_app([game], update_checker=lambda: checks.append(1))
        async with app.run_test(size=(120, 30)) as pilot:
            await wait_until(pilot, lambda: app._update_job is None)
            await pilot.press("enter")
            await wait_until(pilot, game.started.is_set)
            await pilot.press("u")
            await pilot.pause()
            self.assertEqual(len(checks), 1)
            self.assertNotIn("检查更新", text_of(app, "#keybar"))
            await pilot.press("escape")
            await wait_until(pilot, lambda: not app.task_running)
            await pilot.press("u")
            await wait_until(pilot, lambda: len(checks) == 2 and app._update_job is None)
            self.assertEqual(len(checks), 2)

    async def test_check_failure_is_shown(self):
        def fail():
            raise updates.UpdateError("GitHub CLI 未登录")

        app = make_app([DummyGame()], update_checker=fail)
        async with app.run_test(size=(120, 30)) as pilot:
            await wait_until(pilot, lambda: app._update_job is None)
            self.assertIn("检查更新失败", text_of(app, "#version"))
            log_text = "\n".join(line.text for line in app.query_one("#log-view").lines)
            self.assertIn("GitHub CLI 未登录", log_text)


if __name__ == "__main__":
    unittest.main()

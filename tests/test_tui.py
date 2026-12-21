import asyncio
import threading
import unittest

from textual.widgets import Button, Static

from zzz_arcade.core.capture import WindowStatus
from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.tui.app import ArcadeApp
from zzz_arcade.tui.theme import ARCADE_LIGHT_THEME


class DummyGame(ArcadeGame):
    def __init__(self, *, mode="done"):
        self.mode = mode
        self.started = threading.Event()
        self.seen_rounds = None
        self._meta = GameMeta(
            id="mach25",
            name="25 马赫",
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
        ctx.set_status(RunState.DONE, "已复核 30/30 全部完成")
        ctx.log("已复核 30/30。")


class TuiTest(unittest.IsolatedAsyncioTestCase):
    def _make_app(self, game: DummyGame) -> ArcadeApp:
        return ArcadeApp(
            games=[game],
            reader_factory=lambda: object(),
            window_prober=lambda: WindowStatus(True, True, (0, 0, 3840, 2160), (3840, 2160), "已检测到《绝区零》 3840×2160 · 主屏 16:9"),
            admin_checker=lambda: True,
            auto_load_ocr=False,
        )

    async def test_light_minimal_theme_and_controls(self):
        game = DummyGame(mode="done")
        app = self._make_app(game)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            self.assertEqual(app.theme, "arcade-light")
            self.assertFalse(ARCADE_LIGHT_THEME.dark)
            self.assertEqual(ARCADE_LIGHT_THEME.background, "#FFFFFF")
            self.assertEqual(str(app.query_one("#game-title", Static).render()), "25 马赫")
            self.assertEqual(app.rounds_map["mach25"], 80)

            await pilot.press("plus")
            self.assertEqual(app.rounds_map["mach25"], 85)
            await pilot.press("minus")
            await pilot.press("minus")
            self.assertEqual(app.rounds_map["mach25"], 75)

            await pilot.press("enter")
            for _ in range(40):
                await asyncio.sleep(0.02)
                await pilot.pause()
                if not app.task_running and app.state == RunState.DONE:
                    break
            self.assertEqual(game.seen_rounds, 75)
            self.assertEqual(app.state, RunState.DONE)
            self.assertEqual(str(app.query_one("#btn-toggle", Button).label), "启动待命")

    async def test_stop_running_game_via_escape(self):
        game = DummyGame(mode="wait_stop")
        app = self._make_app(game)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("enter")
            for _ in range(40):
                await asyncio.sleep(0.02)
                await pilot.pause()
                if game.started.is_set():
                    break
            self.assertTrue(game.started.is_set())
            self.assertTrue(app.task_running)

            await pilot.press("escape")
            for _ in range(40):
                await asyncio.sleep(0.02)
                await pilot.pause()
                if not app.task_running and app.state == RunState.STOPPED:
                    break
            self.assertEqual(app.state, RunState.STOPPED)
            self.assertFalse(app.task_running)

    async def test_error_handling_keeps_tui_alive(self):
        game = DummyGame(mode="error")
        app = self._make_app(game)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("enter")
            for _ in range(40):
                await asyncio.sleep(0.02)
                await pilot.pause()
                if not app.task_running and app.state == RunState.ERROR:
                    break
            self.assertEqual(app.state, RunState.ERROR)
            self.assertIn("模拟异常", app.status_summary)


if __name__ == "__main__":
    unittest.main()

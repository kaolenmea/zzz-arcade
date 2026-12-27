from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from zzz_arcade.core.capture import Game
from zzz_arcade.core.runtime import RunContext, Stop


class FakeWin32Gui:
    def __init__(self, bounds=(0, 0, 3840, 2160), hwnd=101, foreground=101):
        self.bounds = bounds
        self.hwnd = hwnd
        self.foreground = foreground

    def FindWindow(self, cls, title):
        return self.hwnd

    def IsWindowVisible(self, hwnd):
        return True

    def IsIconic(self, hwnd):
        return False

    def ClientToScreen(self, hwnd, pt):
        return self.bounds[0], self.bounds[1]

    def GetClientRect(self, hwnd):
        return 0, 0, self.bounds[2], self.bounds[3]

    def GetForegroundWindow(self):
        return self.foreground


class FakeCamera:
    def __init__(self, width=3840, height=2160):
        self.width = width
        self.height = height
        self.regions: list[tuple[int, int, int, int]] = []

    def grab(self, region=None, copy=False):
        self.regions.append(region)
        x1, y1, x2, y2 = region
        return np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)


class GameCaptureTest(unittest.TestCase):
    def _make_game(self, bounds=(0, 0, 3840, 2160), screen=(3840, 2160)):
        gui = FakeWin32Gui(bounds=bounds)
        camera = FakeCamera(*screen)
        driver = MagicMock()
        ctx = RunContext()
        with patch.dict(sys.modules, {"win32gui": gui}):
            game = Game(camera, ctx, driver=driver)
        return game, gui, camera, driver, ctx

    def test_frame_full_and_sub_box_scaling(self):
        game, _gui, camera, _driver, _ctx = self._make_game(bounds=(0, 0, 3840, 2160))
        full = game.frame()
        self.assertEqual(camera.regions[-1], (0, 0, 3840, 2160))
        self.assertEqual(full.shape, (1080, 1920, 3))

        # Crop area of the Mach 25 track
        race = game.frame((450, 0, 1470, 1080))
        self.assertEqual(camera.regions[-1], (900, 0, 2940, 2160))
        self.assertEqual(race.shape, (1080, 1020, 3))

        # Crop area of the Snake Duel field (a 1280×720 window with an offset)
        game2, _gui2, camera2, _driver2, _ctx2 = self._make_game(bounds=(100, 50, 1280, 720), screen=(1920, 1080))
        field = game2.frame((480, 196, 1440, 1032))
        self.assertEqual(
            camera2.regions[-1],
            (100 + round(480 * 1280 / 1920), 50 + round(196 * 720 / 1080),
             100 + round(1440 * 1280 / 1920), 50 + round(1032 * 720 / 1080)),
        )
        self.assertEqual(field.shape, (1032 - 196, 1440 - 480, 3))

    def test_hold_guards_and_release_always_frees_key(self):
        game, gui, _camera, driver, ctx = self._make_game()
        game.hold("j")
        driver.key_down.assert_called_once_with("j")

        game.release("j")
        driver.key_up.assert_called_once_with("j")

        # After a stop signal or window switch the guard blocks hold, but release still works so
        # that no key gets stuck
        ctx.request_stop()
        with self.assertRaises(Stop):
            game.hold("j")
        self.assertEqual(driver.key_down.call_count, 1)

        gui.foreground = 999
        game.release("j")
        self.assertEqual(driver.key_up.call_count, 2)


if __name__ == "__main__":
    unittest.main()

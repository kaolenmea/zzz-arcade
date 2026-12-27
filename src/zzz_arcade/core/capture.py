"""Low-latency DXGI capture, and guards for the Zenless Zone Zero (CN) window, foreground state and
hotkeys.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
from time import monotonic, sleep

import cv2

from zzz_arcade.core.runtime import RunContext, Stop
from zzz_arcade.core.win32_input import VK_F9, VK_F10, Win32Input, client_to_screen
from zzz_arcade.i18n import tr

GAME_WINDOW_CLASS = "UnityWndClass"
GAME_WINDOW_TITLE = "绝区零"


@dataclass(frozen=True)
class WindowStatus:
    found: bool
    valid: bool
    bounds: tuple[int, int, int, int] | None
    screen_size: tuple[int, int]
    message: str


def _user32():
    return ctypes.windll.user32


def is_key_pressed(vk: int) -> bool:
    if sys.platform != "win32":
        return False
    return bool(_user32().GetAsyncKeyState(vk) & 0x8000)


def check_stop_hotkey(ctx: RunContext | None = None) -> None:
    if ctx is not None:
        ctx.check_stop()
    if sys.platform == "win32" and (_user32().GetAsyncKeyState(VK_F10) & 0x8001):
        raise Stop(tr("F10 已停止"))


def wait_for_start_hotkey(ctx: RunContext) -> None:
    """On standby, wait for the user to switch to the game and press F9, reacting to F10 and stop
    requests from the client at any time.
    """
    if sys.platform != "win32":
        raise Stop(tr("当前为非 Windows 系统，无法启动游戏自动化"))
    # Clear any key press left over from before
    _user32().GetAsyncKeyState(VK_F9)
    _user32().GetAsyncKeyState(VK_F10)
    while not (_user32().GetAsyncKeyState(VK_F9) & 0x8000):
        check_stop_hotkey(ctx)
        sleep(0.03)


def probe_game_window() -> WindowStatus:
    """Read-only check of the Zenless Zone Zero (CN) window on the primary screen, shown in the
    client.
    """
    if sys.platform != "win32":
        return WindowStatus(False, False, None, (0, 0), tr("非 Windows 环境（仅预览界面）"))

    import win32gui

    u32 = _user32()
    sw, sh = int(u32.GetSystemMetrics(0)), int(u32.GetSystemMetrics(1))
    hwnd = win32gui.FindWindow(GAME_WINDOW_CLASS, GAME_WINDOW_TITLE)
    if not hwnd or not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
        return WindowStatus(False, False, None, (sw, sh), tr("未检测到国服《绝区零》窗口"))

    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    _, _, w, h = win32gui.GetClientRect(hwnd)
    bounds = (int(x), int(y), int(w), int(h))
    if w * 9 != h * 16 or w < 1280 or min(x, y) < 0 or x + w > sw or y + h > sh:
        return WindowStatus(
            True,
            False,
            bounds,
            (sw, sh),
            tr("窗口 {w}×{h}（位置 {x},{y}）不符合主屏 16:9（≥1280×720）要求", w=w, h=h, x=x, y=y),
        )
    return WindowStatus(True, True, bounds, (sw, sh), tr("已检测到《绝区零》 {w}×{h} · 主屏 16:9", w=w, h=h))


class Game:
    """Synchronous menu actions and low-latency capture. While driving, a separate key thread sends
    native Win32 input.
    """

    def __init__(self, camera, ctx: RunContext, driver: Win32Input | None = None):
        import win32gui

        self._win32gui = win32gui
        self.camera = camera
        self.ctx = ctx
        self.driver = driver or Win32Input()
        self.hwnd = win32gui.FindWindow(GAME_WINDOW_CLASS, GAME_WINDOW_TITLE)
        if not self.hwnd or not win32gui.IsWindowVisible(self.hwnd) or win32gui.IsIconic(self.hwnd):
            raise Stop(tr("找不到国服《绝区零》窗口"))
        self.bounds = self.geometry()
        x, y, w, h = self.bounds
        if w * 9 != h * 16 or w < 1280 or min(x, y) < 0 or x + w > camera.width or y + h > camera.height:
            raise Stop(tr("请将游戏完整放在主屏，使用 16:9 分辨率，至少 1280×720"))

    def geometry(self) -> tuple[int, int, int, int]:
        x, y = self._win32gui.ClientToScreen(self.hwnd, (0, 0))
        _, _, w, h = self._win32gui.GetClientRect(self.hwnd)
        return int(x), int(y), int(w), int(h)

    def guard(self) -> None:
        check_stop_hotkey(self.ctx)
        if self._win32gui.GetForegroundWindow() != self.hwnd or self.geometry() != self.bounds:
            raise Stop(tr("游戏离开前台或窗口位置改变，已停止"))

    def wait(self, seconds: float) -> None:
        end = monotonic() + seconds
        while (left := end - monotonic()) > 0:
            self.guard()
            sleep(min(0.04, left))

    def frame(self, box: tuple[int, int, int, int] | None = None):
        x, y, w, h = self.bounds
        left, top, right, bottom = (0, 0, 1920, 1080) if box is None else box
        region = (
            x + round(left * w / 1920),
            y + round(top * h / 1080),
            x + round(right * w / 1920),
            y + round(bottom * h / 1080),
        )
        start = monotonic()
        while True:
            self.guard()
            frame = self.camera.grab(region=region, copy=False)
            if frame is not None:
                return cv2.resize(frame, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
            if monotonic() - start > 1.5:
                raise Stop(tr("DXGI 未收到新画面"))
            sleep(0.002)

    def click(self, x: int, y: int, wait: float = 1.0) -> None:
        self.guard()
        sx, sy = client_to_screen(self.bounds, x, y)
        self.driver.click_screen(sx, sy)
        self.wait(wait)

    def key(self, key: str, duration: float = 0.07) -> None:
        self.guard()
        self.driver.key_tap(key, duration=duration)

    def hold(self, key: str) -> None:
        self.guard()
        self.driver.key_down(key)

    def release(self, key: str) -> None:
        # Releasing keys skips the guard: after switching windows or pressing F10, held keys are
        # released in finally so none get stuck
        self.driver.key_up(key)

    def scroll(self) -> None:
        self.guard()
        sx1, sy1 = client_to_screen(self.bounds, 900, 825)
        sx2, sy2 = client_to_screen(self.bounds, 900, 465)
        self.driver.drag_screen(sx1, sy1, sx2, sy2)
        self.wait(0.45)

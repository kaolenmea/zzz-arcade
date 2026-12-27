"""Native Win32 SendInput keyboard and mouse driver."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import sys
from time import monotonic, sleep

from zzz_arcade.core.runtime import Stop
from zzz_arcade.i18n import tr

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000

VK_F9 = 0x78
VK_F10 = 0x79

KEY_VK: dict[str, int] = {
    **{ch: ord(ch.upper()) for ch in "abcdefghijklmnopqrstuvwxyz0123456789"},
    "esc": 0x1B,
    "enter": 0x0D,
    "space": 0x20,
    "tab": 0x09,
    "shift": 0x10,
    "ctrl": 0x11,
    "alt": 0x12,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "f9": VK_F9,
    "f10": VK_F10,
}
EXTENDED_VK = frozenset({0x25, 0x26, 0x27, 0x28})


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32),
        ("dy", ctypes.c_int32),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("u", _INPUT_UNION),
    ]


def resolve_vk(key: str) -> int:
    name = key.lower()
    if name not in KEY_VK:
        raise ValueError(f"Unsupported key name: {key!r}")
    return KEY_VK[name]


def build_key_input(vk: int, scan: int, *, up: bool = False) -> INPUT:
    flags = KEYEVENTF_SCANCODE
    if vk in EXTENDED_VK:
        flags |= KEYEVENTF_EXTENDEDKEY
    if up:
        flags |= KEYEVENTF_KEYUP
    return INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0),
    )


def build_mouse_input(flags: int, dx: int = 0, dy: int = 0) -> INPUT:
    return INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0),
    )


def client_to_screen(bounds: tuple[int, int, int, int], x: float, y: float) -> tuple[int, int]:
    """Convert 1920×1080 game reference coordinates to physical screen pixels."""
    left, top, width, height = bounds
    return left + round(x * width / 1920), top + round(y * height / 1080)


def screen_to_absolute(sx: float, sy: float, screen_width: int, screen_height: int) -> tuple[int, int]:
    """Convert physical pixels on the primary screen to SendInput absolute coordinates (0–65535)."""
    return (
        round(sx * 65535 / (screen_width - 1)),
        round(sy * 65535 / (screen_height - 1)),
    )


def is_admin() -> bool:
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def set_dpi_aware() -> None:
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))


@contextmanager
def enable_high_res_timer():
    """Set the Windows timer resolution to 1 ms so that short and long presses last exactly as
    intended.
    """
    if sys.platform != "win32":
        yield
        return
    winmm = ctypes.windll.winmm
    winmm.timeBeginPeriod(1)
    try:
        yield
    finally:
        winmm.timeEndPeriod(1)


class Win32Input:
    """Native Win32 scan-code key presses and mouse actions for Unity / Zenless Zone Zero."""

    def __init__(self, user32=None):
        self.user32 = user32 if user32 is not None else ctypes.windll.user32
        self._scan_cache: dict[int, int] = {}

    def _scancode(self, vk: int) -> int:
        scan = self._scan_cache.get(vk)
        if scan is None:
            scan = int(self.user32.MapVirtualKeyW(vk, 0))
            self._scan_cache[vk] = scan
        return scan

    def _send(self, inp: INPUT) -> None:
        sent = self.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent != 1:
            raise Stop(tr("Win32 输入被拦截，请以管理员身份运行「绝区零电玩店」"))

    def key_down(self, key: str) -> None:
        vk = resolve_vk(key)
        self._send(build_key_input(vk, self._scancode(vk), up=False))

    def key_up(self, key: str) -> None:
        vk = resolve_vk(key)
        self._send(build_key_input(vk, self._scancode(vk), up=True))

    def key_tap(self, key: str, duration: float = 0.07) -> None:
        self.key_down(key)
        try:
            if duration > 0:
                sleep(duration)
        finally:
            self.key_up(key)

    def click_screen(self, sx: int, sy: int) -> None:
        if not self.user32.SetCursorPos(int(sx), int(sy)):
            raise Stop(tr("移动光标失败 ({x}, {y})", x=sx, y=sy))
        sleep(0.015)
        self._send(build_mouse_input(MOUSEEVENTF_LEFTDOWN))
        try:
            sleep(0.03)
        finally:
            self._send(build_mouse_input(MOUSEEVENTF_LEFTUP))

    def drag_screen(
        self,
        sx1: int,
        sy1: int,
        sx2: int,
        sy2: int,
        duration: float = 0.45,
        steps: int = 24,
    ) -> None:
        move_abs = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE
        sw = int(self.user32.GetSystemMetrics(0))
        sh = int(self.user32.GetSystemMetrics(1))
        ax1, ay1 = screen_to_absolute(sx1, sy1, sw, sh)
        self._send(build_mouse_input(move_abs, ax1, ay1))
        sleep(0.04)
        self._send(build_mouse_input(MOUSEEVENTF_LEFTDOWN))
        try:
            sleep(0.04)
            start = monotonic()
            for i in range(1, steps + 1):
                ratio = i / steps
                cx = sx1 + (sx2 - sx1) * ratio
                cy = sy1 + (sy2 - sy1) * ratio
                ax, ay = screen_to_absolute(cx, cy, sw, sh)
                self._send(build_mouse_input(move_abs, ax, ay))
                target_t = start + duration * ratio
                left = target_t - monotonic()
                if left > 0:
                    sleep(left)
            # Pause briefly at the end so that the scrolled list does not bounce back from extra
            # inertia
            sleep(0.06)
        finally:
            self._send(build_mouse_input(MOUSEEVENTF_LEFTUP))

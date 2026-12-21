import ctypes
import unittest
from unittest.mock import patch

from zzz_arcade.core.runtime import Stop
from zzz_arcade.core.win32_input import (
    INPUT,
    INPUT_KEYBOARD,
    INPUT_MOUSE,
    KEYBDINPUT,
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    KEYEVENTF_SCANCODE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEINPUT,
    Win32Input,
    build_key_input,
    build_mouse_input,
    client_to_screen,
    resolve_vk,
)


class FakeUser32:
    def __init__(self, *, send_ok=True, cursor_ok=True):
        self.send_ok = send_ok
        self.cursor_ok = cursor_ok
        self.cursor_moves: list[tuple[int, int]] = []
        self.sent: list[INPUT] = []

    def MapVirtualKeyW(self, vk, map_type):
        return (vk & 0xFF) + 0x10

    def SetCursorPos(self, x, y):
        self.cursor_moves.append((x, y))
        return 1 if self.cursor_ok else 0

    def SendInput(self, count, ptr, size):
        assert count == 1
        assert size == ctypes.sizeof(INPUT)
        # 拷贝结构体内容以便断言检查
        copied = INPUT()
        ctypes.memmove(ctypes.byref(copied), ptr, size)
        self.sent.append(copied)
        return 1 if self.send_ok else 0


class Win32InputTest(unittest.TestCase):
    def test_struct_layout_matches_win64(self):
        # 64 位 Windows 下 SendInput 严格校验 cbSize == 40
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(MOUSEINPUT), 32)
            self.assertEqual(ctypes.sizeof(KEYBDINPUT), 24)
            self.assertEqual(ctypes.sizeof(INPUT), 40)

    def test_key_flags_and_extended_keys(self):
        down_a = build_key_input(resolve_vk("a"), 0x1E, up=False)
        self.assertEqual(down_a.type, INPUT_KEYBOARD)
        self.assertEqual(down_a.ki.dwFlags, KEYEVENTF_SCANCODE)
        self.assertEqual(down_a.ki.wScan, 0x1E)

        up_left = build_key_input(resolve_vk("left"), 0x4B, up=True)
        self.assertEqual(up_left.ki.dwFlags, KEYEVENTF_SCANCODE | KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP)

        mouse_down = build_mouse_input(MOUSEEVENTF_LEFTDOWN)
        self.assertEqual(mouse_down.type, INPUT_MOUSE)
        self.assertEqual(mouse_down.mi.dwFlags, MOUSEEVENTF_LEFTDOWN)

        with self.assertRaises(ValueError):
            resolve_vk("unknown_key")

    def test_client_to_screen_scaling(self):
        self.assertEqual(client_to_screen((0, 0, 3840, 2160), 960, 540), (1920, 1080))
        self.assertEqual(client_to_screen((0, 0, 1920, 1080), 1710, 1029), (1710, 1029))
        self.assertEqual(client_to_screen((100, 50, 1280, 720), 960, 540), (740, 410))

    def test_key_tap_releases_even_on_interrupt(self):
        fake = FakeUser32()
        driver = Win32Input(user32=fake)
        with patch("zzz_arcade.core.win32_input.sleep"):
            driver.key_tap("d", 0.065)
        self.assertEqual(len(fake.sent), 2)
        self.assertEqual(fake.sent[0].ki.dwFlags, KEYEVENTF_SCANCODE)
        self.assertEqual(fake.sent[1].ki.dwFlags, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)

        # 按住期间异常中断也必须发送松键事件，避免卡键
        fake2 = FakeUser32()
        driver2 = Win32Input(user32=fake2)
        with patch("zzz_arcade.core.win32_input.sleep", side_effect=Stop("中断")):
            with self.assertRaises(Stop):
                driver2.key_tap("a", 0.2)
        self.assertEqual(len(fake2.sent), 2)
        self.assertEqual(fake2.sent[1].ki.dwFlags, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)

    def test_click_drag_and_uipi_rejection(self):
        fake = FakeUser32()
        driver = Win32Input(user32=fake)
        with patch("zzz_arcade.core.win32_input.sleep"):
            driver.click_screen(1200, 800)
        self.assertEqual(fake.cursor_moves, [(1200, 800)])
        self.assertEqual([i.mi.dwFlags for i in fake.sent], [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP])

        fake_drag = FakeUser32()
        driver_drag = Win32Input(user32=fake_drag)
        with patch("zzz_arcade.core.win32_input.sleep"):
            driver_drag.drag_screen(900, 825, 900, 465, duration=0.32, steps=8)
        self.assertEqual(fake_drag.cursor_moves[0], (900, 825))
        self.assertEqual(fake_drag.cursor_moves[-1], (900, 465))
        self.assertEqual(len(fake_drag.cursor_moves), 9)
        self.assertEqual([i.mi.dwFlags for i in fake_drag.sent], [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP])

        # UIPI 拦截导致 SendInput 返回 0 时立即报错
        blocked = Win32Input(user32=FakeUser32(send_ok=False))
        with self.assertRaises(Stop):
            blocked.key_tap("j", 0.05)


if __name__ == "__main__":
    unittest.main()

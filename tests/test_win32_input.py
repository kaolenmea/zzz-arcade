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
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE,
    MOUSEINPUT,
    Win32Input,
    build_key_input,
    build_mouse_input,
    client_to_screen,
    resolve_vk,
    screen_to_absolute,
)


class FakeUser32:
    def __init__(self, *, send_ok=True, cursor_ok=True, screen_size=(3840, 2160)):
        self.send_ok = send_ok
        self.cursor_ok = cursor_ok
        self.screen_size = screen_size
        self.cursor_moves: list[tuple[int, int]] = []
        self.sent: list[INPUT] = []

    def GetSystemMetrics(self, index):
        return self.screen_size[index]

    def MapVirtualKeyW(self, vk, map_type):
        return (vk & 0xFF) + 0x10

    def SetCursorPos(self, x, y):
        self.cursor_moves.append((x, y))
        return 1 if self.cursor_ok else 0

    def SendInput(self, count, ptr, size):
        assert count == 1
        assert size == ctypes.sizeof(INPUT)
        # Copy the structure so that assertions can check it
        copied = INPUT()
        ctypes.memmove(ctypes.byref(copied), ptr, size)
        self.sent.append(copied)
        return 1 if self.send_ok else 0


class Win32InputTest(unittest.TestCase):
    def test_struct_layout_matches_win64(self):
        # On 64-bit Windows, SendInput strictly checks cbSize == 40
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

        mouse_move = build_mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, 12345, 54321)
        self.assertEqual(mouse_move.mi.dwFlags, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)
        self.assertEqual((mouse_move.mi.dx, mouse_move.mi.dy), (12345, 54321))

        with self.assertRaises(ValueError):
            resolve_vk("unknown_key")

    def test_client_to_screen_and_absolute_scaling(self):
        self.assertEqual(client_to_screen((0, 0, 3840, 2160), 960, 540), (1920, 1080))
        self.assertEqual(client_to_screen((0, 0, 1920, 1080), 1710, 1029), (1710, 1029))
        self.assertEqual(client_to_screen((100, 50, 1280, 720), 960, 540), (740, 410))
        self.assertEqual(screen_to_absolute(0, 0, 3840, 2160), (0, 0))
        self.assertEqual(screen_to_absolute(3839, 2159, 3840, 2160), (65535, 65535))
        self.assertEqual(screen_to_absolute(1920, 1080, 3840, 2160), (round(1920 * 65535 / 3839), round(1080 * 65535 / 2159)))

    def test_key_down_up_and_tap_release_on_interrupt(self):
        fake = FakeUser32()
        driver = Win32Input(user32=fake)
        driver.key_down("j")
        driver.key_up("j")
        self.assertEqual(len(fake.sent), 2)
        self.assertEqual(fake.sent[0].ki.wVk, resolve_vk("j"))
        self.assertEqual(fake.sent[0].ki.dwFlags, KEYEVENTF_SCANCODE)
        self.assertEqual(fake.sent[1].ki.wVk, resolve_vk("j"))
        self.assertEqual(fake.sent[1].ki.dwFlags, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)

        fake_tap = FakeUser32()
        driver_tap = Win32Input(user32=fake_tap)
        with patch("zzz_arcade.core.win32_input.sleep"):
            driver_tap.key_tap("d", 0.065)
        self.assertEqual(len(fake_tap.sent), 2)
        self.assertEqual(fake_tap.sent[0].ki.dwFlags, KEYEVENTF_SCANCODE)
        self.assertEqual(fake_tap.sent[1].ki.dwFlags, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)

        # If interrupted while holding, the key release must still be sent so that no key gets stuck
        fake2 = FakeUser32()
        driver2 = Win32Input(user32=fake2)
        with patch("zzz_arcade.core.win32_input.sleep", side_effect=Stop("interrupted")):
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

        fake_drag = FakeUser32(screen_size=(1920, 1080))
        driver_drag = Win32Input(user32=fake_drag)
        with patch("zzz_arcade.core.win32_input.sleep"):
            driver_drag.drag_screen(900, 825, 900, 465, duration=0.32, steps=8)
        # Dragging uses only SendInput absolute moves, never SetCursorPos
        self.assertEqual(fake_drag.cursor_moves, [])
        move_abs = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE
        flags = [i.mi.dwFlags for i in fake_drag.sent]
        self.assertEqual(flags, [move_abs, MOUSEEVENTF_LEFTDOWN, *([move_abs] * 8), MOUSEEVENTF_LEFTUP])
        self.assertEqual((fake_drag.sent[0].mi.dx, fake_drag.sent[0].mi.dy), screen_to_absolute(900, 825, 1920, 1080))
        self.assertEqual((fake_drag.sent[-2].mi.dx, fake_drag.sent[-2].mi.dy), screen_to_absolute(900, 465, 1920, 1080))
        # If a drag is interrupted, LEFTUP is still sent so that the left button does not get stuck
        fake_abort = FakeUser32(screen_size=(1920, 1080))
        driver_abort = Win32Input(user32=fake_abort)
        with patch("zzz_arcade.core.win32_input.sleep", side_effect=[None, Stop("interrupted")]):
            with self.assertRaises(Stop):
                driver_abort.drag_screen(900, 825, 900, 465, duration=0.32, steps=8)
        self.assertEqual([i.mi.dwFlags for i in fake_abort.sent], [move_abs, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP])

        # When UIPI blocks input and SendInput returns 0, raise an error at once
        blocked = Win32Input(user32=FakeUser32(send_ok=False))
        with self.assertRaises(Stop):
            blocked.key_tap("j", 0.05)


if __name__ == "__main__":
    unittest.main()

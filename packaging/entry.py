"""PyInstaller Windows TUI 独立可执行入口。"""

from __future__ import annotations

import ctypes
import multiprocessing
import sys
import traceback

from zzz_arcade import APP_NAME
from zzz_arcade.core.win32_input import set_dpi_aware
from zzz_arcade.paths import log_dir


def _configure_windows_console() -> None:
    if sys.platform != "win32":
        return
    set_dpi_aware()
    kernel32 = ctypes.windll.kernel32
    kernel32.SetConsoleCP(65001)
    kernel32.SetConsoleOutputCP(65001)
    kernel32.SetConsoleTitleW(APP_NAME)
    # 开启 Win10/11 控制台 VT 24-bit 真彩序列，确保纯白浅色主题正常呈现
    std_out = kernel32.GetStdHandle(-11)
    mode = ctypes.c_uint32()
    if kernel32.GetConsoleMode(std_out, ctypes.byref(mode)):
        kernel32.SetConsoleMode(std_out, mode.value | 0x0004)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    # 冻结安装到只读目录时，禁止 comtypes 生成磁盘缓存
    import comtypes.client

    comtypes.client.gen_dir = None


def _handle_fatal(exc: BaseException) -> None:
    tb = traceback.format_exc()
    crash_log = log_dir() / "crash.log"
    crash_log.parent.mkdir(parents=True, exist_ok=True)
    crash_log.write_text(tb, encoding="utf-8")
    print(f"\n{APP_NAME} 启动失败：{exc}\n完整日志已保存至：{crash_log}", file=sys.stderr, flush=True)
    if getattr(sys, "frozen", False) and len(sys.argv) == 1:
        input("按回车关闭窗口…")


def run() -> int:
    multiprocessing.freeze_support()
    try:
        _configure_windows_console()
        from zzz_arcade.tui.app import main

        return main()
    except KeyboardInterrupt:
        return 0
    except BaseException as exc:
        _handle_fatal(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())

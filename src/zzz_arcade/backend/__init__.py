"""绝区零电玩店后台命令行入口。"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import sys
import traceback

from zzz_arcade import APP_NAME, __version__, paths
from zzz_arcade.i18n import LANGUAGES, set_language


def main(argv: list[str] | None = None, *, configure: Callable[[], None] | None = None) -> int:
    # 在加载 OCR、游戏和冻结包依赖之前隔离第三方库的 print。
    stdout = sys.stdout
    sys.stdout = sys.stderr
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        parser = argparse.ArgumentParser(prog="zzz-arcade-backend", description=f"{APP_NAME} 自动化后台")
        parser.add_argument("--version", action="store_true", help="输出版本号并退出")
        parser.add_argument("--check", action="store_true", help="执行环境与模型预检并退出")
        parser.add_argument("--client-pid", type=int, help="安装更新前需等待退出的客户端进程号")
        parser.add_argument("--language", choices=LANGUAGES, default="zh", help="发给客户端的文字所用的语言")
        args = parser.parse_args(argv)
        set_language(args.language)
        if args.client_pid is not None and args.client_pid <= 0:
            parser.error("--client-pid 必须是正整数")
        if args.version or args.check:
            stdout.reconfigure(encoding="utf-8", line_buffering=True)
        if args.version:
            print(f"{APP_NAME} {__version__}", file=stdout)
            return 0
        if configure is not None:
            configure()
        from zzz_arcade.backend.app import Backend, run_preflight_check
        from zzz_arcade.core.win32_input import set_dpi_aware

        set_dpi_aware()
        if args.check:
            return run_preflight_check(stdout)
        # 异常退出时读线程可能仍在等客户端输入，不能占着解释器关停时要获取的 stdin 缓冲锁。
        return Backend(stdin=sys.stdin.buffer.raw, stdout=stdout.buffer, client_pid=args.client_pid).run()
    except Exception:
        detail = traceback.format_exc()
        sys.stderr.write(detail)
        directory = paths.log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "crash.log").write_text(detail, encoding="utf-8")
        return 1

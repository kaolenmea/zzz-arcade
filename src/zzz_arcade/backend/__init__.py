"""Command-line entry point of the ZZZ Arcade backend."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import sys
import traceback

from zzz_arcade import APP_NAME, __version__, paths
from zzz_arcade.i18n import LANGUAGES, set_language


def main(argv: list[str] | None = None, *, configure: Callable[[], None] | None = None) -> int:
    # Isolate prints from third-party libraries before loading OCR, the games and frozen
    # dependencies.
    stdout = sys.stdout
    sys.stdout = sys.stderr
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        parser = argparse.ArgumentParser(prog="zzz-arcade-backend", description=f"{APP_NAME} automation backend")
        parser.add_argument("--version", action="store_true", help="print the version and exit")
        parser.add_argument("--check", action="store_true", help="check the environment and model, then exit")
        parser.add_argument("--client-pid", type=int, help="process ID of the client to wait for before installing an update")
        parser.add_argument("--language", choices=LANGUAGES, default="zh", help="language of the text sent to the client")
        args = parser.parse_args(argv)
        set_language(args.language)
        if args.client_pid is not None and args.client_pid <= 0:
            parser.error("--client-pid must be a positive integer")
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
        # On an abnormal exit the reader thread may still be waiting for client input; it must not
        # hold the stdin buffer lock that the interpreter needs to shut down.
        return Backend(stdin=sys.stdin.buffer.raw, stdout=stdout.buffer, client_pid=args.client_pid).run()
    except Exception:
        detail = traceback.format_exc()
        sys.stderr.write(detail)
        directory = paths.log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "crash.log").write_text(detail, encoding="utf-8")
        return 1

"""Run state, log channel and cooperative stop signal."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
import threading

from zzz_arcade.i18n import tr


class Stop(Exception):
    """A normal stop of the current automation (hotkey, window switch, failed recognition or
    cancelled by the user).
    """


class RunState(str, Enum):
    IDLE = "idle"
    ARMED = "armed"
    RUNNING = "running"
    DONE = "done"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class RunContext:
    """The channel through which the automation thread reports its state to the backend and receives
    stop requests.
    """

    stop_event: threading.Event = field(default_factory=threading.Event)
    on_log: Callable[[str], None] | None = None
    on_status: Callable[[RunState, str], None] | None = None
    on_progress: Callable[[str, int, int], None] | None = None

    def log(self, message: str) -> None:
        if self.on_log is not None:
            self.on_log(message)
        else:
            print(message, flush=True)

    def set_status(self, state: RunState, summary: str) -> None:
        if self.on_status is not None:
            self.on_status(state, summary)

    def set_progress(self, label: str, done: int, total: int) -> None:
        """Report one progress value (such as achievements 12/30); the client shows one progress bar
        per label.
        """
        if self.on_progress is not None:
            self.on_progress(label, done, total)

    def request_stop(self) -> None:
        self.stop_event.set()

    def check_stop(self) -> None:
        if self.stop_event.is_set():
            raise Stop(tr("已手动停止"))

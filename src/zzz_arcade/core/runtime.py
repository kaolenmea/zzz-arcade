"""统一运行状态、日志通道与协作式停止信号。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
import threading


class Stop(Exception):
    """正常中止当前自动化流程（热键、切窗、识别失败或用户取消）。"""


class RunState(str, Enum):
    IDLE = "就绪"
    ARMED = "待命"
    RUNNING = "运行中"
    DONE = "已完成"
    STOPPED = "已停止"
    ERROR = "异常"


@dataclass
class RunContext:
    """后台自动化线程与 TUI 之间的唯一通信边界。"""

    stop_event: threading.Event = field(default_factory=threading.Event)
    on_log: Callable[[str], None] | None = None
    on_status: Callable[[RunState, str], None] | None = None

    def log(self, message: str) -> None:
        if self.on_log is not None:
            self.on_log(message)
        else:
            print(message, flush=True)

    def set_status(self, state: RunState, summary: str) -> None:
        if self.on_status is not None:
            self.on_status(state, summary)

    def request_stop(self) -> None:
        self.stop_event.set()

    def check_stop(self) -> None:
        if self.stop_event.is_set():
            raise Stop("已停止")

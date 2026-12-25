"""统一运行状态、日志通道与协作式停止信号。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
import threading

from zzz_arcade.i18n import tr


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
    """自动化线程向后台报告运行状态并接收停止请求的通道。"""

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
        """上报一项进度（如「成就」12/30），客户端按 label 各显示一条进度条。"""
        if self.on_progress is not None:
            self.on_progress(label, done, total)

    def request_stop(self) -> None:
        self.stop_event.set()

    def check_stop(self) -> None:
        if self.stop_event.is_set():
            raise Stop(tr("已手动停止"))

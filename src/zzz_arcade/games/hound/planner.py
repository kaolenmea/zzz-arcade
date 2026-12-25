"""把识别到的画面交给 C++ 推演，取回下一步怎么走。"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from .field import COLS, HOME, ROWS, Scene

WAIT, DOWN, LEFT, RIGHT, UP_LEFT, UP_RIGHT, PLUNGE, PLUNGE_LEFT, PLUNGE_RIGHT, PULL_LEFT, PULL_RIGHT, PULL_UP, CUT_LEFT, CUT_RIGHT, CUT_UP = range(15)


class Tuning(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in ("shake", "drop", "fade", "fall", "prick", "thrust", "immune", "wave", "sweep")]
    _fields_ += [(name, ctypes.c_float) for name in ("pome", "coin", "dig", "swat", "second", "risk", "close", "lean", "middle", "brink", "idle", "scent", "linger")]
    _fields_ += [(name, ctypes.c_int) for name in ("horizon", "width")]


@dataclass(frozen=True)
class Move:
    # 先走到这一列，再做 kind
    col: int
    kind: int
    value: float
    doomed: bool
    # 推演里之后打算怎么走，含第一步
    path: tuple[int, ...] = ()


_library = ctypes.CDLL(str(Path(__file__).with_name("dig.dll" if sys.platform == "win32" else "dig.so")))
_library.dig_plan.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Tuning), ctypes.c_void_p]
_library.dig_plan.restype = None
_library.dig_loose.argtypes = [ctypes.c_void_p] * 4
_library.dig_loose.restype = None


# 画面上方还要记住几行，滚出去的方块照样会掉下来
ABOVE = 5


@dataclass
class Grid:
    """推演用的场地：上面 ABOVE 行是记住的，接着是画面里的 ROWS 行，最后一行没看见。"""

    kind: np.ndarray
    hits: np.ndarray
    fade: np.ndarray
    shake: np.ndarray
    slide: np.ndarray
    spikes: np.ndarray
    # 刺块被碰过后，离长刺缩回去还有几拍
    armed: np.ndarray
    # 每列、每行的激光从第几拍照到第几拍，没有就是 (0, 0)
    pillars: np.ndarray
    bars: np.ndarray

    @classmethod
    def blank(cls) -> Grid:
        rows = ABOVE + ROWS + 1
        return cls(*(np.zeros((rows, COLS), np.uint8) for _ in range(7)), np.zeros((COLS, 2), np.int16), np.zeros((rows, 2), np.int16))

    def show(self, scene: Scene) -> None:
        for name in ("kind", "hits", "fade", "slide", "spikes"):
            getattr(self, name)[ABOVE:] = getattr(scene, name)

    def loose(self) -> np.ndarray:
        """哪些格子已经没有支撑，过一会就会往下掉。"""
        out = np.zeros_like(self.kind)
        _library.dig_loose(self.kind.ctypes.data, self.fade.ctypes.data, self.slide.ctypes.data, out.ctypes.data)
        return out > 0


def plan(grid: Grid, x: float, tuning: Tuning, *, lock: int = 0, going: int = 9) -> Move:
    """狗站在横坐标 x（可以在两列之间）时最好的下一步。lock 是刚挖完还有几拍不能动，going 是正按着哪个方向（-1 左，1 右，2 下，9 没按），接着做下去有加分，免得来回改主意。"""
    out = (ctypes.c_int * 36)()
    grids = (grid.kind, grid.hits, grid.fade, grid.shake, grid.slide, grid.spikes, grid.armed, grid.pillars, grid.bars)
    _library.dig_plan(*(a.ctypes.data for a in grids), ABOVE + HOME, x, lock, going, ctypes.byref(tuning), out)
    path = tuple(out[4:4 + out[3]])
    return Move(out[2], path[0] if path else WAIT, out[0] / 100, bool(out[1]), path)

"""Hands the recognized picture to the C++ rollouts and gets the next step back."""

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
    # go to this column first, then do kind
    col: int
    kind: int
    value: float
    doomed: bool
    # what the rollout plans to do from here, including the first step
    path: tuple[int, ...] = ()


_library = ctypes.CDLL(str(Path(__file__).with_name("dig.dll" if sys.platform == "win32" else "dig.so")))
_library.dig_plan.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Tuning), ctypes.c_void_p]
_library.dig_plan.restype = None
_library.dig_loose.argtypes = [ctypes.c_void_p] * 4
_library.dig_loose.restype = None


# Rows to remember above the picture, since blocks that scrolled out still fall down
ABOVE = 5


@dataclass
class Grid:
    """The field for the rollouts: the top ABOVE rows are remembered, then come the ROWS rows of the
    picture, and the last row has not been seen.
    """

    kind: np.ndarray
    hits: np.ndarray
    fade: np.ndarray
    shake: np.ndarray
    slide: np.ndarray
    spikes: np.ndarray
    # Ticks until the long spikes of a touched spike block go back in
    armed: np.ndarray
    # The ticks from and until which each column's and row's laser fires, (0, 0) if none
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
        """Which cells have lost their support and will fall soon."""
        out = np.zeros_like(self.kind)
        _library.dig_loose(self.kind.ctypes.data, self.fade.ctypes.data, self.slide.ctypes.data, out.ctypes.data)
        return out > 0


def plan(grid: Grid, x: float, tuning: Tuning, *, lock: int = 0, going: int = 9) -> Move:
    """The best next step with the hound at x (possibly between two columns). lock is how many ticks
    it cannot move after digging, and going is the direction being held (-1 left, 1 right, 2
    down, 9 none); continuing it gets a bonus, to avoid changing plans back and forth.
    """
    out = (ctypes.c_int * 36)()
    grids = (grid.kind, grid.hits, grid.fade, grid.shake, grid.slide, grid.spikes, grid.armed, grid.pillars, grid.bars)
    _library.dig_plan(*(a.ctypes.data for a in grids), ABOVE + HOME, x, lock, going, ctypes.byref(tuning), out)
    path = tuple(out[4:4 + out[3]])
    return Move(out[2], path[0] if path else WAIT, out[0] / 100, bool(out[1]), path)

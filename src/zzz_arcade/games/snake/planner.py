"""Forward rollout planning for the normal mode: hands the board to the native library, which
simulates the next few seconds many times and picks a direction and whether to boost.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import os
from pathlib import Path
import sys

import numpy as np

from .board import COLS, ROWS, Cell, View
from .brain import _distance
from .enemies import Snake

_LIBRARY = Path(__file__).with_name("rollout.dll" if sys.platform == "win32" else "rollout.so")
_KEYS = "wdsa"
_KINDS = {"紫": 0, "粉": 1, "红": 2, "金": 3, "深蓝": 4, "冰": 5}
_FOODS = {"宝石": 2, "星星": 3, "绿箭头": 4, "清场球": 5}
_INTS = np.ctypeslib.ndpointer(np.int32, flags="C")


def _codes(cells) -> list[int]:
    return [y * COLS + x for x, y in cells if 0 <= x < COLS and 0 <= y < ROWS]


class Planner:
    def __init__(self) -> None:
        self._lib = ctypes.CDLL(str(_LIBRARY))
        self._lib.snake_open.restype = ctypes.c_void_p
        self._lib.snake_open.argtypes = [ctypes.c_int]
        self._lib.snake_close.argtypes = [ctypes.c_void_p]
        self._lib.snake_plan.argtypes = [
            ctypes.c_void_p, _INTS, ctypes.c_int, ctypes.c_int, ctypes.c_int, _INTS, ctypes.c_int,
            _INTS, ctypes.c_int, _INTS, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._pool = self._lib.snake_open(os.cpu_count())
        self._turn = 0
        # (expected value, number of rollouts) of the last plan, for the log
        self.stats = (0.0, 0)

    def close(self) -> None:
        self._lib.snake_close(self._pool)

    def plan(
        self, view: View, trail: Sequence[Cell], snakes: Sequence[Snake], *,
        now: float, grow: int, arrow: float, arrow_wait: float, rainbow: float, boosting: bool, budget: float,
        lead: str | None = None, lead_left: float = 0.0,
    ) -> tuple[str, bool]:
        """Return (direction, whether to hold boost). now is the time of this frame, grow is how
        many more steps the tail stays in place, arrow and rainbow are the remaining seconds of
        the two states, and arrow_wait is how many seconds until the green arrow takes effect.

        If lead is given, the current cell's direction has already been sent as lead and takes
        lead_left more seconds; the move for the cell after it is returned.
        """
        body = set(trail)
        rows: list[int] = []
        count = 0
        tracked: set[Cell] = set()
        # Walls that do not move; own cells missing from the trail count too
        still = view.obstacles | view.body
        for snake in snakes:
            # Least and most seconds since the last move
            least, most = (min(max(now - t, 0), 9) for t in reversed(snake.moved))
            # Enemies whose head or neck overlaps the player are clashing and do not move; one that
            # is visible but has not moved for long is a misread part of a coiled long snake.
            if body.intersection(snake.cells[:2]) or not (snake.dying or snake.unseen) and least > 0.8:
                still = still.union(snake.cells)
                continue
            # Body cells that overlap have just been vacated by the player's tail, so remove them.
            cells = _codes(c for c in snake.cells if c not in body)
            if snake.dying:
                rows += [_KINDS[snake.kind], len(cells), -1, 0, 65, 0, 0, 0, -1, *cells]
            else:
                rows += [
                    _KINDS[snake.kind], len(cells), snake.grow,
                    round(least * 1000), round(most * 1000), int(snake.unseen), snake.hidden,
                    int(snake.leaving and snake.cells[-1] not in body),
                    -1 if snake.depth is None else round(snake.depth * 1000), *cells,
                ]
            tracked.update(snake.cells)
            count += 1
        # Enemy cells not strung into a snake are mostly debris: block them for 0.2 s, then release
        # them from near to far. If an enemy really has just come out, it will be a snake in the
        # next frame.
        loose = _codes(sorted(view.enemies - tracked - still - body, key=lambda cell: _distance(cell, trail[0])))
        if loose:
            rows += [0, len(loose), -1, 200, 200, 0, 0, 0, -1, *loose]
            count += 1
        walls = _codes(still - tracked - body)
        food = [v for c in _codes(view.beans) for v in (c, 1)]
        for cell, item in view.items.items():
            food += [v for c in _codes([cell]) for v in (c, _FOODS[item])]
        boost, stats = ctypes.c_int(), (ctypes.c_double * 2)()
        self._turn += 1
        trail_codes = _codes(trail)
        key = self._lib.snake_plan(
            self._pool, np.array(trail_codes, np.int32), len(trail_codes), grow, _KEYS.index(view.head.key),
            np.array(walls, np.int32), len(walls), np.array(rows, np.int32), count,
            np.array(food, np.int32), len(food) // 2, arrow, arrow_wait, rainbow, int(boosting),
            -1 if lead is None else _KEYS.index(lead), lead_left, budget * 1000,
            self._turn, ctypes.byref(boost), stats,
        )
        self.stats = (stats[0], int(stats[1]))
        return (lead or view.head.key if key < 0 else _KEYS[key]), bool(boost.value)

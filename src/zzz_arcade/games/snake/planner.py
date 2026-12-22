"""常规模式的前向推演规划：把棋盘交给原生库，反复模拟未来几秒后选出方向和是否加速。"""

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
        # 上一次规划的 (期望值, 推演次数)，供记录
        self.stats = (0.0, 0)

    def close(self) -> None:
        self._lib.snake_close(self._pool)

    def plan(
        self, view: View, trail: Sequence[Cell], snakes: Sequence[Snake], *,
        now: float, grow: int, arrow: float, arrow_wait: float, rainbow: float, boosting: bool, budget: float,
        lead: str | None = None, lead_left: float = 0.0,
    ) -> tuple[str, bool]:
        """返回 (方向, 是否按住加速)。now 是这一帧的时刻，grow 是蛇尾还要停几步，arrow、rainbow 是两种状态的剩余秒数，
        arrow_wait 是绿箭头还要几秒才生效。

        给出 lead 时，当前这格的方向已经按 lead 发出，还要 lead_left 秒走完，返回的是再下一格的走法。
        """
        body = set(trail)
        rows: list[int] = []
        count = 0
        tracked: set[Cell] = set()
        # 不会动的墙；轨迹里没有的自身格子也算
        still = view.obstacles | view.body
        for snake in snakes:
            # 离上次前进过了多久，最少和最多各几秒
            least, most = (min(max(now - t, 0), 9) for t in reversed(snake.moved))
            # 头颈和自己重叠的是正在对撞的敌蛇，原地不动；看得见却停了很久的是盘起来的长蛇被认错的一段。
            if body.intersection(snake.cells[:2]) or not (snake.dying or snake.unseen) and least > 0.8:
                still = still.union(snake.cells)
                continue
            # 身体有几格重叠是我方蛇尾刚让开，去掉那几格。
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
        # 没串成蛇的敌蛇格子多半是爆炸碎片，挡 0.2 秒后由近到远逐格消失；真是刚钻出来的敌蛇，下一帧就会串成蛇。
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

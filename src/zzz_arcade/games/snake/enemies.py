"""跨帧追踪敌蛇：把每帧零散的敌蛇格子串成从头到尾有序的蛇身。

单看一帧，贴身折叠、弹字遮挡或红蛇前半段的纯色都会让蛇头忽隐忽现；而两次决策之间敌蛇只前进一两格，
顺着上一次的蛇头去接新长出来的格子就能一直认准它。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass, replace
from math import inf

import numpy as np

from .board import COLS, DIRECTIONS, ROWS, Cell, Head, reach

# 两次更新之间一条蛇最多前进这么多格（掉帧时留出余量）。
MAX_ADVANCE = 5


@dataclass
class Snake:
    kind: str
    cells: list[Cell]
    # 还会停在原地的尾步数：蛇头前进而蛇尾没动，说明还在从洞口钻出来或刚吃过东西
    grow: int = 0
    # 不算正在让开的尾格有几节
    size: int = 0
    # 已经死了，正从头部开始逐节消散，剩下的身体照样挡路
    dying: bool = False
    # 上次更新时头部连着有几节看不见
    hidden: int = 0
    # 蛇头走进现在这格的时刻在 (moved[0], moved[1]] 之间
    moved: tuple[float, float] = (-inf, inf)
    # 蛇头前方被弹字挡着，可能已经往前走了
    unseen: bool = False
    # 前沿伸进头格多深（格），量不出来时为 None
    depth: float | None = None

    def __post_init__(self) -> None:
        self.size = self.size or len(self.cells)

    @property
    def leaving(self) -> bool:
        """蛇头已经进了新格，尾格还没清空。"""
        return len(self.cells) > self.size

    def measure(self, before: int, advanced: bool, now: float) -> None:
        """更新 grow 和 size，before 是上次更新时的节数。

        蛇头进新格后，尾格要再过不到半步才清空，这段时间会多出一节；过了还在，或者多出两节，才是在变长。
        """
        count, settled = len(self.cells), now - self.moved[1] > 0.12
        if count > self.size + 1 or count > self.size and settled:
            self.grow, self.size = 3, count if settled or self.grow else count - 1
        elif count < self.size or count == self.size and (advanced or count < before):
            # 蛇头钻进被挡住的格子时，只看得见蛇尾在缩短，长度其实没变
            self.grow, self.size = 0, self.size if self.unseen else count
        elif self.grow:
            self.size = count

    def shaded(self, covered: Set[Cell]) -> bool:
        return any(c in covered for c in _around(self.cells[0]) if c not in self.cells[:2])

    @property
    def key(self) -> str:
        """最近一次移动的方向，至少要有两节。"""
        (x, y), (px, py) = self.cells[:2]
        return next(k for k, (dx, dy) in DIRECTIONS.items() if (px + dx, py + dy) == (x, y))

    @property
    def head(self) -> Head:
        x, y = self.cells[0]
        return Head(float(x), float(y), self.key)


def pinpoint(snake: Snake, ground: np.ndarray) -> Snake:
    """逐像素量蛇头前沿的位置。新格要伸进去小半才认得出来，前沿伸进去一成就知道拐向哪边了。"""
    x, y = snake.cells[0]
    exits = {
        (x + dx, y + dy): reach(ground, (x + dx, y + dy), key)
        for key, (dx, dy) in DIRECTIONS.items()
        if 0 <= x + dx < COLS and 0 <= y + dy < ROWS and (x + dx, y + dy) != snake.cells[1]
    }
    entered = [cell for cell, depth in exits.items() if 0.1 < depth < 1]
    if len(entered) == 1:
        # 尾巴还停着的，走进新格也不缩短
        return replace(
            snake, cells=entered + snake.cells, size=snake.size + (snake.grow > 0), depth=exits[entered[0]],
        )
    depth = reach(ground, snake.cells[0], snake.key)
    if entered or depth == 1 and min(exits.values(), default=1) == 1:
        return snake
    return replace(snake, depth=depth)


def _around(cell: Cell) -> list[Cell]:
    x, y = cell
    return [(x + dx, y + dy) for dx, dy in DIRECTIONS.values()]


def _bridge(snake: list[Cell], covered: Set[Cell], beside: Callable[[Cell], list[Cell]]) -> list[Cell]:
    """从蛇头穿过被挡住的格子、通到露在外面的蛇身的最短一段，最多三格，接不上时为空。"""
    paths = [[snake[0]]]
    for _ in range(3):
        paths = [[*path, c] for path in paths for c in _around(path[-1]) if c in covered and c not in snake + path]
        for path in paths:
            if beside(path[-1]):
                return path[1:]
    return []


def _thread(cells: dict[Cell, float]) -> list[list[Cell]]:
    """把一团没有历史的格子按颜色深浅串成蛇：从最深的一端出发，每步走向颜色最接近的邻格。

    红蛇前半段是同一种纯色，最深的格子不止一个，这时从只有一个邻格的端点出发。
    """
    left = dict(cells)
    chains = []
    while left:
        top = max(left.values())
        start = min(
            (c for c, shade in left.items() if shade >= top - 2),
            key=lambda c: (sum(n in left for n in _around(c)), -left[c], c),
        )
        chain = [start]
        shade = left.pop(start)
        while True:
            onward = [n for n in _around(chain[-1]) if n in left]
            if not onward:
                break
            # 同色段里优先走出路少的格子，避免把折叠的一排落在后面。
            nxt = min(
                onward,
                key=lambda c: (round(abs(shade - left[c]) / 4), sum(n in left for n in _around(c)), c),
            )
            chain.append(nxt)
            shade = left.pop(nxt)
        chains.append(chain)
    return chains


class EnemyTracker:
    def __init__(self) -> None:
        self.snakes: list[Snake] = []
        # 这一帧里的爆炸碎片，颜色和敌蛇一样，但不挡路
        self.debris: set[Cell] = set()
        # 敌蛇身体消散的格子和时刻
        self._burst: dict[Cell, float] = {}
        self._last = -inf

    def update(self, shades: Mapping[Cell, tuple[str, float]], covered: Set[Cell], now: float) -> list[Snake]:
        """用这一帧的敌蛇格子（色系，越大越靠近蛇头的深浅）推进所有敌蛇，covered 是被弹字挡住的格子。"""
        fresh = {cell: value for cell, value in shades.items()}
        before = {id(snake): len(snake.cells) for snake in self.snakes}
        alive: list[Snake] = []
        for snake in self.snakes:
            seen = [i for i, c in enumerate(snake.cells) if c in fresh and fresh[c][0] == snake.kind]
            if not seen:
                if not snake.dying and covered.issuperset(snake.cells):
                    alive.append(snake)
                elif snake.dying:
                    self._burst |= dict.fromkeys(snake.cells, now)
                continue
            # 头部看不见的节数越来越多才是在消散；弹字也会盖住头，但盖住的地方不会往后扩大。
            if seen[0] >= 3 and seen[0] > snake.hidden > 0:
                snake.dying = True
            snake.hidden = seen[0]
            if snake.dying:
                self._burst |= dict.fromkeys(snake.cells[: seen[0]], now)
                snake.cells = snake.cells[seen[0] : seen[-1] + 1]
                alive.append(snake)
                continue
            # 蛇头不会后退，只有尾巴会缩短，最后一节可见的格子之前都还在，再往后被挡住的可能还在。
            end = seen[-1] + 1
            while end < len(snake.cells) and snake.cells[end] in covered:
                end += 1
            snake.cells = snake.cells[:end]
            alive.append(snake)
        for snake in alive:
            for cell in snake.cells:
                fresh.pop(cell, None)
        heads = {id(snake): snake.cells[0] for snake in alive}
        stuck = [snake for snake in alive if not snake.dying and not self._extend(snake, fresh, covered)]
        for snake in stuck:
            self._regrow(snake, fresh, covered)
        for snake in alive:
            advanced = snake.cells[0] != heads[id(snake)]
            if advanced:
                snake.moved = self._last, now
            # 蛇尾被挡住时看不到它离开，按长度算
            keep = snake.size + (now - snake.moved[1] <= 0.12)
            while not snake.grow and len(snake.cells) > keep and snake.cells[-1] in covered:
                snake.cells.pop()
            snake.unseen = snake.shaded(covered)
            snake.measure(before[id(snake)], advanced, now)
        groups: dict[str, dict[Cell, float]] = {}
        for cell, (kind, shade) in fresh.items():
            groups.setdefault(kind, {})[cell] = shade
        self._burst = {c: t for c, t in self._burst.items() if now - t < 0.4}
        self.debris = set()
        for kind, cells in groups.items():
            for chain in _thread(cells):
                # 刚露头的多半还没从洞口钻完
                alive.append(Snake(kind, chain, grow=3, moved=(-inf, now)))
                # 实机日志里，刚消散的地方旁边突然冒出的一两格，98% 是碎片。下一帧还在就是真的敌蛇。
                if len(chain) <= 2 and any(abs(x - u) <= 1 and abs(y - v) <= 1 for x, y in chain for u, v in self._burst):
                    self.debris.update(chain)
        for snake in alive:
            snake.unseen = snake.shaded(covered)
        self.snakes = alive
        self._last = now
        return [snake for snake in alive if len(snake.cells) >= 2 and not self.debris.issuperset(snake.cells)]

    @staticmethod
    def _extend(snake: Snake, fresh: dict[Cell, tuple[str, float]], covered: Set[Cell]) -> int:
        """沿蛇头接上新长出来的格子，有岔路时走颜色最深的一边，返回前进的格数。"""

        def beside(cell: Cell) -> list[Cell]:
            return [n for n in _around(cell) if n in fresh and fresh[n][0] == snake.kind]

        for step in range(MAX_ADVANCE):
            onward = beside(snake.cells[0])
            if not onward:
                # 中间几格被弹字或清场球挡住时跨过去接
                bridge = _bridge(snake.cells, covered, beside)
                if not bridge:
                    return step
                snake.cells[:0] = bridge[::-1]
                onward = beside(bridge[-1])
            nxt = max(onward, key=lambda c: fresh[c][1])
            del fresh[nxt]
            snake.cells.insert(0, nxt)
        return MAX_ADVANCE

    def _regrow(self, snake: Snake, fresh: dict[Cell, tuple[str, float]], covered: Set[Cell]) -> None:
        """魔豆的光晕会让蛇头前方多认出一格假头。真头从颈部另一侧长出来时，扔掉假头重新接。"""
        for i, neck in enumerate(snake.cells[1:3], 1):
            if any(n in fresh and fresh[n][0] == snake.kind for n in _around(neck)):
                del snake.cells[:i]
                self._extend(snake, fresh, covered)
                return

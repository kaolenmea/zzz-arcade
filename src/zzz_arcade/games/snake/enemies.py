"""Tracks enemy snakes across frames: strings the scattered enemy cells of each frame into bodies
ordered from head to tail.

In a single frame, tight folds, popup text or the solid color of a red snake's front half make
heads come and go. Between two decisions, however, an enemy moves only one or two cells, so
attaching the new cells to the previous head keeps track of it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass, replace
from math import inf

import numpy as np

from .board import COLS, DIRECTIONS, ROWS, Cell, Head, reach

# The most cells a snake moves between two updates (with room for dropped frames).
MAX_ADVANCE = 5


@dataclass
class Snake:
    kind: str
    cells: list[Cell]
    # Steps the tail will still stay in place: if the head advances and the tail does not, the snake
    # is still coming out of its hole or has just eaten
    grow: int = 0
    # Number of segments, not counting the tail cell being vacated
    size: int = 0
    # Dead and dissolving segment by segment from the head; the rest of the body still blocks the
    # way
    dying: bool = False
    # How many segments in a row at the head were hidden at the last update
    hidden: int = 0
    # The head entered its current cell at a time in (moved[0], moved[1]]
    moved: tuple[float, float] = (-inf, inf)
    # Popup text hides the cell ahead of the head, so it may already have moved on
    unseen: bool = False
    # How deep (in cells) the front has entered the head cell, None if it cannot be measured
    depth: float | None = None

    def __post_init__(self) -> None:
        self.size = self.size or len(self.cells)

    @property
    def leaving(self) -> bool:
        """The head has entered a new cell and the tail cell is not empty yet."""
        return len(self.cells) > self.size

    def measure(self, before: int, advanced: bool, now: float) -> None:
        """Update grow and size; before is the number of segments at the last update.

        After the head enters a new cell, the tail cell takes up to half a step to clear, which
        shows one extra segment. Only if it stays longer, or there are two extra segments, is the
        snake growing.
        """
        count, settled = len(self.cells), now - self.moved[1] > 0.12
        if count > self.size + 1 or count > self.size and settled:
            self.grow, self.size = 3, count if settled or self.grow else count - 1
        elif count < self.size or count == self.size and (advanced or count < before):
            # When the head enters a hidden cell only the tail visibly shortens; the length has not
            # really changed
            self.grow, self.size = 0, self.size if self.unseen else count
        elif self.grow:
            self.size = count

    def shaded(self, covered: Set[Cell]) -> bool:
        return any(c in covered for c in _around(self.cells[0]) if c not in self.cells[:2])

    @property
    def key(self) -> str:
        """Direction of the last move; needs at least two segments."""
        (x, y), (px, py) = self.cells[:2]
        return next(k for k, (dx, dy) in DIRECTIONS.items() if (px + dx, py + dy) == (x, y))

    @property
    def head(self) -> Head:
        x, y = self.cells[0]
        return Head(float(x), float(y), self.key)


def pinpoint(snake: Snake, ground: np.ndarray) -> Snake:
    """Measure the front of the head pixel by pixel. A new cell is recognized only once a good part
    is filled, but a tenth is enough to tell which way the head turned.
    """
    x, y = snake.cells[0]
    exits = {
        (x + dx, y + dy): reach(ground, (x + dx, y + dy), key)
        for key, (dx, dy) in DIRECTIONS.items()
        if 0 <= x + dx < COLS and 0 <= y + dy < ROWS and (x + dx, y + dy) != snake.cells[1]
    }
    entered = [cell for cell, depth in exits.items() if 0.1 < depth < 1]
    if len(entered) == 1:
        # If the tail is still staying in place, entering a new cell does not shorten it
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
    """The shortest path from the head through hidden cells to the visible body, at most three
    cells; empty if they do not connect.
    """
    paths = [[snake[0]]]
    for _ in range(3):
        paths = [[*path, c] for path in paths for c in _around(path[-1]) if c in covered and c not in snake + path]
        for path in paths:
            if beside(path[-1]):
                return path[1:]
    return []


def _thread(cells: dict[Cell, float]) -> list[list[Cell]]:
    """String a group of cells without history into a snake by shade: start at the deepest end and
    step to the neighbor with the closest color.

    The front half of a red snake is one solid color with several deepest cells; in that case
    start from an end with a single neighbor.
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
            # Within the same color go to cells with fewer exits first, so a folded row is not left
            # behind.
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
        # Explosion debris in this frame: same colors as enemies, but it does not block the way
        self.debris: set[Cell] = set()
        # Cells where enemy bodies dissolved, and when
        self._burst: dict[Cell, float] = {}
        self._last = -inf

    def update(self, shades: Mapping[Cell, tuple[str, float]], covered: Set[Cell], now: float) -> list[Snake]:
        """Advance all enemies with this frame's enemy cells (color family and shade, larger is
        closer to the head); covered are the cells hidden by popup text.
        """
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
            # Only a growing number of hidden segments at the head means dissolving; popup text can
            # also hide the head, but the hidden part does not grow backwards.
            if seen[0] >= 3 and seen[0] > snake.hidden > 0:
                snake.dying = True
            snake.hidden = seen[0]
            if snake.dying:
                self._burst |= dict.fromkeys(snake.cells[: seen[0]], now)
                snake.cells = snake.cells[seen[0] : seen[-1] + 1]
                alive.append(snake)
                continue
            # Heads never move back and only tails shorten: everything before the last visible cell
            # is still there, and hidden cells after it may be too.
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
            # A hidden tail cannot be seen leaving, so go by length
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
                # A snake that has just appeared is usually still coming out of its hole
                alive.append(Snake(kind, chain, grow=3, moved=(-inf, now)))
                # In logs from real runs, one or two cells suddenly appearing next to a spot that
                # has just dissolved are debris 98% of the time. If they are still there in the next
                # frame, it is a real enemy.
                if len(chain) <= 2 and any(abs(x - u) <= 1 and abs(y - v) <= 1 for x, y in chain for u, v in self._burst):
                    self.debris.update(chain)
        for snake in alive:
            snake.unseen = snake.shaded(covered)
        self.snakes = alive
        self._last = now
        return [snake for snake in alive if len(snake.cells) >= 2 and not self.debris.issuperset(snake.cells)]

    @staticmethod
    def _extend(snake: Snake, fresh: dict[Cell, tuple[str, float]], covered: Set[Cell]) -> int:
        """Attach newly grown cells to the head, taking the deepest color at forks, and return how
        many cells it moved.
        """

        def beside(cell: Cell) -> list[Cell]:
            return [n for n in _around(cell) if n in fresh and fresh[n][0] == snake.kind]

        for step in range(MAX_ADVANCE):
            onward = beside(snake.cells[0])
            if not onward:
                # Bridge a few cells hidden by popup text or the clear ball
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
        """The halo of a magic bean can add a false head cell in front of the head. When the real
        head grows out on the other side of the neck, drop the false one and attach again.
        """
        for i, neck in enumerate(snake.cells[1:3], 1):
            if any(n in fresh and fresh[n][0] == snake.kind for n in _around(neck)):
                del snake.cells[:i]
                self._extend(snake, fresh, covered)
                return

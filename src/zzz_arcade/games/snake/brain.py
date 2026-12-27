"""Boost and shorten modes: choose the next direction, starting from the cell center about to be
reached.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .board import COLS, DIRECTIONS, ROWS, Cell, View, advance

_NEIGHBORS = {
    (x, y): {
        key: (x + dx, y + dy)
        for key, (dx, dy) in DIRECTIONS.items()
        if 0 <= x + dx < COLS and 0 <= y + dy < ROWS
    }
    for x in range(COLS)
    for y in range(ROWS)
}


def _distance(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _cost(start: Cell, blocked: set[Cell], targets: dict[Cell, int]) -> int:
    """Steps to the nearest target by breadth-first search, 0 if there is no target."""
    if not targets:
        return 0
    queue = deque([(start, 0)])
    seen = blocked | {start}
    best = COLS * ROWS
    while queue:
        cell, steps = queue.popleft()
        if steps >= best + 8:
            break
        if cell in targets:
            best = min(best, steps + targets[cell])
        for nxt in _NEIGHBORS[cell].values():
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, steps + 1))
    return best


def choose(view: View, mode: str) -> str:
    start, forward = view.head.next_cell, view.head.key
    blocked = view.body | view.enemies | view.obstacles | {start, advance(start, forward, -1)}
    options = {key: cell for key, cell in _NEIGHBORS[start].items() if cell not in blocked}
    if not options:
        return forward
    # In shorten mode, ram enemy heads; the closer to the head the better.
    targets = {
        advance(enemy.next_cell, enemy.key, n): n for enemy in view.heads for n in range(1, 5)
    } if mode == "缩短" else {}
    mask = np.zeros((ROWS, COLS), np.uint8)
    for x, y in blocked:
        if 0 <= x < COLS and 0 <= y < ROWS:
            mask[y, x] = 1
    danger = set()
    for enemy in view.heads:
        danger.update(advance(enemy.next_cell, enemy.key, n) for n in range(3))

    # When boosting, avoid passages an enemy may close early. The flood fill leaves a ring of
    # turning space for enemies.
    safe = np.zeros_like(mask)
    if mode == "加速":
        for x, y in danger | view.enemies:
            if 0 <= x < COLS and 0 <= y < ROWS:
                safe[y, x] = 1
        safe = cv2.dilate(safe, np.ones((3, 3), np.uint8)) | mask

    def score(key: str) -> tuple[int, int, float]:
        cell = options[key]
        area = cv2.floodFill(mask.copy(), None, cell, 1)[0]
        available = min(area, 2 * len(view.body) + 12)
        risk = 0
        if mode == "加速":
            gap = min((_distance(cell, e) for e in view.enemies), default=COLS)
            risk = 4 * (cell in danger) + max(0, 3 - gap)
        value = 0.25 * (key == forward) - _cost(cell, blocked, targets)
        if mode == "加速":
            if not safe[cell[1], cell[0]]:
                free = cv2.floodFill(safe.copy(), None, cell, 1)[0]
                value -= 0.5 * max(0, 45 - free)
            gap = min((_distance(cell, e) for e in danger), default=COLS)
            value -= 3 * max(0, 6 - gap)
        if mode == "加速" or not targets:
            # In boost runs, cruise along long straights two cells from the wall and stay short, to
            # leave room for turning.
            value += 4 * (key == forward)
            x, y = cell
            margin = min(x, y, COLS - x - 1, ROWS - y - 1)
            value += 1.5 * (margin in {1, 2})
            # A distant enemy can also seal a narrow passage along the wall. Check the open space
            # ahead before turning in.
            x, y = advance(cell, key, 3)
            space = mask[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
            empty = space.size - cv2.countNonZero(space)
            value -= 0.4 * max(0, 45 - empty)
            value -= 8 * (cell in view.items or cell in view.beans)
        if mode == "加速":
            # Popup text briefly covers the eyes, so prefer routes that need no immediate turn.
            for n in range(1, 3):
                ahead = advance(cell, key, n)
                if ahead not in _NEIGHBORS or ahead in blocked:
                    value -= 9 - n
                    break
        else:
            value -= 25 * (cell in view.items or cell in view.beans)
        return available, -risk, value

    return max(options, key=score)

"""实时抓帧、每格决策和异步转向。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from statistics import median
from time import monotonic

import cv2

from zzz_arcade.core.capture import Game
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import Stop

from .board import (
    COLS, DIRECTIONS, FIELD, ROWS, Cell, View, advance, ended, find_head, popup_head,
    rainbow_segment, read_board,
)
from .brain import choose, should_boost
from .goals import Plan


@dataclass(frozen=True)
class Outcome:
    length: int
    longest_boost: float
    max_length: int


def _opening(g: Game) -> View:
    deadline = monotonic() + 12
    while monotonic() < deadline:
        hsv = cv2.cvtColor(g.frame(FIELD), cv2.COLOR_BGR2HSV)
        head = find_head(hsv)
        if head is not None:
            return read_board(hsv, head)
    raise Stop("等待蛇对蛇开局超时，未找到玩家蛇头")


def _init_trail(view: View) -> deque[Cell]:
    """从开局画面按蛇头反方向还原有序蛇身（头在前，尾在后）。"""
    head_cell = view.head.next_cell
    trail: deque[Cell] = deque([head_cell])
    cur = head_cell
    seen = {head_cell}
    while True:
        nxt = advance(cur, view.head.key, -1)
        if nxt in view.body and nxt not in seen:
            trail.append(nxt)
            seen.add(nxt)
            cur = nxt
            continue
        neighbors = [
            (cur[0] + dx, cur[1] + dy)
            for dx, dy in DIRECTIONS.values()
            if (cur[0] + dx, cur[1] + dy) in view.body and (cur[0] + dx, cur[1] + dy) not in seen
        ]
        if len(neighbors) == 1:
            trail.append(neighbors[0])
            seen.add(neighbors[0])
            cur = neighbors[0]
        else:
            break
    return trail


def _bridge(prev: Cell, cell: Cell, key: str) -> list[Cell]:
    """遮眼期间没有新指令，最多在上次按键生效时转一次弯，按当前朝向倒推拐点。"""
    x, y = prev
    dx, dy = DIRECTIONS[key]
    corner = (x, cell[1]) if dx else (cell[0], y)
    path = []
    for ex, ey in (corner, cell):
        while x != ex or y != ey:
            x += (ex > x) - (ex < x)
            y += (ey > y) - (ey < y)
            path.append((x, y))
    return path


def _update_trail(
    trail: deque[Cell],
    cell: Cell,
    view: View,
    length: int,
    in_rainbow: bool,
) -> None:
    """推进蛇头轨迹并修剪尾部，同时补全弹字或彩虹橙闪导致的蛇身缺口。"""
    trail.extendleft(_bridge(trail[0], cell, view.head.key))

    if in_rainbow:
        while len(trail) > max(length, 1):
            trail.pop()
        tracked = set(trail)
        view.body = tracked
        view.enemies -= tracked
        view.beans -= tracked
        view.items = {c: k for c, k in view.items.items() if c not in tracked}
    else:
        # 只要尾部已离开视觉蛇身就及时裁掉；保留未离开的成长尾节
        while len(trail) > 1 and (
            len(trail) > length + 3 or (len(trail) > length and trail[-1] not in view.body)
        ):
            trail.pop()
        if len(trail) >= 2:
            # 用不含最末尾节的有序轨迹填补吃豆弹字造成的蛇身空洞
            solid = set(list(trail)[:-1])
            view.body |= solid
            view.beans -= solid
            view.items = {c: k for c, k in view.items.items() if c not in solid}


def play(g: Game, r: Reader, plan: Plan, *, log: Callable[[str], None]) -> Outcome:
    opening = _opening(g)
    # 等 START 字样消失后再出发。
    g.wait(1.25)
    previous, direction = opening.head.next_cell, opening.head.key
    steering = direction
    length = maximum = len(opening.body)
    # 进食的分数会遮住几节蛇身，取最近五格的中位数。
    lengths = deque([length], maxlen=5)
    trail = _init_trail(opening)
    boost: float | None = None
    boosting = False
    longest_boost = 0.0
    rainbow_start: float | None = None
    rainbow_steps = 0
    last_rainbow = -10.0
    last_eat = -10.0
    prev_edibles: set[Cell] = opening.beans | opening.items.keys()

    def accelerate() -> None:
        nonlocal boost
        if boost is None:
            g.hold("j")
            boost = monotonic()

    def release(at: float | None = None) -> None:
        nonlocal boost, longest_boost
        if boost is not None:
            longest_boost = max(longest_boost, (seen if at is None else at) - boost)
            boost = None
            g.release("j")

    log(f"蛇对蛇 · {plan.mode}，开始移动")
    start = seen = last_step = monotonic()
    step_dts: deque[float] = deque([0.19], maxlen=4)
    with ThreadPoolExecutor(max_workers=1) as keys:
        pending: deque[Future] = deque([keys.submit(g.key, direction, 0.05)])
        try:
            while True:
                hsv = cv2.cvtColor(g.frame(FIELD), cv2.COLOR_BGR2HSV)
                now = monotonic()
                while pending and pending[0].done():
                    pending.popleft().result()
                head = find_head(hsv)
                if now - last_eat < 0.9:
                    # 得分数字的深色描边常在横向或纵向刚恢复视野时把蛇头方向翻转 180°。
                    if steering in {"a", "d"}:
                        if head is None or advance(previous, head.key) == advance(previous, steering, -1):
                            head = popup_head(hsv, previous, steering)
                    elif head is not None and advance(previous, head.key) == advance(previous, steering, -1):
                        head = None
                if head is None:
                    if plan.mode == "常规" and boosting:
                        boosting = False
                        pending.append(keys.submit(release, now))
                    if ended(hsv):
                        break
                    # 长蛇与敌蛇对撞拼刀时双眼会消失 3–5 秒，留足 8 秒宽限以免误中断对局
                    if now - seen > 8:
                        raise Stop("对局中丢失玩家蛇头")
                    continue
                cell = head.next_cell
                # 得分弹字和进食闪光有时会遮住前缘。排除瞬间掉头和跳格的假眼睛。
                if now - seen < 0.15:
                    if advance(cell, head.key) == advance(cell, direction, -1):
                        continue
                    if abs(previous[0] - cell[0]) + abs(previous[1] - cell[1]) > 3:
                        continue
                seen = now
                if cell == previous or not (0 <= cell[0] < COLS and 0 <= cell[1] < ROWS):
                    continue
                step_dist = max(1, abs(cell[0] - previous[0]) + abs(cell[1] - previous[1]))
                if last_step < now and step_dist <= 3:
                    step_dts.append((now - last_step) / step_dist)
                last_step = now
                previous, direction = cell, head.key
                tracked = (set(trail) | {cell}) if head.rainbow else None
                view = read_board(hsv, head, tracked=tracked)
                if cell in prev_edibles or cell in view.beans or cell in view.items:
                    last_eat = now
                prev_edibles = view.beans | view.items.keys()
                if head.rainbow:
                    last_rainbow = now
                    rainbow_steps += 1
                # 彩虹状态色相循环到橙色时单帧 rainbow 会短暂变 False，结合最近彩虹时间戳识别
                in_rainbow = head.rainbow or (
                    now - last_rainbow < 1.2 and len(view.body) < max(4, length // 2)
                )
                # 彩虹状态可以和敌蛇重叠，连通域只用于避让，长度等恢复橙色后再测。
                if in_rainbow:
                    if rainbow_start is None:
                        rainbow_start = now
                    # 彩虹期间连续进食会使尾巴停住，只沿已走过的轨迹检查增长部分。
                    keep = len(trail)
                    while keep > 0 and keep + step_dist > length and not rainbow_segment(hsv, trail[keep - 1]):
                        keep -= 1
                    track_length = max(length, keep + step_dist)
                else:
                    # 彩虹色相循环或弹字可能造成短暂单帧闪断，持续离开彩虹超过 2.5s 才清零计时，
                    # 避免 rainbow_start 被中途重置导致无敌结束瞬间仍在主动撞敌蛇断尾。
                    if now - last_rainbow > 2.5:
                        rainbow_start = None
                        rainbow_steps = 0
                    # 弹字可能持续数格，遮住的身体仍在；对撞失去长度时则按恢复后的画面重测。
                    observed = len(view.body)
                    if now - last_eat < 0.9:
                        observed = max(length, observed)
                    lengths.append(observed)
                    length = int(median(lengths))
                    maximum = max(maximum, length)
                    track_length = length
                _update_trail(trail, cell, view, track_length, in_rainbow)
                if plan.mode == "加速" and not boosting and now - start > 0.3:
                    boosting = True
                    pending.append(keys.submit(accelerate))
                # 达成目标后直行至结算，避免再吃东西或中断加速。
                if (plan.mode == "加速" and boost is not None and now - boost > 126) or (
                    plan.mode == "缩短" and length == 1
                ):
                    continue
                # 松开 J 降速后首格步长恢复常速即解除 fast，避免残留历史中位数导致误弃角落豆；
                # 绿箭头持续加速期间连续两格步长均短于 0.13/0.14s，仍准确保持 fast=True。
                fast = boosting or (
                    step_dts[-1] < 0.13 and (len(step_dts) < 2 or step_dts[-2] < 0.14)
                )
                just_ate = now - last_eat < 0.45
                trail_snap = tuple(trail)
                # 彩虹约持续 9.6 秒，需连续检测到 >=2 格彩虹才开启狩猎（排除进食/绿箭头单帧闪光误判），
                # 并在前 6.2 秒主动狩猎，留足 3.4 秒脱离敌蛇避免结束瞬间断尾。
                hunt = (
                    in_rainbow
                    and rainbow_steps >= 2
                    and rainbow_start is not None
                    and now - rainbow_start < 6.2
                )
                key = choose(view, plan.mode, trail=trail_snap, fast=fast, just_ate=just_ate, hunt=hunt)
                if plan.mode == "常规":
                    want_boost = key == direction and should_boost(
                        view, key, trail=trail_snap, just_ate=just_ate
                    )
                    if want_boost and not boosting:
                        boosting = True
                        pending.append(keys.submit(accelerate))
                    elif not want_boost and boosting:
                        boosting = False
                        pending.append(keys.submit(release, now))
                steering = key
                if key != direction:
                    pending.append(keys.submit(g.key, key, 0.038))
            for event in pending:
                event.result()
            final_boost = max(longest_boost, seen - boost if boost is not None else 0.0)
            return Outcome(length, final_boost, maximum)
        finally:
            keys.submit(release).result()

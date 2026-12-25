"""实时抓帧、每格决策和异步转向。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from statistics import median
from time import perf_counter

import cv2

from zzz_arcade.core.capture import Game
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import Stop
from zzz_arcade.i18n import tr

from .board import (
    COLS, DIRECTIONS, FIELD, ROWS, Cell, Head, Statics, View, advance, ended, find_head, popup_head,
    rainbow_head, rainbow_segment, read_board,
)
from .brain import choose
from .enemies import EnemyTracker, pinpoint
from .goals import Plan
from .planner import Planner

# 实测每格用时（秒）[按住加速][绿箭头]，弹字盖住蛇头时按它推算位置
_PACE = ((0.174, 0.118), (0.086, 0.070))
# 实测松开、按下加速键后，旧步速还会持续这么久
_SHIFT = (0.073, 0.033)


@dataclass(frozen=True)
class Outcome:
    length: int
    longest_boost: float
    max_length: int


def _opening(g: Game) -> View:
    deadline = perf_counter() + 12
    while perf_counter() < deadline:
        hsv = cv2.cvtColor(g.frame(FIELD), cv2.COLOR_BGR2HSV)
        head = find_head(hsv)
        if head is not None:
            return read_board(hsv, head)
    raise Stop(tr("等待蛇对蛇开局超时，未找到玩家蛇头"))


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


def _progress(head: Head) -> float:
    """蛇头走进 next_cell 多深：刚认作下一格时约 0.1，到格心为 1。"""
    (x, y), (dx, dy) = head.next_cell, DIRECTIONS[head.key]
    return 1 + (head.x - x) * dx + (head.y - y) * dy


def _believable(head: Head, trail: deque[Cell], blind: int, keys: Sequence[str], walked: float) -> bool:
    """弹字和爆炸碎片常被认成眼睛，盖住半个蛇头还会把朝向认反，只接受朝向对、接得上、也不在自己身上的蛇头。

    keys 是上次看清的朝向和之后按过的方向，蛇头只可能朝着其中之一。

    轨迹最前面 blind 格是推算的，从最后一次看清的位置算起；walked 是从那里起按步速该走过的格数。
    """
    cell, anchor = head.next_cell, trail[blind]
    if walked < 6 and head.key not in keys:
        return False
    if _distance(cell, anchor) == 1 and cell != advance(anchor, head.key):
        return False
    # 蛇尾两格随时会让开；彩虹期间的轨迹是估计的，不拿来排除。
    return head.rainbow or cell not in islice(trail, blind + 1, max(blind + 1, len(trail) - 2))


def _straight(a: Cell, key: str, b: Cell) -> bool:
    """从 a 朝 key 一直走会不会经过 b。"""
    (dx, dy), (x, y) = DIRECTIONS[key], (b[0] - a[0], b[1] - a[1])
    return x * dx + y * dy == abs(x) + abs(y) > 0


def _distance(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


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
        # 只要尾部已离开视觉蛇身就及时裁掉；保留未离开的成长尾节。弹字底下的尾节看不见，不算离开。
        # 蛇头只能走进尾巴刚让开的格子，所以蛇头又走过的尾节一定已经离开。
        while len(trail) > 1 and (
            len(trail) > length + 3
            or trail.index(trail[-1]) < len(trail) - 1
            or (len(trail) > length and trail[-1] not in view.body | view.covered)
        ):
            trail.pop()
        if len(trail) >= 2:
            # 用不含最末尾节的有序轨迹填补吃豆弹字造成的蛇身空洞
            solid = set(list(trail)[:-1])
            view.body |= solid
            view.beans -= solid
            view.items = {c: k for c, k in view.items.items() if c not in solid}


def play(g: Game, r: Reader, plan: Plan, *, log: Callable[[str], None]) -> Outcome:
    opening = view = _opening(g)
    opened = perf_counter()
    # 等 START 字样消失后再出发。
    g.wait(1.25)
    previous, direction = opening.head.next_cell, opening.head.key
    # steering 是最近一次发出的方向，sighted 是最近一次看清的蛇头朝向
    steering = sighted = direction
    # 看清 sighted 之后按过的方向，加上之前最后一次：它可能晚一格才转
    sent = [direction]
    length = maximum = len(opening.body)
    # 进食的分数会遮住几节蛇身，取最近五格的中位数。
    lengths = deque([length], maxlen=5)
    trail = _init_trail(opening)
    enemies = EnemyTracker()
    statics = Statics()
    boost: float | None = None
    boosting = False
    longest_boost = 0.0
    rainbow_start: float | None = None
    rainbow_steps = 0
    last_rainbow = -10.0
    last_eat = -10.0
    prev_edibles: set[Cell] = opening.beans | opening.items.keys()
    prev_gems = {c for c, k in opening.items.items() if k == "宝石"}
    prev_arrows = {c for c, k in opening.items.items() if k == "绿箭头"}
    # 绿箭头生效的时段
    arrow_from = arrow_until = -10.0
    # 提前算好的下一格：(格子, 方向, 是否加速)
    planned: tuple[Cell, str, bool] | None = None
    # 当前这格是活着的敌蛇的头，正在对撞
    clashing = False
    in_rainbow = False
    # 弹字期间连续推算了几格
    blind = 0
    # 吃下的豆和宝石要让蛇尾原地停几步（宝石 +5 节），判断让位时间时要算上。
    stall = 0

    def accelerate() -> None:
        nonlocal boost
        if boost is None:
            g.hold("j")
            boost = perf_counter()

    def release(at: float | None = None) -> None:
        nonlocal boost, longest_boost
        if boost is not None:
            longest_boost = max(longest_boost, (seen if at is None else at) - boost)
            boost = None
            g.release("j")

    log(tr("蛇对蛇 · {mode}，开始移动", mode=tr(plan.mode)))
    start = seen = perf_counter()
    # 等待期间蛇可能已经走出去了
    last_step = clock = opened
    # 从最近一次跨格起按步速该走了几格，逐帧累计，中途换速也不会算错
    walked = _progress(opening.head) - 0.1
    # 跨格那一刻蛇头走进新格子多深
    depth = 0.1
    # 比该到的位置超前的蛇头先存疑：(第一次看到的时刻, 蛇头)
    doubt: tuple[float, Head] | None = None
    # 速度档不变时最近两格的实测用时
    paces: deque[float] = deque(maxlen=2)
    shifted = False
    # 换速从这一刻起见效
    shift_at = opened
    planner = Planner()
    with ThreadPoolExecutor(max_workers=1) as keys:
        pending: deque[Future] = deque([keys.submit(g.key, direction, 0.05)])

        def early(head: Head) -> bool:
            """蛇头比按步速该到的位置超前太多。画面卡一下再追上来会超前几十毫秒，再多就会赶在上一格之前按下转向键。"""
            lead = _distance(head.next_cell, trail[blind]) + _progress(head) - 0.1 - walked - blind
            return lead * pace > 0.07

        def shift(fast: bool) -> None:
            nonlocal boosting, shifted, shift_at
            boosting, shifted, shift_at = fast, True, perf_counter() + _SHIFT[fast]
            pending.append(keys.submit(accelerate) if fast else keys.submit(release, now))

        def left() -> float:
            """照现在的步速走完这一格还要几秒。"""
            arrow = arrow_from <= now < arrow_until
            old, new = _PACE[not boosting][arrow], _PACE[boosting][arrow]
            wait = min(max(0.0, shift_at - now), (1 - walked) * old)
            return wait + (1 - walked - wait / old) * new

        def steer(key: str, fast: bool) -> None:
            nonlocal steering
            # 点按方向键要占住按键线程几十毫秒，先换速度。
            if fast != boosting:
                shift(fast)
            # 上次的转向可能没赶上那一格，还在游戏里排着队，这时继续直行也要按键盖掉它。
            if key != direction or steering != direction:
                pending.append(keys.submit(g.key, key, 0.038))
            steering = key
            sent.append(key)

        try:
            while True:
                hsv = cv2.cvtColor(g.frame(FIELD), cv2.COLOR_BGR2HSV)
                now = perf_counter()
                while pending and pending[0].done():
                    pending.popleft().result()
                head = find_head(hsv)
                if head is None and ended(hsv):
                    break
                ahead = advance(previous, steering)
                old, pace = (_PACE[fast][arrow_from <= now < arrow_until] for fast in (not boosting, boosting))
                shifting = min(max(shift_at - clock, 0.0), now - clock)
                walked += shifting / old + (now - clock - shifting) / pace
                clock = now
                if head is not None and not _believable(head, trail, blind, [sighted, *sent], walked + blind):
                    head = None
                if head is None and in_rainbow:
                    head = rainbow_head(hsv, previous, {sighted, *sent})
                    if head is not None and not _believable(head, trail, blind, [sighted, *sent], walked + blind):
                        head = None
                if head is not None:
                    if not early(head):
                        doubt = None
                    elif doubt is None or doubt[1].key != head.key:
                        doubt = now, head
                        head = None
                    # 真蛇头一直在往前走，弹字和碎片不会照着步速走。
                    elif now - doubt[0] < 0.03 or not (
                        0.5 < (abs(head.x - doubt[1].x) + abs(head.y - doubt[1].y)) * pace / (now - doubt[0]) < 2.5
                    ):
                        head = None
                if head is None and steering in {"a", "d"} and walked < 4:
                    head = popup_head(hsv, previous, steering, set(trail))
                    if head is not None and early(head):
                        head = None
                # 边缘也看不出来时按步速推算蛇头到了哪一格，不能等弹字散开，横着吃会连挡三格。
                # 正前方是敌蛇，或已经和敌蛇迎头撞上时除外：双方会原地僵持，这时推算会提前转弯。彩虹状态直接穿过去，不会停。
                # 松开加速键有四分之一的时候几乎立刻见效，那样会晚到 0.3 格，等到肯定走过去了再推算。
                guessed = (
                    head is None and plan.mode == "常规" and blind < min(4, len(trail) - 1)
                    and walked > (1.4 if shifted and not boosting else 1.05)
                    and (in_rainbow or ahead not in view.enemies and not clashing)
                )
                if guessed:
                    head = Head(float(ahead[0]), float(ahead[1]), steering)
                if head is None:
                    if plan.mode == "常规" and boosting and walked > 1.5:
                        planned = None
                        shift(False)
                    # 长蛇与敌蛇对撞拼刀时双眼会消失 3–5 秒，留足 8 秒宽限以免误中断对局
                    if now - seen > 8:
                        raise Stop(tr("对局中丢失玩家蛇头"))
                    continue
                cell = head.next_cell
                if not guessed:
                    seen = now
                if not (0 <= cell[0] < COLS and 0 <= cell[1] < ROWS):
                    continue
                if cell == previous:
                    # 看清了就以画面为准，之前推算的几格也由此证实。
                    walked, blind, sighted = _progress(head) - 0.1, 0, head.key
                    del sent[:-1]
                    continue
                # 推算早了，蛇头还没走到，等它跟上来。
                if blind and not guessed and cell == trail[blind]:
                    continue
                # 推算的格子和重新看到的接不上，说明推错了，退回最后一次看清的位置再连。
                # 推算停下后一直没露头，之后在正前方几格外出现，是照推算走过去的。
                if blind and not guessed and cell != ahead and not (
                    head.key == steering and _straight(previous, steering, cell)
                ):
                    for _ in range(blind):
                        trail.popleft()
                    previous = trail[0]
                measured = not guessed and not blind and not shifted
                blind = blind + 1 if guessed else 0
                step_dist = max(1, _distance(cell, previous))
                # 绿箭头可能在弹字底下吃到，画面上认不出来，按实测步速补记和取消。走了不到半格的量不准。
                walk = 1 + _progress(head) - depth
                if not measured or step_dist > 1 or walk < 0.5:
                    paces.clear()
                else:
                    # 实测常速下转弯的那一格要快近 0.03 秒，连续转弯时不补上会认成绿箭头。
                    paces.append((now - last_step) / walk + (0.02 if head.key != direction and not boosting else 0))
                    if len(paces) == 2 and max(paces) < (0.078 if boosting else 0.140) and now >= arrow_until:
                        arrow_until = now + 1.5
                    elif len(paces) == 2 and min(paces) > (0.082 if boosting else 0.155):
                        arrow_until = now
                shifted = False
                last_step = now
                walked = walked - 1 if guessed else _progress(head) - 0.1
                depth = walked + 0.1
                previous, direction = cell, head.key
                if not guessed:
                    sighted = direction
                    del sent[:-1]
                # 加速时一格只有 85 毫秒，等推演完再按键会错过这一格，用上一格提前算好的走法立刻按。
                ready = planned is not None and planned[0] == cell
                if ready:
                    key, want_boost = planned[1:]
                    steer(key, want_boost)
                planned = None
                tracked = (set(trail) | {cell}) if head.rainbow else None
                view = read_board(hsv, head, tracked=tracked)
                # 彩虹和闪光会让自己的蛇身读成敌蛇的颜色，和敌蛇相贴时会被接成它的头。蛇尾两格随时会让开，不扣。
                own = set(islice(trail, max(0, len(trail) - 2)))
                shades = {c: shade for c, shade in view.shades.items() if c not in own}
                # 敌蛇从道具底下穿过，道具画在它身上，和弹字一样挡眼。
                snakes = enemies.update(shades, view.covered | view.items.keys(), now)
                view.enemies -= enemies.debris
                clashing = any(cell == snake.cells[0] for snake in snakes if not snake.dying)
                view.heads = [snake.head for snake in snakes if not snake.dying]
                snakes = [snake if snake.dying else pinpoint(snake, view.ground) for snake in snakes]
                # 平时轨迹末节是正在让开的那格；蛇尾停住的那几步没有格子在让开，轨迹少一节，要多算一步才对得上。
                held = max(0, stall + 1 - step_dist)
                stall = max(0, stall - step_dist)
                if cell in prev_edibles or cell in view.beans or cell in view.items:
                    last_eat = now
                    gain = 5 if cell in prev_gems or view.items.get(cell) == "宝石" else 1
                    stall += gain
                    held += gain
                    if cell in prev_arrows or view.items.get(cell) == "绿箭头":
                        # 走到格心才吃到，在那之前还是原来的步速。
                        eaten = now + (1 - depth) * _PACE[boosting][now < arrow_until]
                        if now >= arrow_until:
                            arrow_from = eaten
                            shifted = True
                        arrow_until = eaten + 10
                prev_edibles = view.beans | view.items.keys()
                prev_gems = {c for c, k in view.items.items() if k == "宝石"}
                prev_arrows = {c for c, k in view.items.items() if k == "绿箭头"}
                statics.settle(view, now)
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
                    # 蛇身是连着的，轨迹上看得见的最后一节之前都在；中间几节会被弹字遮住，或被旁边的冰蛇映成别的颜色。
                    present = view.body | view.covered
                    last = max((n for n, c in enumerate(trail, 1) if c in present), default=0)
                    observed = len(view.body.union(islice(trail, last)))
                    if now - last_eat < 0.9:
                        observed = max(length, observed)
                    lengths.append(observed)
                    length = int(median(lengths))
                    maximum = max(maximum, length)
                    track_length = length
                _update_trail(trail, cell, view, track_length, in_rainbow)
                if plan.mode == "加速" and not boosting and now - start > 0.3:
                    shift(True)
                # 达成目标后直行至结算，避免再吃东西或中断加速。
                if (plan.mode == "加速" and boost is not None and now - boost > 126) or (
                    plan.mode == "缩短" and length == 1
                ):
                    continue
                if plan.mode == "常规":
                    # 需连续检测到 >=2 格彩虹才当成无敌（排除进食/绿箭头单帧闪光误判），并留出余量在结束前脱离敌蛇。
                    invincible = in_rainbow and rainbow_steps >= 2 and rainbow_start is not None
                    situation = dict(
                        now=now,
                        grow=held,
                        arrow=max(0.0, arrow_until - now),
                        arrow_wait=max(0.0, arrow_from - now),
                        rainbow=max(0.0, rainbow_start + 8.5 - now) if invincible else 0.0,
                    )
                    arrow = now < arrow_until
                    if not ready:
                        key, want_boost = planner.plan(
                            view, trail, snakes, **situation,
                            boosting=boosting, budget=0.010 if boosting or arrow else 0.025,
                        )
                        steer(key, want_boost)
                    if boosting or arrow:
                        ahead_plan = planner.plan(
                            view, trail, snakes, **situation, boosting=boosting, lead=key, lead_left=left(),
                            budget=max(0.010, now + left() - 0.022 - perf_counter()),
                        )
                        planned = (advance(cell, key), *ahead_plan)
                else:
                    steer(choose(view, plan.mode), boosting)
            for event in pending:
                event.result()
            final_boost = max(longest_boost, seen - boost if boost is not None else 0.0)
            return Outcome(length, final_boost, maximum)
        finally:
            keys.submit(release).result()
            planner.close()

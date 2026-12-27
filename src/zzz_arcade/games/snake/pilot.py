"""Real-time capture, one decision per cell and asynchronous turning."""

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

# Measured time per cell (seconds) [boost held][green arrow]; used to estimate the position while
# popup text covers the head
_PACE = ((0.174, 0.118), (0.086, 0.070))
# Measured time the old speed continues after releasing or pressing boost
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
    """Restore the ordered body (head first, tail last) from the opening frame by following the head
    backwards.
    """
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
    """No new commands are sent while the eyes are covered, so there is at most one turn, when the
    last key took effect; work back to the corner from the current direction.
    """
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
    """How far the head is into next_cell: about 0.1 when it is first recognized as the next cell, 1
    at the center.
    """
    (x, y), (dx, dy) = head.next_cell, DIRECTIONS[head.key]
    return 1 + (head.x - x) * dx + (head.y - y) * dy


def _believable(head: Head, trail: deque[Cell], blind: int, keys: Sequence[str], walked: float) -> bool:
    """Popup text and debris are often taken for eyes, and covering half a head can flip its
    direction. Accept only a head with a possible direction that connects and is not on the own
    body.

    keys are the last clearly seen direction and the ones pressed since; the head can only face
    one of them.

    The first blind cells of the trail are estimates counted from the last clearly seen position;
    walked is how many cells it should have moved since then at its speed.
    """
    cell, anchor = head.next_cell, trail[blind]
    if walked < 6 and head.key not in keys:
        return False
    if _distance(cell, anchor) == 1 and cell != advance(anchor, head.key):
        return False
    # The two tail cells may clear at any moment, and the trail during rainbow is an estimate, so
    # neither is used to rule a head out.
    return head.rainbow or cell not in islice(trail, blind + 1, max(blind + 1, len(trail) - 2))


def _straight(a: Cell, key: str, b: Cell) -> bool:
    """Whether going straight from a in direction key passes b."""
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
    """Advance the head's trail, trim the tail, and fill gaps in the body caused by popup text or
    the orange phase of a rainbow.
    """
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
        # Trim the tail as soon as it has left the visible body, but keep growing segments that have
        # not. Tail segments hidden by popup text do not count as gone.
        # The head can only enter a cell the tail has just left, so a tail segment the head passes
        # again must be gone.
        while len(trail) > 1 and (
            len(trail) > length + 3
            or trail.index(trail[-1]) < len(trail) - 1
            or (len(trail) > length and trail[-1] not in view.body | view.covered)
        ):
            trail.pop()
        if len(trail) >= 2:
            # Fill holes that popup text leaves in the body from the ordered trail, without its last
            # segment
            solid = set(list(trail)[:-1])
            view.body |= solid
            view.beans -= solid
            view.items = {c: k for c, k in view.items.items() if c not in solid}


def play(g: Game, r: Reader, plan: Plan, *, log: Callable[[str], None]) -> Outcome:
    opening = view = _opening(g)
    opened = perf_counter()
    # Set off only after START has disappeared.
    g.wait(1.25)
    previous, direction = opening.head.next_cell, opening.head.key
    # steering is the last direction sent, sighted the direction of the head when last seen clearly
    steering = sighted = direction
    # Directions pressed since sighted was seen, plus the last one before it: that turn may come one
    # cell late
    sent = [direction]
    length = maximum = len(opening.body)
    # Score popups hide a few body segments, so take the median of the last five cells.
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
    # Period in which the green arrow is active
    arrow_from = arrow_until = -10.0
    # Next cell planned ahead: (cell, direction, boost)
    planned: tuple[Cell, str, bool] | None = None
    # The current cell is the head of a living enemy; the clash is under way
    clashing = False
    in_rainbow = False
    # How many cells in a row were estimated during popup text
    blind = 0
    # Beans and gems eaten keep the tail in place for some steps (gems add 5 segments), which
    # matters for when cells clear.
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
    # The snake may have set off during the wait
    last_step = clock = opened
    # Cells it should have moved since the last crossing, added up frame by frame so speed changes
    # on the way do not matter
    walked = _progress(opening.head) - 0.1
    # How deep the head was in the new cell at the crossing
    depth = 0.1
    # A head ahead of where it should be is doubtful at first: (time first seen, head)
    doubt: tuple[float, Head] | None = None
    # Measured time of the last two cells while the speed did not change
    paces: deque[float] = deque(maxlen=2)
    shifted = False
    # The speed change takes effect from this moment
    shift_at = opened
    planner = Planner()
    with ThreadPoolExecutor(max_workers=1) as keys:
        pending: deque[Future] = deque([keys.submit(g.key, direction, 0.05)])

        def early(head: Head) -> bool:
            """The head is too far ahead of where its speed allows. A stutter followed by catching
            up puts it tens of milliseconds ahead; beyond that, the turn key would be pressed
            before the previous cell.
            """
            lead = _distance(head.next_cell, trail[blind]) + _progress(head) - 0.1 - walked - blind
            return lead * pace > 0.07

        def shift(fast: bool) -> None:
            nonlocal boosting, shifted, shift_at
            boosting, shifted, shift_at = fast, True, perf_counter() + _SHIFT[fast]
            pending.append(keys.submit(accelerate) if fast else keys.submit(release, now))

        def left() -> float:
            """Seconds left to finish this cell at the current speed."""
            arrow = arrow_from <= now < arrow_until
            old, new = _PACE[not boosting][arrow], _PACE[boosting][arrow]
            wait = min(max(0.0, shift_at - now), (1 - walked) * old)
            return wait + (1 - walked - wait / old) * new

        def steer(key: str, fast: bool) -> None:
            nonlocal steering
            # Tapping a direction occupies the key thread for tens of milliseconds, so change the
            # speed first.
            if fast != boosting:
                shift(fast)
            # The last turn may have missed its cell and still be queued in the game, so press the
            # key even when going straight to override it.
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
                    # A real head keeps moving forward; popup text and debris do not follow its
                    # speed.
                    elif now - doubt[0] < 0.03 or not (
                        0.5 < (abs(head.x - doubt[1].x) + abs(head.y - doubt[1].y)) * pace / (now - doubt[0]) < 2.5
                    ):
                        head = None
                if head is None and steering in {"a", "d"} and walked < 4:
                    head = popup_head(hsv, previous, steering, set(trail))
                    if head is not None and early(head):
                        head = None
                # If the edge does not show it either, estimate the head's cell from the speed;
                # waiting for the popup text to clear is not an option, since eating sideways covers
                # three cells in a row.
                # Except when an enemy is straight ahead or already clashing with the head: both
                # then stand still and the estimate would turn too early. In rainbow state the snake
                # passes through and does not stop.
                # Releasing boost takes effect almost at once a quarter of the time, which makes it
                # 0.3 cells late, so estimate only once it has certainly passed.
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
                    # In a clash with a long snake the eyes disappear for 3–5 s, so allow a full 8 s
                    # before ending the run by mistake
                    if now - seen > 8:
                        raise Stop(tr("对局中丢失玩家蛇头"))
                    continue
                cell = head.next_cell
                if not guessed:
                    seen = now
                if not (0 <= cell[0] < COLS and 0 <= cell[1] < ROWS):
                    continue
                if cell == previous:
                    # Once seen clearly, the picture wins, and it confirms the cells estimated
                    # before.
                    walked, blind, sighted = _progress(head) - 0.1, 0, head.key
                    del sent[:-1]
                    continue
                # The estimate was early and the head is not there yet; wait for it to catch up.
                if blind and not guessed and cell == trail[blind]:
                    continue
                # If the estimated cells do not connect to the head seen again, the estimate was
                # wrong: go back to the last clearly seen position and connect from there.
                # If the head stayed hidden after estimating stopped and then appears a few cells
                # straight ahead, it followed the estimate.
                if blind and not guessed and cell != ahead and not (
                    head.key == steering and _straight(previous, steering, cell)
                ):
                    for _ in range(blind):
                        trail.popleft()
                    previous = trail[0]
                measured = not guessed and not blind and not shifted
                blind = blind + 1 if guessed else 0
                step_dist = max(1, _distance(cell, previous))
                # A green arrow may be eaten under popup text without being visible, so add or
                # cancel it from the measured speed. Measurements over less than half a cell are not
                # accurate.
                walk = 1 + _progress(head) - depth
                if not measured or step_dist > 1 or walk < 0.5:
                    paces.clear()
                else:
                    # At normal speed a cell with a turn is measured almost 0.03 s faster; without
                    # correcting for it, turns in a row look like a green arrow.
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
                # At boost a cell takes only 85 ms, too short to wait for a rollout, so press the
                # move planned during the previous cell at once.
                ready = planned is not None and planned[0] == cell
                if ready:
                    key, want_boost = planned[1:]
                    steer(key, want_boost)
                planned = None
                tracked = (set(trail) | {cell}) if head.rainbow else None
                view = read_board(hsv, head, tracked=tracked)
                # Rainbow and sparkles can make the own body read as enemy colors, and next to an
                # enemy it is attached as its head. The two tail cells may clear at any moment, so
                # they are not removed.
                own = set(islice(trail, max(0, len(trail) - 2)))
                shades = {c: shade for c, shade in view.shades.items() if c not in own}
                # When an enemy passes under an item, the item is drawn on top of it and hides it
                # like popup text.
                snakes = enemies.update(shades, view.covered | view.items.keys(), now)
                view.enemies -= enemies.debris
                clashing = any(cell == snake.cells[0] for snake in snakes if not snake.dying)
                view.heads = [snake.head for snake in snakes if not snake.dying]
                snakes = [snake if snake.dying else pinpoint(snake, view.ground) for snake in snakes]
                # Normally the last cell of the trail is the one being vacated. While the tail stays
                # in place no cell is vacated and the trail is one shorter, so one more step must be
                # counted.
                held = max(0, stall + 1 - step_dist)
                stall = max(0, stall - step_dist)
                if cell in prev_edibles or cell in view.beans or cell in view.items:
                    last_eat = now
                    gain = 5 if cell in prev_gems or view.items.get(cell) == "宝石" else 1
                    stall += gain
                    held += gain
                    if cell in prev_arrows or view.items.get(cell) == "绿箭头":
                        # Eaten only at the cell center; until then the old speed applies.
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
                # When the rainbow hue cycles to orange, rainbow briefly becomes False for a frame,
                # so use the time it was last seen as well
                in_rainbow = head.rainbow or (
                    now - last_rainbow < 1.2 and len(view.body) < max(4, length // 2)
                )
                # In rainbow state the snake may overlap enemies; the connected area is only for
                # avoidance, and the length is measured after the color returns to orange.
                if in_rainbow:
                    if rainbow_start is None:
                        rainbow_start = now
                    # Eating repeatedly during rainbow keeps the tail in place, so check for growth
                    # only along the path already traveled.
                    keep = len(trail)
                    while keep > 0 and keep + step_dist > length and not rainbow_segment(hsv, trail[keep - 1]):
                        keep -= 1
                    track_length = max(length, keep + step_dist)
                else:
                    # The rainbow cycle or popup text can cause single-frame dropouts; clear the
                    # timer only after more than 2.5 s without rainbow,
                    # so rainbow_start is not reset midway and the snake does not still ram enemies
                    # when invincibility ends.
                    if now - last_rainbow > 2.5:
                        rainbow_start = None
                        rainbow_steps = 0
                    # The body is continuous: everything before the last visible cell of the trail
                    # is there. Segments in between may be hidden by popup text or tinted by a
                    # nearby ice snake.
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
                # After reaching the goal, go straight until the run ends, to avoid eating anything
                # else or interrupting the boost.
                if (plan.mode == "加速" and boost is not None and now - boost > 126) or (
                    plan.mode == "缩短" and length == 1
                ):
                    continue
                if plan.mode == "常规":
                    # Invincible only after at least 2 cells of rainbow in a row (this rules out
                    # single-frame flashes from eating or green arrows), with a margin to get away
                    # from enemies before it ends.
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

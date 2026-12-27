"""Captures in real time, replans and steers the hound downward."""

from __future__ import annotations

from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import re
from time import perf_counter, sleep

import numpy as np

from zzz_arcade.core.capture import Game
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import Stop
from zzz_arcade.i18n import tr

from . import planner
from .planner import ABOVE, Grid
from .field import BLUE, COIN, COLS, DOWN, EMPTY, FIELD, HARD, HOME, LEFT, POME, PURPLE, RED, RIGHT, ROWS, SOLID, UNKNOWN, UP, WHITE, Scene, find_dog, read

ENERGY_BOX = (1330, 280, 1440, 350)
LIVES_BOX = (1375, 540, 1450, 600)
DEPTH_BOX = (1320, 720, 1450, 775)
SCORE_BOX = (1310, 880, 1460, 935)

# Achievements that need question mark items
_ITEM_GOALS = frozenset({"牧羊犬", "勇者的传承", "咬合强化", "燃魂猛犬", "一往直前", "囤积专家", "收集大师"})

# Energy restored by one pomegranate, and energy used per second from 500 m on
_FEED, _DRAIN = 25, 4.3
# Cells per second when moving sideways
_WALK = 4.8
# How long the hound keeps moving between capturing a frame and a key taking effect (seconds)
_LAG = 0.045
_TICK = 1 / 30
# Cells per second in free fall
_FALL = 7.0
# Time after digging before it can move, fall or dig again (measured, three of four second hits
# within 0.18 s did nothing)
_LOCK = 0.2
# About 0.88 s after touching a spiked side the long spikes come out, and they go back in after
# about 1 s; leave a margin at both ends
_PRICK, _THRUST = 24, 35
# Invincibility from the laurel lasts about 9.8 s measured; leave a margin from when it is
# recognized
_CHARM = 9.0
# How long a laser fires (seconds)
_BEAM = 0.58
# Latest tick at which unsupported blocks start to fall; measured at 29 to 32 ticks
_LATE = 32
# Time between two waves of vertical and horizontal lasers (seconds)
_PERIOD, _SWEEP = 6.0, 5.0
# Horizontal lasers only appear from 900 m on; before that, whole rows of disappearing blocks are
# easily mistaken for them
_BARS_FROM = 880
_SOFT = RED, PURPLE, BLUE, WHITE
_OPEN = (EMPTY, POME, COIN)
_FACES = np.array((LEFT, RIGHT, UP, DOWN))
# If an unsupported block outside the picture has not appeared after this many ticks, assume it
# stopped or disappeared above
_FORGET = 45

_SIDE = {planner.LEFT: -1, planner.PLUNGE_LEFT: -1, planner.CUT_LEFT: -1, planner.PULL_LEFT: -1, planner.UP_LEFT: -1,
         planner.RIGHT: 1, planner.PLUNGE_RIGHT: 1, planner.CUT_RIGHT: 1, planner.PULL_RIGHT: 1, planner.UP_RIGHT: 1}
_WALKS = {planner.LEFT, planner.RIGHT, planner.PLUNGE_LEFT, planner.PLUNGE_RIGHT}
_UPRIGHT = {planner.DOWN, planner.PLUNGE, planner.CUT_UP, planner.PULL_UP}
_PLUNGES = {planner.PLUNGE, planner.PLUNGE_LEFT, planner.PLUNGE_RIGHT}


@dataclass
class Status:
    energy: int = 100
    lives: int = 3
    depth: int = 0
    score: int = 0


@dataclass
class Outcome:
    status: Status
    seconds: float
    deaths: int = 0


class Keys:
    """Holds direction keys and taps J and K. Taps run in another thread so capturing is not
    delayed.
    """

    def __init__(self, g: Game):
        self._driver = g.driver
        self._pool = ThreadPoolExecutor(max_workers=1)
        self.held: str | None = None

    def hold(self, key: str | None) -> bool:
        """Hold only key from now on; return whether the key changed."""
        if key == self.held:
            return False
        if self.held:
            self._driver.key_up(self.held)
        if key:
            self._driver.key_down(key)
        self.held = key
        return True

    def tap(self, key: str, seconds: float = 0.03, at: float = 0.0) -> None:
        """at is the earliest time to press it."""

        def press() -> None:
            sleep(max(0.0, at - perf_counter()))
            self._driver.key_down(key)
            sleep(seconds)
            self._driver.key_up(key)

        self._pool.submit(press)

    def close(self) -> None:
        self._pool.shutdown()
        self.hold(None)


class Beams:
    """One set of lasers (one per column or row): the red line first flashes weakly, then lights up,
    then the laser fires.

    warn is the shortest and longest time from recognizing the red line until it fires. A wave
    fires every period seconds exactly, so one observed wave predicts all later ones; beat is the
    time a seen wave started firing.
    """

    def __init__(self, count: int, warn: tuple[float, float], period: float, beat: float = np.nan):
        self.warn, self.period, self.beat = warn, period, beat
        # When the red line appeared, was last seen, and when it started to fire
        self.since, self.seen, self.fired = (np.full(count, np.nan) for _ in range(3))

    def shift(self, jump: int) -> None:
        self.since, self.seen, self.fired = (_shift(a, jump, np.nan) for a in (self.since, self.seen, self.fired))

    def update(self, lasers: np.ndarray, now: float) -> np.ndarray:
        """Ticks until each laser fires and until it goes out; 0 and 0 if there is none."""
        on = lasers > 0
        self.seen[on] = now
        # The red line drops out for up to 0.28 s in between
        gone = ~(now - self.seen < np.where(np.isnan(self.fired), 0.3, 0.1))
        for a in (self.since, self.seen, self.fired):
            a[gone] = np.nan
        self.since[on & np.isnan(self.since)] = now
        lit = (lasers == 2) & np.isnan(self.fired)
        # Firing without having seen the red line, so the start is unknown
        if (lit & (now - self.since > 0.5)).any() and not (self.fired > now - 1).any():
            self.beat = now
        self.fired[lit] = now
        firing = ~np.isnan(self.fired)
        age = now - np.where(firing, self.fired, self.since)
        soon, late = self.warn[0] - age, self.warn[1] - age
        if not np.isnan(self.beat):
            # Less than 0.3 s from the beat and not firing yet means it is about to
            left = (self.beat - now) % self.period
            soon = late = np.full(age.shape, left if left < self.period - 0.3 else 0.0)
        start = np.where(firing, 0, np.maximum(0, soon / _TICK - 2))
        stop = np.maximum((np.where(firing, -age, late) + _BEAM) / _TICK + 2, start + 1)
        return np.where(gone[:, None], 0, np.stack([start, stop], axis=1)).astype(np.int16)


class Memory:
    """Remembers the field across frames: how long each cell has been unsupported, and whether
    blocks that scrolled out at the top are still there. The picture scrolls with the hound, so
    rows are matched by how far it scrolled.
    """

    def __init__(self, before: Memory | None = None) -> None:
        """before is the memory from before a change of scene; only the laser beat is carried over."""
        self.grid = Grid.blank()
        self._since = np.full(self.grid.kind.shape, np.nan)
        # When each cell was really seen without support; _since may be moved earlier to guard
        # against early falls
        self._hung = np.full(self.grid.kind.shape, np.nan)
        # When each cell last seemed unsupported
        self._loose = np.full(self.grid.kind.shape, -1.0)
        # When a block last slid through each cell
        self._moving = np.full(self.grid.kind.shape, -1.0)
        # When each cell last contained anything
        self._filled = np.full(self.grid.kind.shape, -1.0)
        # When a colored block in each cell turned white in place
        self._blanched = np.full(self.grid.kind.shape, -1.0)
        # Hits the hard block in each cell still needs, 0 if it is not one; and when it was last
        # seen flashing white from a hit
        self._left = np.zeros(self.grid.kind.shape, np.uint8)
        self._struck = np.full(self.grid.kind.shape, -1.0)
        # When a spike block was last seen clearly, and when the hound touched it
        self._spotted = np.full(self.grid.kind.shape, -1.0)
        self._touched = np.full(self.grid.kind.shape, np.nan)
        # Which sides of a spike block have spikes, 0 while unclear; and in how many frames each
        # side (left, right, up, down) and the whole block were seen
        self._sharp = np.zeros(self.grid.kind.shape, np.uint8)
        self._votes = np.zeros((*self.grid.kind.shape, 5), int)
        # Lasers of each column and row
        self._pillars = Beams(COLS, (1.05, 1.55), _PERIOD, before._pillars.beat if before else np.nan)
        self._bars = Beams(ROWS, (0.7, 1.1), _SWEEP, before._bars.beat if before else np.nan)
        self._scroll = 0.0

    def _count(self, shown: np.ndarray, now: float) -> None:
        """Count the hits a hard block still needs. It takes 5: it looks intact, slightly cracked,
        and then equally cracked for the last three, so those are counted down by its white
        flashes.
        """
        rows = slice(ABOVE, ABOVE + ROWS)
        left, struck, hits, fade = self._left[rows], self._struck[rows], self.grid.hits[rows], self.grid.fade[rows]
        flash = (left > 0) & (shown == WHITE)
        # One hit flashes for only about 0.1 s and may drop out in between
        fresh = flash & (now - struck > 0.2)
        left[fresh] -= 1
        struck[fresh] = now
        # Not broken yet: a hard block again after the flash
        held = flash & (left > 0)
        shown[held], fade[held] = HARD, 0
        hard = (shown == HARD) & ~held
        most = np.where(hits == 2, 3, hits)
        # Without having watched it crack, three, two and one left look the same, so assume two
        left[hard] = np.where(left == 0, hits, np.minimum(left, most))[hard]
        left[shown != HARD] = 0
        hits[shown == HARD] = left[shown == HARD]

    def update(self, scene: Scene, x: float, now: float, faint: bool = False) -> Grid:
        """faint means low energy, with a bubble above the hound's head that hides nearby blocks."""
        grid = self.grid
        # After scrolling half a cell the row numbers move by one: the offset jumps from +0.5 to
        # -0.5. Planning can drop several frames in which whole rows scroll by, so match the blocks
        # as well
        least = round(self._scroll - scene.scroll)
        shown = scene.kind[:ROWS]
        jump = max((least, least + 1, least + 2, least - 1), key=lambda j: _agree(grid.kind, shown, j))
        self._scroll = scene.scroll
        if jump:
            for name in ("kind", "hits", "fade", "slide", "spikes"):
                setattr(grid, name, _shift(getattr(grid, name), jump, 0))
            self._since = _shift(self._since, jump, np.nan)
            self._hung = _shift(self._hung, jump, np.nan)
            self._loose = _shift(self._loose, jump, -1.0)
            self._moving = _shift(self._moving, jump, -1.0)
            self._filled = _shift(self._filled, jump, -1.0)
            self._spotted = _shift(self._spotted, jump, -1.0)
            self._touched = _shift(self._touched, jump, np.nan)
            self._sharp = _shift(self._sharp, jump, 0)
            self._votes = _shift(self._votes, jump, 0)
            self._blanched = _shift(self._blanched, jump, -1.0)
            self._left = _shift(self._left, jump, 0)
            self._struck = _shift(self._struck, jump, -1.0)
            self._bars.shift(jump)
        thorny = grid.spikes > 0
        before = np.where(grid.fade[ABOVE:ABOVE + ROWS] == 0, grid.kind[ABOVE:ABOVE + ROWS], EMPTY)
        worn = grid.hits[ABOVE:ABOVE + ROWS].copy()
        # Columns and rows with a firing laser are unreadable, so keep what was seen before
        hidden = np.zeros(grid.kind.shape, bool)
        hidden[ABOVE:ABOVE + ROWS] = ((scene.pillars == 2)[None, :] | (scene.bars == 2)[:, None]) & ~scene.sure[:ROWS]
        kept = {name: getattr(grid, name)[hidden] for name in ("kind", "hits")}
        grid.show(scene)
        for name, values in kept.items():
            getattr(grid, name)[hidden] = values
        grid.fade[hidden] = 0
        # A pomegranate between spikes or behind the hound can look like a cracked hard block; if it
        # was seen clearly before, keep that
        shown = grid.kind[ABOVE:ABOVE + ROWS]
        eaten = ~scene.sure[:ROWS] & (shown == HARD) & np.isin(before, (POME, COIN))
        # Unbreakable blocks neither move nor disappear, but are misread under the red line of a
        # laser
        eaten |= ~scene.sure[:ROWS] & (before == SOLID)
        # Long spikes coming out cover neighboring blocks, which are then guessed as cracked hard
        # blocks
        out = np.pad(scene.thorny[:ROWS] == 2, 1)
        pierced = ~scene.sure[:ROWS] & (shown == HARD) & (out[:-2, 1:-1] | out[2:, 1:-1] | out[1:-1, :-2] | out[1:-1, 2:])
        grid.hits[ABOVE:ABOVE + ROWS][pierced] = worn[pierced]
        eaten |= pierced
        shown[eaten] = before[eaten]
        grid.fade[ABOVE:ABOVE + ROWS][eaten] = 0
        if faint:
            # The bubble itself is guessed as a cracked hard block, so none of the guesses count
            covered = ~scene.sure[:ROWS]
            covered[:HOME - 1] = covered[HOME + 1:] = False
            covered[:, [c for c in range(COLS) if abs(c - x) > 1.6 or abs(c - x) < 0.6]] = False
            shown[covered] = before[covered]
            grid.hits[ABOVE:ABOVE + ROWS][covered] = worn[covered]
        self._count(shown, now)
        # Connected blocks of one color flash white together before disappearing and then look like
        # white blocks. On a real machine, over nine in ten colored blocks that turned white were
        # gone within 0.2 s
        still = scene.sure[:ROWS] & (scene.slide[:ROWS] == 0) & (now - self._moving[ABOVE:ABOVE + ROWS] > 0.1)
        blanched = self._blanched[ABOVE:ABOVE + ROWS]
        blanched[still & (shown == WHITE) & np.isin(before, (RED, PURPLE, BLUE))] = now
        # Blocks that are white anyway get brighter and lose some of their pattern when flashing
        blanched[(scene.fade[:ROWS] > 0) & (now - blanched > 0.35)] = now
        going = (shown == WHITE) & (now - blanched < 0.35)
        grid.fade[ABOVE:ABOVE + ROWS][going] = np.maximum(1, (0.2 - (now - blanched[going])) / _TICK)
        grid.pillars[:] = self._pillars.update(scene.pillars, now)
        rows = slice(ABOVE, ABOVE + ROWS)
        grid.bars[:] = 0
        grid.bars[rows] = self._bars.update(scene.bars, now)
        # Spike blocks do not move, so one clear look is enough. Before the spikes come out the
        # whole block flashes white and may not be recognized
        spotted = np.zeros(grid.kind.shape, bool)
        spotted[rows] = scene.thorny[:ROWS] > 0
        clear = np.zeros(grid.kind.shape, bool)
        clear[rows] = scene.thorny[:ROWS] == 1
        self._spotted[spotted] = now
        thorny = spotted | thorny & ((grid.kind == SOLID) | (now - self._spotted < 2.5))
        # Revival and invincibility flashes cause one or two misread frames, so require several
        self._votes[~thorny] = 0
        self._votes[clear] += np.stack([*(grid.spikes[clear] & face > 0 for face in _FACES), np.ones(clear.sum(), bool)], axis=1)
        seen = (self._votes[..., :4] >= 3) & (self._votes[..., :4] * 4 >= self._votes[..., 4:])
        sharp = (seen * _FACES).sum(axis=2).astype(np.uint8)
        # A spike block always has at least one spiked side. If it is next to a wall and no other
        # side has spikes, they point into the wall and are not visible
        inside = np.zeros(sharp.shape, bool)
        inside[ABOVE + 1:ABOVE + ROWS - 1] = True
        hidden = inside & (sharp == 0) & (self._votes[..., 4] >= 15)
        sharp[hidden[:, 0], 0] = LEFT
        sharp[hidden[:, -1], -1] = RIGHT
        # Touching a side before it is known does not count, since it may have no spikes
        self._touched[(self._sharp == 0) & (sharp > 0)] = np.nan
        self._sharp = sharp
        grid.kind[thorny] = SOLID
        grid.fade[thorny] = 0
        # While the sides are unknown, assume all four
        grid.spikes[:] = np.where(thorny, np.where(self._sharp > 0, self._sharp, LEFT | RIGHT | UP | DOWN), 0)
        self._touched[grid.spikes == 0] = np.nan
        for c in {int(np.floor(x + 0.4)), int(np.ceil(x - 0.4))}:
            for row, col, face in ((HOME, c - 1, RIGHT), (HOME, c + 1, LEFT), (HOME - 1, c, DOWN), (HOME + 1, c, UP)):
                if 0 <= col < COLS and grid.spikes[ABOVE + row, col] & face and np.isnan(self._touched[ABOVE + row, col]):
                    self._touched[ABOVE + row, col] = now
        left = _PRICK + _THRUST - (now - self._touched) / _TICK
        self._touched[left <= 0] = np.nan
        grid.armed[:] = np.maximum(0, np.nan_to_num(left))
        # Outside the picture it is unknown whether blocks disappeared or how far they fell, so keep
        # only those that had not started to fall
        grid.fade[:ABOVE] = grid.slide[:ABOVE] = 0
        falling = grid.loose()
        # Flying debris is sometimes taken for a block and seems to give support again; it only
        # counts if it lasts
        self._loose[falling] = now
        self._since[now - self._loose > 0.12] = np.nan
        self._hung[np.isnan(self._since)] = np.nan
        fresh = falling & np.isnan(self._since)
        self._since[fresh] = self._hung[fresh] = now
        # A block that has just fallen and loses support again shakes for only about 0.2 s before
        # falling on
        self._since[fresh & (now - self._moving < 0.6)] = now - 0.77
        # Sliding exactly into line with the cells for a moment looks like stopping, but it is still
        # falling
        self._since[fresh & (now - self._moving < 0.12)] = now - 1
        sliding = grid.slide > 0
        self._moving[sliding] = now
        self._moving[1:][sliding[:-1]] = now
        age = np.nan_to_num(now - self._since) / _TICK
        # Unsupported for this long without falling means something unrecognized holds it up. This
        # does not apply when the block below was just dug out of a stack: upper ones may shake
        # again before falling, so count from when the cell below became empty
        self._filled[grid.kind != EMPTY] = now
        bare = np.maximum(self._hung[:-1], self._filled[1:])
        propped = np.argwhere(((now - bare) / _TICK > _FORGET + 5) & falling[:-1])
        for row, col in propped:
            if ABOVE <= row < ABOVE + HOME + 1 and grid.kind[row + 1, col] == EMPTY and not (row + 1 == ABOVE + HOME and abs(col - x) < 0.6):
                grid.kind[row + 1, col], grid.hits[row + 1, col] = HARD, 5
        if len(propped):
            falling = grid.loose()
        grid.shake[:] = np.where(falling, np.minimum(1 + age, 200), 0)
        gone = age[:ABOVE] > _FORGET
        grid.kind[:ABOVE][gone] = EMPTY
        grid.shake[:ABOVE][gone] = 0
        return grid


def _agree(known: np.ndarray, shown: np.ndarray, jump: int) -> int:
    """How many blocks match what was seen before if the picture has scrolled up by jump rows."""
    before = _shift(known, jump, EMPTY)[ABOVE:ABOVE + ROWS]
    return int(((before == shown) & (shown != EMPTY) & (shown != UNKNOWN)).sum())


def hide_dog(scene: Scene, x: float) -> None:
    """The hound's colors get guessed as blocks, so clear the cells it covers."""
    for c in {int(np.floor(x + 0.15)), int(np.ceil(x - 0.15))}:
        # While falling the body spans two rows
        for row in {round(HOME + scene.scroll - 0.4), round(HOME + scene.scroll + 0.4)}:
            if not scene.sure[row, c]:
                scene.kind[row, c] = EMPTY
                scene.fade[row, c] = 0


def _shift(rows: np.ndarray, jump: int, fill: float) -> np.ndarray:
    """Scroll up by jump rows, or down if negative."""
    out = np.roll(rows, -jump, axis=0)
    if jump > 0:
        out[-jump:] = fill
    else:
        out[:-jump] = fill
    return out


def read_status(img, r: Reader, last: Status) -> Status:
    """The four numbers on the right; when a number flashes it cannot be read, so its last value is
    kept.
    """
    def number(box: tuple[int, int, int, int], old: int) -> int:
        digits = re.sub(r"\D", "", r.line(img, box))
        return int(digits) if digits else old

    energy = number(ENERGY_BOX, last.energy)
    # The maximum is 100, so anything larger was misread
    return Status(energy if energy <= 100 else last.energy, number(LIVES_BOX, last.lives), number(DEPTH_BOX, last.depth), number(SCORE_BOX, last.score))


def tuning(stuck: float, energy: int = 100, immune: float = 0.0, wave: float = -1.0, goals: Collection[str] = (), sweep: float = -1.0) -> planner.Tuning:
    """stuck is how long the depth has not changed. When stuck, look further ahead, and after longer
    stop waiting for pomegranates and items. The less energy, the more a pomegranate is worth.
    immune is how many seconds of invincibility are left, used to rush down. wave and sweep are
    the seconds until the next vertical and horizontal lasers, negative if unknown. goals are the
    remaining achievements.
    """
    horizon, width = (105, 80) if stuck < 3 else (160, 120)
    coin = 0 if stuck >= 6 else 16 if _ITEM_GOALS.intersection(goals) else 8
    # When about to starve, a pomegranate is a life
    pome = 8 + max(0, 80 - energy) * 0.2 + max(0, 40 - energy) if stuck < 6 else 0
    # When the way out is a bit risky, each plan says "waiting a little longer is better" until it
    # starves; the longer it is stuck, the less waiting is worth
    idle = min(10.0, max(0.0, stuck - 1) * 1.5)
    # Each second costs this much energy, priced like pomegranates: the hungrier, the more it
    # hurries
    second = max(2.0 if stuck < 3 else 4.0, pome / _FEED * _DRAIN)
    rush = immune > 0 and "一往直前" in goals
    if rush:
        # To dive 40 m within one invincibility, collect nothing and rush straight down
        pome = coin = 0.0
    return planner.Tuning(shake=28, drop=6, fade=9, fall=5, prick=_PRICK, thrust=_THRUST, immune=round(immune / _TICK), wave=round(wave / _TICK), sweep=round(sweep / _TICK), pome=pome, coin=coin, dig=0 if stuck < 3 else 1.5, swat=4 if "闪电神经" in goals and energy > 60 else 0, second=8 if rush else max(5.0, second) if immune else second, risk=0.1, close=1, lean=1.5, middle=1, brink=0.5 if stuck < 3 else 0.1, idle=idle, scent=0.8 if stuck < 3 else 0, linger=0.2, horizon=horizon, width=width)


def _patch(kind: np.ndarray, row: int, col: int) -> np.ndarray:
    """Cells connected to (row, col) in the same color, which all disappear together when one is
    dug.
    """
    patch, todo = np.zeros(kind.shape, bool), [(row, col)]
    while todo:
        r, c = todo.pop()
        if 0 <= r < kind.shape[0] and 0 <= c < kind.shape[1] and not patch[r, c] and kind[r, c] == kind[row, col]:
            patch[r, c] = True
            todo += (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)
    return patch


def _lit(grid: planner.Grid, col: int) -> list[int]:
    """Which cells of the left (-1) and right (1) columns have a laser firing now or within half a
    second.
    """
    return [s for s in (-1, 1) if 0 <= col + s < COLS and 0 < grid.pillars[col + s, 0] + 1 <= 16 and grid.pillars[col + s, 1]]


def _catch(grid: planner.Grid, x: float, scroll: float, knobs: planner.Tuning, col: int) -> float:
    """Value of the pomegranates and items eaten on the way when falling and moving to column col
    from here; a large negative number if it cannot get there.
    """
    kind = grid.kind[ABOVE:]
    side, value, eaten = x, 0.0, set()
    for step in range(1, 60):
        deep = HOME + scroll + step * _FALL / 60
        side = min(col, side + _WALK / 60) if col > side else max(col, side - _WALK / 60)
        c = round(side)
        # The body touches one row above and one below, and both must be empty
        for row in {int(deep + 0.1), int(deep + 0.9)}:
            if row >= ROWS:
                return value
            if kind[row, c] not in _OPEN:
                if row <= int(deep + 0.1):
                    return -1000.0   # it runs into something sideways and cannot pass
                spiked = grid.spikes[ABOVE + row, c] & UP
                return value - (3 if spiked else 0) - (1000 if c != col else 0)
            if kind[row, c] in (POME, COIN) and (row, c) not in eaten:
                eaten.add((row, c))
                value += (knobs.pome if kind[row, c] == POME else knobs.coin) * (1 - 0.01 * step)
    return value


def _glide(grid: planner.Grid, x: float, scroll: float, knobs: planner.Tuning) -> int:
    """Which column to drift to while falling. From 600 m on there are wide open areas where
    pomegranates can only be eaten by moving sideways while falling; with nothing to eat, return
    to the middle, within reach of both sides. Leave columns about to be hit by a laser first,
    and do not cross them.
    """
    here = min(COLS - 1, max(0, round(x)))
    # Avoid columns where something is about to fall from above
    falling = (grid.slide[:ABOVE + HOME] + grid.shake[:ABOVE + HOME]).any(axis=0)

    def beams(col: int) -> bool:
        """Whether going to this column means entering a laser; staying means looking at the current
        column only.
        """
        return grid.pillars[min(here + 1, col):max(here - 1, col) + 1, 1].any()

    return max(range(COLS), key=lambda c: _catch(grid, x, scroll, knobs, c) - 0.1 * abs(c - x) - 0.15 * abs(c - COLS // 2) - (20 if falling[c] and c != here else 0) - (50 if beams(c) else 0))


def _detour(grid: planner.Grid, x: float, scroll: float, knobs: planner.Tuning) -> bool:
    """Whether falling with a sideways move reaches something that falling straight does not."""
    here = min(COLS - 1, max(0, round(x)))
    return _catch(grid, x, scroll, knobs, _glide(grid, x, scroll, knobs)) > max(0.0, _catch(grid, x, scroll, knobs, here))


def _strike(turned: bool, dug: float = 0.0) -> float:
    """The earliest time J or K should be pressed: a direction change must take effect first, and
    two hits need a gap. Planning took some time, so use the current clock.
    """
    return max(perf_counter() + (0.035 if turned else 0.0), dug + _LOCK)


def _charged(grid: planner.Grid, col: int) -> bool:
    """Whether standing in this column touches spikes that are out or come out within 0.3 s."""
    armed, spikes, row = grid.armed, grid.spikes, ABOVE + HOME
    sides = ((row, col - 1, RIGHT), (row, col + 1, LEFT), (row - 1, col, DOWN), (row + 1, col, UP))
    return any(0 <= c < COLS and 0 < armed[r, c] <= _THRUST + 9 and spikes[r, c] & face for r, c, face in sides)


def decide(grid: planner.Grid, start: float, knobs: planner.Tuning, lock: int = 0, going: int = 9) -> planner.Move:
    """Normally assume unsupported blocks, spikes and lasers come as early as possible; if that
    leaves no way to survive, bet on them being late.
    """
    move = planner.plan(grid, start, knobs, lock=lock, going=going)
    if not move.doomed:
        return move
    knobs.shake, knobs.prick = _LATE, _PRICK + 2
    armed = np.where(grid.armed > _THRUST, grid.armed + 2, grid.armed).astype(np.uint8)
    # For blocks that should have fallen already, bet that they hang a bit longer; a firing laser
    # has already used up its full time, so this still gives 0
    shake = np.minimum(grid.shake, _LATE - 10)
    pillars, bars = (np.stack([np.maximum(a[:, 0], a[:, 1] - round(_BEAM / _TICK) - 3), a[:, 1]], axis=1) for a in (grid.pillars, grid.bars))
    late = planner.plan(replace(grid, armed=armed, shake=shake, pillars=pillars, bars=bars), start, knobs, lock=lock, going=going)
    return move if late.doomed else late


def play(g: Game, r: Reader, ended: Callable[[object], bool], goals: Collection[str], *, log: Callable[[str], None], watch: Callable | None = None) -> Outcome:
    """Play from clicking start until the results screen appears. goals are the remaining
    achievements.
    """
    keys = Keys(g)
    memory = Memory()
    status = Status()
    out = Outcome(status, 0.0)
    began = seen = spotted = perf_counter()
    glance = began
    pending = None
    x = 3.0
    busy = dug = leapt = moved = strode = began
    move = braced = None
    # The group dug last: (cells, when it was dug, seconds until it can be entered)
    hole = None
    # When the last warning of vertical and horizontal lasers appeared; if none was seen yet, treat
    # it as long ago
    wave = sweep = began - _PERIOD
    # When a gold coin was last seen, for how many frames in a row the hound has flashed in rainbow
    # colors, and until when it is invincible
    gilded, tint, immune = 0.0, 0, 0.0
    # Walking into an empty cell: from where and since when it has not moved: (direction, x, time)
    pushed = 0, 0.0, began
    # Last change of depth: (depth, time)
    sunk = 0, began
    with ThreadPoolExecutor(max_workers=1) as eyes:
        try:
            while True:
                img = g.frame()
                now = perf_counter()
                if pending is not None and pending.done():
                    fresh = pending.result()
                    if fresh.lives < status.lives:
                        out.deaths += 1
                        log(tr("丢了一条命：{status}", status=fresh))
                    status = out.status = fresh
                    pending = None
                scene = read(img[FIELD[1]:FIELD[3], FIELD[0]:FIELD[2]])
                if watch is not None:
                    watch(now - began, img, scene, x, move, keys.held, status)
                if scene is None:
                    # When a single flashing spike block is all that is on the field, one or two
                    # frames may miss it
                    if now - seen > 0.2:
                        keys.hold(None)
                        memory, spotted = Memory(memory), 0.0
                    if now - seen > 1.5 and ended(img):
                        out.seconds = now - began
                        return out
                    if now - seen > 12:
                        raise Stop(tr("对局中看不到场地"))
                    continue
                seen = now
                # During transitions the status bar is not fully drawn and gets misread
                if pending is None and now - glance > 0.4:
                    glance = now
                    pending = eyes.submit(read_status, img, r, status)
                going = {"a": -1, "d": 1}.get(keys.held, 0)
                if going:
                    strode = now
                # Not being found for a while means the estimated position has drifted, so search
                # the whole field
                spot, tinted = find_dog(scene, x if now - spotted < 0.3 else None)
                if scene.gold:
                    gilded = now
                tint = tint + 1 if tinted else 0
                if tint >= 4 and now - gilded < 3 and now > immune:
                    log(tr("吃到桂冠，进入无敌"))
                    immune = now + _CHARM
                if spot is None:
                    x += going * 0.02 * _WALK
                elif now - strode < 0.15 or now - spotted >= 0.3 or abs(spot - x) > 0.5:
                    x = spot
                else:
                    # Standing still, the body sways with its animation
                    x += 0.2 * (spot - x)
                if spot is not None:
                    spotted = now
                x = min(COLS - 1.0, max(0.0, x))
                hide_dog(scene, x)
                kind = scene.kind
                # Turned sideways the head sticks out and shifts the measurement; with blocks on
                # both sides it cannot be standing in them
                low, high = int(np.floor(x)), int(np.ceil(x))
                if low < high and kind[HOME, low] not in _OPEN and scene.sure[HOME, low]:
                    x = float(high)
                elif low < high and kind[HOME, high] not in _OPEN and scene.sure[HOME, high]:
                    x = float(low)
                if status.depth < _BARS_FROM:
                    scene.bars[:] = 0
                if scene.pillars.any() and now - wave > 3:
                    wave = now
                if scene.bars.any() and now - sweep > 3:
                    sweep = now
                grid = memory.update(scene, x, now, status.energy < 30)
                # From here on use the cells corrected by memory; this frame alone would misread
                # whitish spike blocks
                kind = grid.kind[ABOVE:]
                here = min(COLS - 1, max(0, round(x)))
                # Standing on the edge of a pit, with most of the body over it but not far enough to
                # fall, counts as standing in the column beside it
                back = here - 1 if x < here else here + 1
                edge = abs(scene.scroll) <= 0.08 and kind[HOME + 1, here] in _OPEN and abs(x - here) > 0.25 and 0 <= back < COLS and kind[HOME + 1, back] not in _OPEN and kind[HOME, back] in _OPEN
                if edge:
                    x = here + (0.51 if back > here else -0.51)
                    here = back
                if abs(scene.scroll) > 0.08 or kind[HOME + 1, here] not in _OPEN:
                    moved = now
                elif now - moved > 0.3 and not edge:
                    # Settled and not falling means there is something unrecognized below, most
                    # likely a cracked hard block
                    kind[HOME + 1, here], grid.hits[ABOVE + HOME + 1, here] = HARD, 2
                landed = abs(scene.scroll) <= 0.08 and kind[HOME + 1, here] not in _OPEN
                ahead = here + going
                if not (landed and going and 0 <= ahead < COLS and kind[HOME, ahead] in _OPEN and pushed[0] == going and abs(x - pushed[1]) < 0.3):
                    pushed = going, x, now
                elif now - pushed[2] > 0.4:
                    # Not getting through means something is there: a hard block flashes white when
                    # hit, and if a bubble hides that moment it is believed to be gone
                    kind[HOME, ahead], grid.hits[ABOVE + HOME, ahead] = HARD, 2
                if now < busy:
                    continue
                if not landed:
                    hole = None
                    bait = tuning(0.0, status.energy, max(0.0, immune - now), goals=goals)
                    # This column is about to be hit by a laser: move aside while falling instead of
                    # after landing, where the neighbors may be blocked
                    goal = _glide(grid, x, scene.scroll, bait)
                    flee = grid.pillars[here, 1] > 0 and goal != here
                    # In the air: to dive, keep digging. Once diving it cannot move sideways until
                    # landing, so while the ground is out of view and a pomegranate is within reach
                    # beside it, do not dive yet but move over to eat
                    if not flee and move is not None and move.kind in _PLUNGES and not np.isin(kind[HOME + 1:ROWS, here], _OPEN).all() and not _detour(grid, x, scene.scroll, bait):
                        keys.hold("s")
                        if now - dug > 0.09:
                            keys.tap("j")
                            dug = now
                    elif abs(scene.scroll) > 0.08 and now - leapt > 0.5:
                        # Jumping onto a step takes 0.47 s, and the direction must be held
                        # throughout.
                        # The beam is almost a cell wide and grazes even the middle of the next
                        # column: fall along the side away from the laser, or centered if both sides
                        # have one
                        off, lit = x - here, _lit(grid, here)
                        aim = -0.15 * lit[0] if len(lit) == 1 else 0.0
                        near = any(s * (off - aim) > 0.05 for s in lit)
                        if flee or not lit:
                            aim = goal - here
                            near = abs(off - aim) > 0.1
                        keys.hold(("a" if off > aim else "d") if near else None)
                    continue
                ahead = x if edge else x + going * _WALK * _LAG
                if going and not (0 <= here + going < COLS and kind[HOME, here + going] in _OPEN):
                    # Blocked ahead, it stops in the middle of the cell
                    ahead = max(x, min(ahead, here)) if going > 0 else min(x, max(ahead, here))
                if status.depth != sunk[0]:
                    sunk = status.depth, now
                if hole is not None:
                    patch, since, opens = hole
                    left, fade = patch & np.isin(kind, _SOFT), grid.fade[ABOVE:]
                    # A hit flashes within 0.13 s; no reaction after 0.16 s means it missed and
                    # needs another
                    if now - since > (0.28 if fade[patch].any() or (kind[patch] == EMPTY).any() else 0.16) or not left.any():
                        hole = None
                    else:
                        # The group just dug is still flashing and will be gone in a moment
                        fade[left] = max(1, round((since + opens - now) / _TICK))
                knobs = tuning(now - sunk[1], status.energy, max(0.0, immune - now), wave + _PERIOD - now, goals, sweep + _SWEEP - now)
                start, lock = min(COLS - 1.0, max(0.0, ahead)), max(0, round((dug + _LOCK - now) / _TICK))
                move = decide(grid, start, knobs, lock, {"a": -1, "d": 1, "s": 2}.get(keys.held, 9))
                col, side = move.col, _SIDE.get(move.kind, 0)
                if col != round(ahead):
                    keys.hold("d" if col > ahead else "a")
                    continue
                lean = ahead - col
                # The next column is about to be hit by a laser, and leaning over even a little gets
                # hit: take one small step away, once per laser
                lit = _lit(grid, col)
                if not lit:
                    braced = None
                elif len(lit) == 2:
                    # With lasers on both sides, stand exactly in the middle
                    if side == 0 and abs(lean) > 0.08 and now >= dug + _LOCK:
                        keys.hold("a" if lean > 0 else "d")
                        sleep(abs(lean) / _WALK)
                        keys.hold(None)
                        continue
                elif braced != (col, lit[0]) and side != -lit[0] and now >= dug + _LOCK:
                    braced = col, lit[0]
                    keys.hold("a" if lit[0] > 0 else "d")
                    sleep(0.03 + max(0.0, lean * lit[0]) / _WALK)
                    keys.hold(None)
                    continue
                # Too far off center, digging up or down hits the next column; and if its spikes are
                # about to come out, leaning over gets hurt too
                over = col + (1 if lean > 0 else -1)
                pricked = side != over - col and abs(lean) > 0.1 and 0 <= over < COLS and _charged(grid, over)
                if not edge and 0 <= over < COLS and kind[HOME, over] in _OPEN and (move.kind in _UPRIGHT and abs(lean) > 0.35 or pricked):
                    keys.hold("a" if lean > 0 else "d")
                    if not pricked and len(lit) == 1 and lean * lit[0] < 0:
                        # With a laser on the other side, stop as soon as digging is accurate;
                        # standing centered would be grazed
                        sleep((abs(lean) - 0.25) / _WALK)
                        keys.hold(None)
                    continue
                if move.kind in (planner.DOWN, planner.PLUNGE):
                    turned = keys.hold("s")
                    if kind[HOME + 1, col] not in _OPEN:
                        dug = _strike(turned, dug)
                        keys.tap("j", at=dug)
                        busy = dug + (0.2 if kind[HOME + 1, col] == HARD else 0.1)
                        hole = (_patch(kind, HOME + 1, col), dug, 0.15) if kind[HOME + 1, col] != HARD else None
                elif move.kind in (planner.UP_LEFT, planner.UP_RIGHT):
                    turned = keys.hold("a" if side < 0 else "d")
                    # Jumping before reaching the step often misses: on a real machine only 40%
                    # succeed from 0.35 cells or farther, and 90% when close
                    if now - leapt > 0.3 and (col - x) * side < 0.15:
                        leapt = _strike(turned)
                        keys.tap("k", 0.05, leapt)
                        busy = leapt + 0.1
                elif move.kind in (planner.PULL_UP, planner.CUT_UP):
                    dug = _strike(keys.hold("w"), dug)
                    keys.tap("j", at=dug)
                    busy = dug + 0.25
                elif side:
                    beside = kind[HOME, col + side]
                    turned = keys.hold("a" if side < 0 else "d")
                    pulls = move.kind in (planner.PULL_LEFT, planner.PULL_RIGHT)
                    if pulls and (col - x) * side >= 0.15:
                        # Too far away to pull it in, so walk closer first
                        continue
                    if pulls or beside not in _OPEN:
                        dug = _strike(turned, dug)
                        keys.tap("j", at=dug)
                        busy = dug + 0.19
                        hole = (_patch(kind, HOME, col + side), dug, 0.2) if beside not in _OPEN and beside != HARD else None
                    if move.kind not in _WALKS or beside == HARD and grid.shake[ABOVE + HOME, col + side]:
                        # Only dig or pull, without walking after it; release the direction once J
                        # is down. The same goes for a hard block about to fall by itself: walking
                        # into the gap it leaves means being crushed by what falls after it
                        sleep(max(0.0, dug - perf_counter()) + 0.03)
                        keys.hold(None)
                else:
                    keys.hold(None)
        finally:
            keys.close()

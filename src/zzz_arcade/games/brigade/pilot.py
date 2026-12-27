"""Battle loop: capture, recognize and move until the wave ends."""

from __future__ import annotations

from collections import deque
from math import ceil, exp
from time import perf_counter

import cv2
import numpy as np

from .field import CELL, FIELD, HUD, Scene, boss_life, boss_spot, companions, fighting, health, scan
from .moves import Keys
from .stances import Stance
from .steering import BASE_SPEED, BODY, KEYS, LAG, MAGNET, OPEN, SLOWEST, UNIT, Compass, choose


# Where the countdown and the maximum health (the number right of the slash) are in the active area
CLOCK_BOX, LIFE_BOX = (455, 98, 575, 146), (222, 56, 290, 106)
# Bosses fire a ring of bullets every two to four seconds; the peak bullet count is forgotten over
# this many seconds
CALM = 3.0
# Enemies must be this close to the body center to be kicked. A kick takes about 0.8 s to recover,
# so after a missed kick there is none when enemies close in. Keys do nothing during recovery, so
# keep pressing.
# In a full frame rate recording of 安比, kicks at 80 to 110 pixels hit and all beyond 120 miss
KICK = 110
# How many coins running into a companion is worth, and how close to start pressing. With 12 coins
# and 110 pixels, 盒壳 sent only six or seven flying in 30 seconds of wave 7 in a real run, often
# stopping at 120 to 155 pixels without pressing. There are no real results for these two values yet
BUMP, BUMP_REACH = 24.0, 150
# Below this health the character counts as about to fall. The line drops toward the end, since the
# last two or three seconds are worth sitting out. Each row is the base line, the increase per
# second before the end, and the maximum.
# Replaying 218 real waves on difficulty 5 that got down to 45% health, including the cost of
# restarting and falling: 259 seconds per wave on average, versus 422 with a fixed 40% and 441
# without ever leaving.
# The portrait hides the left end of the bar, see health
FLEE = (0.1, 0.03, 0.4)
# Characters with a lot of health need not leave at 40%, but once this many points are left: a hit
# takes about ten in normal waves and seventeen in boss waves, which leaves time to exit after one
# more.
# In wave 8 of the same save with 90 health, 盒壳 lasted 17.6 s on average over 18 tries with a fixed
# 40%, and 22.4 s over 8 tries this way, getting out in time every time
SPARE, BOSS_SPARE = 22, 30
# 咬咬 loses health steadily instead of in jumps, so the common line leaves too early: in wave 6 of a
# real run it lost 2.5% per second and left at 40% with 11 seconds to go, though it would have made
# it
BLEEDING = (0.05, 0.02, 0.4)


class Shots:
    """Tracks enemy bullets and calculates each one's speed on the map. Orbs pulse and are missed in
    some frames, so missing ones are extrapolated for a short while.
    """

    LINGER = 0.2
    # Bullets fly straight, so the longer they are seen the better the speed. Average over at most
    # this many sightings, to follow errors in the character's estimated position
    STEADY = 12

    def __init__(self) -> None:
        # Each row: position relative to the character, speed, when last seen clearly, and how often
        self.tracks = np.zeros((0, 6))
        self.seen = 0.0

    def update(self, scene: Scene, me: np.ndarray, now: float, walked: np.ndarray) -> np.ndarray:
        """walked is how far the character moved since the last frame; returns positions and speeds
        as N×4.
        """
        old = self.tracks
        old[:, :2] += old[:, 2:4] * (now - self.seen) - walked
        self.seen = now
        spots = scene.bullets - me
        fresh = np.zeros((len(spots), 6))
        fresh[:, :2], fresh[:, 4], fresh[:, 5] = spots, now, 1
        gap = np.linalg.norm(spots[:, None] - old[None, :, :2], axis=2)
        # The speed of new bullets is unknown, so allow a larger distance when pairing
        gap[gap > np.where(old[:, 2:4].any(axis=1), 45, 80)] = np.inf
        left = np.ones(len(old), bool)
        # Pair the closest first, using each bullet once
        for _ in range(min(gap.shape)):
            i, j = np.unravel_index(gap.argmin(), gap.shape)
            if gap[i, j] == np.inf:
                break
            # Equivalent to fitting a line through the clearly seen positions
            n = min(old[j, 5] + 1, self.STEADY)
            off = spots[i] - old[j, :2]
            fresh[i, :2] = old[j, :2] + off * (4 * n - 2) / (n * (n + 1))
            fresh[i, 2:4] = old[j, 2:4] + off / (now - old[j, 4]) * 6 / (n * (n + 1))
            fresh[i, 5] = n
            gap[i], gap[:, j] = np.inf, np.inf
            left[j] = False
        self.tracks = np.concatenate([fresh, old[left & (now - old[:, 4] < self.LINGER)]])
        out = self.tracks[:, :4].astype(np.float32)
        out[:, :2] += me
        return out


class Charges:
    """Tells chasing from charging by how far a large one moves on the map."""

    # Charges aim at the character. If the line of the charge passes farther away than this, it is
    # not aimed at the character and is probably several enemies merging and separating
    ASIDE = 200
    # The number of cells of the same large one changes by at most this factor between frames; more
    # means merging or splitting
    ALIKE = 1.3

    def __init__(self) -> None:
        self.history: deque[tuple[float, np.ndarray, np.ndarray]] = deque()

    def update(self, scene: Scene, me: np.ndarray, shift: np.ndarray, now: float) -> np.ndarray | None:
        """Return the large ones charging at the character as rows of center in the picture, speed
        and radius. me is the character's body center in the picture.
        """
        if not scene.heavy.any():
            self.history.clear()
            return None
        # Merge the sample points spread over the same large one, so that cells inside its body are
        # not taken for standing still.
        stride = CELL * 2
        grid = np.zeros(((FIELD[3] - FIELD[1]) // stride + 1, (FIELD[2] - FIELD[0]) // stride + 1), np.uint8)
        x, y = (scene.threats[scene.heavy] // stride).astype(int).T
        grid[y, x] = 1
        _, _, stats, centers = cv2.connectedComponentsWithStats(grid)
        centers = (centers[1:] + 0.5) * stride
        world, size = centers + shift, stats[1:, cv2.CC_STAT_AREA]
        # The movement in a single frame can be less than a cell. Compare after about 0.08 s, when a
        # charge has covered about 64 pixels.
        self.history.append((now, world, size))
        while len(self.history) > 1 and now - self.history[1][0] >= 0.08:
            self.history.popleft()
        then, old, old_size = self.history[0]
        if now - then < 0.08:
            return None
        delta = world[:, None] - old
        match = np.linalg.norm(delta, axis=2).argmin(axis=1)
        velocity = delta[np.arange(len(world)), match] / (now - then)
        speed = np.maximum(np.linalg.norm(velocity, axis=1), 1)
        change = size / old_size[match]
        (x, y), (vx, vy) = (me - centers).T, velocity.T
        # Chasing is about 200 pixels per second, charging about 800. A larger jump is mostly two
        # groups merging or a different target.
        fast = (speed > 450) & (speed < 1200) & (change < self.ALIKE) & (change > 1 / self.ALIKE)
        fast &= (x * vx + y * vy > 0) & (abs(x * vy - y * vx) < self.ASIDE * speed)
        if not fast.any():
            return None
        radius = stats[1:, 2:4].max(axis=1) * stride / 2
        return np.column_stack((centers[fast], velocity[fast], radius[fast])).astype(np.float32)


class Orders:
    """Directions sent. A key shows in the picture only after LAG seconds, so how far the character
    moved must be counted from when it takes effect; otherwise the camera position is wrong and
    bullet speeds jump.
    """

    def __init__(self) -> None:
        self.queue = deque([(float("-inf"), 0)])

    def add(self, direction: int, now: float) -> None:
        self.queue.append((now + LAG, direction))

    def walked(self, since: float, until: float) -> np.ndarray:
        """Movement during this period, in units of the distance per second. since only gets later,
        so directions replaced before it can be forgotten.
        """
        while len(self.queue) > 1 and self.queue[1][0] <= since:
            self.queue.popleft()
        ends = [*(begin for begin, _ in self.queue), until][1:]
        spans = [max(0.0, min(end, until) - max(begin, since)) for (begin, _), end in zip(self.queue, ends)]
        return np.array(spans, np.float32) @ UNIT[[direction for _, direction in self.queue]]


class Skin:
    """Whether the character itself has the color of enemies. 凝视汪 and 猫骑士 are as black as small
    enemies and the shell of 绽壳 looks like a cyan enemy flashing white, so they are taken for an
    enemy that is always touching them.
    """

    # For this many seconds after the start enemies are still far away, so an enemy color on the
    # body is the character itself
    LOOK = 1.0
    # The farthest the body reaches from its center, in pixels
    REACH = 45.0

    def __init__(self, body: float) -> None:
        self.reach = self.REACH * body
        self.begin: float | None = None
        self.frames = self.dark = self.teal = 0
        self.black = self.cyan = False

    def watch(self, scene: Scene, center: np.ndarray, now: float) -> None:
        if self.begin is None:
            self.begin = now
        if now - self.begin < self.LOOK:
            self.frames += 1
            own = np.linalg.norm(scene.threats - center, axis=1) < self.reach
            self.dark += bool((own & ~scene.swift).any())
            self.teal += bool((own & scene.swift).any())
        else:
            self.black, self.cyan = 2 * self.dark > self.frames, 2 * self.teal > self.frames


class Clock:
    """When this wave ends. Things passing behind the countdown cause misreadings, so the same end
    time must come up twice in a row.
    """

    # Until it is recognized, assume this many seconds are left
    UNKNOWN = 40.0

    def __init__(self) -> None:
        self.guess = self.deadline = float("inf")

    def update(self, left: int, now: float) -> None:
        if abs(now + left - self.guess) < 1.5:
            self.deadline = now + left
        self.guess = now + left

    def left(self, now: float) -> float:
        return self.UNKNOWN if self.deadline == float("inf") else max(0.0, self.deadline - now)


class Nerve:
    """Decide how bold to be from how many hits can still be taken and how many to expect at the
    recent rate. After a wave health is refilled and coins not collected disappear.
    """

    # A hit usually takes 4 to 12 health; assume this much before the first one
    HURT = 8.0
    # How often the character gets hit varies widely between real waves: RATE per second on average.
    # The smaller SHAPE is, the more it varies and the sooner real hits outweigh the average
    RATE, SHAPE = 0.12, 0.5
    # More enemies arrive over time, so look only at the last few seconds; the first seconds, before
    # they have all arrived, do not count
    FADE, OPEN = 15.0, 4.0
    # Being bolder means getting hit more: within the same real wave, the hit rate grows with this
    # power of boldness, so six times as bold doubles the hits
    BOLD = 0.4
    # Even at low health it must fight and collect. However much health there is, boldness in normal
    # waves is at most 3: in offline simulations, raising it near the end collects only 6% more
    # coins but takes 17% more hits;
    # in boss waves most coins fall next to the boss and its bullets, so it has to be bolder to get
    # them
    LEAST, MOST, BOSS_MOST = 0.15, 3.0, 8.0
    # 卡牌皇后 never regains health, and money cannot buy it back. In real runs its boldness was around
    # 0.4 and its health wore down from 17 to 0;
    # in offline simulations, going from 0.4 to 0.2 takes 20 to 40% fewer hits for only 10% fewer
    # coins, so the normal value is reduced by this factor
    FRAIL = 0.5

    def __init__(self, rest: float | None = None) -> None:
        """rest is how many seconds the later waves will take, needed only for 卡牌皇后: each hit lowers
        its maximum health by 1, which does not come back after the wave.
        """
        self.rest = rest
        self.full = self.guess = 40.0
        self.sure = False
        self.recent = deque([1.0] * 3, 3)
        self.level, self.top = 1.0, 1.0
        self.hurts: list[float] = []
        # Recent hits and seconds watched (converted by boldness); the older, the less they count
        self.hits = self.span = 0.0
        self.begin = self.now = None
        self.chosen = self.LEAST

    def read(self, full: int) -> None:
        """The recognized maximum health. The slash is sometimes read as 1, so it must be the same
        twice in a row.
        """
        if self.rest is not None and self.sure:
            # The health bar of 卡牌皇后 is always full, so hits show only in the maximum. It never
            # increases, and during several hits every reading is different;
            # a reading is confirmed if the next one is not larger, while after a misreading the
            # next one goes back up
            if full <= self.guess <= self.full:
                self.hits += self.full - self.guess
                self.full = self.guess
        elif full == self.guess:
            self.full, self.sure = full, True
        self.guess = full

    def watch(self, life: float, now: float) -> None:
        """A drop in the health bar is a hit; remember how much was lost. Popup text can cover the
        bar, so take the median of three frames.
        """
        if self.now is None:
            self.begin = self.now = now
        step, self.now = now - self.now, now
        self.hits *= exp(-step / self.FADE)
        self.span *= exp(-step / self.FADE)
        if now - self.begin > self.OPEN:
            self.span += step * self.chosen**self.BOLD
        self.recent.append(life)
        level = sorted(self.recent)[1]
        if level >= self.level:
            if self.top - self.level > 0.02:
                self.hurts.append(self.top - self.level)
                self.hits += 1
            self.top = level
        self.level = level

    def _doom(self, seconds: float) -> float:
        """Probability of not lasting until the end of the wave after one more hit. seconds is the
        time left, converted by boldness.
        """
        # Hits vary in strength, so calculate with a rather strong one
        hurt = 1 / self.full if self.rest is not None else np.quantile(self.hurts, 0.8) if self.hurts else self.HURT / self.full
        shape, span = self.SHAPE + self.hits, self.SHAPE / self.RATE + self.span
        # The rate itself is uncertain, so the number of hits follows a negative binomial
        # distribution
        more = seconds / (span + seconds)
        doom, term = 1.0, (1 - more) ** shape
        for k in range(ceil(self.level / hurt) - 1):
            doom -= term
            term *= (shape + k) / (k + 1) * more
        return max(doom, 0.0)

    def greed(self, left: float, boss: bool) -> float:
        """How much risk to take to fight and collect. left is how many seconds of the wave remain,
        boss whether the wave has a boss.
        """
        most = self.BOSS_MOST if boss else self.MOST
        left += self.rest or 0
        # The bolder, the more hits and the less likely it is to last, which calls for less
        # boldness; bisection finds the value where both agree
        low, high = self.LEAST / 2, most
        for _ in range(8):
            self.chosen = (low * high) ** 0.5
            if self.chosen < 1 / (1 / most + self._doom(left * self.chosen**self.BOLD) / self.LEAST):
                low = self.chosen
            else:
                high = self.chosen
        if self.rest is not None:
            self.chosen *= self.FRAIL
        return self.chosen


class Loot:
    """Remembers what is on the ground. Places out of view keep what was last seen; something
    missing in plain view is probably hidden by enemies or popup text, so keep it for a short
    while.
    """

    KINDS = ("coins", "hearts", "eggs", "chests", "magnets", "candies")
    HEART, CHEST, MAGNET, CANDY = map(KINDS.index, ("hearts", "chests", "magnets", "candies"))
    # Value of each thing in coins. Eggs use strategy.EGG; a chest gives 11 to 13 coins at once; the
    # coin in the candy a boss leaves is worth over a hundred
    WORTH, BOUNTY = np.array([1.0, 2.4, 7.0, 11.0, 0.0, 2.0]), 100.0
    # Only candy within this many pixels of where the boss was last seen is its own; candy elsewhere
    # comes from small enemies. In all 4 clear cases in real runs it was within 65 pixels;
    # if enemies hid the boss before it fell, it may have moved another hundred pixels or so
    SPILL = 200.0
    # How much one coin counts in steering
    UNIT = 2.5
    # Standing close when the boss falls collects the big coin at once without walking over, so
    # approach once its health is down to this
    ALMOST = 0.2
    # Collect magnets in this many last seconds: the later, the more coins they pull in
    LATE = 12.0
    # Cell size and number of cells
    SIZE, SIDE = 48, 38
    LINGER = 0.5

    def __init__(self, grab: float, paying: bool, collector: bool, jackpot: float) -> None:
        """grab is how close the character must be to pull things in. paying is whether collected
        money is still useful; if not, collect only hearts. collector means collecting hearts
        even at full health, since each one permanently gives 老顽童 2 luck. jackpot is what a chest
        is worth in coins beyond its money, see Purse.jackpot.
        """
        # How close to get to each thing to collect it
        self.grab = np.where(np.arange(len(self.KINDS)) == self.CHEST, OPEN, grab)
        self.price = self.WORTH if paying else np.where(np.arange(len(self.KINDS)) == self.HEART, self.WORTH, 0)
        self.price = self.price + jackpot * (np.arange(len(self.KINDS)) == self.CHEST)
        self.bounty = self.BOUNTY if paying else 0.0
        # 2 luck cost two or three coins at shop prices
        self.keepsake = 2.5 if collector and paying else 0.0
        self.count = np.zeros((len(self.KINDS), self.SIDE, self.SIDE), np.float32)
        self.spots = np.zeros((*self.count.shape, 2), np.float32)
        self.seen = np.full(self.count.shape, -np.inf)
        # When the boss's health bar was last seen, how much was left, and where on the map its body
        # is (None if never seen clearly)
        self.boss_at: float | None = None
        self.boss_left = 1.0
        self.boss_spot: np.ndarray | None = None
        self.fallen = False

    @property
    def boss_alive(self) -> bool:
        return self.boss_at is not None and not self.fallen

    def watch_boss(self, field: np.ndarray, shift: np.ndarray, now: float) -> None:
        if (life := boss_life(field)) is not None:
            if self.fallen:
                # The bar is back, so it was only hidden
                self.fallen = False
                self.count[self.CANDY] = 0
            self.boss_at, self.boss_left = now, life
            if (spot := boss_spot(field)) is not None:
                self.boss_spot = spot + shift
        elif self.boss_at is not None and not self.fallen and now - self.boss_at > 0.4:
            self.fallen = True
            # Candy seen before came from small enemies. The boss may fall off screen, so first
            # remember where it was last seen
            self.count[self.CANDY] = 0
            if self.boss_spot is not None:
                column, row = self._cell(self.boss_spot[None])
                self.count[self.CANDY, row, column] = 1
                self.spots[self.CANDY, row, column] = self.boss_spot
                self.seen[self.CANDY, row, column] = now

    def _cell(self, spots: np.ndarray) -> np.ndarray:
        return (spots // self.SIZE).astype(int).clip(0, self.SIDE - 1).T

    def update(self, scene: Scene, feet: np.ndarray, shift: np.ndarray, now: float) -> None:
        """shift moves picture coordinates to map coordinates."""
        y, x = np.mgrid[:self.SIDE, :self.SIDE] * self.SIZE + self.SIZE / 2
        x, y = x - shift[0], y - shift[1]
        inside = (x > 0) & (x < FIELD[2] - FIELD[0]) & (y > 0) & (y < FIELD[3] - FIELD[1])
        for left, top, right, bottom in HUD:
            inside &= (x < left) | (x > right) | (y < top) | (y > bottom)
        gap = np.hypot(x - feet[0], y - feet[1] + 25)
        if (self.count[self.MAGNET][gap < self.grab[self.MAGNET]] > 0).any() and not len(scene.magnets):
            self.count[:] = 0
        for kind, name in enumerate(self.KINDS):
            items = getattr(scene, name) + shift
            column, row = self._cell(items)
            fresh = np.zeros_like(gap, np.float32)
            np.add.at(fresh, (row, column), 1)
            self.spots[kind, row, column] = items
            self.seen[kind, row, column] = now
            gone = (gap < self.grab[kind]) | (inside & (now - self.seen[kind] > self.LINGER))
            self.count[kind] = np.where(fresh > 0, fresh, np.where(gone, 0, self.count[kind]))

    def worth(self, life: float, left: float, greed: float) -> np.ndarray:
        """Each row is a position on the map, the value of collecting it and how close to get."""
        price = self.price * greed
        price[self.HEART] = self.WORTH[self.HEART] * (1 - life) + self.keepsake * greed
        value = self.count * price[:, None, None]
        if self.fallen:
            # If the boss's position was never clear, any of them could be its candy, so treat all
            # as such
            gap = 0 if self.boss_spot is None else np.linalg.norm(self.spots[self.CANDY] - self.boss_spot, axis=2)
            value[self.CANDY] = np.where(gap < self.SPILL, self.count[self.CANDY] * self.bounty * greed, value[self.CANDY])
        if left < self.LATE:
            value[self.MAGNET] = self.count[self.MAGNET] * value.sum()
        there = value > 0
        items = np.column_stack([self.spots[there], value[there], self.grab[np.nonzero(there)[0]]])
        if self.boss_alive and self.boss_left < self.ALMOST and self.boss_spot is not None:
            items = np.vstack([items, [*self.boss_spot, self.bounty * greed, self.grab[self.CANDY]]])
        return (items * (1, 1, self.UNIT, 1)).astype(np.float32)


def doomed(life: float, left: float, bleeds: bool, full: float, boss: bool) -> bool:
    """Whether the character is about to fall with life (a share) left and left seconds until the
    wave ends. bleeds means it loses health all the time anyway, full is its maximum health, boss
    whether a boss is present.
    """
    floor, per_second, most = BLEEDING if bleeds else FLEE
    if not bleeds:
        most = min(most, (BOSS_SPARE if boss else SPARE) / full)
    return life <= min(most, floor + per_second * left)


def fight(g, r, *, speed: int, haste: float, body: float, reach: float, stance: Stance, rest: float | None, paying: bool, collector: bool, jackpot: float, bumps: bool, bleeds: bool, flee: bool) -> bool:
    """Play the current wave in the character's style. flee means not holding out when about to
    fall: return True at once so the caller can exit and retry; returns False when the wave is
    finished. speed is the character's speed stat, haste how much faster than normal enemies are,
    body and reach the factors of size and pull range. For rest see Nerve; for paying, collector
    and jackpot see Loot. bumps means running into its own companions all the time; for bleeds
    see doomed.
    """
    pace = BASE_SPEED * (1 + max(SLOWEST, speed) / 100)
    keys, shots, compass, charges, orders = Keys(g), Shots(), Compass(), Charges(), Orders()
    clock, nerve, loot, skin = Clock(), Nerve(rest), Loot(MAGNET * reach, paying, collector, jackpot), Skin(body)
    mode = stance
    before = perf_counter()
    direction = 0
    storm = 0.0
    kicking = False
    quiet: float | None = None
    low = 0
    look_at = 0.0
    try:
        while True:
            field = g.frame(FIELD)
            now = perf_counter()
            if not fighting(field):
                quiet = quiet or now
                keys.stop()
                if kicking:
                    g.release("j")
                    kicking = False
                direction = 0
                orders.add(direction, now)
                if now - quiet > 0.6:
                    return False
                continue
            quiet = None
            if now > look_at:
                look_at = now + 2.0
                left, full = r.number(field, CLOCK_BOX), r.number(field, LIFE_BOX)
                if left is not None:
                    clock.update(left, now)
                # The maximum is never 0; reading 0 means the number is covered
                if full:
                    nerve.read(full)
            scene = scan(field, body, black=skin.black, cyan=skin.cyan, feet=compass.feet())
            last = compass.spot
            compass.advance(orders.walked(before, now) * pace)
            storm *= exp((before - now) / CALM)
            before = now
            # The triangle above the head can be hidden by the health bar in the top left and the
            # score in the top right; use the estimated position then
            if scene.me is not None:
                compass.correct(scene.me)
            feet, spot = compass.feet(), compass.spot
            skin.watch(scene, feet - (0, BODY), now)
            bullets = shots.update(scene, feet, now, spot - last)
            storm = max(storm, len(bullets))
            rush = charges.update(scene, feet - (0, BODY), spot - feet, now)
            life, left = health(field), clock.left(now)
            nerve.watch(life, now)
            low = low + 1 if doomed(life, left, bleeds, nerve.full, loot.boss_at is not None) else 0
            if flee and low >= 4:
                return True
            loot.watch_boss(field, spot - feet, now)
            loot.update(scene, feet, spot - feet, now)
            mode, greed = stance.at_health(life, mode), nerve.greed(left, loot.boss_at is not None)
            goods = loot.worth(life, left, greed)
            mates = companions(field) if bumps else np.zeros((0, 2), np.float32)
            beside = bool(len(mates)) and np.linalg.norm(mates - (feet - (0, BODY)), axis=1).min() < BUMP_REACH
            if len(mates) and not beside:
                # Look for one only if there is nobody nearby to run into. Companions are located by
                # their feet, like things on the ground
                price = np.tile(np.float32([BUMP * Loot.UNIT * greed, KICK * 0.8]), (len(mates), 1))
                goods = np.vstack([goods, np.column_stack([mates + (0, BODY) + spot - feet, price])]).astype(np.float32)
            direction, nearest = choose(
                scene, bullets, pace, direction, feet, spot, loot=goods,
                greed=greed, stance=mode, charges=rush, drift=orders.walked(now, now + LAG) * pace, storm=storm,
                haste=haste,
            )
            keys.steer(KEYS[direction])
            orders.add(direction, now)
            if kicking:
                g.release("j")
                kicking = False
            elif nearest < KICK or beside:
                g.hold("j")
                kicking = True
    finally:
        keys.stop()
        g.release("j")

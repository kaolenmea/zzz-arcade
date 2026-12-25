"""战斗循环：抓帧、识别、走位，直到这一波结束。"""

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


# 倒计时、生命上限（斜杠右边的数字）在活动区域里的位置
CLOCK_BOX, LIFE_BOX = (455, 98, 575, 146), (222, 56, 290, 106)
# 首领每两到四秒放一圈弹幕，子弹数的峰值按这么多秒慢慢忘掉
CALM = 3.0
# 怪离身体中心这么近才踢得到。踢一次要等约 0.8 秒，踢空了怪贴上来时就踢不出去；冷却里按键没有反应，可以一直连按。
# 安比的全帧率录像里，80 到 110 像素踢得中，120 以外都踢空
KICK = 110
# 走过去撞一名旅伴算捡几枚金币，以及离多近就开始按。真机盒壳第 7 波按 12 枚、110 像素算时，30 秒只撞飞六七次，
# 常停在 120 到 155 像素处不按键。这两个数还没有真机结果
BUMP, BUMP_REACH = 24.0, 150
# 生命低到这条线就算快倒下了：越临近结束线越低，只差两三秒时值得撑过去。每行是底线、离结束每多一秒加多少、最高到多少。
# 拿真机难度 5 剩血到过四成半的 218 波回放，连同重来和倒下的代价，平均 259 秒过一波；一律四成要 422 秒，从不退要 441 秒。
# 血条左端被头像挡着，见 health
FLEE = (0.1, 0.03, 0.4)
# 血厚的主角不用等到四成才算，剩这么多点就该退了：普通波一下十点上下，首领波十七点上下，再挨一下还来得及退出。
# 真机盒壳 90 点生命、同一个存档的第 8 波：一律四成时 18 次平均撑 17.6 秒，这样算 8 次平均 22.4 秒，8 次都来得及退
SPARE, BOSS_SPARE = 22, 30
# 咬咬一直在匀速掉血，不是一下掉一截，照统一的线会退早：真机第 6 波每秒掉 2.5%，剩 11 秒、四成一时退了，其实撑得到头
BLEEDING = (0.05, 0.02, 0.4)


class Shots:
    """跟踪敌方子弹，算出每颗在地图上的速度。光球明暗闪烁会隔帧漏认，没看到的先按原速度推算一小会儿。"""

    LINGER = 0.2
    # 子弹走直线，看得越久速度越准；最多按这么多次平均，好跟上推算主角位置的误差
    STEADY = 12

    def __init__(self) -> None:
        # 每行：相对主角的位置、速度、最后看清的时刻、看清过几次
        self.tracks = np.zeros((0, 6))
        self.seen = 0.0

    def update(self, scene: Scene, me: np.ndarray, now: float, walked: np.ndarray) -> np.ndarray:
        """walked 是主角上一帧以来走过的位移；返回 N×4 的位置和速度。"""
        old = self.tracks
        old[:, :2] += old[:, 2:4] * (now - self.seen) - walked
        self.seen = now
        spots = scene.bullets - me
        fresh = np.zeros((len(spots), 6))
        fresh[:, :2], fresh[:, 4], fresh[:, 5] = spots, now, 1
        gap = np.linalg.norm(spots[:, None] - old[None, :, :2], axis=2)
        # 刚出现的子弹还不知道速度，放宽配对距离
        gap[gap > np.where(old[:, 2:4].any(axis=1), 45, 80)] = np.inf
        left = np.ones(len(old), bool)
        # 从离得最近的一对配起，每颗只配一次
        for _ in range(min(gap.shape)):
            i, j = np.unravel_index(gap.argmin(), gap.shape)
            if gap[i, j] == np.inf:
                break
            # 等于对看清过的位置做直线拟合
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
    """用大块头在地图里的位移分辨追赶和直冲。"""

    # 直冲都瞄着主角，离冲刺的直线超过这么远的不是冲着主角来的，多半是几只怪并在一起又分开
    ASIDE = 200
    # 同一只大块头前后两帧占的格数最多差这么多倍，差得更多是合并或拆开了
    ALIKE = 1.3

    def __init__(self) -> None:
        self.history: deque[tuple[float, np.ndarray, np.ndarray]] = deque()

    def update(self, scene: Scene, me: np.ndarray, shift: np.ndarray, now: float) -> np.ndarray | None:
        """返回朝主角直冲的大块头，每行是画面里的中心、速度和半径。me 是主角身体中心在画面里的位置。"""
        if not scene.heavy.any():
            self.history.clear()
            return None
        # 把同一只大块头铺开的采样点合起来，避免把身体内部的格子误认为静止。
        stride = CELL * 2
        grid = np.zeros(((FIELD[3] - FIELD[1]) // stride + 1, (FIELD[2] - FIELD[0]) // stride + 1), np.uint8)
        x, y = (scene.threats[scene.heavy] // stride).astype(int).T
        grid[y, x] = 1
        _, _, stats, centers = cv2.connectedComponentsWithStats(grid)
        centers = (centers[1:] + 0.5) * stride
        world, size = centers + shift, stats[1:, cv2.CC_STAT_AREA]
        # 单帧位移可能小于一格。隔约 0.08 秒再比，此时直冲约走了 64 像素。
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
        # 追赶约 200 像素/秒，直冲约 800。过大的跳变多半是两团合并或换了目标。
        fast = (speed > 450) & (speed < 1200) & (change < self.ALIKE) & (change > 1 / self.ALIKE)
        fast &= (x * vx + y * vy > 0) & (abs(x * vy - y * vx) < self.ASIDE * speed)
        if not fast.any():
            return None
        radius = stats[1:, 2:4].max(axis=1) * stride / 2
        return np.column_stack((centers[fast], velocity[fast], radius[fast])).astype(np.float32)


class Orders:
    """发出去的方向。按键过 LAG 秒才在画面里生效，主角走了多远要按生效的时刻算，不然镜头位置会算错，子弹速度跟着乱跳。"""

    def __init__(self) -> None:
        self.queue = deque([(float("-inf"), 0)])

    def add(self, direction: int, now: float) -> None:
        self.queue.append((now + LAG, direction))

    def walked(self, since: float, until: float) -> np.ndarray:
        """这段时间里的位移，以每秒走的距离为单位。since 只会越来越晚，在它之前就换掉的方向可以忘了。"""
        while len(self.queue) > 1 and self.queue[1][0] <= since:
            self.queue.popleft()
        ends = [*(begin for begin, _ in self.queue), until][1:]
        spans = [max(0.0, min(end, until) - max(begin, since)) for (begin, _), end in zip(self.queue, ends)]
        return np.array(spans, np.float32) @ UNIT[[direction for _, direction in self.queue]]


class Skin:
    """主角自己是不是怪的颜色。凝视汪、猫骑士和小怪一样黑，绽壳的贝壳像闪白的青怪，会被认成一只一直贴着身子的怪。"""

    # 开局这么多秒怪还离得远，这时身上就有怪的颜色，那是主角自己
    LOOK = 1.0
    # 身体最远到离身体中心这么多像素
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
    """这一波什么时候结束。有东西从倒计时后面经过时会读错，连着两次推出同一个时刻才算数。"""

    # 还没认出来的时候，当作还剩这么多秒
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
    """按还挨得起几下、照最近的挨打频率这一波还要挨几下，决定胆量。一波打完生命会回满，没捡的金币会消失。"""

    # 一下大多掉 4~12 点生命，还没挨过打时先按这么多估
    HURT = 8.0
    # 真机各波的挨打频率差得很远：平均每秒 RATE 下，SHAPE 越小表示差得越远，实际挨的打越早盖过这个平均数
    RATE, SHAPE = 0.12, 0.5
    # 怪越打越多，只看最近这么多秒；开场这几秒怪还没出齐，不算
    FADE, OPEN = 15.0, 4.0
    # 胆量越大挨得越勤：真机上同一波里比较，挨打频率跟着胆量的这个次方涨，胆量翻六倍、挨打翻一倍
    BOLD = 0.4
    # 血再少也要打怪捡东西。血再多，普通波胆量也只到 3：离线模拟里快打完时再放大，金币只多捡 6%，挨打却多 17%；
    # 首领波的金币大半落在首领和弹幕边上，要更大胆才捡得到
    LEAST, MOST, BOSS_MOST = 0.15, 3.0, 8.0
    # 卡牌皇后的生命不回来，钱换不回命。真机 TA 的胆量在 0.4 上下，生命从 17 一路磨到 0；
    # 离线模拟里 0.4 降到 0.2，挨打少两到四成，金币只少一成，所以照平常算出来的再打这个折
    FRAIL = 0.5

    def __init__(self, rest: float | None = None) -> None:
        """rest 是后面几波还有多少秒，只有卡牌皇后要给：TA 每挨一下生命上限少 1，打完一波也不回来。"""
        self.rest = rest
        self.full = self.guess = 40.0
        self.sure = False
        self.recent = deque([1.0] * 3, 3)
        self.level, self.top = 1.0, 1.0
        self.hurts: list[float] = []
        # 最近挨了几下、看了多少秒（按胆量折算过），越早的越不算数
        self.hits = self.span = 0.0
        self.begin = self.now = None
        self.chosen = self.LEAST

    def read(self, full: int) -> None:
        """认出来的生命上限。斜杠有时会认成 1，连着两次一样才算数。"""
        if self.rest is not None and self.sure:
            # 卡牌皇后的血条一直是满的，只能从上限看出挨了几下。TA 的上限只减不增，连着挨打时每次读到的都不一样，
            # 下一次读到的不比它大就证实了它；认错一次的，下一次会读回更大的数
            if full <= self.guess <= self.full:
                self.hits += self.full - self.guess
                self.full = self.guess
        elif full == self.guess:
            self.full, self.sure = full, True
        self.guess = full

    def watch(self, life: float, now: float) -> None:
        """血条降下去就是挨了一下，记住掉了多少。飘字会挡住血条，取三帧的中间值。"""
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
        """再挨一下以后撑不到这一波结束的可能性。seconds 是剩下的时间，按胆量折算过。"""
        # 每下轻重不一，按偏重的算
        hurt = 1 / self.full if self.rest is not None else np.quantile(self.hurts, 0.8) if self.hurts else self.HURT / self.full
        shape, span = self.SHAPE + self.hits, self.SHAPE / self.RATE + self.span
        # 频率本身也拿不准，挨打次数按负二项分布算
        more = seconds / (span + seconds)
        doom, term = 1.0, (1 - more) ** shape
        for k in range(ceil(self.level / hurt) - 1):
            doom -= term
            term *= (shape + k) / (k + 1) * more
        return max(doom, 0.0)

    def greed(self, left: float, boss: bool) -> float:
        """愿意冒多大险去打怪和捡东西。left 是这一波还剩几秒，boss 是这一波有没有首领。"""
        most = self.BOSS_MOST if boss else self.MOST
        left += self.rest or 0
        # 胆量越大挨得越勤，越可能撑不到头，胆量就该越小；二分找两头对得上的那个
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
    """记住地上有什么。看不见的地方按上次看到的算；看得见却没了的，多半被怪或飘字挡住，先留一小会儿。"""

    KINDS = ("coins", "hearts", "eggs", "chests", "magnets", "candies")
    HEART, CHEST, MAGNET, CANDY = map(KINDS.index, ("hearts", "chests", "magnets", "candies"))
    # 每一样的好处，单位是一枚金币的多少倍；蛋按 strategy.EGG 算；开一个宝箱当场多 11 到 13 枚；首领倒下时留的糖果里那枚金币值一百多
    WORTH, BOUNTY = np.array([1.0, 2.4, 7.0, 11.0, 0.0, 2.0]), 100.0
    # 离首领最后露面的地方这么多像素以内的才是它留下的，别处的糖果是小怪掉的。真机看得清的 4 次都在 65 像素以内；
    # 首领倒下前要是正被怪挡着，还会再走出去百来像素
    SPILL = 200.0
    # 一枚金币在走位里算多少
    UNIT = 2.5
    # 首领倒下时离得近，大金币当场到手，不用走过去捡；血剩这么多就先靠过去
    ALMOST = 0.2
    # 最后这么多秒去捡磁铁：越晚捡，吸来的金币越多
    LATE = 12.0
    # 每格多大，一共多少格
    SIZE, SIDE = 48, 38
    LINGER = 0.5

    def __init__(self, grab: float, paying: bool, collector: bool, jackpot: float) -> None:
        """grab 是主角多近就能把东西吸过来，paying 是捡来的钱还有没有用，没用了就只捡心心；
        collector 是满血也要捡心心，老顽童每捡一颗永久多 2 点幸运；jackpot 是开一个宝箱在钱以外还抵几枚金币，见 Purse.jackpot。"""
        # 每一样走到多近算到手
        self.grab = np.where(np.arange(len(self.KINDS)) == self.CHEST, OPEN, grab)
        self.price = self.WORTH if paying else np.where(np.arange(len(self.KINDS)) == self.HEART, self.WORTH, 0)
        self.price = self.price + jackpot * (np.arange(len(self.KINDS)) == self.CHEST)
        self.bounty = self.BOUNTY if paying else 0.0
        # 2 点幸运按店里的价要两三枚金币
        self.keepsake = 2.5 if collector and paying else 0.0
        self.count = np.zeros((len(self.KINDS), self.SIDE, self.SIDE), np.float32)
        self.spots = np.zeros((*self.count.shape, 2), np.float32)
        self.seen = np.full(self.count.shape, -np.inf)
        # 最后一次看到首领的血条是什么时候、还剩多少血，首领身体在地图哪里（没看清过就是 None）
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
                # 血条又出现，刚才只是被挡住了
                self.fallen = False
                self.count[self.CANDY] = 0
            self.boss_at, self.boss_left = now, life
            if (spot := boss_spot(field)) is not None:
                self.boss_spot = spot + shift
        elif self.boss_at is not None and not self.fallen and now - self.boss_at > 0.4:
            self.fallen = True
            # 之前看到的糖果是小怪掉的；首领可能倒在屏幕外，先记在最后看到它的地方
            self.count[self.CANDY] = 0
            if self.boss_spot is not None:
                column, row = self._cell(self.boss_spot[None])
                self.count[self.CANDY, row, column] = 1
                self.spots[self.CANDY, row, column] = self.boss_spot
                self.seen[self.CANDY, row, column] = now

    def _cell(self, spots: np.ndarray) -> np.ndarray:
        return (spots // self.SIZE).astype(int).clip(0, self.SIDE - 1).T

    def update(self, scene: Scene, feet: np.ndarray, shift: np.ndarray, now: float) -> None:
        """shift 是画面坐标到地图坐标的平移。"""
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
        """每行是地图里的位置、捡到的好处和走到多近算到手。"""
        price = self.price * greed
        price[self.HEART] = self.WORTH[self.HEART] * (1 - life) + self.keepsake * greed
        value = self.count * price[:, None, None]
        if self.fallen:
            # 没看清过首领在哪，就说不准是哪一颗，都当成是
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
    """生命还剩 life（比例）、离这一波结束还有 left 秒时，算不算快倒下了。bleeds 是主角本来就一直在掉血，full 是生命上限，boss 是首领在场。"""
    floor, per_second, most = BLEEDING if bleeds else FLEE
    if not bleeds:
        most = min(most, (BOSS_SPARE if boss else SPARE) / full)
    return life <= min(most, floor + per_second * left)


def fight(g, r, *, speed: int, haste: float, body: float, reach: float, stance: Stance, rest: float | None, paying: bool, collector: bool, jackpot: float, bumps: bool, bleeds: bool, flee: bool) -> bool:
    """按主角的打法打完当前这一波。flee 表示快倒下时不硬撑，立刻返回 True，由外面退出重来；打完了返回 False。speed 是主角的速度属性，haste 是怪比平常快几倍，body 和 reach 是体型和吸取范围的倍数，
    rest 见 Nerve，paying、collector 和 jackpot 见 Loot。bumps 表示要一直去撞自己的旅伴，bleeds 见 doomed。"""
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
                # 上限不会是 0，读成 0 是数字被挡住了
                if full:
                    nerve.read(full)
            scene = scan(field, body, black=skin.black, cyan=skin.cyan, feet=compass.feet())
            last = compass.spot
            compass.advance(orders.walked(before, now) * pace)
            storm *= exp((before - now) / CALM)
            before = now
            # 主角头顶的三角会被左上角血条和右上角分数挡住，这时用推算的位置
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
                # 身边没有能撞的才去找。旅伴的位置按脚底算，和地上的东西一样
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

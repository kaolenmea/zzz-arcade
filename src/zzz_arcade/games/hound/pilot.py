"""实时抓帧、重新推演并操作狗往下挖。"""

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

# 要靠捡问号道具完成的成就
_ITEM_GOALS = frozenset({"牧羊犬", "勇者的传承", "咬合强化", "燃魂猛犬", "一往直前", "囤积专家", "收集大师"})

# 一颗石榴补多少能量，500 米往后每秒耗多少
_FEED, _DRAIN = 25, 4.3
# 横移每秒几格
_WALK = 4.8
# 从抓到画面到按键见效，狗又走了这么久（秒）
_LAG = 0.045
_TICK = 1 / 30
# 自由下落每秒几格
_FALL = 7.0
# 按下挖之后这么久才能走动、下落或再挖（隔 0.18 秒以内的第二刀，实测四次里有三次没反应）
_LOCK = 0.2
# 狗贴上刺面后约 0.88 秒长刺弹出，伸出约 1 秒再缩回；两头各留点余量
_PRICK, _THRUST = 24, 35
# 桂冠的无敌实测约 9.8 秒，从认出来算起留点余量
_CHARM = 9.0
# 激光照射多久（秒）
_BEAM = 0.58
# 失去支撑的方块最晚几拍开始掉，实测 29 到 32 拍
_LATE = 32
# 竖向、横向激光两波之间隔多久（秒）
_PERIOD, _SWEEP = 6.0, 5.0
# 横向激光从 900 米开始才有，之前整排同时消失的方块容易认错
_BARS_FROM = 880
_SOFT = RED, PURPLE, BLUE, WHITE
_OPEN = (EMPTY, POME, COIN)
_FACES = np.array((LEFT, RIGHT, UP, DOWN))
# 画面外的方块失去支撑这么多拍后还没出现，就当它在上面停住或消掉了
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
    """方向键按住，J 和 K 点按。点按在另一个线程里做，不耽误抓帧。"""

    def __init__(self, g: Game):
        self._driver = g.driver
        self._pool = ThreadPoolExecutor(max_workers=1)
        self.held: str | None = None

    def hold(self, key: str | None) -> bool:
        """改成只按住 key；返回这次有没有换键。"""
        if key == self.held:
            return False
        if self.held:
            self._driver.key_up(self.held)
        if key:
            self._driver.key_down(key)
        self.held = key
        return True

    def tap(self, key: str, seconds: float = 0.03, at: float = 0.0) -> None:
        """at 是最早什么时刻按下去。"""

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
    """一排激光（每列或每行一道）：红线先弱闪一下再正式亮起，然后照射。

    warn 是从认出红线到照射最短、最长隔多久。每 period 秒照一波，分秒不差，见过一波就能算准后面的；beat 是见过的某一波开始照射的时刻。"""

    def __init__(self, count: int, warn: tuple[float, float], period: float, beat: float = np.nan):
        self.warn, self.period, self.beat = warn, period, beat
        # 红线出现、最近一次看见、开始照射的时刻
        self.since, self.seen, self.fired = (np.full(count, np.nan) for _ in range(3))

    def shift(self, jump: int) -> None:
        self.since, self.seen, self.fired = (_shift(a, jump, np.nan) for a in (self.since, self.seen, self.fired))

    def update(self, lasers: np.ndarray, now: float) -> np.ndarray:
        """每道激光还有几拍照射、几拍熄灭；没有的是 0、0。"""
        on = lasers > 0
        self.seen[on] = now
        # 红线中间会断开一下，最长 0.28 秒
        gone = ~(now - self.seen < np.where(np.isnan(self.fired), 0.3, 0.1))
        for a in (self.since, self.seen, self.fired):
            a[gone] = np.nan
        self.since[on & np.isnan(self.since)] = now
        lit = (lasers == 2) & np.isnan(self.fired)
        # 没看到红线就已经在照的，不知道是从什么时候开始的
        if (lit & (now - self.since > 0.5)).any() and not (self.fired > now - 1).any():
            self.beat = now
        self.fired[lit] = now
        firing = ~np.isnan(self.fired)
        age = now - np.where(firing, self.fired, self.since)
        soon, late = self.warn[0] - age, self.warn[1] - age
        if not np.isnan(self.beat):
            # 离整拍不到 0.3 秒却还没照的，是正要照
            left = (self.beat - now) % self.period
            soon = late = np.full(age.shape, left if left < self.period - 0.3 else 0.0)
        start = np.where(firing, 0, np.maximum(0, soon / _TICK - 2))
        stop = np.maximum((np.where(firing, -age, late) + _BEAM) / _TICK + 2, start + 1)
        return np.where(gone[:, None], 0, np.stack([start, stop], axis=1)).astype(np.int16)


class Memory:
    """跨帧记住场地：每格失去支撑多久了、滚出画面上方的方块还在不在。画面跟着狗滚，要按滚过的行数对上。"""

    def __init__(self, before: Memory | None = None) -> None:
        """before 是换场前的记忆，只有激光的节拍还接着用。"""
        self.grid = Grid.blank()
        self._since = np.full(self.grid.kind.shape, np.nan)
        # 每格真正看到悬空的时刻；_since 会为了防早掉往前拨
        self._hung = np.full(self.grid.kind.shape, np.nan)
        # 每格最近一次看着没有支撑的时刻
        self._loose = np.full(self.grid.kind.shape, -1.0)
        # 每格最近一次有方块滑过的时刻
        self._moving = np.full(self.grid.kind.shape, -1.0)
        # 每格最近一次有东西的时刻
        self._filled = np.full(self.grid.kind.shape, -1.0)
        # 每格有色的方块原地变白的时刻
        self._blanched = np.full(self.grid.kind.shape, -1.0)
        # 每格硬块还要敲几下，不是硬块就是 0；最近一次看到它被敲得闪白的时刻
        self._left = np.zeros(self.grid.kind.shape, np.uint8)
        self._struck = np.full(self.grid.kind.shape, -1.0)
        # 刺块最近一次看清的时刻、被狗碰到的时刻
        self._spotted = np.full(self.grid.kind.shape, -1.0)
        self._touched = np.full(self.grid.kind.shape, np.nan)
        # 刺块哪几面有刺，还没看清是 0；每面（左右上下）和整块各看见过几帧
        self._sharp = np.zeros(self.grid.kind.shape, np.uint8)
        self._votes = np.zeros((*self.grid.kind.shape, 5), int)
        # 每列、每行的激光
        self._pillars = Beams(COLS, (1.05, 1.55), _PERIOD, before._pillars.beat if before else np.nan)
        self._bars = Beams(ROWS, (0.7, 1.1), _SWEEP, before._bars.beat if before else np.nan)
        self._scroll = 0.0

    def _count(self, shown: np.ndarray, now: float) -> None:
        """数硬块还要敲几下。一共 5 下，画面上依次是完好、裂一点、后三下都是裂得最厉害的那种，只能看它闪白几次来倒数。"""
        rows = slice(ABOVE, ABOVE + ROWS)
        left, struck, hits, fade = self._left[rows], self._struck[rows], self.grid.hits[rows], self.grid.fade[rows]
        flash = (left > 0) & (shown == WHITE)
        # 一下只闪 0.1 秒左右，中间可能断开
        fresh = flash & (now - struck > 0.2)
        left[fresh] -= 1
        struck[fresh] = now
        # 还没碎，闪完又是硬块
        held = flash & (left > 0)
        shown[held], fade[held] = HARD, 0
        hard = (shown == HARD) & ~held
        most = np.where(hits == 2, 3, hits)
        # 没看着它一下下裂开的，剩三下、两下、一下分不清，当两下
        left[hard] = np.where(left == 0, hits, np.minimum(left, most))[hard]
        left[shown != HARD] = 0
        hits[shown == HARD] = left[shown == HARD]

    def update(self, scene: Scene, x: float, now: float, faint: bool = False) -> Grid:
        """faint 是能量低，狗头上冒着气泡，会挡住旁边的方块。"""
        grid = self.grid
        # 滚过半格后行号跳一行：偏移从 +0.5 跳到 -0.5。推演时会漏掉几帧，可能整行整行地滚过去，再拿方块对一对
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
        # 激光照着的那几列、几行看不清，沿用照射前看到的
        hidden = np.zeros(grid.kind.shape, bool)
        hidden[ABOVE:ABOVE + ROWS] = ((scene.pillars == 2)[None, :] | (scene.bars == 2)[:, None]) & ~scene.sure[:ROWS]
        kept = {name: getattr(grid, name)[hidden] for name in ("kind", "hits")}
        grid.show(scene)
        for name, values in kept.items():
            getattr(grid, name)[hidden] = values
        grid.fade[hidden] = 0
        # 夹在刺中间、被狗挡住的石榴有时像裂开的硬块，之前看清过就按之前的
        shown = grid.kind[ABOVE:ABOVE + ROWS]
        eaten = ~scene.sure[:ROWS] & (shown == HARD) & np.isin(before, (POME, COIN))
        # 不可破坏块不会动也不会没，被激光的红线压着时会认错
        eaten |= ~scene.sure[:ROWS] & (before == SOLID)
        # 长刺弹出来盖住旁边的方块，会猜成裂开的硬块
        out = np.pad(scene.thorny[:ROWS] == 2, 1)
        pierced = ~scene.sure[:ROWS] & (shown == HARD) & (out[:-2, 1:-1] | out[2:, 1:-1] | out[1:-1, :-2] | out[1:-1, 2:])
        grid.hits[ABOVE:ABOVE + ROWS][pierced] = worn[pierced]
        eaten |= pierced
        shown[eaten] = before[eaten]
        grid.fade[ABOVE:ABOVE + ROWS][eaten] = 0
        if faint:
            # 气泡本身会被猜成裂开的硬块，猜出来的都不算
            covered = ~scene.sure[:ROWS]
            covered[:HOME - 1] = covered[HOME + 1:] = False
            covered[:, [c for c in range(COLS) if abs(c - x) > 1.6 or abs(c - x) < 0.6]] = False
            shown[covered] = before[covered]
            grid.hits[ABOVE:ABOVE + ROWS][covered] = worn[covered]
        self._count(shown, now)
        # 相连的同色方块一起闪白再消失，闪的时候和白方块一个样。实机：有色的原地变白，九成多 0.2 秒内就没了
        still = scene.sure[:ROWS] & (scene.slide[:ROWS] == 0) & (now - self._moving[ABOVE:ABOVE + ROWS] > 0.1)
        blanched = self._blanched[ABOVE:ABOVE + ROWS]
        blanched[still & (shown == WHITE) & np.isin(before, (RED, PURPLE, BLUE))] = now
        # 本来就是白的，闪光时亮一些、花纹淡一些
        blanched[(scene.fade[:ROWS] > 0) & (now - blanched > 0.35)] = now
        going = (shown == WHITE) & (now - blanched < 0.35)
        grid.fade[ABOVE:ABOVE + ROWS][going] = np.maximum(1, (0.2 - (now - blanched[going])) / _TICK)
        grid.pillars[:] = self._pillars.update(scene.pillars, now)
        rows = slice(ABOVE, ABOVE + ROWS)
        grid.bars[:] = 0
        grid.bars[rows] = self._bars.update(scene.bars, now)
        # 刺块不会动，看清过一次就记住；弹刺前整块闪白，那一阵不一定认得出来
        spotted = np.zeros(grid.kind.shape, bool)
        spotted[rows] = scene.thorny[:ROWS] > 0
        clear = np.zeros(grid.kind.shape, bool)
        clear[rows] = scene.thorny[:ROWS] == 1
        self._spotted[spotted] = now
        thorny = spotted | thorny & ((grid.kind == SOLID) | (now - self._spotted < 2.5))
        # 复活、无敌闪光时会看错一两帧，多看几帧才算数
        self._votes[~thorny] = 0
        self._votes[clear] += np.stack([*(grid.spikes[clear] & face > 0 for face in _FACES), np.ones(clear.sum(), bool)], axis=1)
        seen = (self._votes[..., :4] >= 3) & (self._votes[..., :4] * 4 >= self._votes[..., 4:])
        sharp = (seen * _FACES).sum(axis=2).astype(np.uint8)
        # 刺块总有一面有刺。贴着墙、别的面又都没有，刺就是朝着墙里的，画面上看不见
        inside = np.zeros(sharp.shape, bool)
        inside[ABOVE + 1:ABOVE + ROWS - 1] = True
        hidden = inside & (sharp == 0) & (self._votes[..., 4] >= 15)
        sharp[hidden[:, 0], 0] = LEFT
        sharp[hidden[:, -1], -1] = RIGHT
        # 没看清哪面有刺的时候碰到的不算数，那面可能根本没有刺
        self._touched[(self._sharp == 0) & (sharp > 0)] = np.nan
        self._sharp = sharp
        grid.kind[thorny] = SOLID
        grid.fade[thorny] = 0
        # 还没看清是哪面的，先当四面都有
        grid.spikes[:] = np.where(thorny, np.where(self._sharp > 0, self._sharp, LEFT | RIGHT | UP | DOWN), 0)
        self._touched[grid.spikes == 0] = np.nan
        for c in {int(np.floor(x + 0.4)), int(np.ceil(x - 0.4))}:
            for row, col, face in ((HOME, c - 1, RIGHT), (HOME, c + 1, LEFT), (HOME - 1, c, DOWN), (HOME + 1, c, UP)):
                if 0 <= col < COLS and grid.spikes[ABOVE + row, col] & face and np.isnan(self._touched[ABOVE + row, col]):
                    self._touched[ABOVE + row, col] = now
        left = _PRICK + _THRUST - (now - self._touched) / _TICK
        self._touched[left <= 0] = np.nan
        grid.armed[:] = np.maximum(0, np.nan_to_num(left))
        # 画面外的不知道消没消失、掉到哪了，只留还没开始掉的
        grid.fade[:ABOVE] = grid.slide[:ABOVE] = 0
        falling = grid.loose()
        # 飞散的碎片偶尔会被认成方块，看着又有支撑了；持续一阵才算数
        self._loose[falling] = now
        self._since[now - self._loose > 0.12] = np.nan
        self._hung[np.isnan(self._since)] = np.nan
        fresh = falling & np.isnan(self._since)
        self._since[fresh] = self._hung[fresh] = now
        # 刚掉过的方块再失去支撑，只晃 0.2 秒左右就继续掉
        self._since[fresh & (now - self._moving < 0.6)] = now - 0.77
        # 滑到正好对齐格子的那一瞬看着像停住了，其实还在掉
        self._since[fresh & (now - self._moving < 0.12)] = now - 1
        sliding = grid.slide > 0
        self._moving[sliding] = now
        self._moving[1:][sliding[:-1]] = now
        age = np.nan_to_num(now - self._since) / _TICK
        # 悬空这么久还不掉，底下其实有认不出来的东西托着。一摞里下面那块刚被挖掉的不算，上面的有时要再晃一阵才掉，从底下变空算起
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
    """画面往上滚了 jump 行的话，有几格方块和之前看到的一样。"""
    before = _shift(known, jump, EMPTY)[ABOVE:ABOVE + ROWS]
    return int(((before == shown) & (shown != EMPTY) & (shown != UNKNOWN)).sum())


def hide_dog(scene: Scene, x: float) -> None:
    """狗身上的颜色会被猜成方块，把它占的格子清空。"""
    for c in {int(np.floor(x + 0.15)), int(np.ceil(x - 0.15))}:
        # 往下掉的时候身子跨在两行上
        for row in {round(HOME + scene.scroll - 0.4), round(HOME + scene.scroll + 0.4)}:
            if not scene.sure[row, c]:
                scene.kind[row, c] = EMPTY
                scene.fade[row, c] = 0


def _shift(rows: np.ndarray, jump: int, fill: float) -> np.ndarray:
    """往上滚 jump 行，负数是往下。"""
    out = np.roll(rows, -jump, axis=0)
    if jump > 0:
        out[-jump:] = fill
    else:
        out[:-jump] = fill
    return out


def read_status(img, r: Reader, last: Status) -> Status:
    """右侧四个数字；数字闪光时会读不出来，那一项沿用上次的。"""
    def number(box: tuple[int, int, int, int], old: int) -> int:
        digits = re.sub(r"\D", "", r.line(img, box))
        return int(digits) if digits else old

    energy = number(ENERGY_BOX, last.energy)
    # 满格是 100，读出更大的数就是看错了
    return Status(energy if energy <= 100 else last.energy, number(LIVES_BOX, last.lives), number(DEPTH_BOX, last.depth), number(SCORE_BOX, last.score))


def tuning(stuck: float, energy: int = 100, immune: float = 0.0, wave: float = -1.0, goals: Collection[str] = (), sweep: float = -1.0) -> planner.Tuning:
    """stuck 是深度多久没变了。困住了就多想几步，再久就不等石榴和道具了。能量越少石榴越值钱。immune 是还有几秒无敌，趁机多往下冲。
    wave、sweep 是还有几秒来下一波竖向、横向激光，负数是不知道。goals 是还没完成的成就。"""
    horizon, width = (105, 80) if stuck < 3 else (160, 120)
    coin = 0 if stuck >= 6 else 16 if _ITEM_GOALS.intersection(goals) else 8
    # 快饿死时石榴就是一条命
    pome = 8 + max(0, 80 - energy) * 0.2 + max(0, 40 - energy) if stuck < 6 else 0
    # 出路要冒点险时，每次都会算出“再等一会更划算”，一直拖到饿死；困得越久，等着越不划算
    idle = min(10.0, max(0.0, stuck - 1) * 1.5)
    # 拖一秒就少这么多能量，和石榴按同一个价算：越饿越要赶路
    second = max(2.0 if stuck < 3 else 4.0, pome / _FEED * _DRAIN)
    rush = immune > 0 and "一往直前" in goals
    if rush:
        # 要在一次无敌里下潜 40 米，什么都不捡，笔直往下冲
        pome = coin = 0.0
    return planner.Tuning(shake=28, drop=6, fade=9, fall=5, prick=_PRICK, thrust=_THRUST, immune=round(immune / _TICK), wave=round(wave / _TICK), sweep=round(sweep / _TICK), pome=pome, coin=coin, dig=0 if stuck < 3 else 1.5, swat=4 if "闪电神经" in goals and energy > 60 else 0, second=8 if rush else max(5.0, second) if immune else second, risk=0.1, close=1, lean=1.5, middle=1, brink=0.5 if stuck < 3 else 0.1, idle=idle, scent=0.8 if stuck < 3 else 0, linger=0.2, horizon=horizon, width=width)


def _patch(kind: np.ndarray, row: int, col: int) -> np.ndarray:
    """和 (row, col) 同色连成一片的格子，挖一块就一起消失。"""
    patch, todo = np.zeros(kind.shape, bool), [(row, col)]
    while todo:
        r, c = todo.pop()
        if 0 <= r < kind.shape[0] and 0 <= c < kind.shape[1] and not patch[r, c] and kind[r, c] == kind[row, col]:
            patch[r, c] = True
            todo += (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)
    return patch


def _lit(grid: planner.Grid, col: int) -> list[int]:
    """左（-1）右（1）两列里哪几列正照着激光或半秒内就要照。"""
    return [s for s in (-1, 1) if 0 <= col + s < COLS and 0 < grid.pillars[col + s, 0] + 1 <= 16 and grid.pillars[col + s, 1]]


def _catch(grid: planner.Grid, x: float, scroll: float, knobs: planner.Tuning, col: int) -> float:
    """从现在的位置边掉边挪到 col 列，路上吃得到的石榴和道具值多少；挪不过去是很大的负数。"""
    kind = grid.kind[ABOVE:]
    side, value, eaten = x, 0.0, set()
    for step in range(1, 60):
        deep = HOME + scroll + step * _FALL / 60
        side = min(col, side + _WALK / 60) if col > side else max(col, side - _WALK / 60)
        c = round(side)
        # 身子上下各沾着一行，两行都得是空的
        for row in {int(deep + 0.1), int(deep + 0.9)}:
            if row >= ROWS:
                return value
            if kind[row, c] not in _OPEN:
                if row <= int(deep + 0.1):
                    return -1000.0   # 横着撞上了，过不去
                spiked = grid.spikes[ABOVE + row, c] & UP
                return value - (3 if spiked else 0) - (1000 if c != col else 0)
            if kind[row, c] in (POME, COIN) and (row, c) not in eaten:
                eaten.add((row, c))
                value += (knobs.pome if kind[row, c] == POME else knobs.coin) * (1 - 0.01 * step)
    return value


def _glide(grid: planner.Grid, x: float, scroll: float, knobs: planner.Tuning) -> int:
    """往下掉的时候往哪一列靠：600 米往后大片空旷，石榴只能边掉边左右挪着吃；没东西吃就回中间，两边都够得着。要照激光的列得先离开，也不从中穿过去。"""
    here = min(COLS - 1, max(0, round(x)))
    # 上面还有东西要掉下来的列不去
    falling = (grid.slide[:ABOVE + HOME] + grid.shake[:ABOVE + HOME]).any(axis=0)

    def beams(col: int) -> bool:
        """去这一列要不要进激光；留在原地就看脚下这一列。"""
        return grid.pillars[min(here + 1, col):max(here - 1, col) + 1, 1].any()

    return max(range(COLS), key=lambda c: _catch(grid, x, scroll, knobs, c) - 0.1 * abs(c - x) - 0.15 * abs(c - COLS // 2) - (20 if falling[c] and c != here else 0) - (50 if beams(c) else 0))


def _detour(grid: planner.Grid, x: float, scroll: float, knobs: planner.Tuning) -> bool:
    """往旁边挪着掉，能不能吃到直着掉吃不到的东西。"""
    here = min(COLS - 1, max(0, round(x)))
    return _catch(grid, x, scroll, knobs, _glide(grid, x, scroll, knobs)) > max(0.0, _catch(grid, x, scroll, knobs, here))


def _strike(turned: bool, dug: float = 0.0) -> float:
    """最早什么时刻按 J 或 K 才算数：换方向要先等它生效，两刀之间要隔开。推演花了些时间，得按现在的钟算。"""
    return max(perf_counter() + (0.035 if turned else 0.0), dug + _LOCK)


def _charged(grid: planner.Grid, col: int) -> bool:
    """站在这一列会不会碰到正伸着、或 0.3 秒内就要弹出来的刺。"""
    armed, spikes, row = grid.armed, grid.spikes, ABOVE + HOME
    sides = ((row, col - 1, RIGHT), (row, col + 1, LEFT), (row - 1, col, DOWN), (row + 1, col, UP))
    return any(0 <= c < COLS and 0 < armed[r, c] <= _THRUST + 9 and spikes[r, c] & face for r, c, face in sides)


def decide(grid: planner.Grid, start: float, knobs: planner.Tuning, lock: int = 0, going: int = 9) -> planner.Move:
    """平时按悬空的方块、刺和激光最早什么时候来算；这样算没有活路时，赌它们来得晚。"""
    move = planner.plan(grid, start, knobs, lock=lock, going=going)
    if not move.doomed:
        return move
    knobs.shake, knobs.prick = _LATE, _PRICK + 2
    armed = np.where(grid.armed > _THRUST, grid.armed + 2, grid.armed).astype(np.uint8)
    # 早该掉却还没掉的，赌它再挂一会；正照着的激光，照射时长已经填满，这样算出来还是 0
    shake = np.minimum(grid.shake, _LATE - 10)
    pillars, bars = (np.stack([np.maximum(a[:, 0], a[:, 1] - round(_BEAM / _TICK) - 3), a[:, 1]], axis=1) for a in (grid.pillars, grid.bars))
    late = planner.plan(replace(grid, armed=armed, shake=shake, pillars=pillars, bars=bars), start, knobs, lock=lock, going=going)
    return move if late.doomed else late


def play(g: Game, r: Reader, ended: Callable[[object], bool], goals: Collection[str], *, log: Callable[[str], None], watch: Callable | None = None) -> Outcome:
    """从点下开始玩到结算页出现。goals 是还没完成的成就。"""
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
    # 最近挖的那一片：(哪些格子, 什么时候挖的, 几秒后能进去)
    hole = None
    # 上一波竖向、横向激光的预告什么时候出来的；还没见过，当成早就过去了
    wave = sweep = began - _PERIOD
    # 最近一次看到金币的时刻、狗连续几帧闪着彩虹色、无敌到什么时候
    gilded, tint, immune = 0.0, 0, 0.0
    # 往旁边的空格走，从哪、从什么时候起没再挪动：(方向, 横坐标, 时刻)
    pushed = 0, 0.0, began
    # 上次深度变化：(深度, 时刻)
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
                    # 全场只剩一个闪光的刺块时，偶尔有一两帧认不出来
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
                # 过场时状态栏还没画好，会读错
                if pending is None and now - glance > 0.4:
                    glance = now
                    pending = eyes.submit(read_status, img, r, status)
                going = {"a": -1, "d": 1}.get(keys.held, 0)
                if going:
                    strode = now
                # 一直找不到说明推算的位置早就偏了，改成全场找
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
                    # 站着不动时身子会随动作左右晃
                    x += 0.2 * (spot - x)
                if spot is not None:
                    spotted = now
                x = min(COLS - 1.0, max(0.0, x))
                hide_dog(scene, x)
                kind = scene.kind
                # 侧着身子时头伸在前面，量出来会偏；两边是方块的话不可能站进去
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
                # 往后都看记忆修正过的格子，单看这一帧会把发白的刺块认错
                kind = grid.kind[ABOVE:]
                here = min(COLS - 1, max(0, round(x)))
                # 站在坑沿上：身子大半探出去了，但还没走到会掉下去的地方，算作还站在旁边那一列
                back = here - 1 if x < here else here + 1
                edge = abs(scene.scroll) <= 0.08 and kind[HOME + 1, here] in _OPEN and abs(x - here) > 0.25 and 0 <= back < COLS and kind[HOME + 1, back] not in _OPEN and kind[HOME, back] in _OPEN
                if edge:
                    x = here + (0.51 if back > here else -0.51)
                    here = back
                if abs(scene.scroll) > 0.08 or kind[HOME + 1, here] not in _OPEN:
                    moved = now
                elif now - moved > 0.3 and not edge:
                    # 停稳了还没往下掉，说明脚下有认不出来的东西，多半是裂开的硬块
                    kind[HOME + 1, here], grid.hits[ABOVE + HOME + 1, here] = HARD, 2
                landed = abs(scene.scroll) <= 0.08 and kind[HOME + 1, here] not in _OPEN
                ahead = here + going
                if not (landed and going and 0 <= ahead < COLS and kind[HOME, ahead] in _OPEN and pushed[0] == going and abs(x - pushed[1]) < 0.3):
                    pushed = going, x, now
                elif now - pushed[2] > 0.4:
                    # 推不动，说明那里有东西：硬块敲一下会闪白，正好被气泡挡住就一直以为它没了
                    kind[HOME, ahead], grid.hits[ABOVE + HOME, ahead] = HARD, 2
                if now < busy:
                    continue
                if not landed:
                    hole = None
                    bait = tuning(0.0, status.energy, max(0.0, immune - now), goals=goals)
                    # 这一列要照激光了，边掉边横着躲开，别等落地再说：落下去旁边可能是堵死的
                    goal = _glide(grid, x, scene.scroll, bait)
                    flee = grid.pillars[here, 1] > 0 and goal != here
                    # 空中：打算急坠就连着点挖。急坠起来直到落地都不能左右挪，脚下看不到底、旁边有够得着的石榴时先不急坠，挪着吃
                    if not flee and move is not None and move.kind in _PLUNGES and not np.isin(kind[HOME + 1:ROWS, here], _OPEN).all() and not _detour(grid, x, scene.scroll, bait):
                        keys.hold("s")
                        if now - dug > 0.09:
                            keys.tap("j")
                            dug = now
                    elif abs(scene.scroll) > 0.08 and now - leapt > 0.5:
                        # 跳上台阶要 0.47 秒，这期间得一直按住方向
                        # 光束差不多有一格宽，掉到隔壁列时正对着格子中间也会擦到：贴着远离激光的那一侧往下掉；两边都有就站正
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
                    # 前面挡着，走到格子中间就停了
                    ahead = max(x, min(ahead, here)) if going > 0 else min(x, max(ahead, here))
                if status.depth != sunk[0]:
                    sunk = status.depth, now
                if hole is not None:
                    patch, since, opens = hole
                    left, fade = patch & np.isin(kind, _SOFT), grid.fade[ABOVE:]
                    # 打中了 0.13 秒内就会闪，过了 0.16 秒还没动静就是没打中，要补一刀
                    if now - since > (0.28 if fade[patch].any() or (kind[patch] == EMPTY).any() else 0.16) or not left.any():
                        hole = None
                    else:
                        # 刚挖过的一片还闪着，马上就一起没了
                        fade[left] = max(1, round((since + opens - now) / _TICK))
                knobs = tuning(now - sunk[1], status.energy, max(0.0, immune - now), wave + _PERIOD - now, goals, sweep + _SWEEP - now)
                start, lock = min(COLS - 1.0, max(0.0, ahead)), max(0, round((dug + _LOCK - now) / _TICK))
                move = decide(grid, start, knobs, lock, {"a": -1, "d": 1, "s": 2}.get(keys.held, 9))
                col, side = move.col, _SIDE.get(move.kind, 0)
                if col != round(ahead):
                    keys.hold("d" if col > ahead else "a")
                    continue
                lean = ahead - col
                # 旁边一列快要照激光了，身子探过去一点也会被照到：往外挪一小步，每道激光挪一次
                lit = _lit(grid, col)
                if not lit:
                    braced = None
                elif len(lit) == 2:
                    # 两边都有就站到正中间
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
                # 站得太偏，上下挖都会挖到隔壁那一列；隔壁的刺快弹了，探过去一点也会被刺
                over = col + (1 if lean > 0 else -1)
                pricked = side != over - col and abs(lean) > 0.1 and 0 <= over < COLS and _charged(grid, over)
                if not edge and 0 <= over < COLS and kind[HOME, over] in _OPEN and (move.kind in _UPRIGHT and abs(lean) > 0.35 or pricked):
                    keys.hold("a" if lean > 0 else "d")
                    if not pricked and len(lit) == 1 and lean * lit[0] < 0:
                        # 另一侧照着激光，挪到挖得准就停，站正了会擦到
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
                    # 没贴到台阶就起跳容易跳空：实机差 0.35 格以上只有四成跳得上去，贴近了有九成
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
                        # 离得远了吸不到，先走近
                        continue
                    if pulls or beside not in _OPEN:
                        dug = _strike(turned, dug)
                        keys.tap("j", at=dug)
                        busy = dug + 0.19
                        hole = (_patch(kind, HOME, col + side), dug, 0.2) if beside not in _OPEN and beside != HARD else None
                    if move.kind not in _WALKS or beside == HARD and grid.shake[ABOVE + HOME, col + side]:
                        # 只挖、只吸，不跟着走过去；等 J 按下去了再松开方向。硬块自己快掉了也一样，它一掉就会走进空位，被上面跟着掉的砸到
                        sleep(max(0.0, dug - perf_counter()) + 0.03)
                        keys.hold(None)
                else:
                    keys.hold(None)
        finally:
            keys.close()

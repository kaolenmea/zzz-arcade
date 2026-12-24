"""战斗走位：先逐步推演哪些方向躲得开，再在里面按主角的打法权衡打怪和拾取。"""

from __future__ import annotations

import ctypes
from itertools import pairwise
from pathlib import Path
import sys

import cv2
import numpy as np

from .field import FEET, Scene
from .stances import Stance

KEYS = ("", "d", "ds", "s", "as", "a", "aw", "w", "dw")
_DIAGONAL = 0.7071
UNIT = np.array([
    (0, 0), (1, 0), (_DIAGONAL, _DIAGONAL), (0, 1), (-_DIAGONAL, _DIAGONAL),
    (-1, 0), (-_DIAGONAL, -_DIAGONAL), (0, -1), (_DIAGONAL, -_DIAGONAL),
], np.float32)

# 实测速度属性为 0 时每秒走的像素
BASE_SPEED = 305.0
# 主角和怪的速度属性都能减过 -100，真机主角到过 -78，没见过谁停下来，当作至少还剩两成
SLOWEST = -80
# 从抓到一帧到这一帧决定的按键在画面里生效，真机遥测量出约 42 毫秒
LAG = 0.042
# 普通怪物、青色独眼怪和首领那样的大块头平时朝主角走的速度
MONSTER_SPEED, SWIFT_SPEED, BOSS_SPEED = 135.0, 250.0, 200.0
# 躲的时候按小怪跑这么快推演，用走位模拟挑出来的
HUNT_SPEED = 158.0
# 主角身体中心在脚底上方多少
BODY = 45
# 身体中心与怪物采样点、子弹中心小于这个距离就会受伤
TOUCH, HIT = 52.0, 50.0
# 自己撞时小怪采样点在中心外十来像素，取 30 才能稳稳擦到又不钻深
RAM_GAP = 30.0
# 躲不掉的一下的坏处。远离首领、追怪、捡金币加起来能到一两百，必须压过它们，否则会为了这些去挨打
PERIL_COST = 1000.0
# 离危险还差这么多像素以内也算一部分伤害，越远的将来越说不准，每秒再放宽一些
SOFT, BLUR = 10.0, 20.0
# 都躲得开时挑离得远的方向：WIDE 像素以内按这个比例算一点伤害
WIDE, GRAZE = 60.0, 0.02
# 冲撞时钻得太深、泡在怪堆里的坏处
DEEP_COST, SOAK_COST = 30.0, 3.0
# 贴边的坏处，用离线模拟调出来的
EDGE_COST = 3.0
# 首领放整圈弹幕时画面里有这么多子弹。子弹少的时候不用躲大块头那么远，否则普通波会少捡一半金币
STORM = 15.0
# 没有怪也没有东西可捡时往地图中间走
HOME_COST = 3.0
# 怪挤在一起时，这么大一格只算一个点
SPARSE = 48
# 走起来以后不轻易换方向，别的方向坏处要小这么多才换。来回扭等于没走，会被怪围上；太大又会顶着子弹硬走
KEEP = 50.0
# 离地图边缘多近算贴边
EDGE = 400.0
# 没捡到时按离吸取范围还有多远给多少引力
PULL = 180.0
# 晚一秒捡到相当于东西远了多少像素，免得在原地拖着不去
DELAY = 60.0
# 走到这么近，金币、红心和糖果就会被吸过来。真机截图里分界在 275 像素上下，买了冰箱贴纸和邦堡堡的分界也按各自的倍数变；
# 位置会推算偏一点，按近一些的算
MAGNET = 240.0
# 宝箱不会吸过来，要走到跟前才打开。录像里离 120 像素还没开
OPEN = 100.0

# 镜头中心（主角脚底）在画面里的位置，以及镜头在地图里能移动的距离
CENTER = np.array([515.0, 447.0 + FEET], np.float32)
SCROLL = np.array([745.0, 747.0], np.float32)
# 看到的位置和主角实际位置最多差多少（横、竖）。真机三角横着几乎不动，竖着每半秒上下颠一回，站着也一样
SWAY = np.array([(3.0, 18.0), (-6.0, -18.0)], np.float32)
# 主角脚底在地图里能走到的范围
LOW, HIGH = np.array([109.0, 148.0], np.float32), np.array([1663.0, 1728.0], np.float32)

TIMES = np.array([0.1, 0.2, 0.3, 0.45, 0.65, 0.9, 1.2, 1.6, 2.0, 2.5], np.float32)
# 走法分三段，每段一个方向；后两段只在前一段的基础上直走或转弯
_BREAKS = (0.3, 0.9)


def _plans() -> list[tuple[int, int, int]]:
    def turns(way: int) -> list[int]:
        return [0, 1, 3, 5, 7] if way == 0 else [(way - 1 + turn) % 8 + 1 for turn in (-2, -1, 0, 1, 2)] + [0]

    return [(a, b, c) for a in range(9) for b in turns(a) for c in (turns(b)[:5:2] if b else [0])]


PLANS = _plans()
# 每种走法三段各朝哪边（走法 × 段 × 2）
_WAYS = UNIT[np.array(PLANS)]
_FIRST = np.array([a for a, _, _ in PLANS])
# 越远的将来越说不准；乘上时间间隔，让疏密不同的采样点权重一致
_FADE = (0.9 ** TIMES).astype(np.float32)
_WEIGHT = (_FADE * np.gradient(TIMES) * 10).astype(np.float32)
_CLOCK = np.concatenate([[0.0], TIMES]).astype(np.float32)
# 躲避按时间一步步推演，每步 STEP 秒、横竖各走 STRIDE 格，共 STEPS 步。
# 竖着的格子小一些，在格子上量出来的圆就是扁的，接近子弹真实的判定范围（半宽 50、半高 34）
STEP, STEPS = 0.08, 13
STRIDE = np.array([3, 4])
# 推演时按七折的速度走：换键有延迟、弹速有误差，算得太满会拖到最后一刻才躲
RESERVE = 0.7
_AHEAD = (STEP * np.arange(1, STEPS + 1)).astype(np.float32)
_REACH = STRIDE * STEPS + 1
_SPAN = 2 * _REACH + 1
# 一步能走到的格子，以及九个方向各走一步落在哪一格
_MOVES = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tuple(2 * STRIDE + 1))
_HOPS = np.rint(UNIT * STRIDE).astype(int) + _REACH
# 直冲约半秒
_RUSH = int(TIMES.searchsorted(0.5))

# 躲的时候往前推这么多段，每段走几小步、每小步几秒；每个第一步各留几条最好的往下推
LEG_STEPS = np.full(8, 3, np.int32)
LEG_TIMES = np.array([0.1, 0.1, 0.133, 0.133, 0.17, 0.2, 0.25, 0.3], np.float32)
BEAM_WIDTH = 5
# 最多算多少处怪、多少处东西，和 beam.cpp 里的一样
MOBS, GOODS = 96, 64
# 坏处都折成枚数，各项的意思见 beam.cpp 的 Weights。idle 是照单测里躲首领的场面定的，其余是用走位模拟逐轮淘汰挑出来的
WEIGHTS = dict(
    hit=55.0, keep=7.8, turn=4.7, idle=0.5, touch=67.0, sigma=12.6, blur=9.9, slow=0.25, nova=0.25, decay=0.384, fade=0.1, crowd=0.36, crowd_reach=280.0,
    wall=0.65, wall_reach=400.0, corner=1.9, pull=1.39, pull_reach=312.0, engage=3.0, engage_reach=230.0,
)
# 胆量每翻一倍，挨打的坏处变成 2 的负几次方倍；躲不掉一颗子弹的坏处
CARE, PERIL_KITE = 0.365, 120.0


class _Weights(ctypes.Structure):
    _fields_ = [(name, ctypes.c_float) for name in WEIGHTS]


_BEAM = ctypes.CDLL(str(Path(__file__).with_name("beam.dll" if sys.platform == "win32" else "beam.so")))
_FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C")
_BEAM.beam.restype = None
_BEAM.beam.argtypes = [
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, _FLOATS, ctypes.c_int, _FLOATS, ctypes.c_int, _FLOATS, ctypes.c_int,
    _FLOATS, ctypes.c_int, _FLOATS, ctypes.POINTER(_Weights), np.ctypeslib.ndpointer(np.int32, flags="C"), _FLOATS, ctypes.c_int, ctypes.c_int, _FLOATS,
]


class Compass:
    """推算主角在地图里的位置。镜头贴边时能直接看出来，镜头跟着走时按速度累加。"""

    def __init__(self) -> None:
        self.spot = CENTER + SCROLL / 2

    def feet(self) -> np.ndarray:
        """按推算的位置，主角脚底应该在画面里的哪里。"""
        return self.spot - np.clip(self.spot - CENTER, 0, SCROLL)

    def advance(self, walked: np.ndarray) -> None:
        self.spot = np.clip(self.spot + walked, LOW, HIGH)

    def correct(self, feet: np.ndarray) -> None:
        """按看到的三角修正。三角一直上下颠，只能说明主角在一个小范围里，推算的位置出了范围才拉回来。"""
        low, high = feet - CENTER - SWAY
        self.spot = np.clip(self.spot, CENTER + low + SCROLL * (low > 0), CENTER + high + SCROLL * (high >= 0))


def _walk(spot: np.ndarray, speed: float, times: np.ndarray) -> np.ndarray:
    """每种走法在各时刻走到地图的哪里（走法 × 时刻 × 2）。走到边上就停住，转向从停住的地方算起。"""
    path = np.empty((len(PLANS), len(times), 2), np.float32)
    here = np.broadcast_to(spot, (len(PLANS), 2))
    for leg, (begin, end) in enumerate(pairwise((0.0, *_BREAKS, float(times[-1])))):
        now = (times > begin) & (times <= end)
        stride = _WAYS[:, leg] * speed
        path[:, now] = (here[:, None] + stride[:, None] * (times[now] - begin)[:, None]).clip(LOW, HIGH)
        here = (here + stride * (end - begin)).clip(LOW, HIGH)
    return path


def _gaps(body: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """走法 × 时刻 × 目标 的距离。spots 是 时刻 × 目标 × 2 或 目标 × 2。"""
    return np.sqrt((body[:, :, None, 0] - spots[..., 0]) ** 2 + (body[:, :, None, 1] - spots[..., 1]) ** 2)


def _passing(body: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """走法 × 时段 × 目标，每段时间里最近时的距离。子弹太快，只看采样时刻会从中间漏过去。

    body 是 走法 × (1+时刻) × 2，spots 是 (1+时刻) × 目标 × 2，都从现在开始。
    """
    gap = body[:, :, None] - spots
    here, step = gap[:, :-1], np.diff(gap, axis=1)
    when = -(here * step).sum(axis=3) / np.maximum((step**2).sum(axis=3), 1e-6)
    return np.sqrt(((here + step * when.clip(0, 1)[..., None]) ** 2).sum(axis=3))


def _charges(body: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """大块头直冲期间，身体边缘离主角还有多远。"""
    centers = charges[:, :2] + charges[:, 2:4] * _CLOCK[:_RUSH + 1, None, None]
    return (_passing(body[:, :_RUSH + 1], centers) - charges[:, 4]).min(axis=2)


def _peril(me: np.ndarray, spot: np.ndarray, speed: float, bullets: np.ndarray) -> np.ndarray:
    """九个方向各走一步之后，再怎么走都躲不掉几颗子弹。

    把周围划成格子，从最后一步倒推：每格的伤害是那一刻离子弹有多近，加上下一步能走到的格子里最小的伤害，
    这样所有走走停停的走法都算到了。me 是身体中心在画面里的位置，spot 是脚底在地图里的位置。
    """
    cell = speed * RESERVE * STEP / STRIDE
    fly = lambda times: bullets[:, :2] + bullets[:, 2:] * times[:, None, None]
    # 子弹一步能飞三十多像素，半步时的位置也算上
    cells = np.rint((np.concatenate([fly(_AHEAD), fly(_AHEAD - STEP / 2)], axis=1) - me) / cell).astype(int) + _REACH
    # 外面多留一圈，圈外的子弹影响不到能走到的格子
    rim = int(np.ceil((HIT + SOFT + BLUR) / cell[0]))
    left, top = np.ceil((LOW - spot) / cell).clip(-_REACH, 0).astype(int) + _REACH
    right, bottom = np.floor((HIGH - spot) / cell).clip(0, _REACH).astype(int) + _REACH
    walls = np.full(_SPAN[::-1], STEPS, np.float32)
    walls[top:bottom + 1, left:right + 1] = 0
    across, down = STRIDE
    ahead = None
    for k in reversed(range(STEPS)):
        # 只算这一步走得到的格子
        far = STRIDE * (k + 1)
        (x0, y0), (x1, y1) = _REACH - far, _REACH + far + 1
        now = walls[y0:y1, x0:x1].copy()
        spots = cells[k] - _REACH + far + rim
        wide, high = 2 * (far + rim) + 1
        spots = spots[((spots >= 0) & (spots < (wide, high))).all(axis=1)]
        if len(spots):
            clear = np.ones((high, wide), np.uint8)
            clear[spots[:, 1], spots[:, 0]] = 0
            gap = cv2.distanceTransform(clear, cv2.DIST_L2, 3)[rim:-rim, rim:-rim] * cell[0] - HIT
            now += (1 - gap / (SOFT + BLUR * _AHEAD[k])).clip(0, 1) + GRAZE * (1 - gap / WIDE).clip(0, 1)
        if ahead is not None:
            now += cv2.erode(ahead, _MOVES)[down:-down, across:-across]
        ahead = now
    x, y = _HOPS.T
    return ahead[y.clip(top, bottom) - _REACH[1] + down, x.clip(left, right) - _REACH[0] + across]


def _hold(
    scene: Scene, bullets: np.ndarray, charges: np.ndarray | None, speed: float, spot: np.ndarray, shift: np.ndarray, haste: float,
) -> tuple[int, float]:
    """站桩只看眼前半秒。要挨打才挪，能原地躲过就立即松键。"""
    clock = _CLOCK[:_RUSH + 1]
    steps = UNIT[:, None] * speed * clock[:, None]
    body = (spot + steps).clip(LOW, HIGH) - shift - np.array([0, BODY], np.float32)
    nearest = 9999.0
    if len(scene.threats):
        nearest = float(np.linalg.norm(scene.threats - body[0, 0], axis=1).min())
    cost = np.zeros(len(UNIT))
    if len(bullets):
        d = _passing(body, bullets[:, :2] + bullets[:, 2:] * clock[:, None, None])
        cost += (d < HIT).any(axis=1).sum(axis=1)
    if scene.heavy.any():
        big = scene.threats[scene.heavy]
        away = body[0, 0] - big
        gap = np.linalg.norm(away, axis=1)
        moved = big + away * np.minimum(1, BOSS_SPEED * haste * clock[1:, None, None] / np.maximum(gap[:, None], 1))
        d = _gaps(body[:, 1:], moved).min(axis=2)
        cost += (d < TOUCH).sum(axis=1)
    if charges is not None:
        cost += (_charges(body, charges) < TOUCH).sum(axis=1)
    return int(cost.argmin()), nearest


def _ram(
    scene: Scene, bullets: np.ndarray, speed: float, last: int, spot: np.ndarray, shift: np.ndarray, loot: np.ndarray, greed: float, haste: float,
) -> tuple[int, float]:
    """贴上去撞怪，擦到边就好，别钻进怪堆。"""
    path = _walk(spot, speed, TIMES) - shift
    body = path - np.array([0, BODY], np.float32)
    me = spot - shift - np.array([0, BODY], np.float32)
    cost = np.zeros(len(PLANS), np.float32)
    nearest = 9999.0
    if len(scene.threats):
        away = me - scene.threats
        gap = np.linalg.norm(away, axis=1)
        nearest = float(gap.min())
        toward = away / np.maximum(gap, 1)[:, None]
        pace = np.where(scene.heavy, BOSS_SPEED, np.where(scene.swift, SWIFT_SPEED, MONSTER_SPEED)) * haste
        chase = (scene.threats + toward * np.minimum(pace * TIMES[:, None], gap)[..., None]).astype(np.float32)
        d = _gaps(body, chase[:, np.argsort(gap)[:110]])
        # 只算最近的身体边缘，避免大块头占几十个采样点、收益也放大几十倍。
        closest = d.min(axis=2)
        # 尽早够到一次就好，持续重叠只会多挨打。
        miss = ((closest - RAM_GAP).clip(0) + DELAY * TIMES).min(axis=1)
        cost -= 80 * TOUCH / (TOUCH + miss)
        cost += (closest[:, :_RUSH] - RAM_GAP).clip(0).mean(axis=1) / 60
        cost += ((closest < RAM_GAP - 10) * _FADE).max(axis=1) * DEEP_COST + (closest < TOUCH) @ _WEIGHT * SOAK_COST
        # 同样能碰到怪，优先往身体外侧绕，免得被四周的怪堵住退路。
        cost += ((TOUCH - d).clip(0) / TOUCH).sum(axis=2) @ _WEIGHT
    elif not len(loot):
        cost += np.linalg.norm(path + shift - (LOW + HIGH) / 2, axis=2) / 800 @ _WEIGHT * HOME_COST * greed
    if len(bullets):
        cost += _peril(me, spot, speed, bullets)[_FIRST] * PERIL_COST
    end = path[:, -1] + shift
    # 贴边容易被围住，角落两边都算
    cost += ((EDGE - np.minimum(end - LOW, HIGH - end)).clip(0) / EDGE).sum(axis=1) * EDGE_COST
    if len(loot):
        d = _gaps(path + shift - np.array([0, 25], np.float32), loot[:, :2])
        late = DELAY * TIMES[:, None]
        cost -= ((d.min(axis=1) < loot[:, 3]) + PULL / (((d - loot[:, 3]).clip(0) + late).min(axis=1) + 120)) @ loot[:, 2]
    if last:
        cost -= KEEP * (_FIRST == last)
    return int(_FIRST[cost.argmin()]), nearest


def _kite(
    scene: Scene, bullets: np.ndarray, charges: np.ndarray | None, speed: float, last: int, spot: np.ndarray, shift: np.ndarray,
    loot: np.ndarray, greed: float, storm: float, haste: float,
) -> tuple[int, float]:
    """躲着怪捡东西。推演四秒多，怪跟着推演中的主角跑，所以看得出往哪边绕能把它们甩在身后。"""
    me = spot - shift - np.array([0, BODY], np.float32)
    mobs = np.zeros((0, 5), np.float32)
    nearest = 9999.0
    if len(scene.threats):
        gap = np.linalg.norm(me - scene.threats, axis=1)
        nearest = float(gap.min())
        pace = np.where(scene.heavy, BOSS_SPEED, np.where(scene.swift, SWIFT_SPEED, HUNT_SPEED)) * haste
        order = np.argsort(gap)
        # 每格留离主角最近的那个点，先算近的
        _, keep, count = np.unique((scene.threats[order] // SPARSE).astype(int) @ (100, 1), return_index=True, return_counts=True)
        near = np.argsort(keep)[:MOBS]
        keep = order[keep[near]]
        mobs = np.column_stack([scene.threats[keep] + shift, count[near], pace[keep], scene.heavy[keep]]).astype(np.float32)
    shots = np.column_stack([bullets[:, :2] + shift, bullets[:, 2:]]).astype(np.float32)
    rushes = np.zeros((0, 5), np.float32)
    if charges is not None:
        rushes = np.array(charges, np.float32)
        rushes[:, :2] += shift + rushes[:, 2:4] * LAG
    if len(loot):
        # 先算值得去的。胆量已经乘在好处里，这里除掉，改成越胆大越不在乎挨打
        loot = loot[np.argsort(-loot[:, 2] / (np.linalg.norm(loot[:, :2] - spot, axis=1) + 300))[:GOODS]] / np.float32([1, 1, 2.5 * greed, 1])
    bold = greed**-CARE
    weights = _Weights(**WEIGHTS | {"hit": WEIGHTS["hit"] * bold, "nova": WEIGHTS["nova"] * min(1.0, storm / STORM)})
    cost = np.empty(9, np.float32)
    _BEAM.beam(
        *map(float, spot), speed, last, mobs, len(mobs), shots, len(shots), rushes, len(rushes), loot.astype(np.float32), len(loot),
        np.concatenate([LOW, HIGH]), weights, LEG_STEPS, LEG_TIMES, len(LEG_STEPS), BEAM_WIDTH, cost,
    )
    if len(bullets):
        # 一段有 0.3 秒，太粗，钻不过弹缝，眼前一秒的子弹再细算一遍
        cost += _peril(me, spot, speed, bullets) * PERIL_KITE * bold
    return int(cost.argmin()), nearest


def choose(
    scene: Scene, bullets: np.ndarray, speed: float, last: int, feet: np.ndarray, spot: np.ndarray, *, loot: np.ndarray,
    greed: float, stance: Stance, charges: np.ndarray | None, drift: np.ndarray, storm: float, haste: float,
) -> tuple[int, float]:
    """返回 (方向序号, 最近怪物的距离)。

    bullets 是 N×4 的位置和速度（像素/秒），feet 和 spot 是主角脚底在画面和地图里的位置，
    loot 每行是一处掉落物在地图里的位置、捡到的好处和走到多近算到手，greed 是愿意为打怪冒多大险，stance 是按血量调整后的打法，charges 是直冲的大块头，
    drift 是新按键生效之前主角还会走的位移，storm 是最近几秒画面里最多有几颗子弹，haste 是怪比平常快几倍。
    """
    # 画面坐标加上 shift 就是地图坐标
    shift = spot - feet
    # 从新按键生效的时刻推演
    spot = (spot + drift).clip(LOW, HIGH)
    bullets = bullets + np.pad(bullets[:, 2:] * LAG, ((0, 0), (0, 2)))
    if stance is Stance.HOLD:
        return _hold(scene, bullets, charges, speed, spot, shift, haste)
    me = spot - shift - np.array([0, BODY], np.float32)
    # 首领直冲或放出一圈弹幕时先撤，留出避让与穿过弹缝的空间
    ring = scene.heavy.any() and np.count_nonzero(np.linalg.norm(bullets[:, :2] - me, axis=1) < 300) >= 3
    if stance is Stance.KITE or charges is not None or ring:
        return _kite(scene, bullets, charges, speed, last, spot, shift, loot, greed, storm, haste)
    return _ram(scene, bullets, speed, last, spot, shift, loot, greed, haste)

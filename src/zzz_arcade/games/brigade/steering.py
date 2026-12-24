"""战斗走位：先逐步推演哪些方向躲得开，再在里面按主角的打法权衡打怪和拾取。"""

from __future__ import annotations

from itertools import pairwise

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
# 怪长时间追主角的平均速度，会被子弹打退，比短时间的慢
HUNT_SPEED = 150.0
# 主角身体中心在脚底上方多少
BODY = 45
# 身体中心与怪物采样点、子弹中心小于这个距离就会受伤
TOUCH, HIT = 52.0, 50.0
# 自己撞时小怪采样点在中心外十来像素，取 30 才能稳稳擦到又不钻深
RAM_GAP = 30.0
# 首领放整圈弹幕时离它越近弹缝越窄，真机上中心距离不到 350 像素时九成会挨打；离身体边缘这么远以后再远也没好处
BOSS_REACH = 400.0
# 躲不掉的一下的坏处。远离首领、追怪、捡金币加起来能到一两百，必须压过它们，否则会为了这些去挨打
PERIL_COST = 1000.0
# 离危险还差这么多像素以内也算一部分伤害，越远的将来越说不准，每秒再放宽一些
SOFT, BLUR = 10.0, 20.0
# 都躲得开时挑离得远的方向：WIDE 像素以内按这个比例算一点伤害
WIDE, GRAZE = 60.0, 0.02
# 冲撞时钻得太深、泡在怪堆里的坏处
DEEP_COST, SOAK_COST = 30.0, 3.0
# 其余坏处的权重，用离线模拟调出来的：贴近怪、靠近首领、贴边
NEAR_COST, BOSS_COST, EDGE_COST = 0.15, 1.5, 3.0
# 小怪多、打不过来的时候会越围越紧，要提前往空处走。几秒后身边 HERD_REACH 像素内有多少怪，坏处按平方涨，零星几只不用躲
HERD_REACH, HERD_COST = 300.0, 0.03
# 贴近怪的坏处随距离衰减的快慢
NEAR_FADE = 90.0
# 首领放整圈弹幕时画面里有这么多子弹。子弹少的时候不用躲大块头那么远，否则普通波会少捡一半金币
STORM = 15.0
# 离最近的怪超过 ENGAGE 像素就打不着，没有金币可捡；看不见怪时往地图中间走
ENGAGE, ENGAGE_COST = 230.0, 3.0
# 怪和金币挤在一起时，这么大一格只算一个点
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
# 推演怪追着跑用的时刻
FAR = np.array([0.3, 0.9, 1.6, 2.5, 3.6, 4.8, 6.0], np.float32)
_FAR_WEIGHT = (0.9 ** FAR * np.gradient(FAR) * 10).astype(np.float32)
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


def _hunt(spot: np.ndarray, speed: float, spots: np.ndarray, count: np.ndarray, reach: float) -> np.ndarray:
    """怪一路跟着主角追，每种走法在 FAR 各时刻离它们有多近（走法 × 时刻），全部加在一起，离 reach 以外的不算。

    从场地中间退到墙边再被逼进角落要五六秒，不看这么远就会一直往角落里退。只看最近的那只，躲它时会撞进别的怀里。
    spots 是地图里的位置，count 是每个点代表几个采样点。
    怪跑得更快时这里仍按平常的速度算：六秒里谁都围得上来，算进去只会一直贴着墙躲，模拟里挨打更多、捡得更少。
    """
    path = _walk(spot, speed, FAR) - np.array([0, BODY], np.float32)
    x, y = np.repeat(spots.T[:, :, None], len(path), axis=2)
    close = np.empty(path.shape[:2], np.float32)
    for k, wait in enumerate(np.diff(FAR, prepend=0)):
        dx, dy = path[:, k, 0] - x, path[:, k, 1] - y
        gap = np.sqrt(dx * dx + dy * dy)
        near = (gap - HUNT_SPEED * wait).clip(0)
        rest = near / (gap + 1e-3)
        x, y = path[:, k, 0] - dx * rest, path[:, k, 1] - dy * rest
        close[:, k] = count @ (1 - near / reach).clip(0) ** 2
    return close


def _charges(body: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """大块头直冲期间，身体边缘离主角还有多远。"""
    centers = charges[:, :2] + charges[:, 2:4] * _CLOCK[:_RUSH + 1, None, None]
    return (_passing(body[:, :_RUSH + 1], centers) - charges[:, 4]).min(axis=2)


def _thin(spots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每格只留一个点，返回留下哪些、各代表几个。"""
    _, keep, count = np.unique((spots // SPARSE).astype(int) @ (100, 1), return_index=True, return_counts=True)
    return keep, count.astype(np.float32)


def _peril(me: np.ndarray, spot: np.ndarray, speed: float, dangers: list[tuple[np.ndarray, float, float]]) -> np.ndarray:
    """九个方向各走一步之后，再怎么走都躲不掉几下。

    把周围划成格子，从最后一步倒推：每格的伤害是那一刻离危险有多近，加上下一步能走到的格子里最小的伤害，
    这样所有走走停停的走法都算到了。me 是身体中心在画面里的位置，spot 是脚底在地图里的位置。
    dangers 每项是 时刻 × 目标 × 2 的位置、受伤的距离，以及每秒放宽多少。
    """
    cell = speed * RESERVE * STEP / STRIDE
    # 外面多留一圈，圈外的危险影响不到能走到的格子
    grid = [
        (np.rint((spots - me) / cell).astype(int) + _REACH, radius, blur, int(np.ceil((radius + SOFT + blur) / cell[0])))
        for spots, radius, blur in dangers
    ]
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
        for cells, radius, blur, rim in grid:
            spots = cells[k] - _REACH + far + rim
            wide, high = 2 * (far + rim) + 1
            spots = spots[((spots >= 0) & (spots < (wide, high))).all(axis=1)]
            if len(spots):
                clear = np.ones((high, wide), np.uint8)
                clear[spots[:, 1], spots[:, 0]] = 0
                gap = cv2.distanceTransform(clear, cv2.DIST_L2, 3)[rim:-rim, rim:-rim] * cell[0] - radius
                now += (1 - gap / (SOFT + blur * _AHEAD[k])).clip(0, 1) + GRAZE * (1 - gap / WIDE).clip(0, 1)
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


def choose(
    scene: Scene, bullets: np.ndarray, speed: float, last: int, feet: np.ndarray, spot: np.ndarray, *, loot: np.ndarray,
    greed: float, stance: Stance, charges: np.ndarray | None, drift: np.ndarray, storm: float, boss: bool,
    haste: float,
) -> tuple[int, float]:
    """返回 (方向序号, 最近怪物的距离)。

    bullets 是 N×4 的位置和速度（像素/秒），feet 和 spot 是主角脚底在画面和地图里的位置，
    loot 每行是一处掉落物在地图里的位置、捡到的好处和走到多近算到手，greed 是愿意为打怪冒多大险，stance 是按血量调整后的打法，charges 是直冲的大块头，
    drift 是新按键生效之前主角还会走的位移，storm 是最近几秒画面里最多有几颗子弹，boss 是首领是不是还活着，
    haste 是怪比平常快几倍，只用来推演眼前两秒。
    """
    # 画面坐标加上 shift 就是地图坐标
    shift = spot - feet
    # 从新按键生效的时刻推演
    spot = (spot + drift).clip(LOW, HIGH)
    feet = spot - shift
    bullets = bullets + np.pad(bullets[:, 2:] * LAG, ((0, 0), (0, 2)))
    if stance is Stance.HOLD:
        return _hold(scene, bullets, charges, speed, spot, shift, haste)
    path = _walk(spot, speed, TIMES) - shift
    body = np.concatenate([np.broadcast_to(feet, (len(PLANS), 1, 2)), path], axis=1).astype(np.float32) - np.array([0, BODY], np.float32)
    me = body[0, 0]
    cost = np.zeros(len(PLANS), np.float32)
    dangers = []
    nearest = 9999.0
    if len(scene.threats):
        threats, heavy = scene.threats, scene.heavy
        away = me - threats
        gap = np.linalg.norm(away, axis=1)
        nearest = float(gap.min())
        toward = away / np.maximum(gap, 1)[:, None]
        pace = np.where(heavy, BOSS_SPEED, np.where(scene.swift, SWIFT_SPEED, MONSTER_SPEED)) * haste
        chase = lambda times: (threats + toward * np.minimum(pace * times[:, None], gap)[..., None]).astype(np.float32)
        # 首领直冲或放出一圈弹幕时先撤，留出避让与穿过弹缝的空间。
        if stance is not Stance.KITE and (
            charges is not None
            or (heavy.any() and len(bullets) >= 3 and np.count_nonzero(np.linalg.norm(bullets[:, :2] - me, axis=1) < 300) >= 3)
        ):
            stance = Stance.KITE
        if stance is Stance.KITE:
            # 碰到怪的距离比子弹大一点，把怪往主角推近这一点，就能和子弹放在一起推演
            dangers.append((chase(_AHEAD + (TOUCH - HIT) / BOSS_SPEED), HIT, BLUR))
            keep, count = _thin(threats)
            d = _gaps(body[:, 1:], chase(TIMES)[:, keep])
            cost += np.exp((TOUCH - d).clip(max=0) / NEAR_FADE) @ count @ _WEIGHT * NEAR_COST
            big = heavy[keep]
            if not big.all():
                prey = d[:, :, ~big].min(axis=2)
                cost += ((prey - ENGAGE).clip(0, 300) / 300) @ _WEIGHT * ENGAGE_COST * greed
                # 首领活着时不算，不然会为了绕开小怪钻进它的弹幕里
                if not boss:
                    herd = _hunt(spot, speed, threats[keep[~big]] + shift, count[~big], HERD_REACH)
                    cost += herd**2 @ _FAR_WEIGHT * HERD_COST
            if big.any():
                chased = _hunt(spot, speed, threats[keep[big]] + shift, count[big], BOSS_REACH) @ _FAR_WEIGHT
                cost += chased * BOSS_COST * min(1.0, storm / STORM) ** 2
        else:
            near = np.argsort(gap)[:110]
            d = _gaps(body[:, 1:], chase(TIMES)[:, near])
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
        cost += np.linalg.norm(path + shift - (LOW + HIGH) / 2, axis=2) / 800 @ _WEIGHT * ENGAGE_COST * greed
    if len(bullets):
        fly = lambda times: bullets[:, :2] + bullets[:, 2:] * times[:, None, None]
        # 子弹一步能飞三十多像素，半步时的位置也算上
        shots = np.concatenate([fly(_AHEAD), fly(_AHEAD - STEP / 2)], axis=1)
        if dangers:
            shots = np.concatenate([shots, dangers.pop()[0]], axis=1)
        dangers.append((shots, HIT, BLUR))
    if charges is not None:
        for x, y, vx, vy, radius in charges:
            rush = np.array([x, y]) + np.array([vx, vy]) * np.minimum(_AHEAD + LAG, 0.5)[:, None]
            dangers.append((rush[:, None], radius + TOUCH, BLUR))
    if dangers:
        cost += _peril(me, spot, speed, dangers)[_FIRST] * PERIL_COST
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

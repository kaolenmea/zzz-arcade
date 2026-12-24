"""怪奇旅伴对局画面识别：主角、商店布局与按键状态。坐标均为 1920×1080 参考坐标。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# 对局画面的活动区域（左、上、右、下）
FIELD = (446, 24, 1476, 1052)
# 平常体型的主角，头顶青色三角到脚底的平均距离
FEET = 118
# 商店各处相对地毯右下角的位置，均为主角脚底该站的点
STANDS = ((-640, -150), (-423, -88), (-180, -150))
REFRESH = (-506, -296)
GATE = (-426, 120)


@dataclass(frozen=True)
class Point:
    x: float
    y: float


def field_of(img: np.ndarray) -> np.ndarray:
    """从整屏画面里截出活动区域。"""
    left, top, right, bottom = FIELD
    return img[top:bottom, left:right]


def player(field: np.ndarray, body: float) -> Point | None:
    """按头顶的青色三角定位主角脚底。body 是体型的倍数，三角跟着体型一起缩放。"""
    return _under_triangle(cv2.cvtColor(field, cv2.COLOR_BGR2HSV), body)


def _under_triangle(hsv: np.ndarray, body: float) -> Point | None:
    mask = cv2.inRange(hsv, (86, 150, 200), (94, 255, 255))
    # 画面里没多少青色，只在有颜色的那一块里找，快得多
    left, top, width, height = cv2.boundingRect(mask)
    if not width:
        return None
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask[top : top + height, left : left + width])
    value = hsv[top : top + height, left : left + width, 2]
    best = None
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        # 法杖上的青色圆球填得比三角满
        shaped = 0.45 * w * h < area < 0.74 * w * h
        if shaped and 18 <= w / body <= 34 and 12 <= h / body <= 28 and (best is None or area > stats[best][4]):
            # 三角的亮度都在 250 以上。清泉水瓶里的液体、胶囊这些形状碰巧也像，但亮度只有两百出头
            spot = np.s_[y : y + h, x : x + w]
            if np.median(value[spot][labels[spot] == i]) > 240:
                best = i
    if best is None:
        return None
    # 身体一直在一压一弹，三角跟着变扁变高，离脚底也变近变远。平常体型只差十来像素，三角被飘字挡掉一截时
    # 按宽高算反而更偏；体型大了能差出五六十像素，就得按宽高算
    width, height = stats[best][2:4]
    feet = FEET * body if body < 2 else 2.0 * width + 3.3 * height
    return Point(FIELD[0] + left + centers[best][0], FIELD[1] + top + centers[best][1] + feet)


def rug_corner(field: np.ndarray) -> Point | None:
    """商店地毯的右下角，商店里所有东西都按它定位。"""
    mask = cv2.inRange(field, (124, 101, 68), (138, 115, 82))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    big = [i for i in range(1, count) if stats[i][4] > 15000]
    if not big:
        return None
    right = max(stats[i][0] + stats[i][2] for i in big)
    bottom = max(stats[i][1] + stats[i][3] for i in big)
    return Point(FIELD[0] + right, FIELD[1] + bottom)


# 左上角血条、金币/蛋图标和右上角分数会盖住画面，这些地方不找子弹、金币和掉落物
HUD = ((40, 30, 310, 120), (40, 120, 120, 245), (800, 40, 985, 115))
# 首领的名字，和名字下面的血条连边框
BOSS_HUD = ((100, 930, 225, 965), (100, 966, 930, 990))
# 分数框中段的左右范围，上下两条边框，以及数字上方和下方的底色；只有战斗中才有这个框
_SCORE_SPAN = (840, 945)
_SCORE_EDGES = ((49, 53), (106, 110))
_SCORE_INNER = ((58, 66), (94, 102))


def card_open(field: np.ndarray) -> bool:
    """底部弹出信息卡时，画面下方正中是一条紫色下边框。"""
    b, g, r = (int(v) for v in field[979, 514])
    return b > 150 and 70 < r < 160 and g < 90


@dataclass(frozen=True)
class Scene:
    """一帧战斗画面。坐标是相对 FIELD 左上角的像素。"""

    # 主角脚底
    me: np.ndarray | None
    # 怪物身体占据的采样点（N×2），合并成片的怪群和大型首领都按面积铺满
    threats: np.ndarray
    # 每个采样点是否属于首领那样的大块头，它们会突然直冲过来
    heavy: np.ndarray
    # 敌方子弹中心
    bullets: np.ndarray
    coins: np.ndarray
    hearts: np.ndarray
    eggs: np.ndarray
    chests: np.ndarray
    # 磁铁：捡到以后全图的金币和掉落物都吸过来
    magnets: np.ndarray
    # 糖果。首领倒下的地方会留一颗，里面那枚金币值一百多
    candies: np.ndarray
    # 每个采样点是否属于青色独眼怪，它们跑得几乎和主角一样快
    swift: np.ndarray


def _blobs(mask: np.ndarray, low: int, high: int) -> list[tuple[int, int, int, int, int, float, float]]:
    if cv2.countNonZero(mask) < low:
        return []
    # 只算有颜色的那一块；隔点取的小图上，编号用 16 位的比默认快
    left, top, width, height = cv2.boundingRect(mask)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask[top : top + height, left : left + width], ltype=cv2.CV_16U)
    stats[:, :2] += left, top
    return [
        (*map(int, stats[i]), left + float(centers[i][0]), top + float(centers[i][1]))
        for i in range(1, count)
        if low <= stats[i][4] <= high
    ]


def _seek(image: np.ndarray, half: np.ndarray, low: tuple, high: tuple, least: int) -> np.ndarray:
    """颜色在范围里的像素。half 是隔点取的小图，上面就凑不出 least 个像素的，不用再看原图。"""
    if 4 * cv2.countNonZero(cv2.inRange(half, low, high)) < 0.6 * least:
        return np.zeros(image.shape[:2], np.uint8)
    return cv2.inRange(image, low, high)


def _glow(hsv: np.ndarray) -> np.ndarray:
    """敌方光球的颜色：随脉动在正红和玫红之间变，色相会绕过 0。"""
    return cv2.inRange(hsv, (170, 110, 205), (180, 255, 255)) | cv2.inRange(hsv, (0, 110, 205), (4, 255, 255))


def _in_hud(x: float, y: float) -> bool:
    return any(left <= x <= right and top <= y <= bottom for left, top, right, bottom in HUD)


def _points(items: list[tuple[float, float]]) -> np.ndarray:
    return np.array(items, np.float32).reshape(-1, 2)


CELL = 12
# 怪物身体的绿色分量最多是蓝色的这么多
_MONSTER_GREEN = np.array([0.62 * blue + 1 for blue in range(256)], np.uint8)
# 中毒的怪，绿色分量最多、红色分量最少各是蓝色的几成
_VENOM_GREEN, _VENOM_RED = (np.array([share * blue for blue in range(256)], np.uint8) for share in (0.42, 0.55))
# 实心部分有这么多格见方的才算大块头
_HEAVY_CORE = np.ones((5, 5), np.uint8)


def _cells(mask: np.ndarray) -> np.ndarray:
    """压成 12 像素一格，近半格以上命中才算，零星的描边和碎屑就滤掉了。"""
    rows, columns = mask.shape[0] // CELL, mask.shape[1] // CELL
    # 裁成整格再压，快得多，格子也不会越往右下越歪
    whole = mask[: rows * CELL, : columns * CELL]
    return (cv2.resize(whole, (columns, rows), interpolation=cv2.INTER_AREA) > 110).astype(np.uint8)


def _lumps(cells: np.ndarray) -> np.ndarray:
    """只留下大块头占的格子。"""
    _, labels = cv2.connectedComponents(cells)
    return np.isin(labels, np.unique(labels[cv2.erode(cells, _HEAVY_CORE, borderValue=0) > 0])).astype(np.uint8)


def _chunks(cells: np.ndarray) -> np.ndarray:
    """只留下够一只小怪那么大的整块，细条和零星的格子去掉。"""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(cells, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)))
    big = stats[:, cv2.CC_STAT_AREA] >= 6
    big[0] = False
    return big[labels].astype(np.uint8)


def _tailless(cells: np.ndarray, center: np.ndarray, reach: float) -> np.ndarray:
    """去掉黑身主角甩到身子外面的尾巴：离身体中心 reach 以内、比小怪小的零碎。"""
    _, labels, stats, centers = cv2.connectedComponentsWithStats(cells)
    tail = (stats[:, cv2.CC_STAT_AREA] <= 10) & (np.linalg.norm((centers + 0.5) * CELL - center, axis=1) < reach)
    return cells * ~tail[labels]


def companions(field: np.ndarray) -> np.ndarray:
    """盒壳要去撞的几名旅伴在哪（N×2，身体中心）：赌徒和二级电视头是暗红的，电视头是橙的，运动员认头带。"""
    half = cv2.cvtColor(field[::2, ::2], cv2.COLOR_BGR2HSV)
    red = cv2.inRange(half, (0, 120, 125), (3, 205, 200)) | cv2.inRange(half, (174, 120, 125), (180, 205, 200))
    # 暴击的黄字连成一片时也是这个颜色，但比电视头小；赌徒脸上的亮处和头带一个颜色，圈到的还是 TA
    orange, band = cv2.inRange(half, (14, 160, 150), (21, 215, 250)), cv2.inRange(half, (2, 135, 205), (8, 195, 245))
    # 首领的血条也是橙红的
    for left, top, right, bottom in BOSS_HUD:
        for mask in (red, orange, band):
            mask[top // 2 : bottom // 2 + 1, left // 2 : right // 2 + 1] = 0
    found = []
    for mask, low, high in ((red, 350, 1500), (orange, 600, 1500), (band, 75, 500)):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        found += [(2 * cx, 2 * cy) for *_, cx, cy in _blobs(closed, low, high) if not _in_hud(2 * cx, 2 * cy)]
    return _points(found)


def scan(field: np.ndarray, body: float, *, black: bool = False, cyan: bool = False, feet: np.ndarray | None = None) -> Scene:
    """识别一帧战斗画面里的主角、怪物、子弹和掉落物。

    body 是主角体型的倍数，black、cyan 是主角自己黑不黑、青不青，feet 是推算的主角脚底，三角被挡住时用它。
    """
    hsv = cv2.cvtColor(field, cv2.COLOR_BGR2HSV)
    marked = _under_triangle(hsv, body)
    me = None if marked is None else np.array([marked.x - FIELD[0], marked.y - FIELD[1]], np.float32)
    # 小怪是 (32, 16, 17)，旁边有爆炸时映得发红，首领是纯黑；残血时画面四周变暗，暗背景的绿色分量比怪物高，也明显高过红色
    blue, green, red = cv2.split(field)
    mob = cv2.compare(green, cv2.LUT(blue, _MONSTER_GREEN), cv2.CMP_LE) | cv2.compare(green, cv2.add(red, 2), cv2.CMP_LE)
    dark = _cells(cv2.inRange(field, (0, 0, 0), (40, 24, 44)) & mob)
    # 怪挨打时整个闪白，停在浅灰（187 左右）再慢慢变回黑色，首领一路都是灰的。白色旅伴偏暖，红比蓝多；
    # 宝箱的银边、伤害数字、我方的光点也是灰白的，但都细小，凑不成一只怪
    pale = cv2.inRange(hsv, (0, 0, 0), (180, 26, 255)) & cv2.compare(cv2.add(blue, 3), red, cv2.CMP_GE)
    # 快变回黑色时是 (56, 46, 44) 到 (34, 18, 21)，背景和墙的红绿或蓝绿都差得更多
    fading = cv2.inRange(cv2.subtract(blue, green), 3, 18) & cv2.inRange(cv2.absdiff(green, red), 0, 7)
    pale = _cells(pale | fading & cv2.inRange(blue, 34, 140))
    # 首领的名字是白的，血条的底是灰的
    for left, top, right, bottom in BOSS_HUD:
        pale[top // CELL : bottom // CELL + 1, left // CELL : right // CELL + 1] = 0
    # 主角回血、捡到东西、挨打时自己也闪白；凝视汪、猫骑士的身体和小怪一个颜色
    if (here := feet if me is None else me) is not None:
        x, y = here
        columns, rows = (
            slice(*(np.array(span) / CELL).round().astype(int).clip(0)) for span in ((x - 44 * body, x + 44 * body), (y - 100 * body, y + 8))
        )
        pale[rows, columns] = 0
        if black:
            dark[rows, columns] = 0
            dark = _tailless(dark, here - (0, 45 * body), 90 * body)
    heavy = _lumps(dark | pale)
    pale = _chunks(pale)
    # 青色独眼怪和紫红色花怪不是黑的，中毒的怪罩着一层紫色。暗处的墙也发紫，但绿色分量有蓝色的一半
    small = field[::2, ::2]
    venom = _seek(field, small, (41, 0, 26), (95, 34, 80), 64)
    if venom.any():
        venom &= cv2.compare(green, cv2.LUT(blue, _VENOM_GREEN), cv2.CMP_LE) & cv2.compare(red, cv2.LUT(blue, _VENOM_RED), cv2.CMP_GE)
    venom = _cells(venom)
    # 青怪闪白时颜色变淡，色相不变
    flash = _chunks(_cells(cv2.inRange(hsv, (85, 14, 150), (92, 115, 235))))
    if cyan and here is not None:
        # 绽壳的贝壳和闪白的青怪一个颜色。踢怪时身子一歪，壳会甩到身体中心外一百来像素
        ys, xs = np.ogrid[: flash.shape[0], : flash.shape[1]]
        flash[np.hypot((xs + 0.5) * CELL - here[0], (ys + 0.5) * CELL - here[1] + 45 * body) < 110 * body] = 0
    teal = _cells(_seek(field, small, (80, 80, 0), (140, 140, 26), 64)) | flash
    plum = _cells(_seek(field, small, (45, 0, 65), (95, 28, 130), 64))
    # 两格并成一格，减少走位要算的点
    body, lump, quick = (
        cv2.dilate(m, np.ones((2, 2), np.uint8), anchor=(0, 0))[::2, ::2] > 0 for m in (dark | pale | heavy | teal | plum | venom, heavy, teal)
    )
    ys, xs = np.nonzero(body)
    threats = (np.stack([xs, ys], axis=1).astype(np.float32) * 2 + 1) * CELL

    # 多数东西画面里没有，或者先在隔点取的小图上找到大概位置就够了
    half = cv2.resize(hsv, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    bullets = []
    for left, top, w, h, *_ in _blobs(_glow(half), 40, 600):
        # 框外多留一圈，按原图重新量准
        y, x = max(0, 2 * top - 3), max(0, 2 * left - 3)
        box = slice(y, y + 2 * h + 6), slice(x, x + 2 * w + 6)
        glow = _glow(hsv[box])
        for _, _, w, h, area, cx, cy in _blobs(glow, 180, 2200):
            if 16 <= w <= 60 and 16 <= h <= 60 and 0.6 < w / h < 1.6 and not _in_hud(x + cx, y + cy):
                # 光球中心泛白，外圈是浓红；粉色头发和伙伴身上的花纹没有这圈浓红
                core = field[y + round(cy), x + round(cx)]
                rim = np.count_nonzero((glow > 0) & (hsv[box][:, :, 1] > 160))
                if core[2] > 235 and core[1] > 120 and core[0] > 120 and rim > 0.3 * area:
                    bullets.append((x + cx, y + cy))
    gold = cv2.inRange(half, (12, 200, 200), (25, 255, 255))
    coins = [
        (2 * cx, 2 * cy) for _, _, w, h, _, cx, cy in _blobs(gold, 30, 105)
        if w <= 13 and h <= 13 and not _in_hud(2 * cx, 2 * cy)
    ]
    pink = _seek(hsv, half, (164, 200, 160), (173, 255, 255), 350)
    hearts = [
        (cx, cy) for x, y, w, h, area, cx, cy in _blobs(pink, 350, 3000)
        if 25 <= w <= 70 and 25 <= h <= 70 and not _in_hud(cx, cy)
    ]
    teal = _seek(hsv, half, (78, 130, 140), (90, 214, 255), 250)
    eggs = [
        (cx, cy) for x, y, w, h, area, cx, cy in _blobs(teal, 250, 2500)
        if 20 <= w <= 60 and 25 <= h <= 65 and area <= 0.48 * w * h
        and cv2.countNonZero(cv2.inRange(hsv[y : y + h, x : x + w], (85, 130, 95), (99, 255, 185))) >= 0.18 * w * h
        and not _in_hud(cx, cy)
    ]
    # 木箱被一条横贯的银带分成上下两截，隔一会儿还会弹高一下，那时银带有 14 像素高，得跨过去才能合成一整个
    wood = _seek(hsv, half, (10, 150, 130), (17, 225, 215), 350)
    closed = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, np.ones((19, 5), np.uint8)) if wood.any() else wood
    chests = []
    for x, y, w, h, area, cx, cy in _blobs(closed, 700, 5000):
        if 40 <= w <= 110 and 22 <= h <= 90 and not _in_hud(cx, cy):
            # 海盗、机器人的脸上也有木头色和银色，但没有哪条银色从左贯到右
            silver = cv2.inRange(hsv[y : y + h, x : x + w], (0, 0, 140), (180, 45, 255))
            if np.count_nonzero(np.count_nonzero(silver, axis=1) >= 0.85 * w) >= 5:
                chests.append((cx, cy))
    return Scene(
        me, threats, lump[ys, xs], _points(bullets), _points(coins), _points(hearts), _points(eggs), _points(chests),
        *_rare(half), quick[ys, xs],
    )


def _rare(half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """磁铁和糖果的位置。half 是横竖各隔一个像素取的 HSV 画面。画面里多半没有，先数像素，有了再细看。"""
    # 磁铁是马蹄形，左脚红、右脚蓝，隔 15 格；把蓝的往左挪过去，和红的重合的地方就是左脚
    red = cv2.inRange(half, (174, 200, 160), (180, 255, 245)) | cv2.inRange(half, (0, 200, 160), (3, 255, 245))
    blue = cv2.inRange(half, (101, 180, 190), (108, 255, 255))
    foot = red[:, :-15] & blue[:, 15:]
    magnets = []
    if cv2.countNonZero(foot) > 15:
        magnets = [(2 * cx + 15, 2 * cy) for *_, cx, cy in _blobs(foot, 16, 80)]
    # 糖果是浅粉和洋红相间的条纹，几件红粉色的伙伴只有其中一种
    vivid = cv2.inRange(half, (146, 215, 225), (154, 255, 255))
    candies = []
    if cv2.countNonZero(vivid) > 35:
        pale = cv2.inRange(half, (145, 35, 215), (155, 130, 255))
        closed = cv2.morphologyEx(vivid | pale, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        candies = [
            (2 * cx, 2 * cy) for x, y, w, h, area, cx, cy in _blobs(closed, 220, 1000)
            if 18 <= w <= 43 and 18 <= h <= 43
            and all(np.count_nonzero(mask[y : y + h, x : x + w]) > 35 for mask in (vivid, pale))
        ]
    return _points([p for p in magnets if not _in_hud(*p)]), _points([p for p in candies if not _in_hud(*p)])


def boss_life(field: np.ndarray) -> float | None:
    """首领剩余的血量比例，没有首领时返回 None。血条横在画面底部，剩余的是橙红色，掉了的是深灰色；怪物的黑色偏蓝。

    怪和主角走到底部会挡住血条，真机上最多挡掉一半；没有首领时，凑巧同色的不到四分之一。
    """
    b, g, r = cv2.split(field[976:981, 104:926].astype(np.int16))
    gray = (abs(b - g) < 7) & (abs(r - g) < 7) & (g > 26) & (g < 44)
    red = (r > 150) & (b < 90)
    seen = (red | gray).mean()
    return float(red.mean() / seen) if seen > 0.36 else None


def boss_spot(field: np.ndarray) -> np.ndarray | None:
    """首领身体的中心。只有它是纯黑的，怪物的黑色偏蓝；挨打闪白、被怪群盖住大半时认不出。"""
    black = cv2.inRange(field[::4, ::4], (0, 0, 0), (8, 8, 8))
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((6, 6), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(black)
    if len(stats) == 1:
        return None
    big = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    return centers[big] * 4 if stats[big, cv2.CC_STAT_AREA] > 300 else None


def health(field: np.ndarray) -> float:
    """左上角血条剩余的比例。取数字上方的一行像素；血条全长 170 像素，左端 20 像素被头像挡住，所以最低只能看到 0.12。"""
    row = field[60, 100:300]
    return min(1.0, (float(((row[:, 2] > 170) & (row[:, 1] < 80)).sum()) + 20) / 170)


def fighting(field: np.ndarray) -> bool:
    """右上角有带紫边框的深色分数框就是战斗中，选角页底色相近但没有紫边框。

    框是半透明的，强光特效会从底下透上来，所以看上下两条边和数字上下的整片底色，不看单个点。
    """
    left, right = _SCORE_SPAN
    b, g, r = cv2.split(np.concatenate([field[y0:y1, left:right] for y0, y1 in _SCORE_EDGES]).astype(np.int16))
    if ((b - g > 50) & (r - g > 15) & (b > 110)).mean() < 0.5:
        return False
    b, g, r = cv2.split(np.concatenate([field[y0:y1, left:right] for y0, y1 in _SCORE_INNER]))
    return bool(((b < 100) & (g < 95) & (r < 65)).mean() > 0.8)

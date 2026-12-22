"""蛇对蛇场地识别。坐标按 (列, 行) 表示，格心为整数，原点在左上角。"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass, field
from math import ceil, floor

import cv2
import numpy as np

COLS, ROWS = 29, 25
FIELD = (480, 196, 1440, 1032)
# FIELD 内第一个格心和格距，单位为 1920×1080 客户区像素
_X, _Y = 21.5, 23.5
_CW, _CH = 32.7, 32.9
Cell = tuple[int, int]
DIRECTIONS = {"w": (0, -1), "d": (1, 0), "s": (0, 1), "a": (-1, 0)}
_OFFSETS = np.arange(-10, 11, 5)
_SX = np.rint(_X + _CW * np.arange(COLS)[None, :, None, None] + _OFFSETS).astype(int)
_SY = np.rint(_Y + _CH * np.arange(ROWS)[:, None, None, None] + _OFFSETS[:, None]).astype(int)
# 灰块四个斜面在 5×5 采样点上的明暗图案，归一化后用来求相关
_BLOCK = np.array([
    190, 200, 200, 200, 190,
    158, 190, 200, 190, 156,
    158, 159, 180, 159, 158,
    158, 157, 136, 155, 158,
    154, 137, 139, 135, 154,
], dtype=np.float32)
_BLOCK -= _BLOCK.mean()
_BLOCK /= np.linalg.norm(_BLOCK)


def advance(cell: Cell, key: str, steps: int = 1) -> Cell:
    dx, dy = DIRECTIONS[key]
    return cell[0] + dx * steps, cell[1] + dy * steps


@dataclass(frozen=True)
class Head:
    x: float
    y: float
    key: str
    rainbow: bool = False

    @property
    def next_cell(self) -> Cell:
        """刚离开格心便规划下一次转弯，预留约一成格宽给定位误差。"""
        dx, dy = DIRECTIONS[self.key]
        return floor(self.x + 0.5 + 0.40 * dx), floor(self.y + 0.5 + 0.40 * dy)


@dataclass
class View:
    head: Head
    body: set[Cell]
    enemies: set[Cell]
    beans: set[Cell]
    items: dict[Cell, str]
    obstacles: set[Cell]
    # 还活着的敌蛇的头，单帧认不准，由跨帧追踪填入
    heads: list[Head] = field(default_factory=list, kw_only=True)
    # 敌蛇每格的色系和深浅，越大越靠近蛇头，供跨帧追踪使用
    shades: dict[Cell, tuple[str, float]] = field(default_factory=dict)
    # 被弹字挡住、看不准内容的格子
    covered: set[Cell] = field(default_factory=set)
    # 尖刺雷的中心，每颗占两格见方
    mines: list[tuple[float, float]] = field(default_factory=list)
    # 逐像素标出露出来的空地
    ground: np.ndarray = field(default_factory=lambda: np.zeros((830, 960), np.uint8))


class Statics:
    """豆、道具和障碍跨帧核对，滤掉爆炸碎片：碎片常被认成豆，还会盖住尖刺，看上去像多出一条路。

    除了第三波的尖刺雷会沿直线匀速移动，其余都不会动。
    """

    # 障碍被碎片或弹字盖住的时间不会超过这么久（秒）
    KEEP = 1.2

    def __init__(self) -> None:
        self._food: dict[Cell, str] = {}
        # 每颗雷最近一秒的 (时刻, 列, 行)
        self._mines: list[list[tuple[float, float, float]]] = []
        # 障碍格 -> (看到过几次, 最近一次看到的时刻)
        self._walls: dict[Cell, tuple[int, float]] = {}

    def settle(self, view: View, now: float) -> None:
        """食物连续两次看到才算有，障碍看到过两次以后短暂看不见仍算在。"""
        food = dict.fromkeys(view.beans, "豆") | view.items
        # 弹字的描边常被认成障碍，真障碍在弹字出现之前就见过了。
        view.obstacles -= view.covered
        for cell in view.obstacles:
            self._walls[cell] = self._walls.get(cell, (0, now))[0] + 1, now
        self._walls = {c: (n, t) for c, (n, t) in self._walls.items() if now - t < self.KEEP}
        view.obstacles |= {c for c, (n, _) in self._walls.items() if n >= 2} - view.body - view.enemies
        view.obstacles |= self._mine_path(view.mines, now)
        steady = {c: k for c, k in food.items() if self._food.get(c) == k and c not in view.obstacles}
        view.beans = {c for c, k in steady.items() if k == "豆"}
        view.items = {c: k for c, k in steady.items() if k != "豆"}
        self._food = food

    def _mine_path(self, mines: list[tuple[float, float]], now: float) -> set[Cell]:
        """正在移动的雷接下来两秒会占的格子。"""
        self._mines = [track for track in self._mines if now - track[-1][0] < self.KEEP]
        for x, y in mines:
            for track in self._mines:
                if abs(track[-1][1] - x) + abs(track[-1][2] - y) < 1.5:
                    track.append((now, x, y))
                    track[:] = [spot for spot in track if now - spot[0] < 1]
                    break
            else:
                self._mines.append([(now, x, y)])
        path = set()
        for track in self._mines:
            (since, x0, y0), (seen, x, y) = track[0], track[-1]
            # 中心的测量误差约 0.1 格，隔得太近算不准速度
            if seen - since < 0.45 or abs(x - x0) + abs(y - y0) < 0.6 * (seen - since):
                continue
            vx, vy = (x - x0) / (seen - since), (y - y0) / (seen - since)
            for ahead in np.arange(now - seen, now - seen + 2.01, 0.5):
                u, v = x + vx * ahead, y + vy * ahead
                path |= {
                    (a, b)
                    for a in range(max(0, floor(u - 0.4)), min(COLS, ceil(u + 0.4) + 1))
                    for b in range(max(0, floor(v - 0.4)), min(ROWS, ceil(v + 0.4) + 1))
                }
        return path


def find_head(hsv: np.ndarray) -> Head | None:
    """找白色双眼，利用眼睛到蛇头外框的距离，区分同轴的两个方向。"""
    white = cv2.inRange(hsv, (0, 0, 225), (179, 39, 255))
    contours, _ = cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    eyes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 1 <= min(w, h) <= 9 and 6 <= max(w, h) <= 13:
            eyes.append((w, h, x + w / 2, y + h / 2))
    best: tuple[tuple[int, int], Head] | None = None
    for i, (w1, h1, x, y) in enumerate(eyes):
        for w2, h2, xx, yy in eyes[i + 1:]:
            asym = abs(w1 - w2) + abs(h1 - h2)
            if abs(w1 - w2) > 2 or abs(h1 - h2) > 2:
                continue
            dx, dy = abs(x - xx), abs(y - yy)
            vertical = dx > dy
            if min(dx, dy) > 2 or not 10 <= max(dx, dy) <= 17.5:
                continue
            u, v = round((x + xx) / 2), round((y + yy) / 2)
            if not (0 <= v < hsv.shape[0] and 0 <= u < hsv.shape[1]):
                continue
            h, s, value = hsv[v, u]
            # 彩虹状态蛇头会变色，眼睛变成间距更大的斜杠。加速的白光和旁边冰蛇的蓝光会把红头映成粉红，间距不变。
            wide = max(dx, dy) >= 15
            rainbow = bool(h > 17 and not (h >= 175 and s < 110) and (wide or h < 170))
            if s < 38 or value < 221:
                continue
            if rainbow and (not wide or s < 80 or value < 244):
                continue
            # 得分弹字（+XXXX）周围白色像素远多于孤立双眼，直接过滤并在多候选中优先选最干净对称的一对。
            white_px = int(cv2.countNonZero(white[max(0, v - 12):v + 13, max(0, u - 25):u + 26]))
            if white_px >= 220:
                continue
            # 眼睛质心距前缘约 14 像素，距格心约 3.5 像素。
            for key in ("w", "s") if vertical else ("a", "d"):
                ex, ey = advance((u, v), key, 14)
                if not (2 <= ey < len(hsv) and 2 <= ex < hsv.shape[1]):
                    continue
                if hsv[ey - 2:ey + 3, ex - 2:ex + 3, 2].min() < 165:
                    ax, ay = DIRECTIONS[key]
                    head = Head((u - _X - 3.5 * ax) / _CW, (v - _Y - 3.5 * ay) / _CH, key, rainbow)
                    rank = (asym, white_px)
                    if best is None or rank < best[0]:
                        best = (rank, head)
                    break
    return None if best is None else best[1]


def _slashes() -> dict[str, np.ndarray]:
    """彩虹蛇头的双眼是两道斜杠，四个朝向图案不同。核的正值是斜杠，负值是它周围不该发白的地方。"""
    marks = np.zeros((27, 27), np.uint8)
    cv2.line(marks, (3, 11), (7, 15), 1, 3)
    cv2.line(marks, (23, 11), (19, 15), 1, 3)
    near = cv2.dilate(marks, np.ones((3, 3), np.uint8))
    clear = cv2.dilate(marks, np.ones((7, 7), np.uint8)) - near
    clear[8:19, 8:19] = 1 - near[8:19, 8:19]
    kernel = (marks / marks.sum() - clear / clear.sum()).astype(np.float32)
    return {key: np.rot90(kernel, turns).copy() for turns, key in enumerate("wasd")}


_SLASHES = _slashes()


def rainbow_head(hsv: np.ndarray, cell: Cell, keys: Set[str]) -> Head | None:
    """彩虹期间星光和弹字常和眼睛粘在一起，在 cell 附近按斜杠图案找朝着 keys 之一的蛇头。"""
    left, top = max(0, round(_X + (cell[0] - 4.5) * _CW)), max(0, round(_Y + (cell[1] - 4.5) * _CH))
    area = hsv[top : top + round(9 * _CH), left : left + round(9 * _CW)]
    white = cv2.inRange(area, (0, 0, 225), (179, 39, 255)).astype(np.float32) / 255
    vivid = cv2.inRange(area, (0, 60, 244), (179, 255, 255)) > 0
    best, head = 0.7, None
    for key in keys:
        score = cv2.filter2D(white, -1, _SLASHES[key], borderType=cv2.BORDER_CONSTANT) * vivid
        v, u = np.unravel_index(score.argmax(), score.shape)
        if score[v, u] > best:
            best = score[v, u]
            dx, dy = DIRECTIONS[key]
            head = Head(float(left + u - _X - 3.5 * dx) / _CW, float(top + v - _Y - 3.5 * dy) / _CH, key, True)
    return head


def popup_head(hsv: np.ndarray, cell: Cell, key: str, own: Set[Cell]) -> Head | None:
    """横向进食时弹字盖住双眼，从字的上下边缘找橙色蛇头的深色前框。own 是自己的蛇身。"""
    x, y = cell
    dx, _ = DIRECTIONS[key]
    # 从上次决策格心向前看约一格半，只接受已越过该格心的前框。
    cx, cy = round(_X + _CW * x), round(_Y + _CH * y)
    cols = cx + dx * np.arange(10, 65)
    cols = cols[(cols >= 0) & (cols < hsv.shape[1])]
    rows = cy + np.array([-16, -15, -14, 14, 15, 16])
    h, s, v = hsv[rows[:, None], cols].transpose(2, 0, 1)
    red = ((h <= 13) | (h >= 176)) & (s >= 65) & (v >= 190)
    # 贴着自己另一排蛇身折返时，边缘采样会落到相邻那排身体上，把身体末端当成蛇头前框，那一侧不可信。
    ahead = np.round((cols - _X) / _CW).astype(int).tolist()
    red[:3] &= [(c, y - 1) not in own for c in ahead]
    red[3:] &= [(c, y + 1) not in own for c in ahead]
    # 至少 9 个连续窗口内的橙色采样，紧接两个深色边框像素。
    counts = np.cumsum(red, axis=1)
    solid = counts[:, 12:] - counts[:, :-12] >= 9
    edges = np.nonzero(solid[:, :-2] & (v[:, 13:-1] < 170) & (v[:, 14:] < 170))[1]
    if not len(edges):
        return None
    front = cols[edges.max() + 13]
    return Head(float((front - 16 * dx - _X) / _CW), float(y), key)


def _cells(mask: np.ndarray) -> set[Cell]:
    rows, cols = np.nonzero(mask)
    return set(zip(cols.tolist(), rows.tolist()))


def _shades(
    h: np.ndarray, s: np.ndarray, v: np.ndarray, families: tuple[tuple[str, set[Cell], np.ndarray], ...],
) -> dict[Cell, tuple[str, float]]:
    """敌蛇从头到尾是连续渐变色。只在蛇身像素内取平均，跨格的蛇头不会混进背景色。"""
    shades: dict[Cell, tuple[str, float]] = {}
    for name, cells, mask in families:
        count = np.maximum(mask.sum(2), 1)
        hue = (h * mask).sum(2) / count
        # 紫红金的头部饱和度最高，深蓝的头部最暗，冰色的头部最白。
        shade = ((v if name == "深蓝" else s) * mask).sum(2) / count
        if name in {"深蓝", "冰"}:
            shade = -shade
        for x, y in cells:
            kind = "粉" if name == "紫" and hue[y, x] >= 133 else name
            shades[x, y] = (kind, float(shade[y, x]))
    return shades


def _gems(hsv: np.ndarray) -> set[Cell]:
    """青色宝石会跨格移动。按轮廓而非固定格心取样，并要求有深色描边。"""
    mask = cv2.inRange(hsv, (81, 80, 200), (89, 255, 255))
    gems = set()
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (14 <= w <= 35 and 13 <= h <= 34):
            continue
        # 魔豆周围也有一圈青色光晕，但内部是金色的。
        if not mask[y + h // 2, x + w // 2] or cv2.contourArea(contour) < w * h * 0.3:
            continue
        rim = hsv[max(0, y - 5):y + h + 5, max(0, x - 5):x + w + 5, 2]
        if np.count_nonzero(rim < 160) >= 40:
            gems.add((round((x + w / 2 - _X) / _CW), round((y + h / 2 - _Y) / _CH)))
    return gems


# 蛇身描边会伸进旁边的空格几个像素，四个方向不一样
_EDGE = {"w": 4, "a": 5, "s": 6, "d": 5}


def reach(ground: np.ndarray, cell: Cell, key: str) -> float:
    """蛇朝 key 方向走进 cell，前沿伸进去了多深（格），整格看不到空地时为 1。"""
    dx, dy = DIRECTIONS[key]
    x, y = round(_X + _CW * cell[0]), round(_Y + _CH * cell[1])
    # 沿行进方向的三条平行线，都从进入 cell 的那条边开始
    lines = ground[y - 7 : y + 8 : 7, x - 16 : x + 17] if dx else ground[y - 16 : y + 17, x - 7 : x + 8 : 7].T
    lines = lines[:, :: dx + dy] > 0
    clear = lines[:, :-2] & lines[:, 1:-1] & lines[:, 2:]
    if not clear.any(1).all():
        return 1.0
    return max(0.0, (float(np.median(clear.argmax(1))) - _EDGE[key]) / 33)


def _mines(hsv: np.ndarray) -> list[tuple[float, float]]:
    """尖刺雷是直径约两格的暗红球。"""
    red = cv2.inRange(hsv, (165, 90, 110), (179, 255, 235)) | cv2.inRange(hsv, (0, 90, 110), (6, 255, 235))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mines = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(red)[2][1:]:
        if 34 <= w <= 75 and 34 <= h <= 75 and area > 900:
            # 球的上缘有高光，不在暗红范围里，量出的中心偏下 0.2 格
            mines.append(((x + w / 2 - _X) / _CW, (y + h / 2 - _Y) / _CH - 0.2))
    return mines


def _bomb(hsv: np.ndarray) -> tuple[float, float] | None:
    """清场球不断变色，用左上弧光和下方亮点的相对位置定位。"""
    white = cv2.inRange(hsv, (0, 0, 237), (179, 45, 255))
    arcs, dots = [], []
    for contour in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        center = (x + w / 2, y + h / 2)
        if 4 <= w <= 9 and 4 <= h <= 9 and cv2.contourArea(contour) > 10:
            dots.append(center)
        elif 10 <= w <= 22 and 9 <= h <= 22 and cv2.moments(contour)["mu11"] < -250:
            arcs.append(center)
    for a, b in arcs:
        for x, y in dots:
            if not (1 <= a - x <= 18 and 7 <= y - b <= 22 and 14 <= a - x + y - b <= 32):
                continue
            u, v = round(x + 22), round((b + y) / 2 + 8)
            # 排除彩虹蛇头的斜眼和闪光，球内没有蛇身的深色描边。
            core = hsv[max(0, v - 21):v + 22, max(0, u - 21):u + 22, 2]
            if np.count_nonzero(core < 160) <= 50:
                return (u - _X) / _CW, (v - _Y) / _CH
    return None


def read_board(hsv: np.ndarray, head: Head, *, tracked: set[Cell] | None = None) -> View:
    """在每格内采样 5×5 点。加速的白光经过时，橙红色蛇身的饱和度会降至约 55。"""
    samples = hsv[_SY, _SX].reshape(ROWS, COLS, -1, 3)
    h, s, v = samples.transpose(3, 0, 1, 2)
    glow = ((h >= 175) | (h <= 1)) & (s < 110)
    # 魔豆的光晕会把压在上面的红蛇染成橙红，但饱和度仍接近满值；玩家蛇身在这段色相里不超过 230。
    lit_red = (h >= 2) & (h <= 8) & (s >= 240)
    red = (((h >= 2) & (h <= 17) & ~lit_red) | glow) & (s >= 40) & (v >= 222)
    crimson = ((((h >= 156) | (h <= 1)) & (s >= 110)) | lit_red) & (v >= 222)
    spike = ((h >= 172) | (h <= 4)) & (s >= 60) & (v >= 125) & (v <= 220)
    # 清场球的光晕会把紫蛇映得发白
    purple = (h >= 110) & (h <= 155) & (((s >= 90) & (v >= 190)) | ((h >= 112) & (s >= 70) & (v >= 225) & (v < 250)))
    yellow = (h >= 18) & (h <= 32) & (s >= 238) & (v >= 242)
    body = _cells(red.sum(2) >= 13)
    if head.rainbow:
        if tracked:
            # 已知有序蛇身轨迹时直接扣除自身，避免彩虹发光与紧邻敌蛇连通导致敌蛇被误删
            body = set(tracked)
        else:
            # 彩虹的每节颜色不同，以双眼中点为种子，沿深色边框内侧取连通域。
            dx, dy = DIRECTIONS[head.key]
            sx = min(max(round(head.x * _CW + _X + 3.5 * dx), 0), hsv.shape[1] - 1)
            sy = min(max(round(head.y * _CH + _Y + 3.5 * dy), 0), hsv.shape[0] - 1)
            light = cv2.inRange(hsv, (0, 38, 244), (179, 255, 255))
            cv2.floodFill(light, None, (sx, sy), 128)
            body = _cells((light[_SY, _SX] == 128).sum((2, 3)) >= 13)
    purple_cells = _cells(purple.sum(2) >= 6) - body
    crimson_cells = _cells(crimson.sum(2) >= 6) - body
    # 清场球的光晕会显著降低金蛇饱和度。金蛇填满整格，魔豆只占中心的菱形。
    lit_gold = (h >= 26) & (h <= 33) & (s >= 100) & (v >= 235)
    yellow_cells = _cells((yellow.sum(2) >= 6) | (lit_gold.sum(2) >= 15)) - body
    # 第二波起会遇到深蓝长蛇（头部最暗，色相偏紫）和浅蓝蛇（头部接近白色）。
    navy = (h >= 106) & (h <= 150) & (s >= 80) & (s <= 170) & (v >= 45) & (v <= 120)
    # 冰蛇贴着红蛇时会映得偏紫、偏淡。
    ice = (h >= 85) & (h <= 125) & (s >= 54) & (s <= 96) & (v >= 250)
    navy_cells = _cells(navy.sum(2) >= 10) - body
    ice_cells = _cells(ice.sum(2) >= 13) - body
    enemies = purple_cells | crimson_cells | yellow_cells | navy_cells | ice_cells
    beans = _cells(((h >= 19) & (h <= 31) & (s >= 80) & (v >= 210)).sum(2) >= 5)
    green = _cells(((h >= 68) & (h <= 77) & (s >= 100) & (v >= 205)).sum(2) >= 8)
    stars = _cells(((h >= 18) & (h <= 28) & (s >= 205) & (v >= 195)).sum(2) >= 11)
    items = dict.fromkeys(green, "绿箭头") | dict.fromkeys(_gems(hsv), "宝石")
    items.update(dict.fromkeys(stars - enemies - body, "星星"))
    bomb = _bomb(hsv)
    hidden: set[Cell] = set()
    if bomb is not None:
        u, w = bomb
        near = {(x, y): (x - u) ** 2 + (y - w) ** 2 for y in range(ROWS) for x in range(COLS)}
        # 球比一格大一圈，压在下面的看不见，看见的是球自己的颜色；旁边一圈会被光晕冲淡，看不出是不是空地
        under = {cell for cell, d in near.items() if d < 0.8}
        bare = _cells(((h >= 84) & (h <= 97) & (s >= 105) & (v >= 165)).sum(2) >= 13)
        hidden = under | {cell for cell, d in near.items() if d < 4 and cell not in bare}
        items[round(u), round(w)] = "清场球"
        for cells in (enemies, body, purple_cells, crimson_cells, yellow_cells, navy_cells, ice_cells):
            cells -= under
    beans -= items.keys() | body | enemies
    obstacles = _cells(((v < 160) | (s < 30)).sum(2) >= 12) - beans - items.keys()
    spikes = _cells(spike.sum(2) >= 5)
    obstacles |= spikes
    # 灰块被旁边的冰蛇、彩虹照到时颜色会变，四个斜面的明暗图案不变。颜色还算灰的，图案差一点也认。
    grey = ((h >= 100) & (h <= 135) & (s <= 95) & (v >= 125) & (v <= 218)).sum(2) >= 12
    relief = v - v.mean(2, keepdims=True)
    match = relief @ _BLOCK
    obstacles |= _cells((match >= 45) & (match >= np.where(grey, 0.7, 0.87) * np.linalg.norm(relief, axis=2)))
    obstacles -= navy_cells
    shades = _shades(h, s, v, (
        ("紫", purple_cells, purple),
        ("红", crimson_cells, crimson),
        ("金", yellow_cells, yellow | lit_gold),
        ("深蓝", navy_cells, navy),
        ("冰", ice_cells, ice),
    ))
    # 弹字是白字，压在哪几格上，那几格的内容就看不准
    covered = _cells(((s < 45) & (v >= 235)).sum(2) >= 3) | hidden
    ground = cv2.inRange(hsv, (84, 105, 165), (97, 255, 255))
    return View(head, body, enemies, beans, items, obstacles, shades, covered, _mines(hsv) if spikes else [], ground)


def rainbow_segment(hsv: np.ndarray, cell: Cell) -> bool:
    """彩虹蛇身各色都很亮。只在已经走过的格内查验尾节是否仍在。"""
    x, y = cell
    samples = hsv[_SY[y, 0], _SX[0, x]]
    return bool(np.count_nonzero((samples[..., 2] >= 250) & (samples[..., 1] > 65)) >= 12)


def see(img: np.ndarray) -> View | None:
    """识别 FIELD 截图（BGR）。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    head = find_head(hsv)
    if head is None:
        return None
    return read_board(hsv, head)


def ended(hsv: np.ndarray) -> bool:
    """GAME OVER 的两排浅色大字或场地已经转黑。"""
    center = hsv[295:520:5, 200:760:5]
    letters = (center[..., 1] < 65) & (center[..., 2] > 175)
    return letters.mean() > 0.35 or hsv[::20, ::20, 2].mean() < 145

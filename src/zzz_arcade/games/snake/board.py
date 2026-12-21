"""蛇对蛇场地识别。坐标按 (列, 行) 表示，格心为整数，原点在左上角。"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor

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
    heads: list[Head]
    beans: set[Cell]
    items: dict[Cell, str]
    obstacles: set[Cell]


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
            rainbow = bool(h > 17 and not (h >= 175 and s < 110))
            # 彩虹状态蛇头会变色，眼睛变成间距更大的斜杠。
            if s < 38 or value < 221:
                continue
            if rainbow and (max(dx, dy) < 15 or s < 80 or value < 244):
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


def popup_head(hsv: np.ndarray, cell: Cell, key: str) -> Head | None:
    """横向进食时弹字盖住双眼，从字的上下边缘找橙色蛇头的深色前框。"""
    x, y = cell
    dx, _ = DIRECTIONS[key]
    # 从上次决策格心向前看约一格半，只接受已越过该格心的前框。
    cx, cy = round(_X + _CW * x), round(_Y + _CH * y)
    cols = cx + dx * np.arange(10, 65)
    cols = cols[(cols >= 0) & (cols < hsv.shape[1])]
    rows = cy + np.array([-16, -15, -14, 14, 15, 16])
    h, s, v = hsv[rows[:, None], cols].transpose(2, 0, 1)
    red = ((h <= 13) | (h >= 176)) & (s >= 65) & (v >= 190)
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


def _enemy_pixel(hsv: np.ndarray, x: int, y: int) -> bool:
    if not (0 <= x < hsv.shape[1] and 0 <= y < hsv.shape[0]):
        return False
    hue, sat, value = hsv[y, x]
    if 18 <= hue <= 32:
        return sat >= 238 and value >= 242
    return (hue >= 120 or hue <= 1) and sat >= 90 and value >= 190


def _enemy_heads(hsv: np.ndarray) -> list[Head]:
    """用紫、粉、红、金四种敌蛇的头部特征色定位，再沿蛇颈反推方向。"""
    result = []
    dark = cv2.inRange(hsv, (124, 183, 215), (129, 255, 255))
    dark |= cv2.inRange(hsv, (147, 214, 215), (155, 255, 255))
    dark |= cv2.inRange(hsv, (178, 250, 220), (179, 255, 255))
    dark |= cv2.inRange(hsv, (0, 250, 220), (1, 255, 255))
    dark |= cv2.inRange(hsv, (29, 238, 242), (32, 255, 255))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 13:
            continue
        for key, (dx, dy) in DIRECTIONS.items():
            # 长蛇头部可能连续几节同色，从同色区域的端点向内找颈部。
            u = x + w // 2 + dx * (w // 2 - 16)
            v = y + h // 2 + dy * (h // 2 - 16)
            if not _enemy_pixel(hsv, u - 24 * dx, v - 24 * dy):
                continue
            if _enemy_pixel(hsv, u + 20 * dx, v + 20 * dy):
                continue
            result.append(Head((u - _X) / _CW, (v - _Y) / _CH, key))
    return result


def _grid_enemy_heads(
    samples: np.ndarray,
    families: tuple[tuple[set[Cell], np.ndarray], ...],
    existing: list[Head],
) -> list[Head]:
    """按敌蛇色系分别在格子掩膜上找度为 1 的头部端点，避免不同色敌蛇相贴时互相干扰。"""
    opp = {"w": "s", "s": "w", "a": "d", "d": "a"}
    known = [head.next_cell for head in existing]
    extra: list[Head] = []
    for cells, head_px in families:
        head_cells = _cells(head_px.sum(2) >= 6) & cells
        for x, y in head_cells:
            nbs = [k for k, (dx, dy) in DIRECTIONS.items() if (x + dx, y + dy) in cells]
            if len(nbs) != 1:
                continue
            if any(abs(x - kx) + abs(y - ky) <= 1 for kx, ky in known):
                continue
            known.append((x, y))
            extra.append(Head(float(x), float(y), opp[nbs[0]]))
    return extra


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


def _bomb(hsv: np.ndarray) -> Cell | None:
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
                return round((u - _X) / _CW), round((v - _Y) / _CH)
    return None


def read_board(hsv: np.ndarray, head: Head, *, tracked: set[Cell] | None = None) -> View:
    """在每格内采样 5×5 点。加速的白光经过时，橙红色蛇身的饱和度会降至约 55。"""
    samples = hsv[_SY, _SX].reshape(ROWS, COLS, -1, 3)
    h, s, v = samples.transpose(3, 0, 1, 2)
    glow = ((h >= 175) | (h <= 1)) & (s < 110)
    red = (((h >= 2) & (h <= 17)) | glow) & (s >= 40) & (v >= 222)
    crimson = ((h >= 156) | (h <= 1)) & (s >= 110) & (v >= 222)
    spike = ((h >= 172) | (h <= 4)) & (s >= 60) & (v >= 125) & (v <= 220)
    purple = (h >= 110) & (h <= 155) & (s >= 90) & (v >= 190)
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
    # 第二波起会遇到深蓝长蛇（头部最暗）和浅蓝蛇（头部接近白色）。
    navy = (h >= 106) & (h <= 125) & (s >= 85) & (s <= 170) & (v >= 45) & (v <= 120)
    ice = (h >= 87) & (h <= 116) & (s >= 58) & (s <= 96) & (v >= 250)
    navy_cells = _cells(navy.sum(2) >= 10) - body
    ice_cells = _cells(ice.sum(2) >= 13) - body
    enemies = purple_cells | crimson_cells | yellow_cells | navy_cells | ice_cells
    beans = _cells(((h >= 19) & (h <= 31) & (s >= 80) & (v >= 210)).sum(2) >= 5)
    green = _cells(((h >= 68) & (h <= 77) & (s >= 100) & (v >= 205)).sum(2) >= 8)
    stars = _cells(((h >= 18) & (h <= 28) & (s >= 205) & (v >= 195)).sum(2) >= 11)
    items = dict.fromkeys(green, "绿箭头") | dict.fromkeys(_gems(hsv), "宝石")
    items.update(dict.fromkeys(stars - enemies - body, "星星"))
    bomb = _bomb(hsv)
    if bomb is not None:
        items[bomb] = "清场球"
        enemies.discard(bomb)
        body.discard(bomb)
    beans -= items.keys() | body | enemies
    obstacles = _cells(((v < 160) | (s < 30)).sum(2) >= 12) - beans - items.keys()
    obstacles |= _cells(spike.sum(2) >= 5)
    obstacles -= navy_cells
    purple_head = ((h >= 123) & (h <= 130) & (s >= 164) & (v >= 210)) | (
        (h >= 146) & (h <= 156) & (s >= 210) & (v >= 210)
    )
    crimson_head = ((h >= 177) | (h <= 2)) & (s >= 245) & (v >= 215)
    yellow_head = (h >= 28) & (h <= 33) & (s >= 235) & (v >= 240)
    s_med = np.median(s, axis=2)
    families = (
        (purple_cells, purple_head),
        (crimson_cells, crimson_head),
        (yellow_cells, yellow_head),
        (navy_cells, navy & (v <= 67)),
        (ice_cells, ice & (h <= 92) & (s <= 80)),
    )
    head_sets = tuple(_cells(head_px.sum(2) >= 6) & cells for cells, head_px in families)
    heads: list[Head] = []
    for enemy in _enemy_heads(hsv):
        cx, cy = round(enemy.x), round(enemy.y)
        dx, dy = DIRECTIONS[enemy.key]
        # 只保留在所属色系内确为单向端点的像素级蛇头；若敌蛇折叠贴身，则用“头比脖子更饱和”区分真头与假头
        match = next(
            ((cells, hcells) for (cells, _), hcells in zip(families, head_sets) if (cx, cy) in cells),
            None,
        )
        if match is None:
            continue
        family, hcells = match
        # 蛇头跨格时前一格已经着色，中心还在后一格，端点检测应落在最前面的头格。
        if (cx + dx, cy + dy) == enemy.next_cell and enemy.next_cell in family:
            cx, cy = enemy.next_cell
        if (cx + dx, cy + dy) in family or (cx - dx, cy - dy) not in family:
            continue
        deg = sum(1 for ddx, ddy in DIRECTIONS.values() if (cx + ddx, cy + ddy) in family)
        if deg != 1:
            nx, ny = cx - dx, cy - dy
            if not (
                (cx, cy) in hcells
                and s_med[cy, cx] >= 235
                and 215 <= s_med[ny, nx] <= s_med[cy, cx] - 5
            ):
                continue
        heads.append(enemy)
    heads.extend(_grid_enemy_heads(samples, families, heads))
    return View(head, body, enemies, heads, beans, items, obstacles)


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

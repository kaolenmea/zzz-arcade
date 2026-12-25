"""从对局画面读出方块、刺、道具和狗的位置。

场地 7 列，每格 117 像素，画面跟着狗滚动：狗站定时总在画面第 5 行（从 1 数起）。识别在缩小到每格 26 像素的图上做。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FIELD = (449, 0, 1268, 1080)
COLS, ROWS = 7, 9
# 狗站定时所在的行
HOME = 4
CELL = 26

EMPTY, RED, PURPLE, BLUE, WHITE, HARD, SOLID, POME, COIN, UNKNOWN = range(10)
LEFT, RIGHT, UP, DOWN = 1, 2, 4, 8
# 站定时第一行的上边在缩小图里的纵坐标
_TOP = 3
_HALF = 410, 540
_SIZE = (COLS * CELL, 240)
# _FLASHING 是弹刺前闪光、或被碎屑挡住一部分的刺块
_CRACKED, _SPIKY, _GOLD, _DRY, _FLASHING = 10, 11, 12, 13, 14

# 硬块裂开的两个阶段（火苗变小、火苗熄灭）还要挖几下
_HITS = {HARD: 5, _CRACKED: 4, _DRY: 2}
_PLAIN = {_CRACKED: HARD, _DRY: HARD, _SPIKY: SOLID, _FLASHING: SOLID, _GOLD: COIN}

_tiles = np.load(Path(__file__).with_name("tiles.npz"))
_GAIN = _tiles["gain"][None, :, None]
_KINDS = (RED, PURPLE, BLUE, WHITE, HARD, _CRACKED, _DRY, UNKNOWN, _SPIKY)
_TILES = [_tiles[name].astype(np.float32) for name in "RPBWHhdCS"]
# 石榴、道具背后的颜色会变，还会被旁边的刺盖住边，只比轮廓里面。O、Q、q 是石榴闪光的三个样子，I 银币，G、g 金币
# 为了快，道具在再缩小一半的图上比
_ITEMS = []
for _name, _kind, _outline in (("O", POME, "maskpome"), ("Q", POME, "maskpome"), ("q", POME, "maskpome"),
                               ("I", COIN, "maskcoin"), ("G", _GOLD, "maskcoin"), ("g", _GOLD, "maskcoin")):
    _mask = np.repeat(_tiles[_outline][::2, 6:20:2].astype(np.float32)[..., None], 3, axis=2)
    _ITEMS.append((_kind, cv2.resize(_tiles[_name], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)[:, 3:10].astype(np.float32), _mask, _mask.sum()))
# 绿色分量起伏低于这个数的是背景（实拍背景不到 9，石榴、道具、裂开的硬块都在 20 以上）
_SMOOTH = 15
# 和刺块模板的相关度到这个数就是刺块：闪光的有 0.45 到 0.9，别的格子 99.9% 不到 0.52
_ALIKE = 0.6
_ITEM_ERROR = 45
# 刺块旁边那条边和模板平均每个像素最多差多少
_RIM_OFF = 28


@dataclass
class Scene:
    kind: np.ndarray
    hits: np.ndarray
    fade: np.ndarray
    # 正在往下掉的方块：0 没在掉，1..6 是往下一格走了几份
    slide: np.ndarray
    # 刺从这个格子的哪几面伸出来
    spikes: np.ndarray
    # 画面比站定时多滚了多少格，狗站稳时约为 0
    scroll: float
    # 模板认出来的格子，其余是按颜色猜的，狗身上的颜色也会混进去
    sure: np.ndarray
    gold: int
    # 哪些格子是刺块：1 看清了，2 正在闪光或被挡住一部分，看不准哪面有刺
    thorny: np.ndarray
    # 每列、每行的激光：0 没有，1 红线预告，2 正在照射
    pillars: np.ndarray
    bars: np.ndarray
    small: np.ndarray
    blocks: list[list[tuple[int, int]]]


def _match(img: np.ndarray) -> list[list[tuple[int, int]]]:
    """每列认出的方块 [(上边纵坐标, 种类)]，不要求对齐格子。"""
    found = []
    for col in range(COLS):
        # 两边的场地框会盖住最外面几像素
        a, b = (5 if col == 0 else 1), (22 if col == COLS - 1 else 25)
        strip = img[:, col * CELL + a:col * CELL + b].copy()
        error = np.stack([cv2.matchTemplate(strip, tile[:, a:b].copy(), cv2.TM_SQDIFF)[:, 0] for tile in _TILES])
        kind = error.argmin(axis=0)
        error = error.min(axis=0) / (34 * 34 * (b - a) * CELL * 3)
        column: list[tuple[int, int]] = []
        for y in np.argsort(error):
            if error[y] >= 1:
                break
            if all(abs(y - other) >= 22 for other, _ in column):
                column.append((int(y), _KINDS[kind[y]]))
        # 弹刺前整块发白，颜色对不上了，但明暗的花纹没变
        alike = cv2.matchTemplate(strip, _TILES[-1][:, a:b].copy(), cv2.TM_CCOEFF_NORMED)[:, 0]
        for y in np.argsort(-alike):
            if alike[y] < _ALIKE:
                break
            if all(abs(y - other) >= 14 for other, _ in column):
                column.append((int(y), _FLASHING))
        found.append(sorted(column))
    return found


def _items(img: np.ndarray, blocks: list[list[tuple[int, int]]]) -> None:
    """认出石榴和道具，把和它们重在一起的误认方块换掉。"""
    half = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    # 只比中间一条，左右各让一点
    for col in range(COLS):
        strip = half[:, col * 13 + 2:col * 13 + 11].copy()
        error = np.stack([cv2.matchTemplate(strip, tile, cv2.TM_SQDIFF, mask=mask).min(axis=1) / area for _, tile, mask, area in _ITEMS])
        which = error.argmin(axis=0)
        error = error.min(axis=0)
        for y in np.flatnonzero(error < _ITEM_ERROR ** 2):
            if error[y] > error[max(0, y - 4):y + 5].min():
                continue
            # 600 米往后的火焰背景和石榴一样红，但是一片平滑
            if half[y + 2:y + 12, col * 13 + 2:col * 13 + 11, 1].std() < _SMOOTH:
                continue
            # 真的道具周围露着背景（绿色分量很低）；裂开的硬块、狗头上冒的白底石榴气泡都不是。被刺挡住的那两边不算
            left, top = col * 13 + 1, max(0, y + 1)
            sides = half[y + 3:y + 10, [left, left + 10], 1].mean()
            ends = half[[top, min(top + 10, len(half) - 1)], left + 1:left + 10, 1].mean()
            y = int(y) * 2
            # 夹在两个刺块中间的石榴，两边是刺，上下贴着方块，露不出多少背景
            level = [next((b for b, k in blocks[side] if k in (_SPIKY, _FLASHING) and abs(b - y) < 8), None) for side in (col - 1, col + 1) if 0 <= side < COLS]
            flanked = len(level) == 2 and None not in level
            if min(sides, ends) > (60 if flanked else 34):
                continue
            kind = _ITEMS[which[y // 2]][0]
            if flanked:
                # 红块夹在刺中间也像石榴，但四角是亮红的，石榴四角是暗的背景
                y = level[0]
                rows = [max(0, y // 2 + 1), min(y // 2 + 10, len(half) - 1)]
                if half[rows][:, [col * 13 + 4, col * 13 + 8], 2].mean() > 170:
                    kind = RED
            blocks[col] = sorted([b for b in blocks[col] if abs(b[0] - y) >= 15] + [(y, kind)])


def _solid(cells: np.ndarray) -> np.ndarray:
    """哪些像素是不可破坏块的灰紫色。"""
    b, g, r = (cells[..., i] for i in range(3))
    b1 = b + 1
    return (r / b1 > 0.4) & (r / b1 < 0.8) & (g / b1 > 0.42) & (g / b1 < 0.7) & (b > 50) & (b < 145)


def _phase(img: np.ndarray, blocks: list[list[tuple[int, int]]]) -> int | None:
    """大多数方块都停在格子里，它们共同的纵向余数就是画面滚动的相位。"""
    rest = [y % CELL for column in blocks for y, k in column if k not in (POME, COIN, _GOLD) and 5 < y < 205]
    if not rest:
        # 600 米往后有的地方只剩不可破坏块，它们没有模板，看上下边在哪
        solid = _solid(img)
        for col in range(COLS):
            rows = np.flatnonzero(solid[:, col * CELL + 6:col * CELL + 20].mean(axis=1) > 0.5)
            for part in np.split(rows, np.flatnonzero(np.diff(rows) > 7) + 1):
                # 贴着画面上下边的被截断了；结算画面的面板也是这个颜色，但高度不是整格
                if len(part) and part[0] > 3 and part[-1] < 236 and (part[-1] + 1 - part[0] + 2) % CELL <= 2:
                    rest.append(int(part[0]) % CELL)
        if len(rest) < 2 or all(min((a - b) % CELL, (b - a) % CELL) > 1 for i, a in enumerate(rest) for b in rest[:i]):
            return None
    votes = np.bincount(rest, minlength=CELL).astype(float)
    return int((votes + 0.6 * np.roll(votes, 1) + 0.6 * np.roll(votes, -1)).argmax())


def _smooth(cell: np.ndarray) -> bool:
    """是不是一片平滑的背景。四边会混进一点邻块，只看中间。"""
    dy, dx = len(cell) // 5, cell.shape[1] // 5
    return cell[dy:len(cell) - dy, dx:cell.shape[1] - dx, 1].std() < _SMOOTH


def _pale(cell: np.ndarray) -> bool:
    """白方块是不是正在闪光、马上要消失：先后泛粉、泛黄、泛青，花纹变淡。别的颜色闪光时也长这样。"""
    if len(cell) < CELL:
        return False
    inner = cell[4:-4, 4:-4]
    more = (inner - _TILES[_KINDS.index(WHITE)][4:-4, 4:-4]).mean(axis=(0, 1))
    # 实拍：好好的白方块 99.9% 花纹起伏不低于 27，绿、红比样板亮不过 2.0、5.2
    return bool(inner[..., 2].std() < 25 or more[1] > 3 or more[2] > 7)


def _guess(cell: np.ndarray) -> int | None:
    """模板认不出的格子按颜色归类；返回 None 表示是正在消失的闪光。"""
    if _solid(cell).mean() > 0.62:
        return SOLID
    # 激光预告的红线压在不可破坏块正中，只看两边
    middle = cell.shape[1] // 2
    line = cell[:, middle - 1:middle + 2].reshape(-1, 3).mean(axis=0)
    if line[2] > 170 and line[1] < 90 and _solid(cell[:, [1, 2, 3, 4, -5, -4, -3, -2]]).mean() > 0.62:
        return SOLID
    mb, mg, mr = cell.reshape(-1, 3).mean(axis=0)
    if _smooth(cell) and mg <= 140:
        return EMPTY
    if 33 < mg < 85 and mr >= 95 and mb < 135 and mr > 0.95 * mb:
        return _CRACKED
    return None if mg > 140 else EMPTY


def read(frame: np.ndarray) -> Scene | None:
    """识别 FIELD 区域的一帧；一个方块都没有、对不上格子（过场、黑屏）时返回 None。"""
    small = cv2.resize(frame, _SIZE, interpolation=cv2.INTER_AREA)
    img = np.minimum(small.astype(np.float32) * _GAIN, 255)
    blocks = _match(img)
    _items(img, blocks)
    phase = _phase(img, blocks)
    if phase is None:
        return None
    offset = (phase - _TOP + CELL // 2) % CELL - CELL // 2
    shape = (ROWS + 1, COLS)
    kind, hits, fade, slide, spikes = (np.zeros(shape, np.uint8) for _ in range(5))
    kind[ROWS] = UNKNOWN
    seen = np.zeros(shape, bool)
    thorny = np.zeros(shape, np.uint8)
    gold = 0

    for col, column in enumerate(blocks):
        for y, k in column:
            place = (y - _TOP - offset) / CELL
            # 石榴和道具会上下浮动一点
            slack = 0.3 if k in (POME, COIN, _GOLD) else 0.14
            row = int(np.floor(place + slack))
            if not 0 <= row < ROWS:
                continue
            part = place - row
            if part > slack:
                slide[row, col] = 1 + min(5, round(part * 6))
                if row + 1 < ROWS:
                    seen[row + 1, col] = True
            seen[row, col] = True
            hits[row, col] = _HITS.get(k, 0)
            kind[row, col] = _PLAIN.get(k, k)
            gold += k == _GOLD
            if k == WHITE and part <= slack and _pale(img[y:y + CELL, col * CELL:(col + 1) * CELL]):
                fade[row, col] = 6
            if k == _FLASHING:
                thorny[row, col] = 2
            elif k == _SPIKY:
                spikes[row, col] = _spiked(img, y, col)
                thorny[row, col] = 1

    # 最后一个模板是刺块自己，露出来的面积够，不用再猜
    for row, col in zip(*np.nonzero(~seen[:ROWS])):
        y = _TOP + offset + row * CELL
        if y < -8:
            continue
        if y + CELL > 248:
            # 露出来的太少，看不清就当不知道
            kind[row, col] = UNKNOWN
            continue
        # 刺伸进来的格子，只看没被刺盖住的那半边
        left = col > 0 and spikes[row, col - 1] & RIGHT
        right = col < COLS - 1 and spikes[row, col + 1] & LEFT
        top = row > 0 and spikes[row - 1, col] & DOWN
        bottom = spikes[row + 1, col] & UP
        y0 = y + (0 if not top else 11 if bottom else 13)
        y1 = y + (CELL if not bottom else 15 if top else 13)
        x0 = col * CELL + (11 if left and right else 13 if left else 6 if col == 0 else 1)
        x1 = (col + 1) * CELL - (11 if left and right else 13 if right else 6 if col == COLS - 1 else 1)
        box = (max(0, y0), min(240, y1), x0, x1)
        if box[1] - box[0] < 4:
            kind[row, col] = UNKNOWN if row > HOME else EMPTY
            continue
        part = img[box[0]:box[1], box[2]:box[3]]
        cut = (slice(box[0] - y, box[1] - y), slice(box[2] - col * CELL, box[3] - col * CELL))
        # 被狗、气泡或刺盖住一部分的方块，过半像素对得上就算
        same = [(abs(part - tile[cut]).max(axis=2) < 40).mean() for tile in _TILES[:-1]]
        best = int(np.argmax(same))
        # 偏暗红的背景和硬块的底色也对得上过半
        if same[best] > 0.5 and not (_PLAIN.get(_KINDS[best], _KINDS[best]) == HARD and _smooth(part)):
            k = _KINDS[best]
            seen[row, col] = True
        elif left or right or top or bottom:
            k = EMPTY
        else:
            k = _guess(small[box[0]:box[1], box[2]:box[3]].astype(np.float32))
            # 露着深色背景的才是真的空着，狗、气泡挡着的说不准
            seen[row, col] = k == SOLID or k == EMPTY and small[box[0]:box[1], box[2]:box[3], 1].mean() < 40
        if k is None:
            kind[row, col], fade[row, col] = WHITE, 6
            continue
        kind[row, col] = _PLAIN.get(k, k)
        hits[row, col] = _HITS.get(k, 0)
        if k == WHITE and not (left or right or top or bottom) and _pale(img[max(0, y):y + CELL, col * CELL:(col + 1) * CELL]):
            fade[row, col] = 6
    pillars = np.array([_beam(small[:, c * CELL + 12:c * CELL + 15].mean(axis=1), small[:, [c * CELL + 4, c * CELL + 21]].mean(axis=1)) for c in range(COLS)])
    # 同一波是一起照的，照着的时候没有别的预告，只有光晕
    if not (pillars == 2).any():
        pillars[_threads(frame)] = 1
    bars = np.zeros(ROWS, int)
    for row in range(ROWS):
        y = _TOP + offset + row * CELL + 12
        if 8 <= y < 238:
            bars[row] = _beam(small[y:y + 3, 8:-8].mean(axis=0), small[[y - 8, min(y + 9, 239)], 8:-8].mean(axis=0))
    if not (bars == 2).any():
        bars[:] = _stripes(frame, offset)
    return Scene(kind, hits, fade, slide, spikes, -offset / CELL, seen, gold, thorny, pillars, bars, small, blocks)


def _threads(frame: np.ndarray) -> np.ndarray:
    """哪几列正中有激光预告的红线。刚出来时只有一两个像素宽，缩小了就看不见。"""
    half = cv2.resize(frame, _HALF, interpolation=cv2.INTER_AREA).astype(np.int16)
    middle = ((np.arange(COLS) + 0.5) * _HALF[0] / COLS).round().astype(int)
    line = half[:, middle[:, None] + (-1, 0, 1)]
    beside = half[:, middle[:, None] + (-6, 6), 1].min(axis=2)
    red = (beside - line[..., 1].min(axis=2) > 10) & (line[..., 2].max(axis=2) - line[..., 1].min(axis=2) > 40)
    # 实拍：没有线的列 99.9% 在 0.22 以下，出线 0.1 秒后都在 0.3 以上
    return red.mean(axis=0) > 0.3


def _stripes(frame: np.ndarray, offset: int) -> np.ndarray:
    """哪几行正中有横贯全场的激光预告红线。线是纯红的，红方块没有这么纯。"""
    half = cv2.resize(frame, _HALF, interpolation=cv2.INTER_AREA)[:, 10:-10]
    pure = ((half[..., 2] > 200) & (half[..., 1] < 45) & (half[..., 0] < 45)).mean(axis=1)
    middle = ((_TOP + offset + (np.arange(ROWS) + 0.5) * CELL) * _HALF[1] / _SIZE[1]).round().astype(int)
    # 实拍：没有线的时候最多 0.33，有线的都在 0.9 以上
    return np.pad(pure, 8)[8 + middle.clip(-4, _HALF[1] + 3)[:, None] + np.arange(-3, 4)].max(axis=1) > 0.6


def _beam(line: np.ndarray, rim: np.ndarray) -> int:
    """一条贯穿全场的线是不是激光。rim 是它两侧的颜色：照射时中间发白、两侧发青，成片消失的方块则全是白的。"""
    b, g, r = line[:, 0], line[:, 1], line[:, 2]
    if ((b > 200) & (g > 200)).mean() > 0.9 and (rim[:, 0] - rim[:, 2] > 40).mean() > 0.7:
        return 2
    red = ((r > 170) & (g < 90) & (b < 100)).mean() > 0.75
    return int(red and ((rim[:, 2] > 170) & (rim[:, 1] < 90)).mean() < 0.5)


def _rim(tile: np.ndarray, side: int) -> np.ndarray:
    """旁边那一格挨着刺块的 8 个像素宽的边，转成刺尖朝下。side 是这一格在刺块的哪边。"""
    if side == UP:
        return tile[-8:][::-1]
    if side == DOWN:
        return tile[:8]
    return (tile[:, -8:][:, ::-1] if side == LEFT else tile[:, :8]).transpose(1, 0, 2)


# 旁边是各种方块时，那条边上有刺、没刺各该是什么样：方块自己的颜色按比例留下一部分，再加上刺和阴影的颜色
_RIMS = {side: np.stack([[keep * _rim(tile, side) + tint for tile in _TILES[:5]] for keep, tint in zip(keeps, tints)])[:, :, :7]
         for side, keeps, tints in zip((LEFT, RIGHT, UP, DOWN), _tiles["spike_keep"].astype(np.float32), _tiles["spike_tint"].astype(np.float32))}


def _spiked(img: np.ndarray, y: int, col: int) -> int:
    """刺块哪几面伸着刺。每面三根蓝灰色的短刺，画在旁边方块的上面，位置固定，两侧有深色描边。"""
    x = col * CELL
    sides = 0
    for bit, area in ((UP, img[max(0, y - 8):max(0, y), x:x + CELL][::-1]), (DOWN, img[y + CELL:y + CELL + 8, x:x + CELL]),
                      (LEFT, img[y:y + CELL, max(0, x - 8):x].transpose(1, 0, 2)[::-1]),
                      (RIGHT, img[y:y + CELL, x + CELL:x + CELL + 8].transpose(1, 0, 2))):
        if area.shape[:2] != (8, CELL):
            continue
        b, g, r = (area[..., i] for i in range(3))
        steel = (b > g + 15) & (g > r - 5) & (b > 95) & (b < 235) & (g > 50) & (g < 185) & (r < 150)
        # 被碰过、快要弹出来的刺会发白
        steel |= (b > 200) & (g > 190) & (r > 170)
        dark = g < 80
        # 狗和碎屑常会挡掉一根。刺块顶上的冠饰也有三个尖，但比真的刺矮
        reach = 8 if bit == UP else 7
        if sum(steel[2:reach, c - 1:c + 2].any(axis=1).sum() > reach - 5 and dark[4:, c - 3:c - 1].any() and dark[4:, c + 2:c + 4].any() for c in (5, 13, 20)) >= 2:
            sides |= bit
            continue
        # 浅色方块上描边不够黑，拿那条边和有刺、没刺的样子比
        off = np.minimum(np.abs(area[:7] - _RIMS[bit]).max(axis=4), 60).mean(axis=(2, 3)).min(axis=1)
        if off[0] < min(off[1], _RIM_OFF):
            sides |= bit
    return sides


def find_dog(scene: Scene, guess: float | None) -> tuple[float | None, bool]:
    """狗的横坐标（格，第 0 列中心是 0，找不到是 None）和它是不是正闪着彩虹色（无敌）。

    guess 是上次的位置，只在它附近找；None 是全场找。"""
    band = scene.small[96:140].astype(np.int16)
    b, g, r = (band[..., i] for i in range(3))
    clear = np.ones(band.shape[:2], bool)
    for col, column in enumerate(scene.blocks):
        for y, _ in column:
            if y + CELL > 96:
                clear[max(0, y - 96):y + CELL - 96, col * CELL:(col + 1) * CELL] = False
    # 被刺挡住、不是靠模板认出来的方块，和正在消失的闪光
    for row, col in zip(*np.nonzero((scene.sure[:ROWS] | (scene.fade[:ROWS] > 0)) & ~np.isin(scene.kind[:ROWS], (EMPTY, POME, COIN)))):
        y = round(_TOP - 96 + (row - scene.scroll) * CELL)
        clear[max(0, y):max(0, y + CELL), col * CELL:(col + 1) * CELL] = False
    clear[:, :3] = False
    for col in np.flatnonzero(scene.pillars == 2):
        clear[:, col * CELL:(col + 1) * CELL] = False
    # 头上的气泡、挖碎的方块飘的碎屑是纯白，边缘发灰，和狗身一个颜色，连边缘一起排除
    clear &= cv2.dilate((band.min(axis=2) > 245).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    # 身子平时浅灰，能量低时发粉
    plain = _center(clear & (abs(b - g) <= 14) & (r - b >= -6) & (r - b <= 65) & (g >= 120) & (g <= 245), guess, 45)
    if plain is not None:
        return plain, False
    # 无敌时整个身子轮流染成各种颜色，都比背景亮得多
    tinted = _center(clear & (g >= 95) & (g <= 235) & (np.maximum(b, r) >= 140) & (band.min(axis=2) < 215), guess, 90)
    return tinted, tinted is not None


def _center(body: np.ndarray, guess: float | None, least: int) -> float | None:
    mass = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).sum(axis=0).astype(float)
    places = np.arange(mass.size) / CELL - 0.45
    if guess is None:
        guess = places[np.convolve(mass, np.ones(CELL - 5), "same").argmax()]
    mass[abs(places - guess) > 0.9] = 0
    if mass.sum() < least:
        return None
    # 再收窄到一只狗的宽度，旁边的碎屑不算
    guess = (mass * places).sum() / mass.sum()
    mass[abs(places - guess) > 0.6] = 0
    return float((mass * places).sum() / mass.sum())

"""Recognizes the Bizarre Brigade game picture: character, shop layout and key states. All
coordinates are reference coordinates at 1920×1080.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Active area of the game picture (left, top, right, bottom)
FIELD = (446, 24, 1476, 1052)
# Average distance from the cyan triangle above the head to the feet, for a character of normal size
FEET = 118
# Places in the shop relative to the bottom right corner of the carpet; all are where the
# character's feet should be
STANDS = ((-640, -150), (-423, -88), (-180, -150))
REFRESH = (-506, -296)
GATE = (-426, 120)


@dataclass(frozen=True)
class Point:
    x: float
    y: float


def field_of(img: np.ndarray) -> np.ndarray:
    """Cut the active area out of the full picture."""
    left, top, right, bottom = FIELD
    return img[top:bottom, left:right]


def player(field: np.ndarray, body: float) -> Point | None:
    """Locate the character's feet from the cyan triangle above the head. body is the size factor;
    the triangle scales with the body.
    """
    return _under_triangle(cv2.cvtColor(field, cv2.COLOR_BGR2HSV), body)


def _under_triangle(hsv: np.ndarray, body: float) -> Point | None:
    mask = cv2.inRange(hsv, (86, 150, 200), (94, 255, 255))
    # There is little cyan in the picture, so searching only the colored part is much faster
    left, top, width, height = cv2.boundingRect(mask)
    if not width:
        return None
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask[top : top + height, left : left + width])
    value = hsv[top : top + height, left : left + width, 2]
    best = None
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        # The cyan ball on a staff is filled more than the triangle
        shaped = 0.45 * w * h < area < 0.74 * w * h
        if shaped and 18 <= w / body <= 34 and 12 <= h / body <= 28 and (best is None or area > stats[best][4]):
            # The triangle is brighter than 250 everywhere. The liquid in the water bottle and
            # capsules happen to have similar shapes, but are only a bit over 200
            spot = np.s_[y : y + h, x : x + w]
            if np.median(value[spot][labels[spot] == i]) > 240:
                best = i
    if best is None:
        return None
    # The body keeps squashing and stretching, and with it the triangle gets flatter or taller and
    # closer to or farther from the feet. At normal size this is only a dozen pixels, and when popup
    # text cuts off part of the triangle,
    # using its proportions is worse; large bodies differ by fifty or sixty pixels, so there the
    # proportions are needed
    width, height = stats[best][2:4]
    feet = FEET * body if body < 2 else 2.0 * width + 3.3 * height
    return Point(FIELD[0] + left + centers[best][0], FIELD[1] + top + centers[best][1] + feet)


def rug_corner(field: np.ndarray) -> Point | None:
    """Bottom right corner of the shop carpet, which everything in the shop is located by."""
    mask = cv2.inRange(field, (124, 101, 68), (138, 115, 82))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    big = [i for i in range(1, count) if stats[i][4] > 15000]
    if not big:
        return None
    right = max(stats[i][0] + stats[i][2] for i in big)
    bottom = max(stats[i][1] + stats[i][3] for i in big)
    return Point(FIELD[0] + right, FIELD[1] + bottom)


# The health bar and coin/egg icons in the top left and the score in the top right cover the
# picture, so do not look for bullets, coins or drops there
HUD = ((40, 30, 310, 120), (40, 120, 120, 245), (800, 40, 985, 115))
# The boss's name, and the health bar below it with its border
BOSS_HUD = ((100, 930, 225, 965), (100, 966, 930, 990))
# Left and right ends of the middle of the score box, its top and bottom borders, and the background
# above and below the digits; the box exists only in battle
_SCORE_SPAN = (840, 945)
_SCORE_EDGES = ((49, 53), (106, 110))
_SCORE_INNER = ((58, 66), (94, 102))


def card_open(field: np.ndarray) -> bool:
    """When an info card pops up at the bottom, there is a purple bottom border in the lower middle
    of the picture.
    """
    b, g, r = (int(v) for v in field[979, 514])
    return b > 150 and 70 < r < 160 and g < 90


@dataclass(frozen=True)
class Scene:
    """One frame of battle. Coordinates are pixels relative to the top left of FIELD."""

    # The character's feet
    me: np.ndarray | None
    # Sample points covered by enemy bodies (N×2); merged groups and large bosses are filled by area
    threats: np.ndarray
    # Whether each sample point belongs to a large one such as a boss, which may suddenly charge
    heavy: np.ndarray
    # Centers of enemy bullets
    bullets: np.ndarray
    coins: np.ndarray
    hearts: np.ndarray
    eggs: np.ndarray
    chests: np.ndarray
    # Magnets: once picked up, all coins and drops on the map are pulled in
    magnets: np.ndarray
    # Candy. A fallen boss leaves one, and the coin inside is worth over a hundred
    candies: np.ndarray
    # Whether each sample point belongs to a cyan one-eyed enemy, which runs almost as fast as the
    # character
    swift: np.ndarray


def _blobs(mask: np.ndarray, low: int, high: int) -> list[tuple[int, int, int, int, int, float, float]]:
    if cv2.countNonZero(mask) < low:
        return []
    # Only consider the colored part. On the subsampled picture, 16-bit labels are faster than the
    # default
    left, top, width, height = cv2.boundingRect(mask)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask[top : top + height, left : left + width], ltype=cv2.CV_16U)
    stats[:, :2] += left, top
    return [
        (*map(int, stats[i]), left + float(centers[i][0]), top + float(centers[i][1]))
        for i in range(1, count)
        if low <= stats[i][4] <= high
    ]


def _seek(image: np.ndarray, half: np.ndarray, low: tuple, high: tuple, least: int) -> np.ndarray:
    """Pixels in the color range. half is a subsampled picture: if it does not have least pixels,
    the full picture need not be checked.
    """
    if 4 * cv2.countNonZero(cv2.inRange(half, low, high)) < 0.6 * least:
        return np.zeros(image.shape[:2], np.uint8)
    return cv2.inRange(image, low, high)


def _glow(hsv: np.ndarray) -> np.ndarray:
    """Color of enemy orbs: they pulse between red and rose, so the hue wraps around 0."""
    return cv2.inRange(hsv, (170, 110, 205), (180, 255, 255)) | cv2.inRange(hsv, (0, 110, 205), (4, 255, 255))


def _in_hud(x: float, y: float) -> bool:
    return any(left <= x <= right and top <= y <= bottom for left, top, right, bottom in HUD)


def _points(items: list[tuple[float, float]]) -> np.ndarray:
    return np.array(items, np.float32).reshape(-1, 2)


CELL = 12
# The green channel of enemy bodies is at most this share of blue
_MONSTER_GREEN = np.array([0.62 * blue + 1 for blue in range(256)], np.uint8)
# For poisoned enemies, the maximum of green and the minimum of red as shares of blue
_VENOM_GREEN, _VENOM_RED = (np.array([share * blue for blue in range(256)], np.uint8) for share in (0.42, 0.55))
# Only something with a solid part this many cells square is a large one
_HEAVY_CORE = np.ones((5, 5), np.uint8)


def _cells(mask: np.ndarray) -> np.ndarray:
    """Shrink to 12 pixels per cell, counting cells that are at least about half covered, which
    drops thin outlines and debris.
    """
    rows, columns = mask.shape[0] // CELL, mask.shape[1] // CELL
    # Cropping to whole cells first is much faster, and keeps cells from drifting toward the bottom
    # right
    whole = mask[: rows * CELL, : columns * CELL]
    return (cv2.resize(whole, (columns, rows), interpolation=cv2.INTER_AREA) > 110).astype(np.uint8)


def _lumps(cells: np.ndarray) -> np.ndarray:
    """Keep only the cells of large ones."""
    _, labels = cv2.connectedComponents(cells)
    return np.isin(labels, np.unique(labels[cv2.erode(cells, _HEAVY_CORE, borderValue=0) > 0])).astype(np.uint8)


def _chunks(cells: np.ndarray) -> np.ndarray:
    """Keep only solid pieces at least as large as a small enemy, dropping thin strips and stray
    cells.
    """
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(cells, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)))
    big = stats[:, cv2.CC_STAT_AREA] >= 6
    big[0] = False
    return big[labels].astype(np.uint8)


def _tailless(cells: np.ndarray, center: np.ndarray, reach: float) -> np.ndarray:
    """Remove the tail a black character swings outside its body: scraps smaller than a small enemy
    within reach of the body center.
    """
    _, labels, stats, centers = cv2.connectedComponentsWithStats(cells)
    tail = (stats[:, cv2.CC_STAT_AREA] <= 10) & (np.linalg.norm((centers + 0.5) * CELL - center, axis=1) < reach)
    return cells * ~tail[labels]


def companions(field: np.ndarray) -> np.ndarray:
    """Where the companions 盒壳 should run into are (N×2, body centers): the gambler and the level 2
    TV head are dark red, the TV head is orange, and the athlete is recognized by the headband.
    """
    half = cv2.cvtColor(field[::2, ::2], cv2.COLOR_BGR2HSV)
    red = cv2.inRange(half, (0, 120, 125), (3, 205, 200)) | cv2.inRange(half, (174, 120, 125), (180, 205, 200))
    # Joined yellow critical text has this color too, but is smaller than a TV head; the bright part
    # of the gambler's face has the color of the headband, but still marks the gambler
    orange, band = cv2.inRange(half, (14, 160, 150), (21, 215, 250)), cv2.inRange(half, (2, 135, 205), (8, 195, 245))
    # The boss's health bar is orange-red too
    for left, top, right, bottom in BOSS_HUD:
        for mask in (red, orange, band):
            mask[top // 2 : bottom // 2 + 1, left // 2 : right // 2 + 1] = 0
    found = []
    for mask, low, high in ((red, 350, 1500), (orange, 600, 1500), (band, 75, 500)):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        found += [(2 * cx, 2 * cy) for *_, cx, cy in _blobs(closed, low, high) if not _in_hud(2 * cx, 2 * cy)]
    return _points(found)


def scan(field: np.ndarray, body: float, *, black: bool = False, cyan: bool = False, feet: np.ndarray | None = None) -> Scene:
    """Recognize the character, enemies, bullets and drops in one frame of battle.

    body is the character's size factor, black and cyan tell whether the character itself is
    black or cyan, and feet is the estimated position of its feet, used when the triangle is
    hidden.
    """
    hsv = cv2.cvtColor(field, cv2.COLOR_BGR2HSV)
    marked = _under_triangle(hsv, body)
    me = None if marked is None else np.array([marked.x - FIELD[0], marked.y - FIELD[1]], np.float32)
    # Small enemies are (32, 16, 17) and reddish near explosions; bosses are pure black. At low
    # health the picture darkens around the edges, where the dark background has more green than
    # enemies and clearly more green than red
    blue, green, red = cv2.split(field)
    mob = cv2.compare(green, cv2.LUT(blue, _MONSTER_GREEN), cv2.CMP_LE) | cv2.compare(green, cv2.add(red, 2), cv2.CMP_LE)
    dark = _cells(cv2.inRange(field, (0, 0, 0), (40, 24, 44)) & mob)
    # Enemies flash all white when hit, stay light gray (about 187) and slowly return to black;
    # bosses are gray all along. White companions are warmer, with more red than blue.
    # The silver edges of chests, damage numbers and our own light dots are grayish white too, but
    # too thin and small to form an enemy
    pale = cv2.inRange(hsv, (0, 0, 0), (180, 26, 255)) & cv2.compare(cv2.add(blue, 3), red, cv2.CMP_GE)
    # Just before turning black again it goes from (56, 46, 44) to (34, 18, 21), while red-green or
    # blue-green differ more in the background and walls
    fading = cv2.inRange(cv2.subtract(blue, green), 3, 18) & cv2.inRange(cv2.absdiff(green, red), 0, 7)
    pale = _cells(pale | fading & cv2.inRange(blue, 34, 140))
    # The boss's name is white and the base of its health bar gray
    for left, top, right, bottom in BOSS_HUD:
        pale[top // CELL : bottom // CELL + 1, left // CELL : right // CELL + 1] = 0
    # The character also flashes white when healing, collecting something or getting hit; the bodies
    # of 凝视汪 and 猫骑士 have the color of small enemies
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
    # Cyan one-eyed enemies and purplish red flower enemies are not black, and poisoned enemies have
    # a purple tint. Dark walls are purplish too, but their green is half their blue
    small = field[::2, ::2]
    venom = _seek(field, small, (41, 0, 26), (95, 34, 80), 64)
    if venom.any():
        venom &= cv2.compare(green, cv2.LUT(blue, _VENOM_GREEN), cv2.CMP_LE) & cv2.compare(red, cv2.LUT(blue, _VENOM_RED), cv2.CMP_GE)
    venom = _cells(venom)
    # When a cyan enemy flashes white its color fades but the hue stays
    flash = _chunks(_cells(cv2.inRange(hsv, (85, 14, 150), (92, 115, 235))))
    if cyan and here is not None:
        # The shell of 绽壳 has the color of a cyan enemy flashing white. When kicking, it swings over
        # a hundred pixels away from the body center
        ys, xs = np.ogrid[: flash.shape[0], : flash.shape[1]]
        flash[np.hypot((xs + 0.5) * CELL - here[0], (ys + 0.5) * CELL - here[1] + 45 * body) < 110 * body] = 0
    teal = _cells(_seek(field, small, (80, 80, 0), (140, 140, 26), 64)) | flash
    plum = _cells(_seek(field, small, (45, 0, 65), (95, 28, 130), 64))
    # Merge pairs of cells to reduce the points steering has to calculate
    body, lump, quick = (
        cv2.dilate(m, np.ones((2, 2), np.uint8), anchor=(0, 0))[::2, ::2] > 0 for m in (dark | pale | heavy | teal | plum | venom, heavy, teal)
    )
    ys, xs = np.nonzero(body)
    threats = (np.stack([xs, ys], axis=1).astype(np.float32) * 2 + 1) * CELL

    # Most things are not in the picture, or a rough position from the subsampled picture is enough
    half = cv2.resize(hsv, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    bullets = []
    for left, top, w, h, *_ in _blobs(_glow(half), 40, 600):
        # Leave an extra margin outside the box and measure again on the full picture
        y, x = max(0, 2 * top - 3), max(0, 2 * left - 3)
        box = slice(y, y + 2 * h + 6), slice(x, x + 2 * w + 6)
        glow = _glow(hsv[box])
        for _, _, w, h, area, cx, cy in _blobs(glow, 180, 2200):
            if 16 <= w <= 60 and 16 <= h <= 60 and 0.6 < w / h < 1.6 and not _in_hud(x + cx, y + cy):
                # Orbs have a whitish center and a deep red ring; pink hair and patterns on
                # companions lack that ring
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
    # A silver band across a crate divides it in two. Now and then the crate hops and the band is 14
    # pixels high, which must be bridged to join it into one
    wood = _seek(hsv, half, (10, 150, 130), (17, 225, 215), 350)
    closed = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, np.ones((19, 5), np.uint8)) if wood.any() else wood
    chests = []
    for x, y, w, h, area, cx, cy in _blobs(closed, 700, 5000):
        if 40 <= w <= 110 and 22 <= h <= 90 and not _in_hud(cx, cy):
            # The faces of pirates and robots have wood color and silver too, but no silver band
            # from left to right
            silver = cv2.inRange(hsv[y : y + h, x : x + w], (0, 0, 140), (180, 45, 255))
            if np.count_nonzero(np.count_nonzero(silver, axis=1) >= 0.85 * w) >= 5:
                chests.append((cx, cy))
    return Scene(
        me, threats, lump[ys, xs], _points(bullets), _points(coins), _points(hearts), _points(eggs), _points(chests),
        *_rare(half), quick[ys, xs],
    )


def _rare(half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions of magnets and candy. half is the HSV picture sampled at every other pixel. Usually
    there are none, so count pixels first and look closer only if there are some.
    """
    # A magnet is a horseshoe with a red left and a blue right leg 15 cells apart: shift blue to the
    # left, and where it overlaps red is the left leg
    red = cv2.inRange(half, (174, 200, 160), (180, 255, 245)) | cv2.inRange(half, (0, 200, 160), (3, 255, 245))
    blue = cv2.inRange(half, (101, 180, 190), (108, 255, 255))
    foot = red[:, :-15] & blue[:, 15:]
    magnets = []
    if cv2.countNonZero(foot) > 15:
        magnets = [(2 * cx + 15, 2 * cy) for *_, cx, cy in _blobs(foot, 16, 80)]
    # Candy has light pink and magenta stripes; reddish pink companions have only one of the two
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
    """Share of the boss's health left, or None without a boss. The bar is at the bottom of the
    picture, orange-red for what is left and dark gray for what is lost; the black of enemies is
    bluish.

    Enemies and the character can cover the bar at the bottom, up to half of it on a real
    machine; without a boss, less than a quarter happens to have the same color.
    """
    b, g, r = cv2.split(field[976:981, 104:926].astype(np.int16))
    gray = (abs(b - g) < 7) & (abs(r - g) < 7) & (g > 26) & (g < 44)
    red = (r > 150) & (b < 90)
    seen = (red | gray).mean()
    return float(red.mean() / seen) if seen > 0.36 else None


def boss_spot(field: np.ndarray) -> np.ndarray | None:
    """Center of the boss's body. Only bosses are pure black, while enemies are bluish black; it
    cannot be recognized while flashing white or mostly covered by enemies.
    """
    black = cv2.inRange(field[::4, ::4], (0, 0, 0), (8, 8, 8))
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((6, 6), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(black)
    if len(stats) == 1:
        return None
    big = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    return centers[big] * 4 if stats[big, cv2.CC_STAT_AREA] > 300 else None


def health(field: np.ndarray) -> float:
    """Share of the health bar in the top left that is left, from a row of pixels above the digits.
    The bar is 170 pixels long and the portrait covers its left 20, so 0.12 is the lowest visible
    value.
    """
    row = field[60, 100:300]
    return min(1.0, (float(((row[:, 2] > 170) & (row[:, 1] < 80)).sum()) + 20) / 170)


def fighting(field: np.ndarray) -> bool:
    """A dark score box with a purple border in the top right means a battle is running; the
    character screen has a similar background but no purple border.

    The box is translucent and strong effects shine through, so look at both borders and the
    whole background around the digits instead of single points.
    """
    left, right = _SCORE_SPAN
    b, g, r = cv2.split(np.concatenate([field[y0:y1, left:right] for y0, y1 in _SCORE_EDGES]).astype(np.int16))
    if ((b - g > 50) & (r - g > 15) & (b > 110)).mean() < 0.5:
        return False
    b, g, r = cv2.split(np.concatenate([field[y0:y1, left:right] for y0, y1 in _SCORE_INNER]))
    return bool(((b < 100) & (g < 95) & (r < 65)).mean() > 0.8)

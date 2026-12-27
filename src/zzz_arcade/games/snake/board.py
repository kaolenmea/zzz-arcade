"""Recognizes the Snake Duel field. Coordinates are (column, row) with cell centers at integers and
the origin in the top left.
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass, field
from math import ceil, floor

import cv2
import numpy as np

COLS, ROWS = 29, 25
FIELD = (480, 196, 1440, 1032)
# First cell center in FIELD and the cell pitch, in client pixels at 1920×1080
_X, _Y = 21.5, 23.5
_CW, _CH = 32.7, 32.9
Cell = tuple[int, int]
DIRECTIONS = {"w": (0, -1), "d": (1, 0), "s": (0, 1), "a": (-1, 0)}
_OFFSETS = np.arange(-10, 11, 5)
_SX = np.rint(_X + _CW * np.arange(COLS)[None, :, None, None] + _OFFSETS).astype(int)
_SY = np.rint(_Y + _CH * np.arange(ROWS)[:, None, None, None] + _OFFSETS[:, None]).astype(int)
# Light and dark pattern of a gray block's four slopes on 5×5 sample points, normalized for
# correlation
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
        """Plan the next turn right after leaving a cell center, keeping about a tenth of a cell for
        position errors.
        """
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
    # Heads of enemy snakes still alive; one frame is not reliable, so tracking across frames fills
    # them in
    heads: list[Head] = field(default_factory=list, kw_only=True)
    # Color family and shade of each enemy cell, larger is closer to the head; used for tracking
    # across frames
    shades: dict[Cell, tuple[str, float]] = field(default_factory=dict)
    # Cells hidden by popup text, whose content is unclear
    covered: set[Cell] = field(default_factory=set)
    # Centers of spike mines, each two cells square
    mines: list[tuple[float, float]] = field(default_factory=list)
    # Marks the visible empty floor pixel by pixel
    ground: np.ndarray = field(default_factory=lambda: np.zeros((830, 960), np.uint8))


class Statics:
    """Check beans, items and obstacles across frames to drop explosion debris, which is often taken
    for beans and can cover spikes so that a path seems to open.

    Nothing moves except the spike mines of the third wave, which move in a straight line at
    constant speed.
    """

    # Debris or popup text never covers an obstacle for longer than this (seconds)
    KEEP = 1.2

    def __init__(self) -> None:
        self._food: dict[Cell, str] = {}
        # (time, column, row) of each mine during the last second
        self._mines: list[list[tuple[float, float, float]]] = []
        # Obstacle cell -> (times seen, last time seen)
        self._walls: dict[Cell, tuple[int, float]] = {}

    def settle(self, view: View, now: float) -> None:
        """Food counts after being seen twice in a row; an obstacle seen twice still counts while
        briefly hidden.
        """
        food = dict.fromkeys(view.beans, "豆") | view.items
        # Outlines of popup text are often taken for obstacles; real obstacles were seen before the
        # text appeared.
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
        """Cells a moving mine will cover during the next two seconds."""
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
            # The center is measured to about 0.1 cell, so readings too close together give no
            # usable speed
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
    """Find the pair of white eyes and use their distance to the edge of the head to tell the two
    directions of an axis apart.
    """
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
            # In rainbow state the head changes color and the eyes become slashes farther apart. The
            # white glow of boosting and the blue glow of a nearby ice snake turn a red head pink,
            # with the same eye distance.
            wide = max(dx, dy) >= 15
            rainbow = bool(h > 17 and not (h >= 175 and s < 110) and (wide or h < 170))
            if s < 38 or value < 221:
                continue
            if rainbow and (not wide or s < 80 or value < 244):
                continue
            # Score popups (+XXXX) have far more white pixels around them than a lone pair of eyes:
            # filter them out and prefer the cleanest, most symmetric pair.
            white_px = int(cv2.countNonZero(white[max(0, v - 12):v + 13, max(0, u - 25):u + 26]))
            if white_px >= 220:
                continue
            # The centroid of the eyes is about 14 pixels from the front edge and about 3.5 pixels
            # from the cell center.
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
    """The eyes of a rainbow head are two slashes, with a different pattern for each of the four
    directions. Positive kernel values are the slashes, negative ones the surroundings that
    should not be white.
    """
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
    """In rainbow state, sparkles and popup text often merge with the eyes. Near cell, use the slash
    pattern to find a head facing one of keys.
    """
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
    """When eating sideways, popup text covers the eyes; find the dark front edge of the orange head
    above and below the text. own is the player's body.
    """
    x, y = cell
    dx, _ = DIRECTIONS[key]
    # Look about one and a half cells ahead of the last decision center, and accept only a front
    # edge that has passed it.
    cx, cy = round(_X + _CW * x), round(_Y + _CH * y)
    cols = cx + dx * np.arange(10, 65)
    cols = cols[(cols >= 0) & (cols < hsv.shape[1])]
    rows = cy + np.array([-16, -15, -14, 14, 15, 16])
    h, s, v = hsv[rows[:, None], cols].transpose(2, 0, 1)
    red = ((h <= 13) | (h >= 176)) & (s >= 65) & (v >= 190)
    # When turning back along another row of the own body, edge samples land on that row and take
    # the end of the body for the front edge, so that side is not reliable.
    ahead = np.round((cols - _X) / _CW).astype(int).tolist()
    red[:3] &= [(c, y - 1) not in own for c in ahead]
    red[3:] &= [(c, y + 1) not in own for c in ahead]
    # At least 9 consecutive orange samples in the window, immediately followed by two dark border
    # pixels.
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
    """An enemy snake is a continuous gradient from head to tail. Average only body pixels, so a
    head between two cells does not pick up the background.
    """
    shades: dict[Cell, tuple[str, float]] = {}
    for name, cells, mask in families:
        count = np.maximum(mask.sum(2), 1)
        hue = (h * mask).sum(2) / count
        # Purple, red and gold heads are the most saturated, dark blue heads the darkest and ice
        # heads the whitest.
        shade = ((v if name == "深蓝" else s) * mask).sum(2) / count
        if name in {"深蓝", "冰"}:
            shade = -shade
        for x, y in cells:
            kind = "粉" if name == "紫" and hue[y, x] >= 133 else name
            shades[x, y] = (kind, float(shade[y, x]))
    return shades


def _gems(hsv: np.ndarray) -> set[Cell]:
    """Cyan gems move across cells. Sample by outline instead of fixed cell centers, and require a
    dark border.
    """
    mask = cv2.inRange(hsv, (81, 80, 200), (89, 255, 255))
    gems = set()
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (14 <= w <= 35 and 13 <= h <= 34):
            continue
        # Magic beans also have a cyan halo, but are gold inside.
        if not mask[y + h // 2, x + w // 2] or cv2.contourArea(contour) < w * h * 0.3:
            continue
        rim = hsv[max(0, y - 5):y + h + 5, max(0, x - 5):x + w + 5, 2]
        if np.count_nonzero(rim < 160) >= 40:
            gems.add((round((x + w / 2 - _X) / _CW), round((y + h / 2 - _Y) / _CH)))
    return gems


# The border of a snake reaches a few pixels into the neighboring empty cell, differently in each
# direction
_EDGE = {"w": 4, "a": 5, "s": 6, "d": 5}


def reach(ground: np.ndarray, cell: Cell, key: str) -> float:
    """How deep (in cells) the front of a snake moving in direction key has entered cell; 1 if no
    empty floor is visible in the cell.
    """
    dx, dy = DIRECTIONS[key]
    x, y = round(_X + _CW * cell[0]), round(_Y + _CH * cell[1])
    # Three parallel lines along the direction of travel, all starting from the edge where cell is
    # entered
    lines = ground[y - 7 : y + 8 : 7, x - 16 : x + 17] if dx else ground[y - 16 : y + 17, x - 7 : x + 8 : 7].T
    lines = lines[:, :: dx + dy] > 0
    clear = lines[:, :-2] & lines[:, 1:-1] & lines[:, 2:]
    if not clear.any(1).all():
        return 1.0
    return max(0.0, (float(np.median(clear.argmax(1))) - _EDGE[key]) / 33)


def _mines(hsv: np.ndarray) -> list[tuple[float, float]]:
    """Spike mines are dark red balls about two cells wide."""
    red = cv2.inRange(hsv, (165, 90, 110), (179, 255, 235)) | cv2.inRange(hsv, (0, 90, 110), (6, 255, 235))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mines = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(red)[2][1:]:
        if 34 <= w <= 75 and 34 <= h <= 75 and area > 900:
            # The highlight at the top of the ball is outside the dark red range, so the measured
            # center is 0.2 cells too low
            mines.append(((x + w / 2 - _X) / _CW, (y + h / 2 - _Y) / _CH - 0.2))
    return mines


def _bomb(hsv: np.ndarray) -> tuple[float, float] | None:
    """The clear ball keeps changing color; locate it by the relative position of the arc of light
    in its top left and the bright spot below.
    """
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
            # Exclude the slanted eyes and sparkles of rainbow heads; the ball has no dark snake
            # border inside.
            core = hsv[max(0, v - 21):v + 22, max(0, u - 21):u + 22, 2]
            if np.count_nonzero(core < 160) <= 50:
                return (u - _X) / _CW, (v - _Y) / _CH
    return None


def read_board(hsv: np.ndarray, head: Head, *, tracked: set[Cell] | None = None) -> View:
    """Sample 5×5 points in each cell. When the white glow of boosting passes, the saturation of the
    orange-red body drops to about 55.
    """
    samples = hsv[_SY, _SX].reshape(ROWS, COLS, -1, 3)
    h, s, v = samples.transpose(3, 0, 1, 2)
    glow = ((h >= 175) | (h <= 1)) & (s < 110)
    # The halo of a magic bean tints a red snake on top of it orange-red, but its saturation stays
    # near the maximum; the player's body never exceeds 230 in this range of hues.
    lit_red = (h >= 2) & (h <= 8) & (s >= 240)
    red = (((h >= 2) & (h <= 17) & ~lit_red) | glow) & (s >= 40) & (v >= 222)
    crimson = ((((h >= 156) | (h <= 1)) & (s >= 110)) | lit_red) & (v >= 222)
    spike = ((h >= 172) | (h <= 4)) & (s >= 60) & (v >= 125) & (v <= 220)
    # The halo of the clear ball makes a purple snake look whitish
    purple = (h >= 110) & (h <= 155) & (((s >= 90) & (v >= 190)) | ((h >= 112) & (s >= 70) & (v >= 225) & (v < 250)))
    yellow = (h >= 18) & (h <= 32) & (s >= 238) & (v >= 242)
    body = _cells(red.sum(2) >= 13)
    if head.rainbow:
        if tracked:
            # When the ordered path of the own body is known, remove it directly, so a rainbow glow
            # touching an enemy does not get the enemy deleted
            body = set(tracked)
        else:
            # Rainbow segments all have different colors: start from the midpoint of the eyes and
            # take the connected area inside the dark border.
            dx, dy = DIRECTIONS[head.key]
            sx = min(max(round(head.x * _CW + _X + 3.5 * dx), 0), hsv.shape[1] - 1)
            sy = min(max(round(head.y * _CH + _Y + 3.5 * dy), 0), hsv.shape[0] - 1)
            light = cv2.inRange(hsv, (0, 38, 244), (179, 255, 255))
            cv2.floodFill(light, None, (sx, sy), 128)
            body = _cells((light[_SY, _SX] == 128).sum((2, 3)) >= 13)
    purple_cells = _cells(purple.sum(2) >= 6) - body
    crimson_cells = _cells(crimson.sum(2) >= 6) - body
    # The halo of the clear ball strongly lowers a gold snake's saturation. A gold snake fills the
    # whole cell, while a magic bean covers only the diamond in the center.
    lit_gold = (h >= 26) & (h <= 33) & (s >= 100) & (v >= 235)
    yellow_cells = _cells((yellow.sum(2) >= 6) | (lit_gold.sum(2) >= 15)) - body
    # From the second wave on there are long dark blue snakes (darkest head, purplish hue) and light
    # blue snakes (head almost white).
    navy = (h >= 106) & (h <= 150) & (s >= 80) & (s <= 170) & (v >= 45) & (v <= 120)
    # An ice snake next to a red one looks more purple and paler.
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
        # The ball is a bit larger than a cell. What is below it is hidden and shows the ball's
        # color; the ring around it is washed out by the halo, so empty floor cannot be recognized
        # there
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
    # Gray blocks change color when lit by a nearby ice snake or rainbow, but the pattern of their
    # four slopes stays. If the color is still grayish, accept a slightly weaker match.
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
    # Popup text is white; the content of the cells it covers is unclear
    covered = _cells(((s < 45) & (v >= 235)).sum(2) >= 3) | hidden
    ground = cv2.inRange(hsv, (84, 105, 165), (97, 255, 255))
    return View(head, body, enemies, beans, items, obstacles, shades, covered, _mines(hsv) if spikes else [], ground)


def rainbow_segment(hsv: np.ndarray, cell: Cell) -> bool:
    """All colors of the rainbow body are bright. Only check within cells already traveled whether
    the last segment is still there.
    """
    x, y = cell
    samples = hsv[_SY[y, 0], _SX[0, x]]
    return bool(np.count_nonzero((samples[..., 2] >= 250) & (samples[..., 1] > 65)) >= 12)


def see(img: np.ndarray) -> View | None:
    """Recognize a screenshot of FIELD (BGR)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    head = find_head(hsv)
    if head is None:
        return None
    return read_board(hsv, head)


def ended(hsv: np.ndarray) -> bool:
    """The two rows of large light GAME OVER letters, or a field that has already turned black."""
    center = hsv[295:520:5, 200:760:5]
    letters = (center[..., 1] < 65) & (center[..., 2] > 175)
    return letters.mean() > 0.35 or hsv[::20, ::20, 2].mean() < 145

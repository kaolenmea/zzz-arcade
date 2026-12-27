"""Reads the positions of blocks, spikes, items and the hound from the game picture.

The field has 7 columns of 117-pixel cells and scrolls with the hound, which always stands in the
5th row (counting from 1) when at rest. Recognition runs on a picture scaled down to 26 pixels
per cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FIELD = (449, 0, 1268, 1080)
COLS, ROWS = 7, 9
# The row the hound stands in at rest
HOME = 4
CELL = 26

EMPTY, RED, PURPLE, BLUE, WHITE, HARD, SOLID, POME, COIN, UNKNOWN = range(10)
LEFT, RIGHT, UP, DOWN = 1, 2, 4, 8
# y coordinate of the top of the first row in the scaled picture, at rest
_TOP = 3
_HALF = 410, 540
_SIZE = (COLS * CELL, 240)
# _FLASHING is a spike block flashing before its spikes come out, or partly hidden by debris
_CRACKED, _SPIKY, _GOLD, _DRY, _FLASHING = 10, 11, 12, 13, 14

# How many more hits the two cracked stages of a hard block (small flame, flame out) need
_HITS = {HARD: 5, _CRACKED: 4, _DRY: 2}
_PLAIN = {_CRACKED: HARD, _DRY: HARD, _SPIKY: SOLID, _FLASHING: SOLID, _GOLD: COIN}

_tiles = np.load(Path(__file__).with_name("tiles.npz"))
_GAIN = _tiles["gain"][None, :, None]
_KINDS = (RED, PURPLE, BLUE, WHITE, HARD, _CRACKED, _DRY, UNKNOWN, _SPIKY)
_TILES = [_tiles[name].astype(np.float32) for name in "RPBWHhdCS"]
# The color behind pomegranates and items changes and neighboring spikes cover their edges, so
# compare only inside the outline. O, Q and q are the three looks of a flashing pomegranate, I is a
# silver coin, G and g are gold coins.
# For speed, items are compared on a picture scaled down by half again
_ITEMS = []
for _name, _kind, _outline in (("O", POME, "maskpome"), ("Q", POME, "maskpome"), ("q", POME, "maskpome"),
                               ("I", COIN, "maskcoin"), ("G", _GOLD, "maskcoin"), ("g", _GOLD, "maskcoin")):
    _mask = np.repeat(_tiles[_outline][::2, 6:20:2].astype(np.float32)[..., None], 3, axis=2)
    _ITEMS.append((_kind, cv2.resize(_tiles[_name], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)[:, 3:10].astype(np.float32), _mask, _mask.sum()))
# Below this variation of the green channel it is background (under 9 in real recordings;
# pomegranates, items and cracked hard blocks are all above 20)
_SMOOTH = 15
# This correlation with a spike block template makes it a spike block: flashing ones reach 0.45 to
# 0.9, and 99.9% of other cells stay below 0.52
_ALIKE = 0.6
_ITEM_ERROR = 45
# Largest average difference per pixel between the edge next to a spike block and the template
_RIM_OFF = 28


@dataclass
class Scene:
    kind: np.ndarray
    hits: np.ndarray
    fade: np.ndarray
    # Falling blocks: 0 is not falling, 1..6 is how many parts of the way to the next cell are done
    slide: np.ndarray
    # Which sides of the cell spikes reach in from
    spikes: np.ndarray
    # How many cells the picture has scrolled compared with being at rest; about 0 when the hound
    # stands still
    scroll: float
    # Cells recognized by template; the rest are guessed by color, which can include the hound's own
    # colors
    sure: np.ndarray
    gold: int
    # Which cells are spike blocks: 1 seen clearly, 2 flashing or partly hidden so the spiked sides
    # are unclear
    thorny: np.ndarray
    # Laser of each column and row: 0 none, 1 red warning line, 2 firing
    pillars: np.ndarray
    bars: np.ndarray
    small: np.ndarray
    blocks: list[list[tuple[int, int]]]


def _match(img: np.ndarray) -> list[list[tuple[int, int]]]:
    """Blocks recognized in each column as [(y of the top edge, kind)], not necessarily aligned to
    cells.
    """
    found = []
    for col in range(COLS):
        # The frame of the field covers the outermost few pixels on both sides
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
        # Before the spikes come out the whole block turns white: the colors no longer match, but
        # the light and dark pattern stays
        alike = cv2.matchTemplate(strip, _TILES[-1][:, a:b].copy(), cv2.TM_CCOEFF_NORMED)[:, 0]
        for y in np.argsort(-alike):
            if alike[y] < _ALIKE:
                break
            if all(abs(y - other) >= 14 for other, _ in column):
                column.append((int(y), _FLASHING))
        found.append(sorted(column))
    return found


def _items(img: np.ndarray, blocks: list[list[tuple[int, int]]]) -> None:
    """Recognize pomegranates and items, replacing blocks wrongly recognized in the same place."""
    half = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    # Compare only the strip in the middle, with a little tolerance left and right
    for col in range(COLS):
        strip = half[:, col * 13 + 2:col * 13 + 11].copy()
        error = np.stack([cv2.matchTemplate(strip, tile, cv2.TM_SQDIFF, mask=mask).min(axis=1) / area for _, tile, mask, area in _ITEMS])
        which = error.argmin(axis=0)
        error = error.min(axis=0)
        for y in np.flatnonzero(error < _ITEM_ERROR ** 2):
            if error[y] > error[max(0, y - 4):y + 5].min():
                continue
            # From 600 m on, the fiery background is as red as a pomegranate, but smooth
            if half[y + 2:y + 12, col * 13 + 2:col * 13 + 11, 1].std() < _SMOOTH:
                continue
            # Real items have background (very low green) showing around them, unlike cracked hard
            # blocks and the white pomegranate bubble above the hound's head. Sides covered by
            # spikes do not count
            left, top = col * 13 + 1, max(0, y + 1)
            sides = half[y + 3:y + 10, [left, left + 10], 1].mean()
            ends = half[[top, min(top + 10, len(half) - 1)], left + 1:left + 10, 1].mean()
            y = int(y) * 2
            # A pomegranate between two spike blocks has spikes on both sides and blocks above and
            # below, so little background shows
            level = [next((b for b, k in blocks[side] if k in (_SPIKY, _FLASHING) and abs(b - y) < 8), None) for side in (col - 1, col + 1) if 0 <= side < COLS]
            flanked = len(level) == 2 and None not in level
            if min(sides, ends) > (60 if flanked else 34):
                continue
            kind = _ITEMS[which[y // 2]][0]
            if flanked:
                # A red block between spikes also looks like a pomegranate, but its corners are
                # bright red, while a pomegranate has dark background in the corners
                y = level[0]
                rows = [max(0, y // 2 + 1), min(y // 2 + 10, len(half) - 1)]
                if half[rows][:, [col * 13 + 4, col * 13 + 8], 2].mean() > 170:
                    kind = RED
            blocks[col] = sorted([b for b in blocks[col] if abs(b[0] - y) >= 15] + [(y, kind)])


def _solid(cells: np.ndarray) -> np.ndarray:
    """Which pixels have the grayish purple of unbreakable blocks."""
    b, g, r = (cells[..., i] for i in range(3))
    b1 = b + 1
    return (r / b1 > 0.4) & (r / b1 < 0.8) & (g / b1 > 0.42) & (g / b1 < 0.7) & (b > 50) & (b < 145)


def _phase(img: np.ndarray, blocks: list[list[tuple[int, int]]]) -> int | None:
    """Most blocks rest in their cells, so the vertical remainder they share is the phase of the
    scrolling.
    """
    rest = [y % CELL for column in blocks for y, k in column if k not in (POME, COIN, _GOLD) and 5 < y < 205]
    if not rest:
        # From 600 m on, some places have only unbreakable blocks, which have no template, so look
        # at where their top and bottom edges are
        solid = _solid(img)
        for col in range(COLS):
            rows = np.flatnonzero(solid[:, col * CELL + 6:col * CELL + 20].mean(axis=1) > 0.5)
            for part in np.split(rows, np.flatnonzero(np.diff(rows) > 7) + 1):
                # Blocks touching the top or bottom of the picture are cut off. The panel of the
                # results screen has this color too, but its height is not a whole number of cells
                if len(part) and part[0] > 3 and part[-1] < 236 and (part[-1] + 1 - part[0] + 2) % CELL <= 2:
                    rest.append(int(part[0]) % CELL)
        if len(rest) < 2 or all(min((a - b) % CELL, (b - a) % CELL) > 1 for i, a in enumerate(rest) for b in rest[:i]):
            return None
    votes = np.bincount(rest, minlength=CELL).astype(float)
    return int((votes + 0.6 * np.roll(votes, 1) + 0.6 * np.roll(votes, -1)).argmax())


def _smooth(cell: np.ndarray) -> bool:
    """Whether this is smooth background. The edges can include a bit of the neighbors, so look at
    the middle only.
    """
    dy, dx = len(cell) // 5, cell.shape[1] // 5
    return cell[dy:len(cell) - dy, dx:cell.shape[1] - dx, 1].std() < _SMOOTH


def _pale(cell: np.ndarray) -> bool:
    """Whether a white block is flashing and about to disappear: it turns pinkish, yellowish and
    cyanish in turn, and its pattern fades. Other colors look like this too when flashing.
    """
    if len(cell) < CELL:
        return False
    inner = cell[4:-4, 4:-4]
    more = (inner - _TILES[_KINDS.index(WHITE)][4:-4, 4:-4]).mean(axis=(0, 1))
    # In real recordings, 99.9% of intact white blocks have a pattern variation of at least 27, with
    # green and red at most 2.0 and 5.2 brighter than the sample
    return bool(inner[..., 2].std() < 25 or more[1] > 3 or more[2] > 7)


def _guess(cell: np.ndarray) -> int | None:
    """Classify cells no template matches by color; None means a flash that is disappearing."""
    if _solid(cell).mean() > 0.62:
        return SOLID
    # The red warning line of a laser runs through the middle of unbreakable blocks, so look at the
    # sides only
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
    """Recognize one frame of the FIELD area; return None if there is no block at all or the cells
    do not line up (transitions, black screen).
    """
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
            # Pomegranates and items bob up and down a little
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

    # The last template is the spike block itself; if enough of it shows, there is no need to guess
    for row, col in zip(*np.nonzero(~seen[:ROWS])):
        y = _TOP + offset + row * CELL
        if y < -8:
            continue
        if y + CELL > 248:
            # Too little shows to be sure, so treat it as unknown
            kind[row, col] = UNKNOWN
            continue
        # In cells that spikes reach into, look only at the half they do not cover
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
        # Blocks partly covered by the hound, bubbles or spikes count if more than half of the
        # pixels match
        same = [(abs(part - tile[cut]).max(axis=2) < 40).mean() for tile in _TILES[:-1]]
        best = int(np.argmax(same))
        # A dark red background and the base color of hard blocks can match more than half as well
        if same[best] > 0.5 and not (_PLAIN.get(_KINDS[best], _KINDS[best]) == HARD and _smooth(part)):
            k = _KINDS[best]
            seen[row, col] = True
        elif left or right or top or bottom:
            k = EMPTY
        else:
            k = _guess(small[box[0]:box[1], box[2]:box[3]].astype(np.float32))
            # Only visible dark background is really empty; behind the hound or bubbles it is
            # unknown
            seen[row, col] = k == SOLID or k == EMPTY and small[box[0]:box[1], box[2]:box[3], 1].mean() < 40
        if k is None:
            kind[row, col], fade[row, col] = WHITE, 6
            continue
        kind[row, col] = _PLAIN.get(k, k)
        hits[row, col] = _HITS.get(k, 0)
        if k == WHITE and not (left or right or top or bottom) and _pale(img[max(0, y):y + CELL, col * CELL:(col + 1) * CELL]):
            fade[row, col] = 6
    pillars = np.array([_beam(small[:, c * CELL + 12:c * CELL + 15].mean(axis=1), small[:, [c * CELL + 4, c * CELL + 21]].mean(axis=1)) for c in range(COLS)])
    # Lasers of one wave fire together, and while they fire there are no other warnings, only their
    # glow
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
    """Which columns have the red warning line of a laser in the middle. At first it is only one or
    two pixels wide and invisible when scaled down.
    """
    half = cv2.resize(frame, _HALF, interpolation=cv2.INTER_AREA).astype(np.int16)
    middle = ((np.arange(COLS) + 0.5) * _HALF[0] / COLS).round().astype(int)
    line = half[:, middle[:, None] + (-1, 0, 1)]
    beside = half[:, middle[:, None] + (-6, 6), 1].min(axis=2)
    red = (beside - line[..., 1].min(axis=2) > 10) & (line[..., 2].max(axis=2) - line[..., 1].min(axis=2) > 40)
    # In real recordings 99.9% of columns without a line stay below 0.22, and all are above 0.3
    # within 0.1 s of a line appearing
    return red.mean(axis=0) > 0.3


def _stripes(frame: np.ndarray, offset: int) -> np.ndarray:
    """Which rows have a red warning line across the whole field in the middle. The line is pure
    red, purer than any red block.
    """
    half = cv2.resize(frame, _HALF, interpolation=cv2.INTER_AREA)[:, 10:-10]
    pure = ((half[..., 2] > 200) & (half[..., 1] < 45) & (half[..., 0] < 45)).mean(axis=1)
    middle = ((_TOP + offset + (np.arange(ROWS) + 0.5) * CELL) * _HALF[1] / _SIZE[1]).round().astype(int)
    # In real recordings the maximum is 0.33 without a line, and all are above 0.9 with one
    return np.pad(pure, 8)[8 + middle.clip(-4, _HALF[1] + 3)[:, None] + np.arange(-3, 4)].max(axis=1) > 0.6


def _beam(line: np.ndarray, rim: np.ndarray) -> int:
    """Whether a line across the whole field is a laser. rim is the color on both sides of it: when
    firing, the middle is white and the sides are cyan, while blocks disappearing together are
    white all over.
    """
    b, g, r = line[:, 0], line[:, 1], line[:, 2]
    if ((b > 200) & (g > 200)).mean() > 0.9 and (rim[:, 0] - rim[:, 2] > 40).mean() > 0.7:
        return 2
    red = ((r > 170) & (g < 90) & (b < 100)).mean() > 0.75
    return int(red and ((rim[:, 2] > 170) & (rim[:, 1] < 90)).mean() < 0.5)


def _rim(tile: np.ndarray, side: int) -> np.ndarray:
    """The 8-pixel edge of the neighboring cell next to a spike block, turned so the tips point
    down. side is where this cell lies relative to the spike block.
    """
    if side == UP:
        return tile[-8:][::-1]
    if side == DOWN:
        return tile[:8]
    return (tile[:, -8:][:, ::-1] if side == LEFT else tile[:, :8]).transpose(1, 0, 2)


# What that edge looks like with and without spikes for each kind of neighboring block: part of the
# block's own color stays, and the colors of spikes and shadow are added
_RIMS = {side: np.stack([[keep * _rim(tile, side) + tint for tile in _TILES[:5]] for keep, tint in zip(keeps, tints)])[:, :, :7]
         for side, keeps, tints in zip((LEFT, RIGHT, UP, DOWN), _tiles["spike_keep"].astype(np.float32), _tiles["spike_tint"].astype(np.float32))}


def _spiked(img: np.ndarray, y: int, col: int) -> int:
    """Which sides of a spike block have spikes. Each side has three short grayish blue spikes in
    fixed positions, drawn over the neighboring block with dark outlines.
    """
    x = col * CELL
    sides = 0
    for bit, area in ((UP, img[max(0, y - 8):max(0, y), x:x + CELL][::-1]), (DOWN, img[y + CELL:y + CELL + 8, x:x + CELL]),
                      (LEFT, img[y:y + CELL, max(0, x - 8):x].transpose(1, 0, 2)[::-1]),
                      (RIGHT, img[y:y + CELL, x + CELL:x + CELL + 8].transpose(1, 0, 2))):
        if area.shape[:2] != (8, CELL):
            continue
        b, g, r = (area[..., i] for i in range(3))
        steel = (b > g + 15) & (g > r - 5) & (b > 95) & (b < 235) & (g > 50) & (g < 185) & (r < 150)
        # Spikes that have been touched and are about to come out turn white
        steel |= (b > 200) & (g > 190) & (r > 170)
        dark = g < 80
        # The hound and debris often hide one of them. The crest on top of a spike block also has
        # three tips, but shorter than real spikes
        reach = 8 if bit == UP else 7
        if sum(steel[2:reach, c - 1:c + 2].any(axis=1).sum() > reach - 5 and dark[4:, c - 3:c - 1].any() and dark[4:, c + 2:c + 4].any() for c in (5, 13, 20)) >= 2:
            sides |= bit
            continue
        # On light blocks the outlines are not dark enough, so compare that edge with how it looks
        # with and without spikes
        off = np.minimum(np.abs(area[:7] - _RIMS[bit]).max(axis=4), 60).mean(axis=(2, 3)).min(axis=1)
        if off[0] < min(off[1], _RIM_OFF):
            sides |= bit
    return sides


def find_dog(scene: Scene, guess: float | None) -> tuple[float | None, bool]:
    """x coordinate of the hound (in cells, column 0 is centered at 0, None if not found) and
    whether it is flashing in rainbow colors (invincible).

    guess is its last position and limits the search to that area; None searches the whole field.
    """
    band = scene.small[96:140].astype(np.int16)
    b, g, r = (band[..., i] for i in range(3))
    clear = np.ones(band.shape[:2], bool)
    for col, column in enumerate(scene.blocks):
        for y, _ in column:
            if y + CELL > 96:
                clear[max(0, y - 96):y + CELL - 96, col * CELL:(col + 1) * CELL] = False
    # Blocks hidden by spikes and not recognized by template, and disappearing flashes
    for row, col in zip(*np.nonzero((scene.sure[:ROWS] | (scene.fade[:ROWS] > 0)) & ~np.isin(scene.kind[:ROWS], (EMPTY, POME, COIN)))):
        y = round(_TOP - 96 + (row - scene.scroll) * CELL)
        clear[max(0, y):max(0, y + CELL), col * CELL:(col + 1) * CELL] = False
    clear[:, :3] = False
    for col in np.flatnonzero(scene.pillars == 2):
        clear[:, col * CELL:(col + 1) * CELL] = False
    # The bubble above the head and debris from dug blocks are pure white with grayish edges, the
    # same color as the body, so exclude them with their edges
    clear &= cv2.dilate((band.min(axis=2) > 245).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    # The body is light gray normally and pinkish at low energy
    plain = _center(clear & (abs(b - g) <= 14) & (r - b >= -6) & (r - b <= 65) & (g >= 120) & (g <= 245), guess, 45)
    if plain is not None:
        return plain, False
    # When invincible the whole body cycles through colors, all much brighter than the background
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
    # Narrow it down to the width of one hound, leaving out debris beside it
    guess = (mass * places).sum() / mass.sum()
    mass[abs(places - guess) > 0.6] = 0
    return float((mass * places).sum() / mass.sum())

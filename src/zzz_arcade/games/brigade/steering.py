"""Movement in battle: first plays forward step by step which directions can dodge, then weighs
fighting and collecting among them in the character's style.
"""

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

# Measured pixels per second at speed 0
BASE_SPEED = 305.0
# Speed stats of the character and enemies can both be reduced below -100. In real runs the
# character got to -78 and nobody ever stopped, so assume at least 20% is left
SLOWEST = -80
# From capturing a frame until the key decided on it takes effect in the picture; about 42 ms from
# real telemetry
LAG = 0.042
# Normal speeds at which regular enemies, cyan one-eyed enemies and large ones such as bosses
# approach the character
MONSTER_SPEED, SWIFT_SPEED, BOSS_SPEED = 135.0, 250.0, 200.0
# When dodging, assume small enemies run this fast; chosen with the movement simulation
HUNT_SPEED = 158.0
# How far the character's body center is above the feet
BODY = 45
# Closer than this between the body center and an enemy sample point or bullet center means getting
# hurt
TOUCH, HIT = 52.0, 50.0
# When ramming, sample points of small enemies are a dozen pixels off the center; 30 touches them
# reliably without going too deep
RAM_GAP = 30.0
# Cost of an unavoidable hit. Staying away from bosses, chasing enemies and collecting coins can add
# up to one or two hundred, and this must outweigh them or it would take hits for those
PERIL_COST = 1000.0
# Being within this many pixels of danger counts as part of a hit; the further ahead, the less
# certain, so widen it each second
SOFT, BLUR = 10.0, 20.0
# When every direction dodges, choose the one with more distance: within WIDE pixels count a small
# share of a hit
WIDE, GRAZE = 60.0, 0.02
# Cost of ramming too deep and sitting in a pile of enemies
DEEP_COST, SOAK_COST = 30.0, 3.0
# Cost of hugging the edge, tuned in offline simulations
EDGE_COST = 3.0
# When a boss fires a full ring there are this many bullets in the picture. With few bullets there
# is no need to stay so far from large ones; otherwise normal waves collect only half the coins
STORM = 15.0
# With no enemies and nothing to collect, go toward the middle of the map
HOME_COST = 3.0
# When enemies crowd together, a cell this large counts as one point
SPARSE = 48
# Once moving, do not change direction lightly: another one must cost this much less. Going back and
# forth means not moving and being surrounded, but too large a value runs straight into bullets
KEEP = 50.0
# How close to the edge of the map counts as hugging it
EDGE = 400.0
# How strongly things not collected yet attract, by how far they are from the pull range
PULL = 180.0
# How many pixels farther something seems for each second later it is collected, so it does not put
# it off
DELAY = 60.0
# Within this distance coins, hearts and candy are pulled in. In real screenshots the limit is about
# 275 pixels, and it changes with the factors of the 冰箱贴纸 and 邦堡堡 as well;
# the position estimate is slightly off, so use a shorter distance
MAGNET = 240.0
# Chests are not pulled in and open only up close. In recordings they are still closed at 120 pixels
OPEN = 100.0

# Where the camera center (the character's feet) is in the picture, and how far the camera can move
# on the map
CENTER = np.array([515.0, 447.0 + FEET], np.float32)
SCROLL = np.array([745.0, 747.0], np.float32)
# Largest difference between the visible and the real position (horizontal, vertical). On a real
# machine the triangle barely moves sideways, but bobs up and down every half second even when
# standing
SWAY = np.array([(3.0, 18.0), (-6.0, -18.0)], np.float32)
# Where the character's feet can go on the map
LOW, HIGH = np.array([109.0, 148.0], np.float32), np.array([1663.0, 1728.0], np.float32)

TIMES = np.array([0.1, 0.2, 0.3, 0.45, 0.65, 0.9, 1.2, 1.6, 2.0, 2.5], np.float32)
# A path has three sections with one direction each; the later two only go straight on or turn from
# the one before
_BREAKS = (0.3, 0.9)


def _plans() -> list[tuple[int, int, int]]:
    def turns(way: int) -> list[int]:
        return [0, 1, 3, 5, 7] if way == 0 else [(way - 1 + turn) % 8 + 1 for turn in (-2, -1, 0, 1, 2)] + [0]

    return [(a, b, c) for a in range(9) for b in turns(a) for c in (turns(b)[:5:2] if b else [0])]


PLANS = _plans()
# Directions of the three sections of each path (path × section × 2)
_WAYS = UNIT[np.array(PLANS)]
_FIRST = np.array([a for a, _, _ in PLANS])
# The further ahead, the less certain; multiplied by the time step, so that sample points of
# different density weigh the same
_FADE = (0.9 ** TIMES).astype(np.float32)
_WEIGHT = (_FADE * np.gradient(TIMES) * 10).astype(np.float32)
_CLOCK = np.concatenate([[0.0], TIMES]).astype(np.float32)
# Dodging is played forward in time, STEP seconds and STRIDE cells in each direction per step, STEPS
# steps in all.
# Cells are less high than wide, so a circle measured in cells is flat, close to the real hit area
# of bullets (50 half-width, 34 half-height)
STEP, STEPS = 0.08, 13
STRIDE = np.array([3, 4])
# Play forward at 70% of the speed: key changes lag and bullet speeds are inexact, so a tight
# calculation would dodge only at the last moment
RESERVE = 0.7
_AHEAD = (STEP * np.arange(1, STEPS + 1)).astype(np.float32)
_REACH = STRIDE * STEPS + 1
_SPAN = 2 * _REACH + 1
# Cells reachable in one step, and the cell each of the nine directions leads to
_MOVES = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tuple(2 * STRIDE + 1))
_HOPS = np.rint(UNIT * STRIDE).astype(int) + _REACH
# A charge lasts about half a second
_RUSH = int(TIMES.searchsorted(0.5))

# How many sections to look ahead when dodging, how many small steps each has and how many seconds
# each takes; the best few continuations of each first step are kept
LEG_STEPS = np.full(8, 3, np.int32)
LEG_TIMES = np.array([0.1, 0.1, 0.133, 0.133, 0.17, 0.2, 0.25, 0.3], np.float32)
BEAM_WIDTH = 5
# At most how many enemies and things are considered, the same as in beam.cpp
MOBS, GOODS = 96, 64
# All costs are converted to coins; see Weights in beam.cpp for the meaning of each. idle comes from
# the unit test scenes of dodging bosses, the rest from rounds of elimination in the movement
# simulation
WEIGHTS = dict(
    hit=55.0, keep=7.8, turn=4.7, idle=0.5, touch=67.0, sigma=12.6, blur=9.9, slow=0.25, nova=0.25, decay=0.384, fade=0.1, crowd=0.36, crowd_reach=280.0,
    wall=0.65, wall_reach=400.0, corner=1.9, pull=1.39, pull_reach=312.0, engage=3.0, engage_reach=230.0,
)
# Each doubling of boldness multiplies the cost of a hit by 2 to minus this power; and the cost of
# an unavoidable bullet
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
    """Estimates the character's position on the map. It is visible directly when the camera is at
    an edge; while the camera follows, it is added up from the speed.
    """

    def __init__(self) -> None:
        self.spot = CENTER + SCROLL / 2

    def feet(self) -> np.ndarray:
        """Where in the picture the character's feet should be, by the estimated position."""
        return self.spot - np.clip(self.spot - CENTER, 0, SCROLL)

    def advance(self, walked: np.ndarray) -> None:
        self.spot = np.clip(self.spot + walked, LOW, HIGH)

    def correct(self, feet: np.ndarray) -> None:
        """Correct it with the visible triangle. The triangle keeps bobbing and only tells that the
        character is within a small range, so the estimate is pulled back only when it leaves
        that range.
        """
        low, high = feet - CENTER - SWAY
        self.spot = np.clip(self.spot, CENTER + low + SCROLL * (low > 0), CENTER + high + SCROLL * (high >= 0))


def _walk(spot: np.ndarray, speed: float, times: np.ndarray) -> np.ndarray:
    """Where on the map each path is at each time (path × time × 2). It stops at the edge, and turns
    start from where it stopped.
    """
    path = np.empty((len(PLANS), len(times), 2), np.float32)
    here = np.broadcast_to(spot, (len(PLANS), 2))
    for leg, (begin, end) in enumerate(pairwise((0.0, *_BREAKS, float(times[-1])))):
        now = (times > begin) & (times <= end)
        stride = _WAYS[:, leg] * speed
        path[:, now] = (here[:, None] + stride[:, None] * (times[now] - begin)[:, None]).clip(LOW, HIGH)
        here = (here + stride * (end - begin)).clip(LOW, HIGH)
    return path


def _gaps(body: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """Distances as path × time × target. spots is time × target × 2 or target × 2."""
    return np.sqrt((body[:, :, None, 0] - spots[..., 0]) ** 2 + (body[:, :, None, 1] - spots[..., 1]) ** 2)


def _passing(body: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """Closest distance within each period, as path × period × target. Bullets are fast and would
    slip through between sample times.

    body is path × (1+times) × 2 and spots is (1+times) × target × 2, both starting now.
    """
    gap = body[:, :, None] - spots
    here, step = gap[:, :-1], np.diff(gap, axis=1)
    when = -(here * step).sum(axis=3) / np.maximum((step**2).sum(axis=3), 1e-6)
    return np.sqrt(((here + step * when.clip(0, 1)[..., None]) ** 2).sum(axis=3))


def _charges(body: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """How far the edge of a large one's body is from the character while it charges."""
    centers = charges[:, :2] + charges[:, 2:4] * _CLOCK[:_RUSH + 1, None, None]
    return (_passing(body[:, :_RUSH + 1], centers) - charges[:, 4]).min(axis=2)


def _peril(me: np.ndarray, spot: np.ndarray, speed: float, bullets: np.ndarray) -> np.ndarray:
    """How many bullets cannot be dodged any more after one step in each of the nine directions,
    whatever comes next.

    The surroundings are divided into cells and calculated backwards from the last step: the
    damage of a cell is how close it is to bullets at that moment plus the smallest damage among
    the cells reachable next, which covers every path with any stops. me is the body center in
    the picture, spot the feet on the map.
    """
    cell = speed * RESERVE * STEP / STRIDE
    fly = lambda times: bullets[:, :2] + bullets[:, 2:] * times[:, None, None]
    # Bullets fly over thirty pixels per step, so include their position at half a step
    cells = np.rint((np.concatenate([fly(_AHEAD), fly(_AHEAD - STEP / 2)], axis=1) - me) / cell).astype(int) + _REACH
    # Leave an extra ring outside; bullets beyond it do not affect reachable cells
    rim = int(np.ceil((HIT + SOFT + BLUR) / cell[0]))
    left, top = np.ceil((LOW - spot) / cell).clip(-_REACH, 0).astype(int) + _REACH
    right, bottom = np.floor((HIGH - spot) / cell).clip(0, _REACH).astype(int) + _REACH
    walls = np.full(_SPAN[::-1], STEPS, np.float32)
    walls[top:bottom + 1, left:right + 1] = 0
    across, down = STRIDE
    ahead = None
    for k in reversed(range(STEPS)):
        # Only calculate cells reachable by this step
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
    """Standing still looks only half a second ahead. Move only to avoid a hit, and release the keys
    at once if standing still dodges it.
    """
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
    """Close in to ram enemies: just touch the edge without going into the pile."""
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
        # Count only the nearest edge, so that a large one covering dozens of sample points does not
        # multiply the gain by dozens.
        closest = d.min(axis=2)
        # Touching once, early, is enough; staying in contact only takes more hits.
        miss = ((closest - RAM_GAP).clip(0) + DELAY * TIMES).min(axis=1)
        cost -= 80 * TOUCH / (TOUCH + miss)
        cost += (closest[:, :_RUSH] - RAM_GAP).clip(0).mean(axis=1) / 60
        cost += ((closest < RAM_GAP - 10) * _FADE).max(axis=1) * DEEP_COST + (closest < TOUCH) @ _WEIGHT * SOAK_COST
        # If both reach an enemy, prefer going around the outside, so that enemies do not cut off
        # the way back.
        cost += ((TOUCH - d).clip(0) / TOUCH).sum(axis=2) @ _WEIGHT
    elif not len(loot):
        cost += np.linalg.norm(path + shift - (LOW + HIGH) / 2, axis=2) / 800 @ _WEIGHT * HOME_COST * greed
    if len(bullets):
        cost += _peril(me, spot, speed, bullets)[_FIRST] * PERIL_COST
    end = path[:, -1] + shift
    # The edge is where it gets surrounded; in a corner both sides count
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
    """Collect while avoiding enemies. Plays over four seconds forward with enemies following the
    simulated character, which shows which way leaves them behind.
    """
    me = spot - shift - np.array([0, BODY], np.float32)
    mobs = np.zeros((0, 5), np.float32)
    nearest = 9999.0
    if len(scene.threats):
        gap = np.linalg.norm(me - scene.threats, axis=1)
        nearest = float(gap.min())
        pace = np.where(scene.heavy, BOSS_SPEED, np.where(scene.swift, SWIFT_SPEED, HUNT_SPEED)) * haste
        order = np.argsort(gap)
        # Keep the point closest to the character in each cell, and calculate near ones first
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
        # Calculate worthwhile ones first. Boldness is already multiplied into the gains; divide it
        # out here, so that being bolder means caring less about hits
        loot = loot[np.argsort(-loot[:, 2] / (np.linalg.norm(loot[:, :2] - spot, axis=1) + 300))[:GOODS]] / np.float32([1, 1, 2.5 * greed, 1])
    bold = greed**-CARE
    weights = _Weights(**WEIGHTS | {"hit": WEIGHTS["hit"] * bold, "nova": WEIGHTS["nova"] * min(1.0, storm / STORM)})
    cost = np.empty(9, np.float32)
    _BEAM.beam(
        *map(float, spot), speed, last, mobs, len(mobs), shots, len(shots), rushes, len(rushes), loot.astype(np.float32), len(loot),
        np.concatenate([LOW, HIGH]), weights, LEG_STEPS, LEG_TIMES, len(LEG_STEPS), BEAM_WIDTH, cost,
    )
    if len(bullets):
        # A section of 0.3 s is too coarse to pass between bullets, so calculate those within the
        # next second again in detail
        cost += _peril(me, spot, speed, bullets) * PERIL_KITE * bold
    return int(cost.argmin()), nearest


def choose(
    scene: Scene, bullets: np.ndarray, speed: float, last: int, feet: np.ndarray, spot: np.ndarray, *, loot: np.ndarray,
    greed: float, stance: Stance, charges: np.ndarray | None, drift: np.ndarray, storm: float, haste: float,
) -> tuple[int, float]:
    """Return (direction index, distance to the nearest enemy).

    bullets is N×4 of positions and speeds (pixels per second); feet and spot are the character's
    feet in the picture and on the map; each row of loot is the position of a drop on the map,
    its value and how close to get; greed is how much risk to take for fighting; stance is the
    style adjusted by health; charges are charging large ones; drift is how far the character
    still moves before a new key takes effect; storm is the most bullets in the picture in the
    last few seconds; haste is how much faster than normal enemies are.
    """
    # Picture coordinates plus shift are map coordinates
    shift = spot - feet
    # Play forward from when the new key takes effect
    spot = (spot + drift).clip(LOW, HIGH)
    bullets = bullets + np.pad(bullets[:, 2:] * LAG, ((0, 0), (0, 2)))
    if stance is Stance.HOLD:
        return _hold(scene, bullets, charges, speed, spot, shift, haste)
    me = spot - shift - np.array([0, BODY], np.float32)
    # When a boss charges or fires a ring of bullets, retreat first to leave room for dodging and
    # for passing between bullets
    ring = scene.heavy.any() and np.count_nonzero(np.linalg.norm(bullets[:, :2] - me, axis=1) < 300) >= 3
    if stance is Stance.KITE or charges is not None or ring:
        return _kite(scene, bullets, charges, speed, last, spot, shift, loot, greed, storm, haste)
    return _ram(scene, bullets, speed, last, spot, shift, loot, greed, haste)

"""Item cards: reads the name, a companion's attack and the description."""

from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np

# The card that pops up at the bottom when standing next to a stall, always in the same place
ACTION_BOX = (1258, 778, 1336, 816)
# Limit the right edge to stay clear of the text on the refresh card, and so that short names are
# not lost in blank space
NAME_BOX = (522, 776, 950, 818)
TEXT_BOX = (524, 836, 1396, 990)
POWER_LABEL_BOX = (590, 846, 676, 880)
POWER_BOX = (590, 874, 676, 904)
# The description on a companion's card is below the row with attack and bonds
COMPANION_TEXT_TOP = 916
REFRESH_BOX = (1140, 782, 1222, 826)
REFRESH_COST_BOX = (690, 782, 800, 826)
_CARD_BG = (51, 25, 18)


@dataclass(frozen=True)
class Card:
    name: str
    companion: bool
    # the companion's attack; items have none
    power: int | None
    lines: tuple[str, ...]

    @property
    def text(self) -> str:
        return "".join(self.lines)


def _settled(img: np.ndarray) -> bool:
    """Read the card only once it has slid in and is not fading, because transparency and vertical
    offset during the animation cause misreadings.
    """
    b, g, r = cv2.split(img[744:747, 520:1400].astype(np.int16))
    # The top border is purple normally and pulses when selected, almost pinkish white at its
    # brightest
    if (((b - g > 75) & (r > 63)) | (b > 235)).sum(axis=1).max() <= 700:
        return False
    return float(np.sort(img[776:818, 522:950].max(axis=2).ravel())[-100:].mean()) > 180


def _rows(panel: np.ndarray) -> list[tuple[int, int]]:
    """Cut out the text lines by projecting onto rows. Flavor text is gray and darker than the main
    text, so it is left out; a wrapped single green character is kept.
    """
    bright = ((panel.max(axis=2) > 170) | ((panel[:, :, 1] > 140) & (panel[:, :, 2] < 90))).sum(axis=1) > 3
    edges = np.flatnonzero(np.diff(np.r_[False, bright, False]))
    return [(int(lo), int(hi)) for lo, hi in edges.reshape(-1, 2) if hi - lo >= 14]


def _mask_blue_icon(strip: np.ndarray) -> np.ndarray:
    """Blank out the blue armor shield icon, so that it is not read as a 0 right after a number
    (such as 「+1护甲」 as 「+10护甲」).
    """
    h, s, v = cv2.split(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV))
    cols = ((h >= 95) & (h <= 120) & (s > 90) & (v > 120)).sum(axis=0) > 2
    if not cols.any():
        return strip
    cleaned = strip.copy()
    mask = cv2.dilate(cols.astype(np.uint8)[None, :], np.ones((1, 5), np.uint8))[0] > 0
    cleaned[:, mask] = _CARD_BG
    return cleaned


def read_card(img: np.ndarray, r) -> Card | None:
    """Read the item card at the bottom of the full picture; return None if there is none or it is
    still sliding or fading.
    """
    if r.line(img, ACTION_BOX) != "购买" or not _settled(img):
        return None
    name = "".join(re.findall(r"[0-9A-Za-z\u4e00-\u9fff]+", r.line(img, NAME_BOX)))
    companion = "击力" in r.line(img, POWER_LABEL_BOX)
    power = None
    if companion:
        # Companions such as 海盗 show an attack bonus in brackets (such as "5(300%…"), so take only
        # the base attack at the start
        matched = re.match(r"(\d+)", r.line(img, POWER_BOX))
        power = int(matched[1]) if matched else None
    left, top, right, bottom = TEXT_BOX
    top = COMPANION_TEXT_TOP if companion else top
    lines = []
    for lo, hi in _rows(img[top:bottom, left:right]):
        strip = _mask_blue_icon(img[top + lo - 6 : top + hi + 6, left:right])
        lines.append(r.line(strip, (0, 0, strip.shape[1], strip.shape[0])))
    return Card(name, companion, power, tuple(lines))

"""The shop between waves: reading cards, buying, refreshing and starting the next wave."""

from __future__ import annotations

from dataclasses import dataclass
import re
from time import monotonic

import cv2
import numpy as np

from zzz_arcade.core.runtime import Stop
from zzz_arcade.i18n import tr

from .card import REFRESH_BOX, REFRESH_COST_BOX, Card, read_card
from .field import GATE, REFRESH, STANDS, field_of, fighting, rug_corner
from .moves import Floor

GOLD_BOX = (552, 166, 650, 206)
EGG_BOX = (552, 222, 650, 262)
HP_BOX = (586, 80, 736, 126)
# Positions of the three price tags (icon plus number) relative to the bottom right corner of the
# carpet
PRICES = {
    "商店": ((-715, -186, -577, -140), (-494, -130, -356, -84), (-250, -186, -112, -140)),
    "祭坛": ((-671, -134, -547, -88), (-451, -81, -327, -35), (-206, -134, -82, -88)),
}
# HSV ranges of the currency icons on price tags. The triangle above the character's head has the
# color of eggs and must not count as one when passing the tags of the normal shop
CURRENCIES = {
    "商店": {"金币": ((12, 200, 200), (25, 255, 255))},
    "祭坛": {"蛋": ((78, 130, 130), (92, 255, 255)), "生命": ((164, 200, 160), (175, 255, 255))},
}
# The wooden board of a price tag
_BOARD = (87, 112, 155), (137, 162, 205)
# Whether an orange octopus (shop) or a purple demon (altar) is behind the stalls
_KEEPER = (900, 190, 1020, 320)

PANEL_FIRST = {
    "生命": (800, 180, 940, 222), "生命恢复": (800, 250, 940, 292), "弹道数量": (800, 320, 940, 362), "分数倍率": (800, 390, 940, 432),
    "碰撞伤害": (1270, 180, 1396, 222), "攻击范围": (1270, 250, 1396, 292), "暴击率": (1270, 320, 1396, 362), "速度": (1270, 390, 1396, 432),
    "护甲": (1300, 476, 1396, 518), "近程伤害": (1300, 570, 1396, 612), "远程伤害": (1300, 664, 1396, 706),
    "额外伤害": (1300, 760, 1396, 802), "寻宝": (1300, 854, 1396, 896), "幸运": (1300, 948, 1396, 990),
}
PANEL_LAST = {"闪避": (1300, 732, 1396, 774), "攻击速度": (1300, 826, 1396, 868), "工资": (1300, 934, 1396, 976)}


@dataclass(frozen=True)
class Price:
    currency: str
    amount: int
    # The number is red when it is too expensive
    affordable: bool


def shop_kind(img: np.ndarray) -> str | None:
    """Whether this is the normal shop or the altar, which takes eggs and health; None if neither is
    open.
    """
    left, top, right, bottom = _KEEPER
    blue, green, red = np.median(img[top:bottom, left:right].reshape(-1, 3), axis=0)
    if red > 150 and blue < 90:
        return "商店"
    if green < 60 and blue < 90 and red < 110:
        return "祭坛"
    return None


class Blocked(Stop):
    """A companion walked behind the price tag and the number is unreadable."""


def read_digits(img: np.ndarray, box: tuple[int, int, int, int], ink: np.ndarray, r) -> int | None:
    """Read a number. ink marks the pixels in the box with the color of the digits. Repeated digits
    such as "11" get merged into one, so read digit by digit when the count does not match.
    """
    left, top, _, bottom = box
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    marks = sorted((int(x), int(w), int(h)) for x, _, w, h, _ in stats[1:count] if h > 0.5 * (bottom - top))
    if not marks:
        return None
    # The head of 智造体 has almost the color of the digits, and when it stands behind them two
    # neighboring digits join. The widest digit is only 0.77 times its height, while two digits are
    # at least 1.22 times unless one is a 1
    marks = [half for x, w, h in marks for half in ([(x, w // 2, h), (x + w // 2, w - w // 2, h)] if w > 1.2 * h else [(x, w, h)])]
    amount = r.number(img, box)
    digits = [] if amount is None else list(str(amount))
    if len(digits) != len(marks):
        digits = [str(r.number(img, (left + x - 5, top, left + x + w + 5, bottom))) for x, w, _ in marks]
        if any(len(digit) > 1 for digit in digits):
            return None
    # "7" gets read as "1". A "1" is less than half as wide as high, a "7" more than 70%
    return int("".join("17"[w > 0.6 * h] if digit in "17" else digit for digit, (_, w, h) in zip(digits, marks)))


def read_count(img: np.ndarray, box: tuple[int, int, int, int], r) -> int | None:
    """Read the number of coins or eggs in the top left. Companions walk behind the digits, which
    are opaque with a fixed color: keep only that color and paint the rest as background.
    """
    left, top, right, bottom = box
    blue, green, red = cv2.split(img[top:bottom, left:right].astype(np.int16))
    ink = (green > 150) & (green < 190) & (blue - green > 22) & (blue - green < 46) & (red - green > -6) & (red - green < 26)
    img = img.copy()
    img[top:bottom, left:right][~ink] = (107, 82, 48)
    return read_digits(img, box, ink.astype(np.uint8), r)


def read_price(img: np.ndarray, box: tuple[int, int, int, int], kind: str, r) -> Price | None:
    """Read a price tag: first the currency icon, then the number to its right. Sold-out stalls have
    no icon, so return None.
    """
    left, top, right, bottom = box
    hsv = cv2.cvtColor(img[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    # A complete coin ring has about 190 pixels; popup text passing over it cuts it into pieces
    best, edge, currency = 45, 0, None
    for name, (low, high) in CURRENCIES[kind].items():
        count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(hsv, low, high))
        for x, _, w, _, area in stats[1:count]:
            if area > best:
                best, edge, currency = area, x + w, name
    if currency is None:
        return None
    # There is always a number right of the icon; if this color reaches the right side of the tag,
    # it belongs to a companion
    if edge > 0.8 * (right - left):
        raise Blocked("a companion covers the price tag")
    left += int(edge) + 2
    panel = img[top:bottom, left:right]
    white = cv2.inRange(panel, (200, 200, 200), (255, 255, 255))
    red = cv2.inRange(panel, (0, 0, 170), (90, 90, 255))
    if cv2.inRange(panel, _BOARD[0], _BOARD[1]).mean() > 0.9 * 255:
        # Empty board on the right means the stall was sold long ago, and the gold is a weapon held
        # by a companion. Waiting does not help, as it will not walk away
        return None
    affordable = bool(white.sum() > red.sum())
    amount = read_digits(img, (left, top, right, bottom), white if affordable else red, r)
    if amount is None:
        raise Blocked(f"the price tag has a {currency} icon but the number cannot be read")
    return Price(currency, amount, affordable)


def read_stats(g, r) -> dict[str, int]:
    """Open the stats panel and read all stats; the battle is paused while it is open."""
    g.key("k")
    g.wait(0.45)
    stats = {}
    img = g.frame()
    for name, box in PANEL_FIRST.items():
        stats[name] = _signed(name, r.line(img, box))
    for _ in range(13):
        g.key("s", 0.03)
        g.wait(0.04)
    g.wait(0.25)
    img = g.frame()
    for name, box in PANEL_LAST.items():
        stats[name] = _signed(name, r.line(img, box))
    g.key("k")
    g.wait(0.3)
    return stats


def _signed(name: str, text: str) -> int:
    # At the cap it says "60|60", and the vertical bar is read as 1
    if capped := re.fullmatch(r"(\d{2,3})\D?1?\1", text):
        return int(capped[1])
    found = re.search(r"-?\d+", text)
    if not found:
        raise Stop(tr("属性面板上的{name}读不出来：{text!r}", name=tr(name), text=text))
    return int(found.group())


class Shop:
    """The shop after a wave. On waves with an altar the altar comes first; walking into the circle
    switches to the normal shop, and entering the circle again starts the battle.
    """

    def __init__(self, g, r, body: float):
        self.g, self.r = g, r
        self.floor = Floor(g, body)
        self.kind = "商店"

    def arrive(self) -> None:
        """Walk to the edge of the circle and see whether this is the shop or the altar."""
        self.floor.settle()
        clear = 0
        # The shopkeeper takes a while to come out of the ground. After the demon appears the
        # picture darkens within half a second for over a second and prices are unreadable, so the
        # altar counts as open only after being bright several times in a row
        for _ in range(40):
            img = self.g.frame()
            kind = shop_kind(img)
            clear = clear + 1 if kind is not None and rug_corner(field_of(img)) is not None else 0
            if clear >= (5 if kind == "祭坛" else 1):
                self.kind = kind
                return
            self.g.wait(0.15)
        raise Stop(tr("看不出面前是商店还是祭坛"))

    def gold(self) -> int:
        return self._count(GOLD_BOX, "金币")

    def eggs(self) -> int:
        return self._count(EGG_BOX, "蛋")

    def _count(self, box: tuple[int, int, int, int], name: str) -> int:
        """Read the number in the top left. It bounces when changing, so it must be the same twice
        in a row.
        """
        last = None
        for _ in range(12):
            now = read_count(self.g.frame(), box, self.r)
            if now is not None and now == last:
                return now
            last = now
            self.g.wait(0.12)
        raise Stop(tr("左上角的{name}数量读不出来", name=tr(name)))

    def life(self) -> int:
        """Maximum health. The bar says "27/27" and the slash is often read as a digit; then split
        it assuming both numbers have the same length.

        Health is refilled after a wave but the maximum may grow afterwards, so the first number
        can be slightly smaller.
        """
        text = self.r.line(self.g.frame(), HP_BOX)
        half = len(text) // 2
        found = re.fullmatch(r"(\d+)/(\d+)", text) or re.fullmatch(rf"(\d{{{half}}}).(\d{{{half}}})", text)
        if not found or int(found[1]) > int(found[2]):
            raise Stop(tr("生命无法读取：{text!r}", text=text))
        return int(found[2])

    def prices(self) -> list[Price | None]:
        """Stand by the refresh sign and read the prices of the three stalls, None if empty.
        Companions walk around and cover the tags, so they must read the same twice in a row.
        """
        # All tags are below the refresh sign, so even a large character does not cover them
        self.floor.walk(REFRESH)
        x, y = int(self.floor.corner.x), int(self.floor.corner.y)
        last = None
        for _ in range(40):
            img = self.g.frame()
            try:
                now = [read_price(img, (x + a, y + b, x + c, y + d), self.kind, self.r) for a, b, c, d in PRICES[self.kind]]
            except Blocked:
                now = None
            if now is not None and now == last:
                return now
            last = now
            self.g.wait(0.2)
        raise Stop(tr("价格牌一直看不清"))

    def inspect(self, stand: int) -> Card:
        """Walk to a stall and read its card."""
        self.floor.walk(STANDS[stand])
        for _ in range(4):
            self.g.wait(0.2)
            card = read_card(self.g.frame(), self.r)
            if card is not None:
                return card
        raise Stop(tr("走到第 {n} 个摊位却没有弹出商品卡", n=stand + 1))

    def buy(self, stand: int, body: float) -> None:
        """Walk to a stall and buy; body is the size factor after buying. The icon on the price tag
        disappears after the sale.
        """
        self.inspect(stand)
        self.g.key("j")
        self.floor.body = body
        self.g.wait(0.3)
        if self.prices()[stand] is not None:
            raise Stop(tr("按了购买，第 {n} 个摊位的东西还在", n=stand + 1))

    def refresh_cost(self) -> int:
        """Walk to the refresh sign and read the refresh price from the card."""
        self.floor.walk(REFRESH)
        # The card slides for a while before it stops
        for _ in range(4):
            self.g.wait(0.25)
            img = self.g.frame()
            cost = self.r.number(img, REFRESH_COST_BOX)
            if self.r.line(img, REFRESH_BOX) == "刷新" and cost is not None:
                return cost
        raise Stop(tr("没有读到刷新价"))

    def refresh(self) -> None:
        """Press J by the refresh sign to get new items."""
        self.g.key("j")
        self.g.wait(0.6)

    def leave(self) -> bool:
        """Walk into the circle and press J. Return True if the normal shop replaces the altar, or
        False if the battle starts.
        """
        self.floor.walk(GATE)
        self.g.wait(0.15)
        self.g.key("j")
        end = monotonic() + 8
        while monotonic() < end:
            img = self.g.frame()
            if fighting(field_of(img)):
                return False
            if self.kind == "祭坛" and shop_kind(img) == "商店":
                self.g.wait(0.4)
                return True
            self.g.wait(0.05)
        raise Stop(tr("走进圈里以后既没有开战，也没有换成商店"))

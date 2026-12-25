"""波次之间的商店：看卡片、买东西、刷新、进下一波。"""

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
# 三块价格牌（图标加数字）相对地毯右下角的位置
PRICES = {
    "商店": ((-715, -186, -577, -140), (-494, -130, -356, -84), (-250, -186, -112, -140)),
    "祭坛": ((-671, -134, -547, -88), (-451, -81, -327, -35), (-206, -134, -82, -88)),
}
# 价格牌上货币图标的 HSV 范围。主角头顶的三角和蛋同色，走过普通商店的价格牌时不能当成蛋
CURRENCIES = {
    "商店": {"金币": ((12, 200, 200), (25, 255, 255))},
    "祭坛": {"蛋": ((78, 130, 130), (92, 255, 255)), "生命": ((164, 200, 160), (175, 255, 255))},
}
# 价格牌的木板
_BOARD = (87, 112, 155), (137, 162, 205)
# 摊位后面是橙色章鱼（商店）还是紫色魔王（祭坛）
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
    # 买不起时数字是红的
    affordable: bool


def shop_kind(img: np.ndarray) -> str | None:
    """现在面前是普通商店还是用蛋和生命付款的祭坛；两者都没开时返回 None。"""
    left, top, right, bottom = _KEEPER
    blue, green, red = np.median(img[top:bottom, left:right].reshape(-1, 3), axis=0)
    if red > 150 and blue < 90:
        return "商店"
    if green < 60 and blue < 90 and red < 110:
        return "祭坛"
    return None


class Blocked(Stop):
    """旅伴走到价格牌后面，数字看不清。"""


def read_digits(img: np.ndarray, box: tuple[int, int, int, int], ink: np.ndarray, r) -> int | None:
    """读一个数。ink 是框里数字颜色的像素。「11」这样重复的数字会被识别合并成一个，位数对不上时逐位读。"""
    left, top, _, bottom = box
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    marks = sorted((int(x), int(w), int(h)) for x, _, w, h, _ in stats[1:count] if h > 0.5 * (bottom - top))
    if not marks:
        return None
    # 智造体的头和数字颜色相近，站在后面时挨着的两个字会连成一块。最宽的字也只有高的 0.77 倍，除「1」以外两个字至少 1.22 倍
    marks = [half for x, w, h in marks for half in ([(x, w // 2, h), (x + w // 2, w - w // 2, h)] if w > 1.2 * h else [(x, w, h)])]
    amount = r.number(img, box)
    digits = [] if amount is None else list(str(amount))
    if len(digits) != len(marks):
        digits = [str(r.number(img, (left + x - 5, top, left + x + w + 5, bottom))) for x, w, _ in marks]
        if any(len(digit) > 1 for digit in digits):
            return None
    # 「7」会被认成「1」。「1」的宽不到高的一半，「7」在七成以上
    return int("".join("17"[w > 0.6 * h] if digit in "17" else digit for digit, (_, w, h) in zip(digits, marks)))


def read_count(img: np.ndarray, box: tuple[int, int, int, int], r) -> int | None:
    """读左上角的金币数或蛋数。旅伴会站到数字后面，数字不透明、颜色固定，只留下这个颜色，其余涂成底色。"""
    left, top, right, bottom = box
    blue, green, red = cv2.split(img[top:bottom, left:right].astype(np.int16))
    ink = (green > 150) & (green < 190) & (blue - green > 22) & (blue - green < 46) & (red - green > -6) & (red - green < 26)
    img = img.copy()
    img[top:bottom, left:right][~ink] = (107, 82, 48)
    return read_digits(img, box, ink.astype(np.uint8), r)


def read_price(img: np.ndarray, box: tuple[int, int, int, int], kind: str, r) -> Price | None:
    """读一块价格牌：先认货币图标，再读图标右边的数字。卖掉的摊位没有图标，返回 None。"""
    left, top, right, bottom = box
    hsv = cv2.cvtColor(img[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    # 完整的金币圆环约 190 个像素，飘字从上面经过时会切成几块
    best, edge, currency = 45, 0, None
    for name, (low, high) in CURRENCIES[kind].items():
        count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(hsv, low, high))
        for x, _, w, _, area in stats[1:count]:
            if area > best:
                best, edge, currency = area, x + w, name
    if currency is None:
        return None
    # 图标右边总有数字；这块颜色一直伸到牌子右边，就是旅伴身上的东西
    if edge > 0.8 * (right - left):
        raise Blocked("旅伴挡住了价格牌")
    left += int(edge) + 2
    panel = img[top:bottom, left:right]
    white = cv2.inRange(panel, (200, 200, 200), (255, 255, 255))
    red = cv2.inRange(panel, (0, 0, 170), (90, 90, 255))
    if cv2.inRange(panel, _BOARD[0], _BOARD[1]).mean() > 0.9 * 255:
        # 右边是整块空木板：这一摊早卖掉了，金色的是旅伴手里伸过来的兵器。站着等，TA 也不会走开
        return None
    affordable = bool(white.sum() > red.sum())
    amount = read_digits(img, (left, top, right, bottom), white if affordable else red, r)
    if amount is None:
        raise Blocked(f"价格牌上有{currency}图标，但读不出数字")
    return Price(currency, amount, affordable)


def read_stats(g, r) -> dict[str, int]:
    """打开属性面板读出全部属性；面板打开时战斗是暂停的。"""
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
    # 到上限后写成「60|60」，竖线会认成 1
    if capped := re.fullmatch(r"(\d{2,3})\D?1?\1", text):
        return int(capped[1])
    found = re.search(r"-?\d+", text)
    if not found:
        raise Stop(tr("属性面板上的{name}读不出来：{text!r}", name=tr(name), text=text))
    return int(found.group())


class Shop:
    """一波打完后的商店。开祭坛的波次先是祭坛，走进圈里换成普通商店，再进圈才开战。"""

    def __init__(self, g, r, body: float):
        self.g, self.r = g, r
        self.floor = Floor(g, body)
        self.kind = "商店"

    def arrive(self) -> None:
        """走到圈边，看清这是商店还是祭坛。"""
        self.floor.settle()
        clear = 0
        # 店主从地里钻出来要一会儿；魔王冒头后半秒内画面还会暗一秒多，看不清价格，所以祭坛要连着几次都亮才算开张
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
        """读左上角的数量。数字变化时会弹跳，连着两次读到同一个数才算。"""
        last = None
        for _ in range(12):
            now = read_count(self.g.frame(), box, self.r)
            if now is not None and now == last:
                return now
            last = now
            self.g.wait(0.12)
        raise Stop(tr("左上角的{name}数量读不出来", name=tr(name)))

    def life(self) -> int:
        """生命上限。血条上是「27/27」，斜杠常被认成数字，这时按前后位数相同来拆。

        一波打完生命会回满，但上限随后可能又涨，所以前一个数会小一点。
        """
        text = self.r.line(self.g.frame(), HP_BOX)
        half = len(text) // 2
        found = re.fullmatch(r"(\d+)/(\d+)", text) or re.fullmatch(rf"(\d{{{half}}}).(\d{{{half}}})", text)
        if not found or int(found[1]) > int(found[2]):
            raise Stop(tr("生命无法读取：{text!r}", text=text))
        return int(found[2])

    def prices(self) -> list[Price | None]:
        """站到刷新牌旁看三个摊位的价格，空摊位是 None。旅伴会走来走去挡住价格牌，连着两次读到一样的才算。"""
        # 牌子都在刷新牌下方，主角体型再大也挡不住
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
        """走到摊位旁读卡片。"""
        self.floor.walk(STANDS[stand])
        for _ in range(4):
            self.g.wait(0.2)
            card = read_card(self.g.frame(), self.r)
            if card is not None:
                return card
        raise Stop(tr("走到第 {n} 个摊位却没有弹出商品卡", n=stand + 1))

    def buy(self, stand: int, body: float) -> None:
        """走到摊位旁买下，body 是成交后的体型倍数。成交后价格牌上的图标会消失。"""
        self.inspect(stand)
        self.g.key("j")
        self.floor.body = body
        self.g.wait(0.3)
        if self.prices()[stand] is not None:
            raise Stop(tr("按了购买，第 {n} 个摊位的东西还在", n=stand + 1))

    def refresh_cost(self) -> int:
        """走到刷新牌旁，从卡片上读刷新价。"""
        self.floor.walk(REFRESH)
        # 卡片要滑一会儿才停住
        for _ in range(4):
            self.g.wait(0.25)
            img = self.g.frame()
            cost = self.r.number(img, REFRESH_COST_BOX)
            if self.r.line(img, REFRESH_BOX) == "刷新" and cost is not None:
                return cost
        raise Stop(tr("没有读到刷新价"))

    def refresh(self) -> None:
        """站在刷新牌旁按 J 换一批货。"""
        self.g.key("j")
        self.g.wait(0.6)

    def leave(self) -> bool:
        """走进圈里按 J。离开祭坛后面前换成普通商店时返回 True，开战时返回 False。"""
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

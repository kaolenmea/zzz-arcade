"""商品卡片：读出名称、旅伴的攻击力和说明文字。"""

from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np

# 站到摊位旁时底部弹出的信息卡，位置固定在画面下方
ACTION_BOX = (1258, 778, 1336, 816)
# 限制右边界避开刷新卡「刷新」文字并避免短名被空白压丢字
NAME_BOX = (522, 776, 950, 818)
TEXT_BOX = (524, 836, 1396, 990)
POWER_LABEL_BOX = (590, 846, 676, 880)
POWER_BOX = (590, 874, 676, 904)
# 旅伴卡的说明排在攻击力和羁绊那一行下面
COMPANION_TEXT_TOP = 916
REFRESH_BOX = (1140, 782, 1222, 826)
REFRESH_COST_BOX = (690, 782, 800, 826)
_CARD_BG = (51, 25, 18)


@dataclass(frozen=True)
class Card:
    name: str
    companion: bool
    # 旅伴的攻击力，道具没有
    power: int | None
    lines: tuple[str, ...]

    @property
    def text(self) -> str:
        return "".join(self.lines)


def _settled(img: np.ndarray) -> bool:
    """卡片滑入到位且未淡出时才读，避免动画半透明和垂直偏移造成错读。"""
    b, g, r = cv2.split(img[744:747, 520:1400].astype(np.int16))
    # 上边框平时是紫色，选中时一明一暗地发光，亮的时候接近粉白
    if (((b - g > 75) & (r > 63)) | (b > 235)).sum(axis=1).max() <= 700:
        return False
    return float(np.sort(img[776:818, 522:950].max(axis=2).ravel())[-100:].mean()) > 180


def _rows(panel: np.ndarray) -> list[tuple[int, int]]:
    """按行投影切出一行行文字。风味文字是灰色的，比正文暗，不会被切进来；绿色单字换行也纳入。"""
    bright = ((panel.max(axis=2) > 170) | ((panel[:, :, 1] > 140) & (panel[:, :, 2] < 90))).sum(axis=1) > 3
    edges = np.flatnonzero(np.diff(np.r_[False, bright, False]))
    return [(int(lo), int(hi)) for lo, hi in edges.reshape(-1, 2) if hi - lo >= 14]


def _mask_blue_icon(strip: np.ndarray) -> np.ndarray:
    """遮掉蓝色护甲盾牌图标，防止紧跟在数字后面被读成 0（如「+1护甲」读成「+10护甲」）。"""
    h, s, v = cv2.split(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV))
    cols = ((h >= 95) & (h <= 120) & (s > 90) & (v > 120)).sum(axis=0) > 2
    if not cols.any():
        return strip
    cleaned = strip.copy()
    mask = cv2.dilate(cols.astype(np.uint8)[None, :], np.ones((1, 5), np.uint8))[0] > 0
    cleaned[:, mask] = _CARD_BG
    return cleaned


def read_card(img: np.ndarray, r) -> Card | None:
    """读取整屏画面底部的商品卡；没有弹出或仍在滑入/淡出动画中时返回 None。"""
    if r.line(img, ACTION_BOX) != "购买" or not _settled(img):
        return None
    name = "".join(re.findall(r"[0-9A-Za-z\u4e00-\u9fff]+", r.line(img, NAME_BOX)))
    companion = "击力" in r.line(img, POWER_LABEL_BOX)
    power = None
    if companion:
        # 海盗等旅伴攻击力带括号加成（如「5(300%…」），只取开头的基础攻击力
        matched = re.match(r"(\d+)", r.line(img, POWER_BOX))
        power = int(matched[1]) if matched else None
    left, top, right, bottom = TEXT_BOX
    top = COMPANION_TEXT_TOP if companion else top
    lines = []
    for lo, hi in _rows(img[top:bottom, left:right]):
        strip = _mask_blue_icon(img[top + lo - 6 : top + hi + 6, left:right])
        lines.append(r.line(strip, (0, 0, strip.shape[1], strip.shape[0])))
    return Card(name, companion, power, tuple(lines))

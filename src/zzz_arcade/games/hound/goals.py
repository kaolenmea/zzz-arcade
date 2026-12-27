"""Table of the 30 Soul Hounds III achievements, with scanning and claiming."""

from __future__ import annotations

from zzz_arcade.core.arcade import scan_achievements

TITLE = "噬魂犬3"

ALL = frozenset({
    "清扫表面", "自由挖掘", "冥后的赐福", "闪电神经", "牧羊犬", "勇者的传承", "咬合强化", "燃魂猛犬", "带刺的栅栏", "惯性定律",
    "苹果落下", "阻塞疏通", "大吃大嚼", "深度挖掘", "持续向下", "初窥深渊", "清理能手", "一往直前", "自由落体", "囤积专家",
    "冥王的庇护", "贪食者", "深渊区域", "遥望冥府", "回归冥府", "冥卫特权", "冥后爱犬", "地狱漫步", "清理大师", "收集大师",
})


def scan(g, r, previous=None, log=None, on_progress=None) -> set[str]:
    return scan_achievements(g, r, TITLE, ALL, previous, log=log, on_progress=on_progress)

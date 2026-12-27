"""Table of the 30 Snake Duel achievements, scanning and claiming, and planning of runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from zzz_arcade.core.arcade import achievement_counter, scan_achievements

TITLE = "蛇对蛇"

BOOST = frozenset({"急速狂飙", "生死竞速", "极速漂移", "超越光速"})
SHORT = "短小精悍"
NORMAL = frozenset({
    "零食",
    "小甜点",
    "茁壮成长",
    "禁止通行",
    "开胃菜",
    "冤家路窄",
    "拉长变形",
    "来者不拒",
    "迎头痛击",
    "地头蛇",
    "吞象",
    "盘踞一方",
    "庞然大物",
    "大胃王",
    "战术大师",
    "硕大无朋",
    "围追堵截",
    "领主蛇",
    "霸主蛇",
    "君王蛇",
    "世界之蛇",
    "史前巨物",
    "进化顶点",
    "杂食动物",
    "黑洞胃袋",
})
ALL = BOOST | {SHORT} | NORMAL


@dataclass(frozen=True)
class Plan:
    mode: str


def schedule(pending: set[str], attempts: Mapping[str, int]) -> Plan | None:
    """Choose the game mode from the remaining achievements, rotating after several tries in the
    same mode so it does not get stuck.
    """
    if not pending:
        return None
    candidates: list[Plan] = []
    if pending & BOOST:
        candidates.append(Plan("加速"))
    if SHORT in pending:
        candidates.append(Plan("缩短"))
    if pending - BOOST - {SHORT}:
        candidates.append(Plan("常规"))
    return min(candidates, key=lambda p: attempts[p.mode] // 2)


def counter(img, r) -> int:
    return achievement_counter(img, r, TITLE, total=len(ALL))


def scan(g, r, previous=None, log=None, on_progress=None) -> set[str]:
    return scan_achievements(g, r, TITLE, ALL, previous, log=log, on_progress=on_progress)

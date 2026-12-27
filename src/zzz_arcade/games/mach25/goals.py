"""The achievements screen is the only source of progress. Plans runs from the remaining goals and
the unlock conditions of the vehicles.
"""
from __future__ import annotations

from dataclasses import dataclass

from zzz_arcade.core.arcade import achievement_counter, scan_achievements

TITLE = "25马赫"
TAXI, DUCK, UFO, BEAST, POT = CARS = ("涡喷出租车","速滑鸭","微缩飞碟","异星兽","魔壶")
TASKS = {
 TAXI: ("安全驾驶","风驰电掣","狂野司机","马路王者"),
 DUCK: ("赶鸭子上架","鸭雀无声","毫无压力","鸭不停蹼"),
 BEAST: ("八足并行","远古的呼唤","星潮涌动","真理的凝视"),
 POT: ("从天而降","壶中天地","燃烧的魔女","巫灵眷顾"),
 UFO: ("规范飞行","超尘逐电","天外来客","太空漫步"),
}
COMMON={"一骑绝尘","出师未捷","自力更生","遨游宇宙","遥遥领先","选择困难症","势如破竹","视若珍宝","超越自我","车马盈门"}
ALL = COMMON.union(*TASKS.values())


@dataclass(frozen=True)
class Plan:
    car: str
    mode: str="竞速"
    switch: bool=False


def schedule(pending,attempts):
    switch="选择困难症" in pending
    if not pending:
        return None
    candidates=[]
    if "出师未捷" in pending:
        candidates.append(Plan(TAXI,"首排锐刺",switch))
    if "遨游宇宙" not in pending and pending.intersection(TASKS[UFO]):
        candidates.append(Plan(UFO,"竞速",switch))
    if "自力更生" in pending:
        candidates.append(Plan(UFO if "遨游宇宙" not in pending else TAXI,"零道具",switch))
    if "视若珍宝" in pending and "出师未捷" not in pending:
        candidates.append(Plan(BEAST,"保环",switch))
    for car,lock in [(TAXI,None),(BEAST,"出师未捷"),(POT,"一骑绝尘"),(DUCK,"自力更生")]:
        if lock not in pending and pending.intersection(TASKS[car]):
            candidates.append(Plan(car,"竞速",switch))
    if "势如破竹" in pending:
        candidates.append(Plan(UFO if "遨游宇宙" not in pending else TAXI,"避减速",switch))
    if not candidates:
        return Plan(UFO if "遨游宇宙" not in pending else TAXI,"竞速",switch)
    return min(candidates,key=lambda p:attempts[p.car,p.mode]//2)


def counter(img, r):
    return achievement_counter(img, r, TITLE, total=len(ALL))


def scan(g, r, previous=None, log=None, on_progress=None):
    return scan_achievements(g, r, TITLE, ALL, previous, log=log, on_progress=on_progress)

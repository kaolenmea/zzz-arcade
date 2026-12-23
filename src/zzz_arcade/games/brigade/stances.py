"""主角的战斗走位。"""

from __future__ import annotations

from enum import Enum, auto


class Stance(Enum):
    KITE = auto()   # 躲怪，顺路捡东西
    RAM = auto()    # 主角自己撞
    HOLD = auto()   # 站桩

    def at_health(self, life: float, previous: Stance) -> Stance:
        """贴身打到六成血就撤，回到八成再贴。"""
        if self is Stance.RAM and (life <= 0.6 or (previous is Stance.KITE and life < 0.8)):
            return Stance.KITE
        return self


_STANCES = {
    "紫紫": Stance.RAM,
    "袋袋": Stance.HOLD,
}


def stance_for(hero: str) -> Stance:
    return _STANCES.get(hero, Stance.KITE)

"""How the main characters move in battle."""

from __future__ import annotations

from enum import Enum, auto


class Stance(Enum):
    KITE = auto()   # avoid enemies and collect on the way
    RAM = auto()    # ram them with the own body
    HOLD = auto()   # stand still

    def at_health(self, life: float, previous: Stance) -> Stance:
        """Stay close until health is down to 60%, retreat, and close in again at 80%."""
        if self is Stance.RAM and (life <= 0.6 or (previous is Stance.KITE and life < 0.8)):
            return Stance.KITE
        return self


_STANCES = {
    "紫紫": Stance.RAM,
    "袋袋": Stance.HOLD,
}


def stance_for(hero: str) -> Stance:
    return _STANCES.get(hero, Stance.KITE)

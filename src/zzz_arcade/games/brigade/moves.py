"""Moves by holding direction keys."""

from __future__ import annotations

from time import monotonic

from zzz_arcade.core.runtime import Stop
from zzz_arcade.i18n import tr

from .field import FIELD, GATE, Point, card_open, player, rug_corner
from .steering import BODY

# Where the shopkeeper lies cannot be crossed: to the left, right and below, relative to the bottom
# right corner of the carpet. The right side is next to the map's wall, where the character gets to
# 15 at most
KEEPER_LEFT, KEEPER_RIGHT, KEEPER_FOOT = -800, 5, -340
# This close to the target counts as arrived; not arriving after this many seconds is an error
SLACK, PATIENCE = 16, 25.0


class Keys:
    """Remembers which direction keys are held and sends key events only on changes."""

    def __init__(self, g):
        self.g = g
        self.down: set[str] = set()

    def steer(self, keys: str) -> None:
        for key in self.down - set(keys):
            self.g.release(key)
            self.down.remove(key)
        for key in set(keys) - self.down:
            # F10 or switching windows raises Stop here; the keys pressed before are already
            # recorded, so stop can release them
            self.g.hold(key)
            self.down.add(key)

    def stop(self) -> None:
        self.steer("")


def heading(dx: float, dy: float) -> str:
    """Which keys to press to walk to the target; an empty string if already there."""
    keys = ""
    if abs(dx) > SLACK:
        keys += "d" if dx > 0 else "a"
    if abs(dy) > SLACK:
        keys += "s" if dy > 0 else "w"
    return keys


class Floor:
    """The shop between waves. Everything is located from the bottom right corner of the carpet.
    Near the shop the camera stays still, so the carpet's position is fixed then and no longer
    updated.
    """

    def __init__(self, g, body: float):
        self.g = g
        # The character's size compared with normal
        self.body = body
        self.corner: Point | None = None
        self.settled = False

    def settle(self) -> None:
        """Walk to the edge of the circle and fix the carpet's position once the camera has settled.
        No info card pops up there and nothing covers the carpet.
        """
        self.corner, self.settled = None, False
        last = None
        # The picture darkens briefly when the altar opens and the carpet is unclear, so wait a few
        # more times
        for _ in range(16):
            # On the way one or two frames may misread the carpet and seem to have arrived, so check
            # each time whether it is still at the edge
            self.walk(GATE)
            self.g.wait(0.2)
            now = rug_corner(self.g.frame(FIELD))
            if now and last and abs(now.x - last.x) + abs(now.y - last.y) <= 4:
                self.corner, self.settled = now, True
                return
            last = now
        raise Stop(tr("商店的地毯位置一直在变"))

    def walk(self, offset: tuple[float, float]) -> None:
        """Walk to offset from the bottom right corner of the carpet. The game decides what is close
        by the body center; the larger the body, the farther its center is from the feet, so the
        feet must be lower.
        """
        offset = offset[0], offset[1] + BODY * (self.body - 1)
        keys = Keys(self.g)
        end = monotonic() + PATIENCE
        seen = monotonic()
        behind = False
        try:
            while monotonic() < end:
                field = self.g.frame(FIELD)
                me = player(field, self.body)
                if me is None:
                    # Behind the shopkeeper, the triangle above the head is hidden by the wave text,
                    # the portrait or bond icons. When already walking around, keep going the same
                    # way;
                    # if it is not visible from the start, walk left to the end first, then down and
                    # out
                    lost = monotonic() - seen
                    if not behind or lost > 2.5:
                        keys.steer("" if lost < 0.5 else "a" if lost < 2.5 else "s")
                    continue
                seen = monotonic()
                if not self.settled and not card_open(field):
                    self.corner = rug_corner(field) or self.corner
                if self.corner is None:
                    # The shop is at the top of the map, so walk up until the carpet is visible
                    keys.steer("w")
                    continue
                x, y = me.x - self.corner.x, me.y - self.corner.y
                behind = y < KEEPER_FOOT
                if behind:
                    # Behind the shopkeeper, walk around on the nearer side
                    middle = (KEEPER_LEFT + KEEPER_RIGHT) / 2
                    keys.steer("s" if not KEEPER_LEFT < x < KEEPER_RIGHT else "a" if x < middle else "d")
                    continue
                want = heading(offset[0] - x, offset[1] - y)
                if not want:
                    return
                keys.steer(want)
        finally:
            keys.stop()
        raise Stop(tr("商店里走不到 {offset}", offset=offset))

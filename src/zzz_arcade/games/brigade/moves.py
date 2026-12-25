"""按住方向键走位。"""

from __future__ import annotations

from time import monotonic

from zzz_arcade.core.runtime import Stop
from zzz_arcade.i18n import tr

from .field import FIELD, GATE, Point, card_open, player, rug_corner
from .steering import BODY

# 店主趴着的地方走不过去：左右两边和脚下，相对地毯右下角。右边紧挨着地图的墙，主角最多走到 15
KEEPER_LEFT, KEEPER_RIGHT, KEEPER_FOOT = -800, 5, -340
# 离目标这么近就算走到；走这么多秒还没到就报错
SLACK, PATIENCE = 16, 25.0


class Keys:
    """记住按住了哪些方向键，只在变化时发按键。"""

    def __init__(self, g):
        self.g = g
        self.down: set[str] = set()

    def steer(self, keys: str) -> None:
        for key in self.down - set(keys):
            self.g.release(key)
            self.down.remove(key)
        for key in set(keys) - self.down:
            # 按 F10 或切窗时会在这里抛 Stop，前面按下的键已经记着，stop 能松开
            self.g.hold(key)
            self.down.add(key)

    def stop(self) -> None:
        self.steer("")


def heading(dx: float, dy: float) -> str:
    """朝目标走该按哪些键；已经走到时返回空串。"""
    keys = ""
    if abs(dx) > SLACK:
        keys += "d" if dx > 0 else "a"
    if abs(dy) > SLACK:
        keys += "s" if dy > 0 else "w"
    return keys


class Floor:
    """波次之间的商店。东西都按地毯右下角定位；走到商店跟前镜头就固定了，这时定下地毯位置不再更新。"""

    def __init__(self, g, body: float):
        self.g = g
        # 主角的体型是平常的几倍
        self.body = body
        self.corner: Point | None = None
        self.settled = False

    def settle(self) -> None:
        """走到圈边，等镜头停稳后定下地毯位置。圈边不会弹出信息卡，地毯没有遮挡。"""
        self.corner, self.settled = None, False
        last = None
        # 祭坛开张时画面会暗一下，看不清地毯，多等几次
        for _ in range(16):
            # 路上会有一两帧认错地毯，以为已经走到，所以每次都看看还在不在圈边
            self.walk(GATE)
            self.g.wait(0.2)
            now = rug_corner(self.g.frame(FIELD))
            if now and last and abs(now.x - last.x) + abs(now.y - last.y) <= 4:
                self.corner, self.settled = now, True
                return
            last = now
        raise Stop(tr("商店的地毯位置一直在变"))

    def walk(self, offset: tuple[float, float]) -> None:
        """走到相对地毯右下角的 offset 处。游戏按身体中心算离谁近，体型越大中心离脚底越远，脚就得越往下站。"""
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
                    # 在店主背后时，头顶的三角会被上方的「第几波」、头像或羁绊图标盖住。正绕着走就照原方向接着走，
                    # 一开始就看不见时先往左走到头，再往下走出来
                    lost = monotonic() - seen
                    if not behind or lost > 2.5:
                        keys.steer("" if lost < 0.5 else "a" if lost < 2.5 else "s")
                    continue
                seen = monotonic()
                if not self.settled and not card_open(field):
                    self.corner = rug_corner(field) or self.corner
                if self.corner is None:
                    # 商店在地图上方，先往上走到能看见地毯
                    keys.steer("w")
                    continue
                x, y = me.x - self.corner.x, me.y - self.corner.y
                behind = y < KEEPER_FOOT
                if behind:
                    # 在店主背后，从近的一边绕出来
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

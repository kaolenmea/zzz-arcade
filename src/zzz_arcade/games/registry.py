"""已接入「绝区零电玩店」的自动化游戏注册表。"""

from __future__ import annotations

from zzz_arcade.core.game_base import ArcadeGame
from zzz_arcade.games.brigade import BrigadeGame
from zzz_arcade.games.hound import HoundGame
from zzz_arcade.games.mach25 import Mach25Game
from zzz_arcade.games.snake import SnakeGame


def get_games() -> list[ArcadeGame]:
    """按展示顺序返回所有电玩自动化模块。新增小游戏时在此追加实例即可。"""
    return [
        Mach25Game(),
        SnakeGame(),
        BrigadeGame(),
        HoundGame(),
    ]

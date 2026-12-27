"""Registry of the games ZZZ Arcade can play."""

from __future__ import annotations

from zzz_arcade.core.game_base import ArcadeGame
from zzz_arcade.games.brigade import BrigadeGame
from zzz_arcade.games.hound import HoundGame
from zzz_arcade.games.mach25 import Mach25Game
from zzz_arcade.games.snake import SnakeGame


def get_games() -> list[ArcadeGame]:
    """Return all arcade modules in display order. Append an instance here to add a game."""
    return [
        Mach25Game(),
        SnakeGame(),
        BrigadeGame(),
        HoundGame(),
    ]

"""电玩小游戏自动化模块的统一插件协议。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext


@dataclass(frozen=True)
class GameMeta:
    id: str
    name: str
    subtitle: str
    description: str
    supported_pages: str
    default_rounds: int = 80
    min_rounds: int = 1
    max_rounds: int = 200


class ArcadeGame(ABC):
    """每个电玩小游戏实现此接口并在 games/registry.py 注册即可接入 TUI。"""

    @property
    @abstractmethod
    def meta(self) -> GameMeta:
        ...

    @abstractmethod
    def run(self, ctx: RunContext, rounds: int, reader: Reader) -> None:
        ...

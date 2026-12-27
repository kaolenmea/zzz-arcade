"""Common plugin protocol of the arcade automation modules."""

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
    """Each arcade game implements this interface and registers in games/registry.py to be available
    in the backend.
    """

    @property
    @abstractmethod
    def meta(self) -> GameMeta:
        ...

    @abstractmethod
    def run(self, ctx: RunContext, rounds: int, reader: Reader) -> None:
        ...

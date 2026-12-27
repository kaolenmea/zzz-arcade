"""Adapter of the Bizarre Brigade automation module."""

from __future__ import annotations

from zzz_arcade.core.arcade import run_arcade_session
from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext
from zzz_arcade.games.brigade.runner import play


class BrigadeGame(ArcadeGame):
    _meta = GameMeta(
        id="brigade",
        name="怪奇旅伴",
        subtitle="全成就自动游玩 · 63 项成就",
        description=(
            "自动扫描成就页、按未完成目标选主角和难度，战斗中躲避走位、波间自动买旅伴和道具，并领取「怪奇旅伴」成就奖励。"
        ),
        supported_pages="电玩店卡带 / 开始游戏 / 选角 / 难度 / 成就 / 对局 / 结算页",
        default_rounds=80,
        min_rounds=1,
        max_rounds=200,
    )

    @property
    def meta(self) -> GameMeta:
        return self._meta

    def run(self, ctx: RunContext, rounds: int, reader: Reader) -> None:
        run_arcade_session(ctx, "怪奇旅伴", lambda game: play(game, reader, rounds, ctx))

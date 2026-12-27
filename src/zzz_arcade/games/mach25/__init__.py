"""Adapter of the Mach 25 automation module."""

from __future__ import annotations

from zzz_arcade.core.arcade import run_arcade_session
from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext
from zzz_arcade.games.mach25.runner import play


class Mach25Game(ArcadeGame):
    _meta = GameMeta(
        id="mach25",
        name="25 马赫",
        subtitle="全成就自动游玩 · 5 车 30 项成就",
        description=(
            "内置 23 段赛道片段表与透视跟踪，自动扫描成就页、排局选车、赛道避障拾取并领取「25 马赫」成就奖励。"
        ),
        supported_pages="电玩店卡带 / 开始游戏 / 选车 / 成就 / 结算页",
        default_rounds=80,
        min_rounds=1,
        max_rounds=200,
    )

    @property
    def meta(self) -> GameMeta:
        return self._meta

    def run(self, ctx: RunContext, rounds: int, reader: Reader) -> None:
        run_arcade_session(ctx, "25 马赫", lambda game: play(game, reader, rounds, ctx=ctx))

"""Adapter of the Soul Hounds III automation module."""

from __future__ import annotations

from zzz_arcade.core.arcade import run_arcade_session
from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext


class HoundGame(ArcadeGame):
    _meta = GameMeta(
        id="hound",
        name="噬魂犬3",
        subtitle="全成就自动游玩 · 30 项成就",
        description="自动扫描成就页，实时识别方块并推演下一步往下挖，边躲落石边收集石榴，并领取「噬魂犬3」成就奖励。",
        supported_pages="电玩店卡带 / 开始游戏 / 成就 / 对局 / 结算页",
        default_rounds=60,
        min_rounds=1,
        max_rounds=200,
    )

    @property
    def meta(self) -> GameMeta:
        return self._meta

    def run(self, ctx: RunContext, rounds: int, reader: Reader) -> None:
        from zzz_arcade.games.hound.runner import play

        run_arcade_session(ctx, "噬魂犬3", lambda game: play(game, reader, rounds, ctx=ctx))

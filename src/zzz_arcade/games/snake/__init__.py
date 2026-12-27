"""Adapter of the Snake Duel automation module."""

from __future__ import annotations

from zzz_arcade.core.arcade import run_arcade_session
from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext
from zzz_arcade.games.snake.runner import play


class SnakeGame(ArcadeGame):
    _meta = GameMeta(
        id="snake",
        name="蛇对蛇",
        subtitle="全成就自动游玩 · 30 项成就",
        description=(
            "自动扫描成就页、按未完成目标调度常规/加速/缩短模式实时对局，并领取「蛇对蛇」成就奖励。"
        ),
        supported_pages="电玩店卡带 / 开始游戏 / 成就 / 对局 / 结算页",
        default_rounds=80,
        min_rounds=1,
        max_rounds=200,
    )

    @property
    def meta(self) -> GameMeta:
        return self._meta

    def run(self, ctx: RunContext, rounds: int, reader: Reader) -> None:
        run_arcade_session(ctx, "蛇对蛇", lambda game: play(game, reader, rounds, ctx=ctx))

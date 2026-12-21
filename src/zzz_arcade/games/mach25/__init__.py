"""「25 马赫」电玩自动化模块适配器。"""

from __future__ import annotations

import sys

from zzz_arcade.core.capture import Game, wait_for_start_hotkey
from zzz_arcade.core.game_base import ArcadeGame, GameMeta
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.core.win32_input import enable_high_res_timer, is_admin, set_dpi_aware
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
        if sys.platform != "win32":
            raise Stop("当前为非 Windows 系统，无法执行游戏自动化")
        if not is_admin():
            raise Stop("需要管理员权限才能向《绝区零》发送原生按键，请右键以管理员身份运行")

        set_dpi_aware()
        ctx.set_status(RunState.ARMED, "等待切入《绝区零》前台后按 F9 开始（F10 取消）")
        ctx.log("已进入待命：请将《绝区零》切到主屏前台并停在 25 马赫页面，按 F9 开始。")
        wait_for_start_hotkey(ctx)

        ctx.set_status(RunState.RUNNING, "正在初始化 DXGI 抓帧与窗口守卫…")
        ctx.log("收到 F9，启动 25 马赫自动化。")

        # PyInstaller 冻结到只读目录时，禁止 comtypes 向包目录写 gen 缓存
        import comtypes.client

        comtypes.client.gen_dir = None
        import dxcam

        with enable_high_res_timer(), dxcam.create(output_color="BGR") as camera:
            game = Game(camera, ctx)
            play(game, reader, rounds, ctx=ctx)

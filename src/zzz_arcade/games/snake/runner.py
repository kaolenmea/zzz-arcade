"""蛇对蛇界面状态机与局循环。"""

from __future__ import annotations

from collections import Counter
import re

from zzz_arcade.core.arcade import (
    arcade_screen,
    expect_frame,
    expect_screen,
    open_achievements,
    open_start_page,
)
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.games.snake import pilot
from zzz_arcade.games.snake.goals import ALL, TITLE, scan, schedule

RESULT_TITLE_BOX = (670, 470, 860, 535)
RESULT_SCORE_BOX = (670, 535, 1250, 605)
RESULT_BEST_BOX = (670, 645, 860, 710)
PLAY_ESC_BOX = (150, 985, 300, 1045)
PLAY_BOOST_BOX = (1620, 985, 1785, 1045)


def screen(img, r) -> str | None:
    common = arcade_screen(img, r, TITLE)
    if common is not None:
        return common
    if r.line(img, RESULT_TITLE_BOX) == "本局成绩" and r.line(img, RESULT_BEST_BOX) == "最佳成绩":
        return "结算"
    if r.line(img, PLAY_ESC_BOX) == "ESC返回" and r.line(img, PLAY_BOOST_BOX) == "J加速":
        return "对局"
    return None


def result_score(img, r) -> str:
    """从结算页读取「本次成绩」数值。"""
    text = r.line(img, RESULT_SCORE_BOX)
    matched = re.search(r"本次成绩\D*(\d+)", text)
    if not matched:
        raise Stop(f"结算页本次成绩无法读取 {text!r}")
    return matched.group(1)


def expect(g, r, *allowed: str, timeout: float = 5.0) -> str:
    return expect_screen(g, r, screen, *allowed, timeout=timeout)


def inspect_goals(g, r, previous=None, *, log=None, on_progress=None) -> set[str]:
    state = expect(g, r, "结算", "对局", "退出", "电玩店", "开始", "成就")
    if state == "结算":
        g.key("esc")
        # 退出小游戏回到开始页时有过渡动画，过早点击左上角返回会被吞掉
        g.wait(1.8)
        state = expect(g, r, "开始", "电玩店")
    elif state == "对局":
        g.key("esc")
        g.wait(0.55)
        state = expect(g, r, "退出")
    if state == "退出":
        g.click(1264, 628, 1.8)
        state = expect(g, r, "开始", "电玩店")
    open_achievements(g, state, lambda *allowed: expect(g, r, *allowed))
    return scan(g, r, previous, log=log, on_progress=on_progress)


def start(g, r) -> None:
    open_start_page(g, lambda *allowed: expect(g, r, *allowed))
    g.click(1710, 1029, 0.4)


def wait_result(g, r, *, timeout: float = 8.0) -> str:
    """等待结算页出现并读出「本次成绩」。"""
    _, img = expect_frame(g, r, screen, "结算", timeout=timeout)
    return result_score(img, r)


def play(g, r, limit: int, ctx: RunContext | None = None) -> set[str]:
    log = ctx.log if ctx is not None else (lambda msg: print(msg, flush=True))
    total = len(ALL)
    progress = [0]

    def on_progress(count: int, _earned: list[str]) -> None:
        progress[0] = count
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, f"已核对成就 {count}/{total}")
            ctx.set_progress("成就", count, total)

    attempts: Counter[str] = Counter()
    pending = inspect_goals(g, r, log=log, on_progress=on_progress)
    for i in range(limit):
        plan = schedule(pending, attempts)
        if not plan:
            break
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, f"第 {i + 1} 局 · {plan.mode}")
            ctx.set_progress("局数", i + 1, limit)
        log(f"第 {i + 1} 局  模式={plan.mode}")
        start(g, r)
        outcome = pilot.play(g, r, plan, log=log)
        score = wait_result(g, r)
        log(
            f"第 {i + 1} 局结算  本次成绩={score}"
            f"  末长={outcome.length}  最长={outcome.max_length}"
            f"  最长加速={outcome.longest_boost:.1f}s"
        )
        attempts[plan.mode] += 1
        pending = inspect_goals(g, r, pending, log=log, on_progress=on_progress)
    if pending:
        log(f"达到本次局数上限，剩余 {sorted(pending)}")
        if ctx is not None:
            ctx.set_status(RunState.DONE, f"已跑满 {limit} 局 · 成就 {progress[0]}/{total}")
    else:
        log(f"已复核 {total}/{total}。")
        if ctx is not None:
            ctx.set_status(RunState.DONE, f"已复核 {total}/{total} 全部完成")
    return pending

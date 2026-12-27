"""Soul Hounds III screen state machine and run loop."""

from __future__ import annotations

import re

from zzz_arcade.core.arcade import arcade_screen, expect_frame, expect_screen, open_achievements, open_start_page
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.games.hound import pilot
from zzz_arcade.games.hound.goals import ALL, TITLE, scan
from zzz_arcade.i18n import tr

RESULT_SCORE_BOX = (800, 575, 1215, 630)
RESULT_BEST_BOX = (800, 650, 1215, 705)
PLAY_ESC_BOX = (150, 1000, 280, 1045)
PLAY_DIG_BOX = (1540, 1000, 1880, 1045)


def finished(img, r) -> bool:
    return "本次成绩" in r.line(img, RESULT_SCORE_BOX) and "最好成绩" in r.line(img, RESULT_BEST_BOX)


def screen(img, r) -> str | None:
    common = arcade_screen(img, r, TITLE)
    if common is not None:
        return common
    if finished(img, r):
        return "结算"
    if "返回" in r.line(img, PLAY_ESC_BOX) and "跳跃" in r.line(img, PLAY_DIG_BOX):
        return "对局"
    return None


def expect(g, r, *allowed: str, timeout: float = 5.0) -> str:
    return expect_screen(g, r, screen, *allowed, timeout=timeout)


def inspect_goals(g, r, previous=None, *, log=None, on_progress=None) -> set[str]:
    state = expect(g, r, "结算", "对局", "退出", "电玩店", "开始", "成就")
    if state == "结算":
        g.key("esc")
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


def result_depth(g, r) -> int:
    """Wait for the results screen and read this run's result (meters dug)."""
    _, img = expect_frame(g, r, screen, "结算", timeout=8.0)
    text = r.line(img, RESULT_SCORE_BOX)
    matched = re.search(r"本次成绩\D*(\d+)", text)
    if not matched:
        raise Stop(tr("结算页本次成绩无法读取 {text!r}", text=text))
    return int(matched.group(1))


def play(g, r, limit: int, ctx: RunContext | None = None) -> set[str]:
    log = ctx.log if ctx is not None else (lambda msg: print(msg, flush=True))
    total = len(ALL)
    progress = [0]

    def on_progress(count: int, _earned: list[str]) -> None:
        progress[0] = count
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, tr("已核对成就 {count}/{total}", count=count, total=total))
            ctx.set_progress(tr("成就"), count, total)

    pending = inspect_goals(g, r, log=log, on_progress=on_progress)
    for i in range(limit):
        if not pending:
            break
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, tr("第 {n} 局", n=i + 1))
            ctx.set_progress(tr("局数"), i + 1, limit)
        log(tr("第 {n} 局", n=i + 1))
        start(g, r)
        outcome = pilot.play(g, r, lambda img: finished(img, r), pending, log=log)
        depth = result_depth(g, r)
        log(tr(
            "第 {n} 局结算  深度={depth}  得分={score}  用时={seconds:.0f}s  丢命={deaths}",
            n=i + 1, depth=depth, score=outcome.status.score, seconds=outcome.seconds, deaths=outcome.deaths,
        ))
        pending = inspect_goals(g, r, pending, log=log, on_progress=on_progress)
    if pending:
        log(tr("达到本次局数上限，剩余 {pending}", pending=sorted(pending)))
        if ctx is not None:
            ctx.set_status(RunState.DONE, tr("已跑满 {limit} 局 · 成就 {count}/{total}", limit=limit, count=progress[0], total=total))
    else:
        log(tr("已复核 {total}/{total}。", total=total))
        if ctx is not None:
            ctx.set_status(RunState.DONE, tr("已复核 {total}/{total} 全部完成", total=total))
    return pending

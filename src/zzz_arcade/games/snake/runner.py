"""Snake Duel screen state machine and run loop."""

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
from zzz_arcade.i18n import tr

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
    """Read this run's score from the results screen."""
    text = r.line(img, RESULT_SCORE_BOX)
    matched = re.search(r"本次成绩\D*(\d+)", text)
    if not matched:
        raise Stop(tr("结算页本次成绩无法读取 {text!r}", text=text))
    return matched.group(1)


def expect(g, r, *allowed: str, timeout: float = 5.0) -> str:
    return expect_screen(g, r, screen, *allowed, timeout=timeout)


def inspect_goals(g, r, previous=None, *, log=None, on_progress=None) -> set[str]:
    state = expect(g, r, "结算", "对局", "退出", "电玩店", "开始", "成就")
    if state == "结算":
        g.key("esc")
        # Leaving the game for the start screen has an animation; clicking back in the top left too
        # early is swallowed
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
    """Wait for the results screen and read this run's score."""
    _, img = expect_frame(g, r, screen, "结算", timeout=timeout)
    return result_score(img, r)


def play(g, r, limit: int, ctx: RunContext | None = None) -> set[str]:
    log = ctx.log if ctx is not None else (lambda msg: print(msg, flush=True))
    total = len(ALL)
    progress = [0]

    def on_progress(count: int, _earned: list[str]) -> None:
        progress[0] = count
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, tr("已核对成就 {count}/{total}", count=count, total=total))
            ctx.set_progress(tr("成就"), count, total)

    attempts: Counter[str] = Counter()
    pending = inspect_goals(g, r, log=log, on_progress=on_progress)
    for i in range(limit):
        plan = schedule(pending, attempts)
        if not plan:
            break
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, tr("第 {n} 局 · {mode}", n=i + 1, mode=tr(plan.mode)))
            ctx.set_progress(tr("局数"), i + 1, limit)
        log(tr("第 {n} 局  模式={mode}", n=i + 1, mode=tr(plan.mode)))
        start(g, r)
        outcome = pilot.play(g, r, plan, log=log)
        score = wait_result(g, r)
        log(tr(
            "第 {n} 局结算  本次成绩={score}  末长={length}  最长={longest}  最长加速={boost:.1f}s",
            n=i + 1, score=score, length=outcome.length, longest=outcome.max_length, boost=outcome.longest_boost,
        ))
        attempts[plan.mode] += 1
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

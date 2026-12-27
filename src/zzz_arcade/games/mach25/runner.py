"""Mach 25 screen state machine, vehicle choice and run loop."""

from __future__ import annotations

from collections import Counter

from zzz_arcade.core.arcade import arcade_screen, expect_screen, open_achievements, open_start_page
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.games.mach25.goals import CARS, TITLE, scan, schedule
from zzz_arcade.games.mach25.pilot import drive
from zzz_arcade.i18n import tr


def screen(img, r) -> str | None:
    common = arcade_screen(img, r, TITLE)
    if common is not None:
        return common
    if r.line(img, (626, 588, 788, 652)) == "本轮得分" and "最高得分" in r.line(img, (629, 681, 942, 744)):
        return "结算"
    if r.line(img, (850, 493, 1070, 556)) in CARS:
        return "选车"
    return None


def expect(g, r, *allowed: str) -> str:
    return expect_screen(g, r, screen, *allowed)


def inspect_goals(g, r, previous=None, *, log=None, on_progress=None):
    state = expect(g, r, "结算", "选车", "电玩店", "开始", "成就")
    if state in ("结算", "选车"):
        g.key("esc")
        g.wait(0.55)
        state = expect(g, r, "退出", "开始")
        if state == "退出":
            g.click(1270, 626, 1.8)
            state = expect(g, r, "开始", "电玩店")
    open_achievements(g, state, lambda *allowed: expect(g, r, *allowed))
    return scan(g, r, previous, log=log, on_progress=on_progress)


def start(g, r, plan) -> None:
    open_start_page(g, lambda *allowed: expect(g, r, *allowed))
    g.click(1710, 1029, 2.1)
    expect(g, r, "选车")
    last = None
    for i in range(15):
        img = g.frame()
        name = r.line(img, (850, 493, 1070, 556))
        if name not in CARS or last == name:
            raise Stop(tr("未能确认选车切换 {last} → {name}", last=last, name=name))
        if name == plan.car and (not plan.switch or i >= 10):
            if img[510:538, 665:720, 2].mean() < 200:
                raise Stop(tr("{name} 仍然锁定，请检查解锁条件", name=name))
            g.key("j")
            return
        last = name
        g.key("d")
        g.wait(0.36)
    raise Stop(tr("未找到目标车"))


def play(g, r, limit: int, trace=None, ctx: RunContext | None = None) -> set[str]:
    log = ctx.log if ctx is not None else (lambda msg: print(msg, flush=True))
    progress = [0]

    def on_progress(count: int, _earned: list[str]) -> None:
        progress[0] = count
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, tr("已核对成就 {count}/{total}", count=count, total=30))
            ctx.set_progress(tr("成就"), count, 30)

    attempts = Counter()
    pending = inspect_goals(g, r, log=log, on_progress=on_progress)
    for i in range(limit):
        plan = schedule(pending, attempts)
        if not plan:
            break
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, tr("第 {n} 局 · {car} · {mode}", n=i + 1, car=plan.car, mode=tr(plan.mode)))
            ctx.set_progress(tr("局数"), i + 1, limit)
        log(tr("第 {n} 局  {car}  {mode}  切换十次={switch}", n=i + 1, car=plan.car, mode=tr(plan.mode), switch=plan.switch))
        start(g, r, plan)
        drive(g, r, plan, trace=trace, log=log)
        attempts[plan.car, plan.mode] += 1
        g.wait(1.45)
        pending = inspect_goals(g, r, pending, log=log, on_progress=on_progress)
    if pending:
        log(tr("达到本次局数上限，剩余 {pending}", pending=sorted(pending)))
        if ctx is not None:
            ctx.set_status(RunState.DONE, tr("已跑满 {limit} 局 · 成就 {count}/{total}", limit=limit, count=progress[0], total=30))
    else:
        log(tr("已复核 {total}/{total}。", total=30))
        if ctx is not None:
            ctx.set_status(RunState.DONE, tr("已复核 {total}/{total} 全部完成", total=30))
    return pending

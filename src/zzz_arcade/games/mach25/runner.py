"""25 马赫界面状态机、选车与局循环。"""

from __future__ import annotations

from collections import Counter
from time import monotonic

from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.games.mach25.goals import CARS, scan, schedule
from zzz_arcade.games.mach25.pilot import drive


def screen(img, r) -> str | None:
    def read(*box):
        return r.line(img, box)

    if read(1384, 560, 1480, 598) == "25马赫":
        if read(1090, 1005, 1160, 1050) == "成就":
            return "电玩店"
        if read(1636, 1000, 1774, 1057) == "开始游戏":
            return "开始"
    if read(250, 220, 385, 270) == "25马赫" and read(1630, 996, 1770, 1059) == "全部领取":
        return "成就"
    if read(626, 588, 788, 652) == "本轮得分" and "最高得分" in read(629, 681, 942, 744):
        return "结算"
    if read(850, 493, 1070, 556) in CARS:
        return "选车"
    if "是否退出游戏" in read(830, 489, 1090, 559) and read(1234, 600, 1327, 652) == "确认":
        return "退出"
    return None


def expect(g, r, *allowed) -> str:
    end = monotonic() + 5
    state = None
    while monotonic() < end:
        img = g.frame()
        state = screen(img, r)
        if state in allowed:
            return state
        g.wait(0.18)
    raise Stop(f"未识别到预期界面 {allowed}，当前识别为 {state}")


def inspect_goals(g, r, previous=None, *, log=None, on_progress=None):
    state = expect(g, r, "结算", "选车", "电玩店", "开始", "成就")
    if state in ("结算", "选车"):
        g.key("esc")
        g.wait(0.55)
        state = expect(g, r, "退出", "开始")
        if state == "退出":
            g.click(1270, 626, 1.8)
            state = expect(g, r, "开始", "电玩店")
    if state == "开始":
        g.click(110, 52, 0.95)
        state = expect(g, r, "电玩店")
    if state == "电玩店":
        g.click(1125, 1025, 1.15)
        expect(g, r, "成就")
    return scan(g, r, previous, log=log, on_progress=on_progress)


def start(g, r, plan) -> None:
    expect(g, r, "成就")
    g.click(110, 50, 0.9)
    expect(g, r, "电玩店")
    g.click(1710, 1029, 0.9)
    expect(g, r, "开始")
    g.click(1710, 1029, 2.1)
    expect(g, r, "选车")
    last = None
    for i in range(15):
        img = g.frame()
        name = r.line(img, (850, 493, 1070, 556))
        if name not in CARS or last == name:
            raise Stop(f"未能确认选车切换 {last} → {name}")
        if name == plan.car and (not plan.switch or i >= 10):
            if img[510:538, 665:720, 2].mean() < 200:
                raise Stop(f"{name} 仍然锁定，请检查解锁条件")
            g.key("j")
            return
        last = name
        g.key("d")
        g.wait(0.36)
    raise Stop("未找到目标车")


def play(g, r, limit: int, trace=None, ctx: RunContext | None = None) -> set[str]:
    log = ctx.log if ctx is not None else (lambda msg: print(msg, flush=True))
    progress = [0]

    def on_progress(count: int, _earned: list[str]) -> None:
        progress[0] = count
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, f"已核对成就 {count}/30")
            ctx.set_progress("成就", count, 30)

    attempts = Counter()
    pending = inspect_goals(g, r, log=log, on_progress=on_progress)
    for i in range(limit):
        plan = schedule(pending, attempts)
        if not plan:
            break
        if ctx is not None:
            ctx.set_status(RunState.RUNNING, f"第 {i + 1} 局 · {plan.car} · {plan.mode}")
            ctx.set_progress("局数", i + 1, limit)
        log(f"第 {i + 1} 局  {plan.car}  {plan.mode}  切换十次={plan.switch}")
        start(g, r, plan)
        drive(g, r, plan, trace=trace, log=log)
        attempts[plan.car, plan.mode] += 1
        g.wait(1.45)
        pending = inspect_goals(g, r, pending, log=log, on_progress=on_progress)
    if pending:
        log(f"达到本次局数上限，剩余 {sorted(pending)}")
        if ctx is not None:
            ctx.set_status(RunState.DONE, f"已跑满 {limit} 局 · 成就 {progress[0]}/30")
    else:
        log("已复核 30/30。")
        if ctx is not None:
            ctx.set_status(RunState.DONE, "已复核 30/30 全部完成")
    return pending

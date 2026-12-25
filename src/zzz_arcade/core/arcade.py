"""电玩店公共界面识别、成就扫描领取与会话启动。"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
import re
import sys
from time import monotonic

import numpy as np

from zzz_arcade.core.capture import Game, wait_for_start_hotkey
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.core.win32_input import enable_high_res_timer, is_admin, set_dpi_aware
from zzz_arcade.i18n import tr

TITLE_CART_BOX = (1384, 560, 1480, 598)
ACH_BUTTON_BOX = (1090, 1005, 1160, 1050)
START_BUTTON_BOX = (1636, 1000, 1774, 1057)

TITLE_ACH_BOX = (250, 220, 385, 270)
ACH_PROGRESS_BOX = (633, 294, 715, 327)
CLAIM_ALL_BOX = (1630, 996, 1770, 1059)
FIRST_CLAIM_BOX = (1668, 378, 1741, 416)
POPUP_TITLE_BOX = (912, 390, 1005, 455)
POPUP_OK_BOX = (937, 704, 1024, 756)
EXIT_TITLE_BOX = (830, 489, 1090, 559)
EXIT_OK_BOX = (1234, 600, 1327, 652)


def arcade_screen(img, r, title: str) -> str | None:
    """识别电玩店公共页面：电玩店卡带页、开始游戏页、成就页、退出确认框。"""
    if r.line(img, TITLE_CART_BOX) == title:
        if r.line(img, ACH_BUTTON_BOX) == "成就":
            return "电玩店"
        if r.line(img, START_BUTTON_BOX) == "开始游戏":
            return "开始"
    if r.line(img, TITLE_ACH_BOX) == title and r.line(img, CLAIM_ALL_BOX) == "全部领取":
        return "成就"
    if "是否退出游戏" in r.line(img, EXIT_TITLE_BOX) and r.line(img, EXIT_OK_BOX) == "确认":
        return "退出"
    return None


def expect_frame(
    g,
    r,
    detect: Callable[..., str | None],
    *allowed: str,
    timeout: float = 5.0,
) -> tuple[str, object]:
    """轮询画面直到识别为允许的界面之一，返回 (界面名, 对应画面)，超时则抛 Stop。"""
    end = monotonic() + timeout
    state = None
    while monotonic() < end:
        img = g.frame()
        state = detect(img, r)
        if state in allowed:
            return state, img
        g.wait(0.18)
    names = "/".join(tr(name) for name in allowed)
    raise Stop(tr("未识别到预期界面 {allowed}，当前识别为 {state}", allowed=names, state=tr(state or "无")))


def expect_screen(
    g,
    r,
    detect: Callable[..., str | None],
    *allowed: str,
    timeout: float = 5.0,
) -> str:
    """轮询画面直到识别为允许的界面之一，超时则抛 Stop。"""
    state, _ = expect_frame(g, r, detect, *allowed, timeout=timeout)
    return state


def open_achievements(g, state: str, expect_fn: Callable[..., str]) -> None:
    """从开始页或电玩店卡带页进入成就页；已在成就页则不操作。"""
    if state == "开始":
        g.click(110, 52, 0.95)
        state = expect_fn("电玩店")
    if state == "电玩店":
        g.click(1125, 1025, 1.15)
        expect_fn("成就")


def open_start_page(g, expect_fn: Callable[..., str]) -> None:
    """从成就页返回电玩店卡带页并进入开始游戏页。"""
    expect_fn("成就")
    g.click(110, 50, 0.9)
    expect_fn("电玩店")
    g.click(1710, 1029, 0.9)
    expect_fn("开始")


def achievement_rows(img, r) -> Iterator[tuple[int, str, str]]:
    """逐行定位成就列表可见条目，返回 (行中心 y, 成就名, 右侧状态/进度)。"""
    bright = (img[350:888, 245:440, 1] > 190).sum(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, bright > 4, False]))
    for lo, hi in edges.reshape(-1, 2):
        if 16 <= hi - lo <= 26:
            y = 350 + (lo + hi) // 2
            if y < 363 or y > 876:
                continue
            yield y, r.line(img, (243, y - 18, 396, y + 18)), r.line(img, (1608, y - 18, 1807, y + 18))


def achievement_counter(img, r, title: str, total: int = 30) -> int:
    """校验当前成就页标题并返回已领取成就数。"""
    if r.line(img, TITLE_ACH_BOX) != title:
        raise Stop(tr("没有识别到 {title} 成就页", title=title))
    text = r.line(img, ACH_PROGRESS_BOX)
    # 成就页分母固定，斜杠偶尔会被 OCR 误读成 1/l/I/|（如 '27/30' 读成 '27130'）
    matched = re.fullmatch(rf"(\d{{1,2}})[/1lI|]{total}", text)
    if not matched or int(matched.group(1)) > total:
        raise Stop(tr("成就进度无法读取 {text!r}", text=text))
    return int(matched.group(1))


def goal_name(text: str, goals: Collection[str]) -> str | None:
    """把识别出的文字对到成就表里的名字；生僻字会认错（如「梦魇」读成「梦魔」），允许唯一一个只差一字的名字。"""
    if text in goals:
        return text
    close = [name for name in goals if len(name) == len(text) and sum(a != b for a, b in zip(name, text)) == 1]
    return close[0] if len(close) == 1 else None


def scan_achievements(
    g,
    r,
    title: str,
    goals: Collection[str],
    previous: set[str] | None = None,
    *,
    log: Callable[[str], None] | None = None,
    on_progress: Callable[[int, list[str]], None] | None = None,
    max_pages: int = 8,
) -> set[str]:
    """扫描成就页并自动领取已完成奖励，返回仍待完成的成就名集合。"""
    total = len(goals)
    img = g.frame()
    count = achievement_counter(img, r, title, total=total)
    earned: set[str] = set()
    if r.line(img, FIRST_CLAIM_BOX) == "领取":
        earned = {goal_name(name, goals) or name for _, name, value in achievement_rows(img, r) if value == "领取"}
        if r.line(img, CLAIM_ALL_BOX) != "全部领取":
            raise Stop(tr("成就领取按钮未识别"))
        g.click(1700, 1029, 1.45)
        popup = g.frame()
        if r.line(popup, POPUP_TITLE_BOX) != "获得" or r.line(popup, POPUP_OK_BOX) != "确认":
            raise Stop(tr("未识别到奖励确认框"))
        g.click(969, 730, 1.2)
        img = g.frame()
        new_count = achievement_counter(img, r, title, total=total)
        if new_count <= count:
            raise Stop(tr("领取后进度未增加"))
        count = new_count
    emit = log if log is not None else (lambda msg: print(msg, flush=True))
    emit(tr("已领取 {count}/{total}", count=count, total=total))
    if on_progress is not None:
        on_progress(count, sorted(earned))
    if previous is not None and earned <= previous and len(previous - earned) == total - count:
        if earned:
            emit(tr("本轮领取 {names}", names=tr("、").join(sorted(earned))))
        return previous - earned
    pending: dict[str, str] = {}
    for _ in range(max_pages):
        if len(pending) == total - count:
            return set(pending)
        for _, name, value in achievement_rows(img, r):
            # 成就进度斜杠偶尔会被 OCR 误读成 1/l/I/|（如 '67/90' 读成 '67190'）
            goal = goal_name(name, goals)
            if goal and re.fullmatch(r"\d+[/1lI|]\d+", value):
                pending[goal] = value
        if len(pending) >= total - count:
            break
        g.scroll()
        img = g.frame()
        achievement_counter(img, r, title, total=total)
    if len(pending) != total - count:
        raise Stop(tr("识别到 {found} 条待完成，游戏应有 {expected} 条。请重新打开成就首页", found=len(pending), expected=total - count))
    return set(pending)


def run_arcade_session(ctx: RunContext, game_name: str, entry: Callable[[Game], None]) -> None:
    """校验 Windows 管理员权限、等待 F9 待命并初始化 DXGI 会话后执行游戏主循环。"""
    if sys.platform != "win32":
        raise Stop(tr("当前为非 Windows 系统，无法执行游戏自动化"))
    if not is_admin():
        raise Stop(tr("需要管理员权限才能向《绝区零》发送原生按键，请右键以管理员身份运行"))

    set_dpi_aware()
    ctx.set_status(RunState.ARMED, tr("等待切入《绝区零》前台后按 F9 开始（F10 取消）"))
    ctx.log(tr("已进入待命：请将《绝区零》切到主屏前台并停在 {game}页面，按 F9 开始。", game=tr(game_name)))
    wait_for_start_hotkey(ctx)

    ctx.set_status(RunState.RUNNING, tr("正在初始化 DXGI 抓帧与窗口守卫…"))
    ctx.log(tr("收到 F9，启动 {game}自动化。", game=tr(game_name)))

    # PyInstaller 冻结到只读目录时，禁止 comtypes 向包目录写 gen 缓存
    import comtypes.client

    comtypes.client.gen_dir = None
    import dxcam

    with enable_high_res_timer(), dxcam.create(output_color="BGR") as camera:
        entry(Game(camera, ctx))

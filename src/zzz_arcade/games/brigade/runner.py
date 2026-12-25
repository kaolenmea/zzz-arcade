"""怪奇旅伴界面状态机与局循环。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import re
from time import monotonic

import cv2

from zzz_arcade.core.arcade import arcade_screen, expect_screen, open_achievements, open_start_page
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.i18n import tr

from .field import FIELD, field_of, fighting
from .goals import ALL, COLUMNS, HEROES, TITLE, WAVES, Plan, scan, schedule
from .pilot import fight
from .shop import Shop, read_stats
from .stances import stance_for
from .strategy import Purse, shop_around

PAGE_TITLE_BOX = (860, 108, 1060, 162)
HERO_NAME_BOX = (556, 450, 800, 494)
# 没解锁的主角这里写着「主角未解锁」
HERO_BUTTON_BOX = (860, 930, 1060, 980)
RESULT_TITLE_BOX = (826, 100, 1094, 162)
# 「本次成绩：1694300」居中显示，数字越长越靠左
RESULT_LABEL_BOX = (760, 206, 1160, 254)
WAVE_BOX = (900, 70, 1020, 118)
# 整局结束时画面中间挂出的 VICTORY! / DEFEAT! 横幅
BANNER_BOX = (768, 300, 1156, 400)
# 开始游戏时问要不要接着上次退出的那一局
SAVE_BOX = (720, 504, 1192, 548)
DROP_SAVE, LOAD_SAVE = (828, 628), (1126, 628)
# 同一波最多读档重来几次，之后就打到底。重来一次不到一分钟，打回第 7 波要七八分钟，还不一定到得了，所以从第 7 波起多试几次
RETRIES, LATE, LATE_RETRIES = 8, 6, 20
DIFFICULTY_ROWS = (276, 416, 556, 696, 836)


def screen(img, r) -> str | None:
    common = arcade_screen(img, r, TITLE)
    if common is not None:
        return common
    title = r.line(img, PAGE_TITLE_BOX)
    if title == "选择探梦者":
        return "选角"
    if title == "选择难度":
        return "难度"
    if r.line(img, RESULT_LABEL_BOX).startswith("本次成绩"):
        return "结算"
    if "上次的存档" in r.line(img, SAVE_BOX):
        return "存档"
    if re.fullmatch(r"第\d+波", r.line(img, WAVE_BOX)):
        return "对局"
    return None


def expect(g, r, *allowed: str, timeout: float = 5.0) -> str:
    return expect_screen(g, r, screen, *allowed, timeout=timeout)


def pick_hero(g, r, hero: str) -> bool:
    """在选角页用方向键移到目标主角并确认。主角还没解锁时返回 False，停在选角页。"""
    for _ in range(4):
        img = g.frame()
        name = r.line(img, HERO_NAME_BOX)
        if name == hero:
            if "未解锁" in r.line(img, HERO_BUTTON_BOX):
                return False
            g.key("j")
            g.wait(0.9)
            if expect(g, r, "难度", "选角") == "难度":
                return True
            # 刚用鼠标点进来时，第一次按键会被游戏吞掉
            continue
        if name not in HEROES:
            raise Stop(tr("选角页认不出主角名 {name!r}", name=name))
        row, col = divmod(HEROES.index(name), COLUMNS)
        goal_row, goal_col = divmod(HEROES.index(hero), COLUMNS)
        for key, steps in (("s", goal_row - row), ("w", row - goal_row), ("d", goal_col - col), ("a", col - goal_col)):
            for _ in range(steps):
                g.key(key, 0.05)
                g.wait(0.18)
        g.wait(0.2)
    raise Stop(tr("选不到主角 {hero}", hero=hero))


def chosen_difficulty(img) -> int:
    """难度页上现在选中的难度，选中的那一行有青色外框。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    frames = [int((cv2.inRange(hsv[y - 58:y - 42, 700:1220], (75, 60, 200), (95, 255, 255)) > 0).sum()) for y in DIFFICULTY_ROWS]
    if max(frames) < 500:
        raise Stop(tr("难度页看不出选中了哪一行"))
    return frames.index(max(frames)) + 1


def pick_difficulty(g, r, difficulty: int) -> None:
    """用上下键移到目标难度并确认。鼠标点击只会按默认难度开局，不能用。"""
    for _ in range(8):
        now = chosen_difficulty(g.frame())
        if now == difficulty:
            g.key("j")
            g.wait(0.8)
            expect(g, r, "对局", timeout=8)
            return
        g.key("s" if now < difficulty else "w", 0.05)
        g.wait(0.3)
    raise Stop(tr("选不到难度 {difficulty}", difficulty=difficulty))


def wave_number(g, r) -> int:
    """正上方的「第 N 波」。背景里有东西经过时，单帧可能把数字认成别的字。"""
    for _ in range(10):
        text = r.line(g.frame(), WAVE_BOX)
        if found := re.search(r"\d+", text):
            return int(found.group())
        g.wait(0.1)
    raise Stop(tr("波次无法读取：{text!r}", text=text))


def result(img, r) -> tuple[bool, int]:
    """结算页的 (是否通关, 本次成绩)。"""
    text, title = r.line(img, RESULT_LABEL_BOX), r.line(img, RESULT_TITLE_BOX)
    # 数字右边的奖章会认成标点
    score = re.search(r"成绩\D?(\d+)", text)
    if not score:
        raise Stop(tr("结算页本次成绩无法读取 {text!r}", text=text))
    outcome = re.search("VICT|DEFE", title.upper())
    if not outcome:
        raise Stop(tr("结算页的胜负无法读取：{title!r}", title=title))
    return outcome[0] == "VICT", int(score[1])


def after_wave(g, r, *, endless: bool) -> str:
    """一波刚打完时，看接下来是整局结算、无尽波次的下一波，还是商店。无尽波次之间没有商店，隔三秒左右直接开打。"""
    end = monotonic() + (8 if endless else 1.2)
    while monotonic() < end:
        img = g.frame()
        # 横幅只挂一秒左右，之后就是结算页
        if re.search("VICT|DEFE", r.line(img, BANNER_BOX).upper()) or screen(img, r) == "结算":
            return "结算"
        if fighting(field_of(img)):
            return "战斗"
        g.wait(0.05)
    if endless:
        raise Stop(tr("无尽波次没有接着开打"))
    return "商店"


def answer_save(g, button: tuple[int, int], wait: float) -> None:
    """在存档弹窗上点一个按钮。弹窗淡入完之前点击会被吞掉。"""
    g.wait(0.8)
    g.click(*button, wait)


def confirm_exit(g, r) -> str:
    """在退出确认框上点「确认」，返回退到了哪一页。"""
    # 真机上弹窗早已显示完，点下去也会没反应：对局里偶尔一次，从选角页退出时常常要点到第三下
    for _ in range(5):
        g.click(1264, 628, 1.8)
        state = expect(g, r, "退出", "开始", "电玩店")
        if state != "退出":
            return state
    raise Stop(tr("退出确认框点了五次都没反应"))


def press_start(g, r) -> str:
    """在开始页点「开始」，返回进了哪一页。"""
    g.click(1710, 1029, 1.0)
    state = expect(g, r, "选角", "存档", "开始")
    if state == "开始":
        # 和退出确认框一样，点下去偶尔也没反应
        g.click(1710, 1029, 1.0)
        state = expect(g, r, "选角", "存档")
    return state


def rewind(g, r) -> str:
    """快倒下时退出这一局再读档，回到离开上一家店的那一刻：买过的东西和剩下的钱都在，怪会重新来过。

    倒下以后存档就没了。返回读档后的「商店」，或者慢了一步时所在的「结算」「开始」「选角」。
    """
    g.key("esc")
    g.wait(1.2)
    state = expect(g, r, "退出", "结算", "开始")
    if state != "退出":
        return state
    if confirm_exit(g, r) == "电玩店":
        g.click(1710, 1029, 0.9)
        expect(g, r, "开始")
    if press_start(g, r) == "选角":
        # 弹出退出确认框的那一刻已经倒下，没有存档可读了
        return "选角"
    answer_save(g, LOAD_SAVE, 1.5)
    expect(g, r, "对局")
    return "商店"


def climb(g, r, plan: Plan, *, log: Callable[[str], None]) -> tuple[bool, int] | None:
    """从战斗或商店接着打到结算页，返回 (是否通关, 本次成绩)。不求通关的局把要追的都凑齐了，或者求通关的局眼看没戏了，就停在商店里，返回 None。快倒下时读档重来，没来得及退出就倒下了也返回 None。"""
    # wave 是打完了几波，新开的局一波都还没打
    purse = Purse(plan, wave=0)
    stats = read_stats(g, r)
    purse.read(stats)
    retries = 0
    while True:
        fought = fighting(g.frame(FIELD))
        if fought:
            then = "战斗"
            while then == "战斗":
                # 第一波之前没有店，无尽波次之间也没有；卡牌皇后的生命不回满，退回去还是那么多
                flee = retries < (LATE_RETRIES if purse.wave >= LATE else RETRIES) and 0 < purse.wave < WAVES[plan.difficulty] and purse.rest is None
                fled = fight(
                    g, r, speed=stats["速度"], haste=purse.haste, body=purse.body, reach=purse.reach,
                    stance=stance_for(plan.hero), rest=purse.rest, paying=purse.paying, collector=plan.hero == "老顽童", jackpot=purse.jackpot, bumps=purse.build.bumps, bleeds=plan.hero == "咬咬", flee=flee,
                )
                if fled:
                    retries += 1
                    log(tr("第 {wave} 波快倒下了，读档重来（第 {retries} 次）", wave=purse.wave + 1, retries=retries))
                    then = rewind(g, r)
                    continue
                retries = 0
                # 有无限路牌时，最后一波打完还会再开一次店，之后就不再有了
                then = after_wave(g, r, endless=purse.wave >= WAVES[plan.difficulty])
                purse.fought(purse.wave + 1)
            if then == "结算":
                expect(g, r, "结算", timeout=10)
                return result(g.frame(), r)
            if then in ("开始", "选角"):
                log(tr("没来得及退出就倒下了"))
                return None
        purse.fought(wave_number(g, r))
        shop = Shop(g, r, purse.body)
        shop.arrive()
        # 打完一波会自动成长。从商店接着打时，开头已经读过这次进店的面板，按它盖掉上面补记的那几波。
        if fought:
            stats = read_stats(g, r)
        purse.read(stats)
        while True:
            shop_around(shop, purse, log=log)
            if shop.kind == "商店":
                stats = read_stats(g, r)
                purse.read(stats)
                log(tr("属性 {stats}", stats={tr(name): amount for name, amount in stats.items()}))
                if purse.finished:
                    log(tr("要追的都凑齐了，提前收工"))
                    return None
                if purse.hopeless:
                    log(tr("胜算太低，重开"))
                    return None
            if not shop.leave():
                break
            shop.arrive()


def inspect_goals(g, r, previous=None, *, log=None, on_progress=None) -> set[str]:
    """从任意支持的页面回到成就页，核对并领取成就。"""
    state = expect(g, r, "结算", "对局", "退出", "存档", "难度", "选角", "电玩店", "开始", "成就")
    if state == "存档":
        # 先读档再退出，上次没打完的局还留着，等真要开新局时才放弃
        answer_save(g, LOAD_SAVE, 1.5)
        state = expect(g, r, "对局")
    # 难度页退回选角页，选角页退回开始页，结算页直接退回开始页
    while state in ("难度", "选角", "结算", "对局"):
        g.key("esc")
        g.wait(1.2)
        state = expect(g, r, "退出", "选角", "开始", "电玩店")
    if state == "退出":
        state = confirm_exit(g, r)
    elif state == "成就":
        # 列表可能停在中间，重新进一次让它回到开头
        g.click(110, 50, 0.9)
        state = expect(g, r, "电玩店")
    open_achievements(g, state, lambda *allowed: expect(g, r, *allowed))
    return scan(g, r, previous, log=log, on_progress=on_progress)


def start(g, r, plan: Plan) -> bool:
    """从成就页开一局。主角还没解锁时返回 False，停在选角页。"""
    open_start_page(g, lambda *allowed: expect(g, r, *allowed))
    if press_start(g, r) == "存档":
        answer_save(g, DROP_SAVE, 1.2)
        expect(g, r, "选角")
    # 页面淡入完之前按键会被吞掉
    g.wait(0.8)
    if not pick_hero(g, r, plan.hero):
        return False
    pick_difficulty(g, r, plan.difficulty)
    return True


def play(g, r, limit: int, ctx: RunContext) -> set[str]:
    total = len(ALL)
    progress = [0]

    def on_progress(count: int, _earned: list[str]) -> None:
        progress[0] = count
        ctx.set_status(RunState.RUNNING, tr("已核对成就 {count}/{total}", count=count, total=total))
        ctx.set_progress(tr("成就"), count, total)

    attempts: Counter[Plan] = Counter()
    locked: set[str] = set()
    pending = inspect_goals(g, r, log=ctx.log, on_progress=on_progress)
    played = 0
    while played < limit and (plan := schedule(pending, attempts, locked)) is not None:
        label = tr("{hero} · 难度 {difficulty} · {focus}", hero=plan.hero, difficulty=plan.difficulty, focus=tr("、").join(plan.focus))
        ctx.set_status(RunState.RUNNING, tr("第 {n} 局 · {label}", n=played + 1, label=label))
        ctx.set_progress(tr("局数"), played + 1, limit)
        ctx.log(tr("第 {n} 局  {label}", n=played + 1, label=label))
        if start(g, r, plan):
            outcome = climb(g, r, plan, log=ctx.log)
            played += 1
            if outcome is not None:
                won, score = outcome
                ctx.log(tr("第 {n} 局结算  {outcome}  本次成绩={score}", n=played, outcome=tr("通关") if won else tr("阵亡"), score=score))
            attempts[plan] += 1
        else:
            if plan.hero == "咬咬":
                ctx.log(tr("{hero}还没解锁，要先在《噬魂犬3》里跑到 1000 米，本次运行不再选", hero=plan.hero))
            else:
                ctx.log(tr("{hero}还没解锁，本次运行不再选", hero=plan.hero))
            locked.add(plan.hero)
        pending = inspect_goals(g, r, pending, log=ctx.log, on_progress=on_progress)
    if not pending:
        ctx.log(tr("已复核 {total}/{total}。", total=total))
        ctx.set_status(RunState.DONE, tr("已复核 {total}/{total} 全部完成", total=total))
    else:
        ctx.log(tr("剩余 {names}", names=tr("、").join(sorted(pending))))
        ctx.set_status(RunState.DONE, tr("本次结束 · 成就 {count}/{total}", count=progress[0], total=total))
    return pending

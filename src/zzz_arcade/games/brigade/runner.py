"""Bizarre Brigade screen state machine and run loop."""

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
# For locked characters this says 「主角未解锁」
HERO_BUTTON_BOX = (860, 930, 1060, 980)
RESULT_TITLE_BOX = (826, 100, 1094, 162)
# 「本次成绩：1694300」 is centered, so longer numbers start farther left
RESULT_LABEL_BOX = (760, 206, 1160, 254)
WAVE_BOX = (900, 70, 1020, 118)
# The VICTORY! / DEFEAT! banner in the middle of the picture when the whole run ends
BANNER_BOX = (768, 300, 1156, 400)
# The question at the start whether to continue the run left last time
SAVE_BOX = (720, 504, 1192, 548)
DROP_SAVE, LOAD_SAVE = (828, 628), (1126, 628)
# At most how many times to reload the same wave before playing it to the end. A retry takes less
# than a minute, while getting back to wave 7 takes seven or eight and may fail, so allow more from
# wave 7 on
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
    """Move to the character with the direction keys on the character screen and confirm. Return
    False and stay there if it is still locked.
    """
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
            # Right after entering with a mouse click, the game swallows the first key press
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
    """The difficulty selected on the difficulty screen; the selected row has a cyan border."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    frames = [int((cv2.inRange(hsv[y - 58:y - 42, 700:1220], (75, 60, 200), (95, 255, 255)) > 0).sum()) for y in DIFFICULTY_ROWS]
    if max(frames) < 500:
        raise Stop(tr("难度页看不出选中了哪一行"))
    return frames.index(max(frames)) + 1


def pick_difficulty(g, r, difficulty: int) -> None:
    """Move to the difficulty with the up and down keys and confirm. Clicking with the mouse always
    starts the default difficulty, so it cannot be used.
    """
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
    """The wave text at the top center. When something passes in the background, a single frame may
    misread the number.
    """
    for _ in range(10):
        text = r.line(g.frame(), WAVE_BOX)
        if found := re.search(r"\d+", text):
            return int(found.group())
        g.wait(0.1)
    raise Stop(tr("波次无法读取：{text!r}", text=text))


def result(img, r) -> tuple[bool, int]:
    """(whether cleared, score) from the results screen."""
    text, title = r.line(img, RESULT_LABEL_BOX), r.line(img, RESULT_TITLE_BOX)
    # The medal right of the number is read as punctuation
    score = re.search(r"成绩\D?(\d+)", text)
    if not score:
        raise Stop(tr("结算页本次成绩无法读取 {text!r}", text=text))
    outcome = re.search("VICT|DEFE", title.upper())
    if not outcome:
        raise Stop(tr("结算页的胜负无法读取：{title!r}", title=title))
    return outcome[0] == "VICT", int(score[1])


def after_wave(g, r, *, endless: bool) -> str:
    """Right after a wave, see whether the results, the next endless wave or a shop follows. There
    is no shop between endless waves; the next one starts after about three seconds.
    """
    end = monotonic() + (8 if endless else 1.2)
    while monotonic() < end:
        img = g.frame()
        # The banner stays for only about a second before the results screen
        if re.search("VICT|DEFE", r.line(img, BANNER_BOX).upper()) or screen(img, r) == "结算":
            return "结算"
        if fighting(field_of(img)):
            return "战斗"
        g.wait(0.05)
    if endless:
        raise Stop(tr("无尽波次没有接着开打"))
    return "商店"


def answer_save(g, button: tuple[int, int], wait: float) -> None:
    """Click a button in the save dialog. Clicks are swallowed until it has faded in."""
    g.wait(0.8)
    g.click(*button, wait)


def confirm_exit(g, r) -> str:
    """Click confirm in the exit dialog and return which screen it led to."""
    # On a real machine clicks can do nothing even long after the dialog has appeared: occasionally
    # during a run, while leaving the character screen often takes three clicks
    for _ in range(5):
        g.click(1264, 628, 1.8)
        state = expect(g, r, "退出", "开始", "电玩店")
        if state != "退出":
            return state
    raise Stop(tr("退出确认框点了五次都没反应"))


def press_start(g, r) -> str:
    """Click start on the start screen and return which screen opened."""
    g.click(1710, 1029, 1.0)
    state = expect(g, r, "选角", "存档", "开始")
    if state == "开始":
        # As with the exit dialog, a click occasionally does nothing
        g.click(1710, 1029, 1.0)
        state = expect(g, r, "选角", "存档")
    return state


def rewind(g, r) -> str:
    """When about to fall, exit the run and reload to the moment of leaving the last shop: items and
    money are kept, and the enemies start over.

    After falling the save is gone. Return the shop screen after reloading, or the results, start
    or character screen if it was too late.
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
        # It had already fallen when the exit dialog appeared, so there is no save to load
        return "选角"
    answer_save(g, LOAD_SAVE, 1.5)
    expect(g, r, "对局")
    return "商店"


def climb(g, r, plan: Plan, *, log: Callable[[str], None]) -> tuple[bool, int] | None:
    """Play from a battle or shop to the results screen and return (whether cleared, score). Runs
    not aimed at clearing stop in the shop once all goals are met, as do runs aimed at clearing
    that have no chance left, and return None. When about to fall, reload and retry; if it falls
    before it can exit, also return None.
    """
    # wave is how many waves are done; a new run has none
    purse = Purse(plan, wave=0)
    stats = read_stats(g, r)
    purse.read(stats)
    retries = 0
    while True:
        fought = fighting(g.frame(FIELD))
        if fought:
            then = "战斗"
            while then == "战斗":
                # There is no shop before the first wave or between endless waves; the health of
                # 卡牌皇后 is not refilled, so going back would not change it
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
                # With an endless signpost, one more shop opens after the last wave and none after
                # that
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
        # Finishing a wave brings automatic growth. When continuing from a shop, the panel of this
        # visit was already read at the start and overrides the waves added above.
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
    """Return from any supported screen to the achievements screen, then check and claim
    achievements.
    """
    state = expect(g, r, "结算", "对局", "退出", "存档", "难度", "选角", "电玩店", "开始", "成就")
    if state == "存档":
        # Load the save and then exit, so the unfinished run is kept and only abandoned when a new
        # one really starts
        answer_save(g, LOAD_SAVE, 1.5)
        state = expect(g, r, "对局")
    # The difficulty screen returns to the character screen, that to the start screen, and the
    # results screen directly to the start screen
    while state in ("难度", "选角", "结算", "对局"):
        g.key("esc")
        g.wait(1.2)
        state = expect(g, r, "退出", "选角", "开始", "电玩店")
    if state == "退出":
        state = confirm_exit(g, r)
    elif state == "成就":
        # The list may be scrolled to the middle, so enter again to return to the top
        g.click(110, 50, 0.9)
        state = expect(g, r, "电玩店")
    open_achievements(g, state, lambda *allowed: expect(g, r, *allowed))
    return scan(g, r, previous, log=log, on_progress=on_progress)


def start(g, r, plan: Plan) -> bool:
    """Start a run from the achievements screen. Return False and stay on the character screen if
    the character is still locked.
    """
    open_start_page(g, lambda *allowed: expect(g, r, *allowed))
    if press_start(g, r) == "存档":
        answer_save(g, DROP_SAVE, 1.2)
        expect(g, r, "选角")
    # Key presses are swallowed until the screen has faded in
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

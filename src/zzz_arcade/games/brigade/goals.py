"""The 63 Bizarre Brigade achievements, unlock conditions of the 28 main characters and planning of
runs.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass

from zzz_arcade.core.arcade import scan_achievements

TITLE = "怪奇旅伴"

# Order on the character screen, left to right and top to bottom, 7 per row
HEROES = (
    "阿工", "凝视汪", "玉菜", "大壶", "瓷偶", "滑滑", "卡牌国王",
    "老顽童", "袋袋", "猫骑士", "赤鳞", "咬咬", "紫紫", "橙橙",
    "阿吞", "冰宝", "斗笠客", "卡牌皇后", "铠壳", "盒壳", "绽壳",
    "铃", "哲", "妮可", "安比", "比利", "猫又", "邦堡堡",
)
COLUMNS = 7
# Waves on each difficulty
WAVES = {1: 4, 2: 6, 3: 10, 4: 10, 5: 10}

# Clear difficulty 5 with this character
MASTERY = {
    "阿工": "脱离噩梦", "凝视汪": "死亡凝视", "玉菜": "白菜扎根", "大壶": "蒸汽力量！", "瓷偶": "梦幻娃娃",
    "滑滑": "光滑如新", "卡牌国王": "王国伟业", "老顽童": "科研成就", "袋袋": "资源回收", "猫骑士": "喵喵冲锋",
    "赤鳞": "人鱼传说", "咬咬": "冥府再临", "紫紫": "紫色传奇", "橙橙": "橙色史诗", "阿吞": "探险家的荣耀",
    "冰宝": "冰雪传说", "斗笠客": "英雄之旅", "卡牌皇后": "皇室典范", "铠壳": "一言不发", "盒壳": "半开半合",
    "绽壳": "完全绽放", "铃": "头号绳匠", "哲": "最强店长", "妮可": "盆满钵满", "安比": "雷霆万束",
    "比利": "机械狂潮", "猫又": "别惹猫咪", "邦堡堡": "美味风暴",
}
# Clear any difficulty with this character
CLEAR = {"阿工": "入睡", "妮可": "精打细算", "安比": "再看一部", "比利": "限量手办"}
DIFFICULTY = {1: "热血实习", 2: "加班战神", 3: "麻木探索", 4: "重燃信念", 5: "无梦英雄"}
SCORE = {50_000: "初级探梦者", 500_000: "中级探梦者", 1_000_000: "梦境探索专家", 2_000_000: "清扫梦魇", 5_000_000: "寻找苏醒之道"}
GOLD = {200: "黄金狂想", 500: "超级富翁", 800: "富可敌国"}
PARTY = {10: "朋友，朋友！", 15: "伙伴盛宴"}
# A stat reaches this value
STAT = {
    "生命": ("身体强健", 121), "护甲": ("不可撼动", 15), "生命恢复": ("无尽忍耐", 10), "攻击范围": ("火力全开", 100),
    "弹道数量": ("精准扫射", 6), "暴击率": ("弱点瞄准", 100), "额外伤害": ("致命打击", 100), "幸运": ("时运来临", 50),
    "闪避": ("闪避大师", 60), "攻击速度": ("极限出招", 70), "速度": ("来去如风", 50), "工资": ("退休生活", 200),
    "分数倍率": ("所向无敌", 120),
}
ONE_LIFE, WAVE_12, GIANT = "极限挣扎", "停不下来", "该减肥了"
ALL = frozenset(
    set(MASTERY.values()) | set(CLEAR.values()) | set(DIFFICULTY.values()) | set(SCORE.values()) | set(GOLD.values())
    | set(PARTY.values()) | {name for name, _ in STAT.values()} | {ONE_LIFE, WAVE_12, GIANT}
)

# Achievements that unlock a character. 阿工, 橙橙 and 妮可, not listed, need no unlocking; 咬咬 requires
# reaching 1000 m in Soul Hounds III, which cannot be told from this game's achievements and is only
# found out when choosing the character
UNLOCK = {
    "凝视汪": "来去如风", "玉菜": "入睡", "大壶": "不可撼动", "瓷偶": "超级富翁", "滑滑": "无尽忍耐", "卡牌国王": "退休生活",
    "老顽童": "麻木探索", "袋袋": "时运来临", "猫骑士": "无梦英雄", "赤鳞": "重燃信念", "紫紫": "伙伴盛宴", "阿吞": "加班战神",
    "冰宝": "精准扫射", "斗笠客": ONE_LIFE, "卡牌皇后": "致命打击", "铠壳": "弱点瞄准", "盒壳": "火力全开", "绽壳": "清扫梦魇",
    "铃": "所向无敌", "哲": WAVE_12, "安比": "精打细算", "比利": "再看一部", "猫又": "限量手办", "邦堡堡": GIANT,
}


# Achievements that depend only on whether the results screen says cleared
CLEARING = frozenset({*MASTERY.values(), *CLEAR.values(), *DIFFICULTY.values()})
# These count only the panel and team at the moment of leaving; reaching them midway and dropping
# below again does not count. In a real run 妮可's bonus damage reached 105 but was only 45 at the
# end, and 「致命打击」 was not awarded
ON_LEAVING = frozenset({name for name, _ in STAT.values()} | {*PARTY.values(), ONE_LIFE, GIANT})
# Characters to clear difficulties with: in real runs 玉菜 went all the way to difficulty 4, and the
# poison of 阿吞 takes health by percentage, which is especially effective against bosses
VANGUARD = ("玉菜", "阿吞", "阿工")
# Those who do not shoot or deal much less damage struggle in the first waves of the simulations, so
# they come last
SHAKY = ("滑滑", "卡牌国王")
# Characters whose traits make it easiest, best first
SPECIALIST = {
    "精准扫射": ("玉菜", "比利"), "来去如风": ("邦堡堡", "橙橙", "猫又"), "退休生活": ("妮可", "滑滑"), "时运来临": ("妮可", "绽壳", "老顽童", "猫骑士"),
    "闪避大师": ("凝视汪", "安比", "猫骑士"), "弱点瞄准": ("凝视汪", "比利"), "致命打击": ("妮可", "斗笠客", "猫又"),
    "不可撼动": ("邦堡堡", "卡牌皇后", "安比"), "身体强健": ("橙橙", "妮可", "袋袋"), "火力全开": ("妮可", "玉菜", "哲"),
    "无尽忍耐": ("瓷偶", "凝视汪", "玉菜"), "极限出招": ("猫又", "比利", "阿工"), "所向无敌": ("紫紫", "玉菜", "阿工"),
    WAVE_12: ("妮可", "斗笠客", "凝视汪", "猫又"), GIANT: ("妮可",), PARTY[10]: ("妮可", "绽壳"), PARTY[15]: ("妮可", "绽壳"), ONE_LIFE: ("玉菜", "妮可"),
    **dict.fromkeys(GOLD.values(), ("猫又", "阿吞", "滑滑", "阿工")), **dict.fromkeys(SCORE.values(), VANGUARD),
}
# Going for these ruins the run, so do not combine them with clearing it: attack range relies on
# fuel that greatly lowers attack speed, and at 1 health clearing is out of the question
WRECKING = ("火力全开", ONE_LIFE)
# Estimate how many achievements a run can get, for ranking only. CHANCE is the chance to clear it,
# CLAIM the chance of a special goal by how well it suits the character.
CHANCE = {1: 0.95, 2: 0.9, 3: 0.8, 4: 0.6, 5: 0.4}
# On difficulty 3, income from wave 5 on is only about 70% of that on higher difficulties in real
# runs, which makes special goals harder. Difficulty 2 is only used for getting down to 1 health.
SPECIAL_WEIGHT = {2: 1, 3: 0.85, 4: 1, 5: 1}
CLAIM = (0.8, 0.6, 0.45, 0.3)
# At most how many special goals to pursue in one run; more would spread the money too thin
CROWDED = 7


@dataclass(frozen=True)
class Plan:
    hero: str
    difficulty: int
    # Achievements to get in this run; if none, just clear it
    focus: tuple[str, ...] = ()
    # Not pursued deliberately, only taken when one step away
    also: tuple[str, ...] = ()

    @property
    def clearing(self) -> bool:
        return not self.focus or any(name in CLEARING for name in self.focus)


def scan(g, r, previous=None, log=None, on_progress=None) -> set[str]:
    return scan_achievements(g, r, TITLE, ALL, previous, log=log, on_progress=on_progress, max_pages=20)


def top_difficulty(pending: set[str]) -> int:
    """Highest difficulty available: clearing one unlocks the next, and difficulty 2 is open from
    the start.
    """
    return next((level for level in range(2, 6) if DIFFICULTY[level] in pending), 5)


def _clears(hero: str, difficulty: int, pending: Collection[str]) -> tuple[str, ...]:
    """Achievements this character can get by clearing this difficulty."""
    names = (DIFFICULTY[difficulty], CLEAR.get(hero), MASTERY[hero] if difficulty == 5 else None)
    return tuple(name for name in names if name in pending)


def _specials(hero: str, difficulty: int, pending: Collection[str]) -> list[str]:
    """Special goals this character can pursue together in one run on this difficulty, best suited
    first. Runs shorter than ten waves cannot complete them, and the endless signpost does not
    appear either.
    """
    if WAVES[difficulty] < 10:
        return []
    # Pursue the highest score and coin tier; lower ones come along the way
    passed = {name for ladder in (SCORE, GOLD) for name in [rung for rung in ladder.values() if rung in pending][:-1]}
    names = [name for name, heroes in SPECIALIST.items() if hero in heroes and name in pending and name not in passed and name != ONE_LIFE]
    return sorted(names, key=lambda name: SPECIALIST[name].index(hero))[:CROWDED]


def schedule(pending: set[str], attempts: Mapping[Plan, int], locked: Collection[str] = ()) -> Plan | None:
    """Choose the plan expected to yield the most achievements. Retries of clearing are weighted
    down by character and difficulty, retries of special goals by character and goal. locked are
    characters found locked when choosing.
    """
    top = top_difficulty(pending)

    def tries(hero: str, alike: Callable[[Plan], bool]) -> int:
        return sum(count for plan, count in attempts.items() if plan.hero == hero and alike(plan))

    def promise(plan: Plan) -> float:
        hero, level = plan.hero, plan.difficulty
        win = CHANCE[level] * (1 - 0.1 * VANGUARD.index(hero) if hero in VANGUARD else 0.4 if hero in SHAKY else 0.7)
        win *= 0.6 ** tries(hero, lambda past: past.difficulty == level and past.clearing)
        # Every character has to clear the highest difficulty eventually, so what comes along with
        # that is not worth a separate run on a lower one
        along = {*_clears(hero, top, pending), *_specials(hero, top, pending)} - {*WRECKING} if level != top and MASTERY[hero] in pending else ()
        total = 0.0
        for name in plan.focus:
            if name in CLEARING:
                # Clearing the highest difficulty opens the next, and all later characters are
                # waiting for it
                chance = win * (3 if name == DIFFICULTY[top] else 1)
            else:
                weight = CHANCE[level] if name == WAVE_12 else SPECIAL_WEIGHT[level]
                chance = CLAIM[SPECIALIST[name].index(hero)] * weight * 0.6 ** tries(hero, lambda past: name in past.focus)
            # Take achievements that unlock new characters first
            total += chance * (1.2 if name in UNLOCK.values() else 1) * (0.5 if name in along else 1)
        return total

    options = []
    for hero in HEROES:
        if hero in locked or UNLOCK.get(hero) in pending:
            continue
        focuses = [
            (level, (*_clears(hero, level, pending), *(name for name in _specials(hero, level, pending) if name not in WRECKING)))
            for level in sorted({1, min(3, top), top})
        ]
        focuses.append((top, tuple(_specials(hero, top, pending))))
        if ONE_LIFE in pending and hero in SPECIALIST[ONE_LIFE]:
            # The lower the difficulty, the easier it is to survive with little health; difficulty 1
            # has only three shops, not enough to get down to 1
            focuses.append((2, (ONE_LIFE,)))
        for level, focus in focuses:
            if focus:
                options.append(Plan(hero, level, focus, tuple(name for name, _ in STAT.values() if name in pending and name not in focus)))
    return max(options, key=promise, default=None)

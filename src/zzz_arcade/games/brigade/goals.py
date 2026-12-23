"""怪奇旅伴 63 项成就、28 名主角的解锁条件与排局。"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass

from zzz_arcade.core.arcade import scan_achievements

TITLE = "怪奇旅伴"

# 选角页从左到右、从上到下的顺序，每行 7 个
HEROES = (
    "阿工", "凝视汪", "玉菜", "大壶", "瓷偶", "滑滑", "卡牌国王",
    "老顽童", "袋袋", "猫骑士", "赤鳞", "咬咬", "紫紫", "橙橙",
    "阿吞", "冰宝", "斗笠客", "卡牌皇后", "铠壳", "盒壳", "绽壳",
    "铃", "哲", "妮可", "安比", "比利", "猫又", "邦堡堡",
)
COLUMNS = 7
# 每个难度打几波
WAVES = {1: 4, 2: 6, 3: 10, 4: 10, 5: 10}

# 用该主角通关难度 5
MASTERY = {
    "阿工": "脱离噩梦", "凝视汪": "死亡凝视", "玉菜": "白菜扎根", "大壶": "蒸汽力量！", "瓷偶": "梦幻娃娃",
    "滑滑": "光滑如新", "卡牌国王": "王国伟业", "老顽童": "科研成就", "袋袋": "资源回收", "猫骑士": "喵喵冲锋",
    "赤鳞": "人鱼传说", "咬咬": "冥府再临", "紫紫": "紫色传奇", "橙橙": "橙色史诗", "阿吞": "探险家的荣耀",
    "冰宝": "冰雪传说", "斗笠客": "英雄之旅", "卡牌皇后": "皇室典范", "铠壳": "一言不发", "盒壳": "半开半合",
    "绽壳": "完全绽放", "铃": "头号绳匠", "哲": "最强店长", "妮可": "盆满钵满", "安比": "雷霆万束",
    "比利": "机械狂潮", "猫又": "别惹猫咪", "邦堡堡": "美味风暴",
}
# 用该主角通关任意难度
CLEAR = {"阿工": "入睡", "妮可": "精打细算", "安比": "再看一部", "比利": "限量手办"}
DIFFICULTY = {1: "热血实习", 2: "加班战神", 3: "麻木探索", 4: "重燃信念", 5: "无梦英雄"}
SCORE = {50_000: "初级探梦者", 500_000: "中级探梦者", 1_000_000: "梦境探索专家", 2_000_000: "清扫梦魇", 5_000_000: "寻找苏醒之道"}
GOLD = {200: "黄金狂想", 500: "超级富翁", 800: "富可敌国"}
PARTY = {10: "朋友，朋友！", 15: "伙伴盛宴"}
# 属性达到该值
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

# 解锁该主角要先完成的成就；没列的阿工、橙橙、妮可不用解锁，咬咬要在《噬魂犬3》里跑到 1000 米，
# 从本游戏的成就看不出有没有解锁，选角时才知道
UNLOCK = {
    "凝视汪": "来去如风", "玉菜": "入睡", "大壶": "不可撼动", "瓷偶": "超级富翁", "滑滑": "无尽忍耐", "卡牌国王": "退休生活",
    "老顽童": "麻木探索", "袋袋": "时运来临", "猫骑士": "无梦英雄", "赤鳞": "重燃信念", "紫紫": "伙伴盛宴", "阿吞": "加班战神",
    "冰宝": "精准扫射", "斗笠客": ONE_LIFE, "卡牌皇后": "致命打击", "铠壳": "弱点瞄准", "盒壳": "火力全开", "绽壳": "清扫梦魇",
    "铃": "所向无敌", "哲": WAVE_12, "安比": "精打细算", "比利": "再看一部", "猫又": "限量手办", "邦堡堡": GIANT,
}


# 只看结算是否通关的成就
CLEARING = frozenset({*MASTERY.values(), *CLEAR.values(), *DIFFICULTY.values()})
# 只看离开那一刻的面板和队伍，中途达标、结束前又掉下去的不给。真机妮可的额外伤害到过 105，结算时只剩 45，「致命打击」就没拿到
ON_LEAVING = frozenset({name for name, _ in STAT.values()} | {*PARTY.values(), ONE_LIFE, GIANT})
# 打通难度靠这几名：真机里玉菜一路通到难度 4，阿吞的毒按百分比扣血，对首领特别有效
VANGUARD = ("玉菜", "阿吞", "阿工")
# 自己不开火或伤害大减，模拟里前几波就很吃力，排在后面
SHAKY = ("滑滑", "卡牌国王", "老顽童")
# 哪些主角的特性最容易拿到，越靠前越合适
SPECIALIST = {
    "精准扫射": ("玉菜", "比利"), "来去如风": ("邦堡堡", "橙橙", "猫又"), "退休生活": ("妮可", "滑滑"), "时运来临": ("妮可", "绽壳", "老顽童", "猫骑士"),
    "闪避大师": ("凝视汪", "安比", "猫骑士"), "弱点瞄准": ("凝视汪", "比利"), "致命打击": ("妮可", "斗笠客", "猫又"),
    "不可撼动": ("邦堡堡", "卡牌皇后", "安比"), "身体强健": ("橙橙", "妮可", "袋袋"), "火力全开": ("妮可", "玉菜", "哲"),
    "无尽忍耐": ("瓷偶", "凝视汪", "玉菜"), "极限出招": ("猫又", "比利", "阿工"), "所向无敌": ("紫紫", "玉菜", "阿工"),
    WAVE_12: ("妮可", "斗笠客", "凝视汪", "猫又"), GIANT: ("妮可",), PARTY[10]: ("妮可", "绽壳"), PARTY[15]: ("妮可", "绽壳"), ONE_LIFE: ("玉菜", "妮可"),
    **dict.fromkeys(GOLD.values(), ("猫又", "阿吞", "滑滑", "阿工")), **dict.fromkeys(SCORE.values(), VANGUARD),
}
# 凑它们会拖垮这一局，不和通关一起追：攻击范围靠大减攻速的燃料，压到 1 点生命就别想通关了
WRECKING = ("火力全开", ONE_LIFE)
# 估算一局能拿几项用，只比较先后。CHANCE 估通关把握，CLAIM 按拿手程度估专项把握。
CHANCE = {1: 0.95, 2: 0.9, 3: 0.8, 4: 0.6, 5: 0.4}
# 真机难度 3 从第 5 波起进账只有高难度的七成左右，凑专项更吃力。难度 2 只用来压到 1 生命。
SPECIAL_WEIGHT = {2: 1, 3: 0.85, 4: 1, 5: 1}
CLAIM = (0.8, 0.6, 0.45, 0.3)
# 一局最多专门追几项，再多钱就摊薄了
CROWDED = 7


@dataclass(frozen=True)
class Plan:
    hero: str
    difficulty: int
    # 这一局要拿的成就，没有就只求通关
    focus: tuple[str, ...] = ()
    # 不专门去堆，差一步就能凑齐时顺手拿的
    also: tuple[str, ...] = ()

    @property
    def clearing(self) -> bool:
        return not self.focus or any(name in CLEARING for name in self.focus)


def scan(g, r, previous=None, log=None, on_progress=None) -> set[str]:
    return scan_achievements(g, r, TITLE, ALL, previous, log=log, on_progress=on_progress, max_pages=20)


def top_difficulty(pending: set[str]) -> int:
    """能选的最高难度：通关一个难度才开放下一个，难度 2 一开始就开放。"""
    return next((level for level in range(2, 6) if DIFFICULTY[level] in pending), 5)


def _clears(hero: str, difficulty: int, pending: Collection[str]) -> tuple[str, ...]:
    """这名主角通关这个难度能拿的成就。"""
    names = (DIFFICULTY[difficulty], CLEAR.get(hero), MASTERY[hero] if difficulty == 5 else None)
    return tuple(name for name in names if name in pending)


def _specials(hero: str, difficulty: int, pending: Collection[str]) -> list[str]:
    """这名主角在这个难度一局里能一起追的专项，拿手的在前。打不满十波的凑不齐，无限路牌也见不着。"""
    if WAVES[difficulty] < 10:
        return []
    # 分数和金币追最高的一档，低的顺路就有
    passed = {name for ladder in (SCORE, GOLD) for name in [rung for rung in ladder.values() if rung in pending][:-1]}
    names = [name for name, heroes in SPECIALIST.items() if hero in heroes and name in pending and name not in passed and name != ONE_LIFE]
    return sorted(names, key=lambda name: SPECIALIST[name].index(hero))[:CROWDED]


def schedule(pending: set[str], attempts: Mapping[Plan, int], locked: Collection[str] = ()) -> Plan | None:
    """挑预计能多拿几项的计划。通关重试按主角和难度降权，专项重试按主角和目标降权。locked 是选角时发现还没解锁的主角。"""
    top = top_difficulty(pending)

    def tries(hero: str, alike: Callable[[Plan], bool]) -> int:
        return sum(count for plan, count in attempts.items() if plan.hero == hero and alike(plan))

    def promise(plan: Plan) -> float:
        hero, level = plan.hero, plan.difficulty
        win = CHANCE[level] * (1 - 0.1 * VANGUARD.index(hero) if hero in VANGUARD else 0.4 if hero in SHAKY else 0.7)
        win *= 0.6 ** tries(hero, lambda past: past.difficulty == level and past.clearing)
        # 每名主角早晚要通关最高难度，到时候能顺路拿的不值得另开一局低难度
        along = {*_clears(hero, top, pending), *_specials(hero, top, pending)} - {*WRECKING} if level != top and MASTERY[hero] in pending else ()
        total = 0.0
        for name in plan.focus:
            if name in CLEARING:
                # 打通最高难度才能开下一档，后面所有主角都等着
                chance = win * (3 if name == DIFFICULTY[top] else 1)
            else:
                weight = CHANCE[level] if name == WAVE_12 else SPECIAL_WEIGHT[level]
                chance = CLAIM[SPECIALIST[name].index(hero)] * weight * 0.6 ** tries(hero, lambda past: name in past.focus)
            # 能解锁新主角的先拿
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
            # 难度越低，血少的时候越活得下来；难度 1 只有三家店，来不及压到 1
            focuses.append((2, (ONE_LIFE,)))
        for level, focus in focuses:
            if focus:
                options.append(Plan(hero, level, focus, tuple(name for name, _ in STAT.values() if name in pending and name not in focus)))
    return max(options, key=promise, default=None)

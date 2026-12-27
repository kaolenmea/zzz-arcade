"""Shop decisions: everything owned is turned into a single number, and an item is worth the
difference it makes. Unless noted otherwise, values are in coins after wave 1.

Damage and survival are products, so their logarithms are added: the higher attack speed, shots
or percent damage already are, the less more of them is worth, and whatever is lacking is worth
the most.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher, get_close_matches
from functools import lru_cache
from math import ceil, exp, hypot, inf, lgamma, log, prod
import re
from typing import NamedTuple
from unicodedata import normalize

from zzz_arcade.core.runtime import Stop
from zzz_arcade.i18n import tr

from .builds import ABSORBED, ALTAR_MATES, BONDS, BUILDS, FUSIONS, ITEMS, MATES, MERGES, PROWESS, SEEN, SPELLINGS, UPGRADED, Build, Mate
from .card import Card
from .goals import CLEARING, GIANT, GOLD, HEROES, ON_LEAVING, ONE_LIFE, PARTY, SCORE, STAT, WAVE_12, WAVES, Plan
from .shop import Price, Shop
from .stances import Stance, stance_for
from .steering import BASE_SPEED, MONSTER_SPEED, SLOWEST

# Everything below is listed by wave. Prices for the first nine waves come from real runs without
# discounts. A shop after wave 10 exists only with an endless signpost, so its price is extrapolated
# from the last few waves. Income is the average of real runs without wages; the last two waves were
# never played.
PRICE_LEVEL = (1.0, 1.25, 1.88, 2.73, 3.75, 4.85, 6.7, 7.45, 8.6, 9.7)
INCOME = (58, 54, 110, 250, 260, 330, 600, 350, 690, 800, 800, 800)
SECONDS = (20, 25, 30, 30, 35, 35, 40, 40, 45, 60, 15, 15)
BOSSES = (4, 7, 10, 11)
# NEED is the damage per second each wave requires, derived with the formulas below from the area
# and health bars of the enemies in recordings. Waves 11 and 12 are extrapolated, with only one real
# run.
NEED = (7, 16, 28, 45, 52, 70, 100, 130, 170, 300, 290, 370)
# Hits taken in a wave with just enough damage per second at speed 0, without the extra for ramming
# or standing still. The first 10 waves come from the total health lost in 36 waves on difficulty 5
# by characters who dodge, after enemies were no longer missed; wave 10 has only one run, and waves
# 11 and 12 are extrapolated.
# Waves 3 and 4 were estimated again from all real logs: total health lost in 56 recorded waves and
# points of health lost in 8 waves of 卡牌皇后, then checked against which runs survived.
HITS = (0.3, 0.5, 1, 2.4, 3.1, 3.5, 5.3, 6.5, 5.7, 16, 12, 12)
# Even very high damage per second does not prevent all hits, and the more so later on: this many
# more per wave from wave 5. Fitted to 237 real waves (without 卡牌皇后) by held-out likelihood,
# much better than a fixed 2 extra hits, which predicts 10 hits for waves 8 to 10 where 15 were
# taken.
# 卡牌皇后 is excluded: every point of its health is gone for good, so steering never trades health for
# coins, and in the 41 waves counted it took fewer hits than even without this.
SCRAPES = 1.86
# Health lost per hit on difficulty 3 with 0 armor, averaged over the same telemetry weighted by
# health lost
BLOW = (2.5, 2.6, 2.7, 3.4, 4.1, 5, 6.8, 7.2, 7.5, 8, 9.5, 10)
# Enemy health and attack on each difficulty relative to difficulty 3. Health lost per hit was
# measured; the health factor rests on few samples.
TOUGHNESS = {1: 0.7, 2: 0.9, 3: 1.0, 4: 1.15, 5: 1.3}
FIERCENESS = {1: 0.7, 2: 0.9, 3: 1.0, 4: 1.15, 5: 1.4}

LAST_WAVE, ENDLESS, DONUT = "终结路牌", "无限路牌", "受潮甜甜圈"
# At most 20 refreshes and 20 purchases per shop; further clicks do nothing.
LIMIT = 20
# Chests opened per wave with 0 treasure hunting, counted in 44 real waves: with a master key each
# one gives 3 more luck, and for 阿吞 each gives 1 more health.
# After subtracting automatic growth and purchases there were 50 in total, a whole number every
# time. Wave 1 has no samples, and from wave 10 on it is extrapolated. Steering did not recognize
# every chest then, so there can only be more now.
CHESTS = (0.1, 0.1, 0.1, 0.7, 0.7, 0.7, 1.4, 1.4, 1.4, 2, 0.5, 0.5)
ROLL_GAIN = {"商店": 0.45, "祭坛": 0.2}
# The left and right stalls always hold items; the middle one is a companion about 70% of the time.
MATE_CHANCE = 0.7
# The level of items in normal shops depends only on luck, not on the wave. The chances of level 2
# or higher, level 3 or higher, and level 4 are logistic regressions given as (intercept, increase
# per ln(1+luck)).
# 1036 real items: at 0 luck almost 70% are level 1, above 15 only 20%, and with negative luck all
# 55 were level 1.
TIER_ODDS = ((-1.02, 0.66), (-2.98, 0.42), (-5.87, 0.58))
# Altars offer only level 3 and 4 items; estimated from the 91 seen in real runs.
ALTAR_ODDS = (0, 0, 0.86, 0.14)
# After a fusion at an altar, each altar slot is an endless signpost with about this chance until
# one is bought. It was 51 of the 73 cards read at two real altars; those too expensive were not
# read, so this is set a bit lower.
SIGN_CHANCE = 0.6

DRINKS = {
    "苏打茶", "桃子海", "怪草园", "午后惊醒", "氧泡", "午夜狂歌", "悠悠时光", "果恋", "黄燃料", "橙悦", "热咖啡",
    "清柠山泉", "摇滚桑葚", "半夜12点", "维C浪潮", "必醒", "玫瑰矿泉水", "胜道", "狂热颜料", "抹茶蜂蜜", "平和水",
    "无茶苏打茶", "桃子湖", "荒草园", "傍晚小憩", "纯氧", "午夜之音", "恍惚时刻", "禁止果恋", "灰燃料", "橙怨",
    "温咖啡", "柠檬精", "电音葡萄", "正午12点", "涓流维C", "别睡！", "荆棘之河", "输途", "冷酷颜料", "海苔蜂蜜", "安宁水",
}
# These grow only with each drink bought, so after buying them the bottles really bought are counted
PER_DRINK = {"怪味饮料", "诡道饮料", "清泉水", "纯净水"}
# Items the formulas do not cover, that may be good or bad, or that ruin the run; bought only if the
# route names them.
UNSURE = {
    "红色套娃", "香水", "香水小样", "图钉", "生锈图钉", "饺子", "露馅饺子", "营养三明治", "重口三明治", "机器人卡牌", "生日蜡烛",
    "沉默蜡烛", "土豆", "月亮纸徽章", "月亮折纸徽章", "胆怯", "胆怯（妮可版）", "灵魂天平", "残缺果核", "便当盒", "腐烂便当盒", "汇聚的希望",
    "缠绕的噩梦", "散落的希望", "失控的噩梦", "寂静闹钟", "聒噪的闹钟", "愤怒", "恼火", "谎言", "谣言", "睡莲", "枯萎睡莲", "酸味橘子",
    "苦涩青桔", "尖刺瑜伽球", "漏气瑜伽球", "谜之工作证", "掉毛羽毛笔", "干劲", "摆烂", "冰凉团扇", "狂暴团扇", "盒装鱼油", "袋装鱼油", "小房子", "沽名钓誉",
}
# Not bought normally, only while going for a certain achievement. Those that ruin the next waves
# are bought only in runs not meant to be cleared.
TOOLS = {
    "火力全开": ("灰燃料",), "致命打击": ("谣言", "谎言"), GIANT: (DONUT,),
    PARTY[10]: ("沉默蜡烛", "生日蜡烛"), PARTY[15]: ("沉默蜡烛", "生日蜡烛"),
    ONE_LIFE: ("散落的希望", "汇聚的希望", "月亮纸徽章", "月亮折纸徽章", "红色套娃", "小房子", "沉默蜡烛", "生日蜡烛"),
}
RUINOUS = {"灰燃料", "谣言", "谎言"}
# Body size from one 受潮甜甜圈. Guides say buying it is enough for 「该减肥了」; the game does not state the
# threshold.
GIANT_SIZE = 300
# Companions that train while shopping: how many percent their own damage grows with each refresh or
# drink bought, as (level 1, level 2)
DRILLS = {"眯眼狐": ("刷新", 5, 15), "外星客": ("饮料", 5, 25)}
# Refreshes and drinks to expect in each later shop, set below the average of all characters in real
# runs
HABITS = {"刷新": 4, "饮料": 1.2}
# On the altar's 「好心」 cards bonds are icons that cannot be read, so they look as if everyone
# benefits. Who benefits and by how much comes from the catalog instead of the card.
HEARTS = {
    "勇气": (("四叶草", "头套", "水果"), {"护甲": 1}), "莽撞": (("四叶草", "头套", "水果"), {"护甲": 1, "生命": -2}),
    "谦卑": (("瓜纹球", "炽红拳套", "跳跳兔耳"), {"生命": 2}), "羞怯": (("瓜纹球", "炽红拳套", "跳跳兔耳"), {"生命": 1, "工资": -1}),
}
# Companions that join along with an altar fusion: (which, how many). 杰克 brings two random ones, so
# it is unknown which.
ESCORTS = {"推来推去贝拉": ("充气大锤", 5), "宠物大师丽莎": ("怪物旅伴", 1), "志得意满杰克": ("二级旅伴", 2)}
# Items that turn one stat into another: source -> (item, resulting stat, amount per point). A
# negative ratio means the source counts only while negative.
LINKS = {
    "工资": (("幻灯片", "额外伤害", -1.0), ("故障拨片", "额外伤害", 1.0)),
    "近程伤害": (("硬面饼", "碰撞伤害", 0.5), ("发霉面饼", "碰撞伤害", 0.5)),
    "护甲": (("尖刺瑜伽球", "碰撞伤害", 1 / 3),),
    "幸运": (("昂贵水果", "生命", 0.5), ("临期水果", "生命", 0.5)),
    "速度": (("护颈环", "护甲", -0.5), ("迷你护颈环", "护甲", 0.5)),
}
# The same table the other way round: resulting stat -> (source, item, amount per point)
_DERIVED = {
    stat: tuple((source, item, ratio) for source, links in LINKS.items() for item, other, ratio in links if other == stat)
    for stat in {other for links in LINKS.values() for _, other, _ in links}
}
# Highest maximum health after buying; with 月亮纸徽章 it cannot grow any more
CEILINGS = {"散落的希望": 1, "汇聚的希望": 2}
FROZEN = ("月亮纸徽章", "月亮折纸徽章")
CAPS = {"攻击速度": 90, "闪避": 60, "暴击率": 100}
# The stats panel does not show these, so they have to be tracked.
UNSEEN = {"穿透", "分裂", "反弹", "体型", "暴击伤害", "吸取范围", "怪物速度", "击退", "击飞距离"}

ALIASES = {
    "伤害": "额外伤害", "弹道数量": "弹道", "闪避率": "闪避", "子弹穿透": "穿透", "子弹分裂": "分裂", "子弹反弹": "反弹", "生命上限": "生命",
}
# OCR sometimes reads icons between the number and the stat name. Match the longest word, to tell
# 攻击速度 from 速度.
_ATTRIBUTES = "|".join(sorted({
    "生命", "生命恢复", "护甲", "闪避", "速度", "攻击速度", "额外伤害", "近程伤害", "远程伤害", "暴击率", "攻击范围", "幸运", "寻宝",
    "工资", "弹道", "碰撞伤害", "暴击伤害", "分数倍率", "体型", "穿透", "分裂", "反弹", "吸取范围", "击飞距离", "击退",
} | ALIASES.keys(), key=len, reverse=True))
_BONUS = re.compile(r"([+-])(\d+)(?:[~～]([+-]?\d+))?(%?)[^+\-\d,。]{0,2}?(" + _ATTRIBUTES + ")")
_CONDITION = re.compile("若|被击飞|受伤|受到伤害|闪避时|购买.+时|命中|击杀|杀死|拾取|开.*箱时|持续|暴击时")
_SUBJECT = re.compile("主角|全队|此旅伴|旅伴|怪物")
_ATTACH = re.compile(r"(\d+)%(生命|速度|工资|幸运)")


class Effect(NamedTuple):
    stat: str
    amount: float
    percent: bool
    # Character, whole team, companions, this companion, enemies
    target: str
    # 常驻: shown on the panel; 战斗: only in battle; 每战: once more for good per battle; 开箱: once per
    # chest opened; 站定: only while standing still; 偶发: depends on luck; 下场: only the next wave
    when: str
    # Only for companions with these bonds
    tags: tuple[str, ...] = ()


@lru_cache(maxsize=1024)
def effects(text: str) -> tuple[Effect, ...]:
    found = []
    for sentence in normalize("NFKC", text).split("。"):
        if re.search("(商店刷新|购买饮料)时,此旅伴", sentence):
            # What grows only while shopping is tracked separately, see DRILLS
            continue
        when, target, tags, counted = "常驻", "主角", (), False
        for clause in re.split("[,、;]", sentence):
            bonus = _BONUS.findall(clause)
            # The condition in 「被击飞时，全队+10攻击速度，持续5秒」 applies to the end of the sentence.
            # 「每-2速度会+1护甲」 covers only itself; see LINKS for the conversion.
            if "每" in clause:
                counted = not bonus
                bonus = []
            elif "下场" in clause or "本回合" in clause:
                when = "下场"
            elif re.search("不动|静止", clause):
                when = "站定"
            elif "战斗开始" in clause:
                when = "每战"
            elif re.search("开.*箱时", clause):
                when = "开箱"
            elif _CONDITION.search(clause) or counted:
                when = "偶发"
            elif "战斗" in clause and when == "常驻":
                when = "战斗"
            subjects = _SUBJECT.findall(clause)
            if subjects:
                target, tags = subjects[-1], tuple(re.findall("「(.+?)」", clause))
            if "价格" in clause:
                continue
            for sign, low, high, percent, stat in bonus:
                if target == "怪物":
                    if stat != "速度":
                        continue
                    stat = "怪物速度"
                amount = int(sign + low)
                if high:
                    amount = (amount + int(high if high[0] in "+-" else sign + high)) / 2
                found.append(Effect(ALIASES.get(stat, stat), amount, bool(percent), target, when, tags))
    return tuple(found)


def _plain(text: str) -> str:
    return re.sub(r"[^\w+\-%]|_", "", normalize("NFKC", text))


def _key(name: str) -> str:
    """Digits and letters in names are often lost, so compare only the Han characters. Parentheses
    hold notes added to items of the same name.
    """
    return re.sub(r"（.*）|[^\u4e00-\u9fff]", "", name)


# Every translated name of an item is registered; different items of the same name are told apart by
# description.
def _register() -> dict[bool, dict[str, tuple[str, ...]]]:
    names = {}
    for companion, catalogue in ((False, ITEMS), (True, MATES | UPGRADED | ALTAR_MATES)):
        table = {}
        for name in catalogue:
            for spelling in (name, *SPELLINGS.get(name, ())):
                table[_key(spelling)] = (*table.get(_key(spelling), ()), name)
        names[companion] = table
    return names


_NAMES = _register()


@lru_cache(maxsize=1024)
def identity(card: Card) -> str:
    """Identify by name if it is in the catalog, otherwise by description. If neither matches, keep
    the name as read and estimate from the numbers in the description.
    """
    if card.companion:
        for prefix, shown in (("骑兵", "骑兵"), ("驯兽", "驯兽师"), ("兽使", "驯兽师"), ("恶魔", "恶魔")):
            if card.name.startswith(prefix):
                return shown + "○○"
        if card.name in HEROES:
            return card.name
    catalogue = MATES | UPGRADED | ALTAR_MATES if card.companion else ITEMS
    names = _NAMES[card.companion].get(_key(card.name), ())
    if len(names) == 1:
        return names[0]
    text = _plain(card.text)
    scores = {}
    for name in names or catalogue:
        for info in ((MATES.get(name), UPGRADED.get(name), ALTAR_MATES.get(name)) if card.companion else (ITEMS[name],)):
            if info:
                known = _plain(info.effect)
                # Descriptions that differ only in numbers are two different things
                if names or Counter(re.findall(r"\d+", known)) == Counter(re.findall(r"\d+", text)):
                    scores[name] = max(scores.get(name, 0), SequenceMatcher(None, known, text, autojunk=False).ratio())
    best = max(scores, key=scores.get, default=None)
    return best if best and (names or scores[best] > 0.6) else card.name


@lru_cache(maxsize=256)
def _upgraded(card: Card) -> bool:
    name = identity(card)
    if name not in UPGRADED:
        return False
    if name not in MATES or card.power == UPGRADED[name].attack:
        return True
    if card.power == MATES[name].attack:
        return False
    # Look up the description only when the attack cannot be read; level 1 and level 2 with the same
    # numbers cannot be told apart by description.
    numbers, low, high = (re.findall(r"\d+", normalize("NFKC", text)) for text in (card.text, MATES[name].effect, UPGRADED[name].effect))
    if low != high and numbers in (low, high):
        return numbers == high
    raise Stop(tr("旅伴{name}的攻击力无法确定等级：{power}", name=name, power=card.power))


def _wording(card: Card) -> str:
    """Description of an item. Bonds are icons on the card, so the text reads as if everyone
    benefits; where a bond is named, use the text from the catalog.
    """
    name = identity(card)
    info = (UPGRADED if _upgraded(card) else MATES).get(name) if card.companion else ITEMS.get(name)
    return info.effect if info and "」旅伴" in info.effect else card.text


def _afield(name: str, senior: bool) -> list[Effect]:
    """Bonuses that exist only while this companion is on the field. For random ones it is unknown
    who they are, so they count as having none.
    """
    mate = (UPGRADED | ALTAR_MATES if senior else MATES).get(name)
    return [effect for effect in effects(mate.effect) if effect.when in ("战斗", "偶发", "每战", "开箱") or effect.target == "怪物"] if mate else []


@dataclass(frozen=True)
class Offer:
    stand: int
    price: Price
    card: Card


@dataclass
class Purse:
    """Everything owned in this run. owned holds all purchases so far; team and senior are the level
    1 and higher companions after merging.
    """

    plan: Plan
    wave: int = 1
    life: float = 0
    gold: float = 0
    eggs: float = 0
    owned: Counter[str] = field(default_factory=Counter)
    team: Counter[str] = field(default_factory=Counter)
    senior: Counter[str] = field(default_factory=Counter)
    # Numbers of the stats panel, read again on entering the first shop after each wave and before
    # leaving a normal shop
    stats: dict[str, float] = field(default_factory=dict)
    # Stats of the character the panel does not show
    hidden: Counter[str] = field(default_factory=Counter)
    # Approximate worth of bonuses that exist only in battle; used only to estimate strength, not to
    # judge whether a goal is met
    combat: Counter[str] = field(default_factory=Counter)
    # The stats companions benefit from, and those only for companions with certain bonds, stored by
    # (bond, stat)
    shared: Counter[str] = field(default_factory=Counter)
    banded: Counter[tuple[tuple[str, ...], str]] = field(default_factory=Counter)
    # Stats that grow for good with every battle, stored by (recipient, stat), where the recipient
    # is 「主角」, 「旅伴」 or a set of bonds. Growth per chest opened exists only for bonds.
    swell: Counter[tuple[str | tuple[str, ...], str]] = field(default_factory=Counter)
    chested: Counter[tuple[tuple[str, ...], str]] = field(default_factory=Counter)
    # Damage companions gained by training in shops, with the same name and level combined, stored
    # by (name, whether level 2)
    drilled: Counter[tuple[str, bool]] = field(default_factory=Counter)
    # Stats for the next wave only, stored by (wave, stat)
    brief: Counter[tuple[int, str]] = field(default_factory=Counter)
    # Bonds whose bonus has already been given
    lit: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.shared.update(self.build.team)
        for name in self.build.starter:
            name, senior = name.removesuffix("二级"), name in ALTAR_MATES or name.endswith("二级")
            (self.senior if senior else self.team)[name] += 1
            # Permanent ones are already on the starting panel
            for effect in _afield(name, senior):
                self._feel(effect)
        layers = self.bonds()
        self.lit = {tag for tag, (need, _) in BONDS.items() if layers[tag] >= need}

    @property
    def build(self) -> Build:
        return BUILDS[self.plan.hero]

    @property
    def unarmed(self) -> bool:
        """The character does not shoot, by trait or because it bought a yoga ball."""
        return not self.build.fires or bool(self.owned["尖刺瑜伽球"] + self.owned["漏气瑜伽球"])

    @property
    def companions(self) -> int:
        return self.team.total() + self.senior.total()

    @property
    def final(self) -> int:
        """Number of the last wave. Buying an endless signpost means aiming for wave 12."""
        if self.owned[LAST_WAVE]:
            return self.wave + 1
        return 12 if self.owned[ENDLESS] else WAVES[self.plan.difficulty]

    @property
    def funds(self) -> dict[str, float]:
        """The most that can be paid in each currency. One point of health must be left; 卡牌皇后 loses
        none when paying with it.
        """
        return {"金币": self.gold, "蛋": self.eggs, "生命": float("inf") if self.plan.hero == "卡牌皇后" else self.life - 1}

    def income(self, wave: int) -> float:
        """Coins that can be collected in the given wave, without wages. On difficulty 3 and below
        it is clearly less from wave 5 on: 70% on average in 9 real waves on difficulty 3.
        """
        # 袋袋 stands still and coins all over the field fly to it; in real waves 2 and 3 it got 25%
        # more than others
        return INCOME[wave - 1] * (1 if self.plan.difficulty > 3 or wave < 5 else 0.7) * (1.25 if self.plan.hero == "袋袋" else 1)

    def rung(self, wave: int) -> int:
        """Which tier of enemies the given wave brings. With a 终结路牌 the next wave is the final boss
        battle right away, as in real runs that bought it after waves 5 and 8.
        """
        return WAVES[self.plan.difficulty] if self.owned[LAST_WAVE] else wave

    @property
    def markdown(self) -> float:
        """How much to subtract from the price factor. 袋袋 and the cabbage bond come from real price
        tags; green tables and red charts are estimated the same way.
        """
        return 0.4 * (self.plan.hero == "袋袋") + 0.2 * (self.owned["绿色表格"] + self.owned["红色图表"]) + 0.3 * (self.bonds()["翠玉白菜"] >= 5)

    def asking(self, companion: bool) -> float:
        """Price of companions and items in a normal shop as a multiple of the base price. For 绽壳
        companions get cheaper and items dearer over time, fitted to price tags in 15 shops of 3
        real runs.
        """
        level = max(0, self.inflation - self.markdown)
        if self.plan.hero == "绽壳":
            level *= 0.7 / (1 + 0.14 * (self.wave - 1)) if companion else 1.15 + 0.09 * (self.wave - 1)
        return level

    @property
    def waves_left(self) -> int:
        """How many more normal shops there are to spend money in. There is one more before the
        endless waves and none between them.
        """
        return min(self.final - 1, WAVES[self.plan.difficulty]) - self.wave

    @property
    def inflation(self) -> float:
        return PRICE_LEVEL[self.wave - 1]

    @property
    def quest(self) -> list[str]:
        """Achievements this run goes for that are not met yet, without those for clearing, known
        only at the results. Coins, score and wave 12 also count only at the end.
        """
        return [name for name in self.plan.focus
                if name not in CLEARING and not (name in ON_LEAVING and _progress(name, self, growing=False) == 1)]

    @property
    def signposted(self) -> bool:
        """After a fusion at an altar and before buying a signpost, altars fill up with endless
        signposts. 铃's companions are owned from the start or bought in normal shops and do not
        count; none appeared in 6 real batches.
        """
        return not self.owned[ENDLESS] and self.plan.hero != "铃" and any(self.senior[name] for name in ALTAR_MATES)

    @property
    def finished(self) -> bool:
        """Clearing is not the aim and every goal is met right now, so leaving now earns them all."""
        return not self.plan.clearing and not self.quest

    @property
    def hopeless(self) -> bool:
        """When going for difficulty 5, restart if the first few shops did not lead to a decent
        build.
        """
        plan = self.plan
        if not plan.clearing or plan.difficulty != 5:
            return False
        if self.build.staple and self.wave == 2:
            name, count = self.build.staple
            return self.owned[name] < count
        if plan.hero not in HOPE or self.wave not in (3, 4):
            return False
        return sum(_alive(self, wave) for wave in range(self.wave + 1, self.final + 1)) < HOPE[plan.hero][self.wave - 3]

    @property
    def rest(self) -> float | None:
        """Seconds left to fight after the next wave. Only 卡牌皇后 has one health bar for the whole
        run; others refill every wave, so it is None.
        """
        return sum(SECONDS[self.wave + 1 : self.final]) if self.plan.hero == "卡牌皇后" else None

    @property
    def paying(self) -> bool:
        """Whether money collected in the next wave is still useful. After the last wave there is no
        shop, except when going for an amount collected in one wave, or for characters like 铠壳
        who fight entirely by collecting coins.
        """
        return self.wave + 1 < self.final or self.plan.hero == "铠壳" or any(goal in self.quest for goal in GOLD.values())

    def read(self, stats: Mapping[str, float]) -> None:
        """Copy the stats panel. The health of 卡牌皇后 does not change in shops, and the panel's 「8|8」
        is not read reliably, so the health bar counts.
        """
        self.stats = dict(stats)
        if self.plan.hero != "卡牌皇后":
            self.life = stats["生命"]

    @property
    def refund(self) -> int:
        """Coins 眯眼狐 gives back per refresh."""
        return 3 * self.team["眯眼狐"] + 5 * self.senior["眯眼狐"]

    def roll(self, fee: float, kind: str) -> None:
        """With each refresh 妮可 gains luck and wages in proportion to the refresh price, also at the
        full price for the free one after selling out. The share was measured in two real runs;
        the panel corrects it on leaving the shop.
        """
        self.drill("刷新")
        if self.plan.hero == "妮可":
            for stat in ("幸运", "工资"):
                self.gain(stat, ROLL_GAIN[kind] * fee)

    def drill(self, habit: str) -> None:
        """After a refresh or a drink, every companion that trains on it gets stronger. 斗笠客 has
        absorbed the ability, so it grows on the character itself.
        """
        for name, (when, low, high) in DRILLS.items():
            if when == habit:
                if self.plan.hero == "斗笠客":
                    self.gain("额外伤害", low * self.team[name])
                else:
                    self.drilled[name, False] += low * self.team[name]
                    self.drilled[name, True] += high * self.senior[name]

    def drilling(self, name: str, senior: bool, shops: float) -> float:
        """How many percent of damage this companion gains in total over the given number of shops.
        Those that joined earlier have trained more, so use the average.
        """
        if name not in DRILLS:
            return 0
        habit, low, high = DRILLS[name]
        count = (self.senior if senior else self.team)[name]
        return self.drilled[name, senior] / count + shops * HABITS[habit] * (high if senior else low)

    def current(self, stat: str) -> float:
        """Current value."""
        if stat == "生命":
            return self.life
        if stat in UNSEEN:
            return self.hidden[stat]
        return self.stats["弹道数量" if stat == "弹道" else stat]

    def expected(self, stat: str) -> float:
        """Approximate average value in battle. Bond levels give the character their bonus only when
        the battle starts, and the panels of 铠壳 and 瓷偶 in real runs do not show it.
        """
        amount = self.current(stat) + self.combat[stat] + self.mounting(stat)
        for tag, (other, each) in self.build.ranks.items():
            if other == stat:
                amount += each * self.bonds()[tag] * self.build.gain.get(stat, 1)
        return amount

    def mounting(self, stat: str) -> float:
        """How much this stat of the character grows for good with every battle."""
        total = self.swell.get(("主角", stat), 0)
        for tag, (other, each) in self.build.accrues.items():
            if other == stat:
                total += each * self.bonds()[tag]
        return total and total * self.build.gain.get(stat, 1)

    def fought(self, wave: int) -> None:
        """The given wave is over. Bonuses 「战斗开始时」 are added once more for good with every battle:
        in real runs the damage on the panel of 卡牌皇后 grew by 5 per wave after buying 贪婪, and 奇怪饭团
        took 2 armor per wave.
        """
        for _ in range(wave - self.wave):
            for tag, (stat, each) in self.build.accrues.items():
                self.gain(stat, each * self.bonds()[tag])
            for (who, stat), amount in self.swell.items():
                if who == "主角":
                    self.gain(stat, amount)
                elif who == "旅伴":
                    self.shared[stat] += amount
                else:
                    self.banded[who, stat] += amount
            for key, amount in self.chested.items():
                self.banded[key] += amount * self.boxes(1)
            if keys := self.owned["万能钥匙"] + self.owned["无用钥匙"]:
                self.gain("幸运", 3 * keys * self.boxes(1))
            self.wave += 1

    @property
    def body(self) -> float:
        """Body size as a multiple of the normal one."""
        return 1 + self.current("体型") / 100

    @property
    def reach(self) -> float:
        """Pull range as a multiple of the normal one; at the minimum, things have to be walked
        over.
        """
        return max(0, 1 + (self.current("吸取范围") + self.build.innate.get("吸取范围", 0)) / 100)

    @property
    def jackpot(self) -> float:
        """How many coins opening a chest in battle is worth, without the money inside. When 眼罩 can
        kill the whole field, this is like getting out of a tight spot; 愤怒 restores 12 health per
        chest, and each key gives 3 more luck.
        """
        health = 5 * 1.35 ** self.wave * TOUGHNESS[self.plan.difficulty]
        blast = 0.2 * max(0, self.expected("寻宝")) * (self.owned["安眠眼罩"] + self.owned["透光眼罩"])
        return 60 * min(1, blast / health) + 20 * (self.owned["愤怒"] + self.owned["恼火"]) + 3 * self.owned["万能钥匙"]

    @property
    def haste(self) -> float:
        """Speed of enemies as a multiple of the normal one. In real runs those of 大壶 and 阿吞 are 15%
        and 30% faster, as their traits say.
        """
        return 1 + max(SLOWEST, self.build.innate.get("怪物速度", 0) + self.current("怪物速度")) / 100

    def merging(self, card: Card) -> bool:
        name = identity(card)
        return name in MERGES and self.team[name] == 2 and not _upgraded(card) and self.plan.hero != "斗笠客"

    def bonds(self) -> Counter[str]:
        bonds = Counter()
        if self.plan.hero == "斗笠客":
            return bonds
        # A level 2 companion counts for three levels, so merging loses no bond
        for team, catalogue, layers in ((self.team, MATES, 1), (self.senior, UPGRADED, 3), (self.senior, ALTAR_MATES, 1)):
            for name, n in team.items():
                if name in catalogue:
                    for bond in catalogue[name].bonds:
                        bonds[bond] += n * layers
        if self.senior["万事通沃尔特"]:
            bonds.update(dict.fromkeys(BONDS, 1))
        return bonds

    def boxes(self, waves: float) -> float:
        """About how many chests are opened in total during the next waves."""
        treasure = self.expected("寻宝")
        return sum(min(1, waves - n) * _chests(treasure, self.rung(self.wave + n + 1)) for n in range(ceil(waves)))

    def grown(self, stat: str, shops: float) -> float:
        """How much more of this stat automatic growth gives over the given number of shops,
        including what other stats are turned into.
        """
        growth = self.build.growth
        total = shops * growth.get(stat, 0)
        if stat == "额外伤害" and self.plan.hero == "斗笠客":
            total += shops * self.build.gain[stat] * sum(HABITS[habit] * low * self.team[name] for name, (habit, low, _) in DRILLS.items())
        if stat == "幸运" and (keys := self.owned["万能钥匙"] + self.owned["无用钥匙"]):
            total += 3 * keys * self.boxes(shops)
        for source, item, ratio in _DERIVED.get(stat, ()):
            if self.owned[item] and source in growth:
                now = self.current(source)
                total += self.owned[item] * (max(0, ratio * (now + shops * growth[source])) - max(0, ratio * now))
        return total

    def copy(self) -> Purse:
        """Copy for trying things out. replace cannot be used, since it would give the starting
        companions and stats again.
        """
        other = copy(self)
        for name in ("owned", "team", "senior", "stats", "hidden", "combat", "shared", "banded", "swell", "chested", "drilled", "brief", "lit"):
            setattr(other, name, getattr(self, name).copy())
        return other

    def gain(self, stat: str, amount: float) -> None:
        """Change a stat of the character, along with the stats derived from it."""
        amount *= self.build.gain.get(stat, 1)
        before = self.current(stat)
        if stat == "生命":
            if self.plan.hero != "卡牌皇后" and not (amount > 0 and any(self.owned[name] for name in FROZEN)):
                # It was never seen below 1, so it stops at 1
                self.life = max(1, min([self.life + amount, *(top for name, top in CEILINGS.items() if self.owned[name])]))
        elif stat in UNSEEN:
            self.hidden[stat] += amount
        else:
            self.stats["弹道数量" if stat == "弹道" else stat] = before + amount
        for name, other, ratio in LINKS.get(stat, ()):
            if self.owned[name]:
                delta = self.owned[name] * (max(0, ratio * (before + amount)) - max(0, ratio * before))
                self.gain(other, delta)
                if other in self.build.lends:
                    self.shared[other] += delta
        for other, ratio in self.build.links.get(stat, ()):
            self.gain(other, ratio * amount)

    def take(self, card: Card, price: Price) -> None:
        """Make or try out one purchase. Resources are corrected by what is read at the start of
        each batch.
        """
        name = identity(card)
        if price.currency == "金币":
            self.gold -= price.amount
        elif price.currency == "蛋":
            self.eggs -= price.amount
        elif self.plan.hero != "卡牌皇后":
            self.life = max(1, self.life - price.amount)
        bonds = self.bonds()
        # The third one merges them into level 2 right away, and the bonus follows the level 2
        # description
        text = UPGRADED[MERGES[name]].effect if card.companion and self.merging(card) else _wording(card)
        if card.companion:
            self._recruit(name, card)
        if name not in HEROES and name not in HEARTS:
            for effect in effects(text):
                if name not in PER_DRINK or effect.when != "偶发":
                    self._feel(effect)
        self.owned[name] += 1
        if name in CEILINGS:
            self.gain("生命", 0)
        for stat, links in LINKS.items():
            for item, other, ratio in links:
                if item == name:
                    bonus = max(0, ratio * self.current(stat))
                    self.gain(other, bonus)
                    if other in self.build.lends:
                        self.shared[other] += bonus
        if name in HEARTS:
            tags, extra = HEARTS[name]
            layers = sum(bonds[tag] for tag in tags)
            for stat, amount in extra.items():
                self.gain(stat, amount * layers)
        if name == "小白菜" and (self.plan.hero == "玉菜" or self.owned["玉菜"]):
            self.gain("弹道", 1)
            self.gain("生命", -2)
        if name in DRINKS:
            speed = 3 * (self.owned["怪味饮料"] + self.owned["诡道饮料"])
            self.gain("攻击速度", speed)
            self.shared["攻击速度"] += speed
            self.gain("生命", self.owned["清泉水"] + self.owned["纯净水"])
            if self.plan.hero == "赤鳞":
                # Includes the 1 health it raises first; this matches the health in 4 of 5 real
                # shops
                self.gain("生命", 1)
                self.gold += self.life // 10
                self.gain("护甲", -2)
                self.brief[self.wave, "怪物数量"] += 5
            self.drill("饮料")
        if self.plan.hero == "绽壳" and not card.companion and ITEMS[name].tier == 4:
            self.team["随机旅伴"] += 1
            self._welcome(1)
        if name in ("奇怪饭团", "廉价饭团"):
            self.eggs += 3
        if name == "尖刺瑜伽球" and self.plan.hero == "紫紫":
            self.team["刺球"] += 1
            self._welcome(1)
        if name == "创世神罗杰":
            self.gold += 500
        if name in ("沉默蜡烛", "生日蜡烛"):
            self.team["随机旅伴"] += 2
            self._welcome(2)
        if name == "酸味橘子":
            # Raises it to the cap no matter how low it was; estimating strength applies the cap
            self.brief[self.wave, "攻击速度"] = inf

    def _recruit(self, name: str, card: Card) -> None:
        if name in HEROES:
            return
        if self.plan.hero == "斗笠客":
            # The character absorbs the ability; the companion does not join the field or merge
            self.team[name] += 1
            return
        merged, joined = self.merging(card), 1
        if merged:
            self._retire(self.team, name, 2)
            self.senior[MERGES[name]] += 1
            if name == "小白菜":
                self.senior["二级旅伴"] += 1
                joined = 2
        elif _upgraded(card) or name in ALTAR_MATES:
            # 铃 buys finished ones in normal shops
            if name in ALTAR_MATES and self.plan.hero != "铃":
                self._melt(name, card)
            self.senior[name] += 1
            if name in ESCORTS:
                escort, count = ESCORTS[name]
                (self.team if escort in MATES else self.senior)[escort] += count
                joined += count
        else:
            self.team[name] += 1
        self._welcome(joined)
        after = self.bonds()
        for tag, (need, stats) in BONDS.items():
            # When an altar uses up companions and a lost bond level is completed again, the bonus
            # is not given twice: in a real run 卡牌皇后 went from 2 levels of 跳跳兔耳 to 1 and back, and
            # dodge did not change
            if after[tag] >= need and tag not in self.lit:
                self.lit.add(tag)
                for stat, amount in stats.items():
                    self.gain(stat, amount)
                    self._spread(tag, stat, amount)

    def _spread(self, tag: str, stat: str, amount: float) -> None:
        """Companions benefit from bond bonuses as well: only the card of 晨星 says 「主角」."""
        if tag != "晨星" or stat in self.build.lends:
            self.shared[stat] += amount

    @property
    def materials(self) -> Counter[str]:
        """Companions available for altar fusions, written as in the recipes."""
        return self.team + Counter({f"{name}二级": n for name, n in self.senior.items()}) + Counter({"二级旅伴": self.senior.total()})

    def _melt(self, name: str, card: Card) -> None:
        """An altar fusion uses up its ingredients. In a real run 炽红拳套 fell from 5 levels to 3 as
        soon as 沃尔特 was bought: three companions left, and 沃尔特 added one level to every bond.
        """
        recipes, stock = [one.parts for one in FUSIONS if one.result == name], self.materials
        parts = min(recipes, key=lambda recipe: (Counter(recipe) - stock).total())
        if name.endswith("○○"):
            # 「驯兽万事通沃尔特」 uses up the one in its name
            base = "刺球" if card.name.endswith("刺球") else (get_close_matches(card.name, self.senior, 1) or ["二级旅伴"])[0] + "二级"
            parts = (base, parts[-1])
        for part in parts:
            squad, one, stranger = (self.senior, part.removesuffix("二级"), "二级旅伴") if part.endswith("二级") else (self.team, part, "随机旅伴")
            # It is unknown which companions candles and 小白菜 gave, so ingredients missing in the
            # records must be them
            self._retire(squad, one if squad[one] else stranger, 1)

    def _retire(self, squad: Counter[str], name: str, count: int) -> None:
        """When a fusion uses up a companion, the bonuses that need it on the field are gone, and
        the new one gives its own by its description.

        Permanent bonuses given on joining are not taken back: in a real run 赤鳞's third 绒绒 merged
        into level 2 and the health and armor of the first two stayed, and 卡牌皇后 lost no speed
        when 鼓舞兔 was used up.
        """
        squad -= Counter({name: count})
        for effect in _afield(name, squad is self.senior):
            self._feel(effect._replace(amount=-count * effect.amount))

    def _welcome(self, count: int) -> None:
        """Every companion that joins costs more wages, and merging three does not lower them."""
        for stat, amount in self.build.per_mate.items():
            self.gain(stat, amount * count)

    def _feel(self, effect: Effect) -> None:
        stat, amount, percent, target, when, tags = effect
        if target == "此旅伴":
            if self.plan.hero != "斗笠客":
                return
            target = "主角"
        if stat == "生命" and percent:
            amount *= self.life / 100
        if when == "站定":
            amount *= 1 if self.plan.hero == "袋袋" else 0.1
        elif when == "偶发":
            amount *= 0.35
        if when == "开箱":
            if tags:
                self.chested[tags, stat] += amount
                return
            amount *= 0.35
        if when == "每战":
            if tags:
                self.swell[tags, stat] += amount
                return
            if target != "主角" or stat in self.build.lends:
                self.swell["旅伴", stat] += amount
            if target != "旅伴":
                self.swell["主角", stat] += amount
            return
        if tags:
            self.banded[tags, stat] += amount
            return
        if target != "主角" or stat in self.build.lends:
            self.shared[stat] += amount * (when != "下场")
        if target == "旅伴":
            return
        if when == "下场":
            self.brief[self.wave, stat] += amount * self.build.gain.get(stat, 1)
        elif when == "常驻":
            self.gain(stat, amount)
        else:
            self.combat[stat] += amount * self.build.gain.get(stat, 1)


class Strength(NamedTuple):
    # Damage per second
    damage: float
    # Hits it can take
    lives: float
    # Hits taken as a multiple of the normal number
    exposure: float
    # Speed as a multiple of normal small enemies
    edge: float


def _rate(speed: float) -> float:
    """Attacks per second. Recordings give intervals of 0.55, 0.45, 0.40 and 0.35 s at attack speeds
    10, 25, 37 and 49; the rest is extrapolated on the same curve.

    There is a lower limit as well: 妮可 bought three 灰燃料 with -75 attack speed each, and the panel
    stayed at -88.
    """
    return exp(0.011 * max(-CAPS["攻击速度"], min(speed, CAPS["攻击速度"]))) / 0.6


def _chests(treasure: float, rung: int) -> float:
    """About how many chests are opened in the wave with enemies of the given tier."""
    return CHESTS[rung - 1] * (1 + max(0, treasure) / 100)


def _volley(shots: float) -> float:
    """Average hits of one volley. The center shot always hits and those beside it about half the
    time; with only two, there is nothing straight ahead.
    """
    return max(1, 0.55 + 0.45 * shots - 0.3 * (round(shots) == 2))


def _span(extra: float) -> float:
    """How attack range multiplies the chance of really reaching enemies. Regression of 85 real
    waves on enemy area and hits taken: 妮可 at range -150 had piles of 300 cells and took dozens
    of hits in the last waves, but only 50 cells at +115.
    """
    return exp(max(-150, min(extra, 100)) / 100)


def _landed(damage: float, critical: float, health: float, boss: bool) -> float:
    """Effective damage of each hit. Against small enemies, whatever exceeds their remaining health
    is wasted; against bosses it is not.
    """
    chance = min(max(critical, 0), CAPS["暴击率"]) / 100
    useful = sum(p * hit / hypot(1, hit / health) for p, hit in ((1 - chance, damage), (chance, 2 * damage)))
    return (useful + damage * (1 + chance)) / 2 if boss else useful


def strength(purse: Purse, wave: int) -> Strength:
    """Damage per second in the given wave with everything owned, how many hits it can take
    including healing and armor, and how much more often than normal it gets hit.
    """
    now = _strength(purse, wave)
    if purse.plan.hero != "盒壳":
        return now
    # From 25 s into the battle until the end of the wave, each point of the team's ranged damage
    # becomes 4 melee damage
    turned = purse.copy()
    for stats in (turned.stats, turned.combat, turned.shared):
        stats["近程伤害"] = stats.get("近程伤害", 0) + 4 * stats.get("远程伤害", 0)
        stats["远程伤害"] = 0
    late = max(0, 1 - 25 / SECONDS[purse.rung(wave) - 1])
    # Expected hits are inversely proportional to damage per second, so the two parts are averaged
    # by hits. Averaging damage per second would underestimate the hits taken once firepower
    # collapses in the second part.
    return now._replace(damage=1 / ((1 - late) / now.damage + late / _strength(turned, wave).damage))


def _strength(purse: Purse, wave: int) -> Strength:
    build, hero = purse.build, purse.plan.hero
    rung, shops = purse.rung(wave), wave - purse.wave - 1
    level, i = TOUGHNESS[purse.plan.difficulty], rung - 1
    boss, crowd, seconds = rung in BOSSES, 4 + rung, SECONDS[i]
    health = 5 * 1.35 ** i * level * build.foes(wave)[0]
    caps = CAPS | build.caps

    def stat(name: str) -> float:
        # The maximum health 皇后 loses when hurt never comes back, so neither health that grows only
        # in battle nor health from later drinks counts.
        if name == "生命" and hero == "卡牌皇后":
            return purse.life
        amount = purse.expected(name) + build.innate.get(name, 0) + (shops and purse.grown(name, shops) + shops * purse.mounting(name))
        if not shops:
            amount += purse.brief[purse.wave, name]
        if name == "攻击速度":
            # About one drink more is bought per shop
            amount += 3.6 * shops * (purse.owned["怪味饮料"] + purse.owned["诡道饮料"])
        elif name == "生命":
            amount += 1.2 * shops * (purse.owned["清泉水"] + purse.owned["纯净水"]) + (purse.boxes(shops) if hero == "阿吞" else 0)
        return min(amount, caps.get(name, amount))

    luck, treasure, wage, speed, life = map(stat, ("幸运", "寻宝", "工资", "速度", "生命"))
    bonus = max(0.1, 1 + stat("额外伤害") / 100)
    critical = min(max(stat("暴击率"), 0), CAPS["暴击率"])
    # It rings once per coin. More treasure hunting drops more; negative values do not drop less. In
    # boss waves three quarters of the coins drop only when the boss falls, too late for the fight.
    treasure = max(0, treasure)
    coins = purse.income(rung) * (0.25 if boss else 1) / 1.6 * (1 + treasure / 200)

    # 安比 fights by sending enemies flying, and every 3 attack speed shortens the interval by 1%
    shots = _rate(stat("攻击速度")) if hero != "安比" else _rate(0) / (1 - stat("攻击速度") / 300)
    if hero == "斗笠客":
        # The base interval is 20% shorter. It multiplies with attack speed and does not count
        # toward its cap.
        shots /= 0.8
    base = 6 + sum(ratio * stat(name) for name, ratio in build.blow.items())
    if hero == "斗笠客":
        base += sum(n * _attached(MATES[name], stat) for name, n in purse.team.items() if name in MATES)
    hit = _landed(max(1, base) * bonus, critical, health, boss)
    if hero == "阿吞":
        # Poison takes a tenth of maximum health per second. Small enemies die before it takes
        # effect, so it matters only against bosses.
        hit += (0.3 if boss else 0.1) * health
    pierce, split = stat("穿透"), stat("分裂")
    volley = _volley(stat("弹道"))
    if hero == "比利":
        # The two extra bullets are lost with the first hit and come back only in the next wave;
        # dodged hits do not count. The average number of hits gives the average share of the time
        # it has them.
        struck = HITS[i] * (1 - max(0, stat("闪避")) / 100)
        volley += (_volley(stat("弹道") + 2) - volley) * (1 - exp(-struck)) / struck
    reach = volley + 0.9 * (1 - 0.6 ** max(0, pierce)) + 0.17 * split + 0.005 * stat("反弹")
    range_ = _span(stat("攻击范围"))
    damage = 0 if build.fires and purse.unarmed else build.arms[0] * shots * hit * reach * range_

    # Companions attack on their own, and the more there are, the more often they finish off the
    # same dying enemy: n of similar strength together equal only √n of them. With mixed strengths
    # take the root of the sum of squares, so adding a weak one does not drag down the rest.
    # In over 50 real waves on difficulty 5, both the number of enemies and the hits taken suggest
    # that companions are worth about half as much as the same damage per second from the character.
    squad = []
    for team, catalogue, anyone, senior in ((purse.team, MATES, ANY_JUNIOR, False), (purse.senior, UPGRADED | ALTAR_MATES, ANY_SENIOR, True)):
        for name, n in team.items():
            if n:
                # The 猎魔人 fires along with the character, regardless of its own attack speed
                chasing = shots * (not purse.unarmed) if name == "猎魔人" else None
                if hero == "比利":
                    # The companion does not attack by itself; it has a 50% chance to shoot when 比利
                    # lands a critical hit
                    chasing = (chasing or 0) + 0.5 * critical / 100 * shots
                squad += [_mate_damage(name, catalogue.get(name, anyone), purse, stat, shops, health, boss, chasing, purse.drilling(name, senior, shops))] * n
    damage += 0.9 * hypot(*squad)

    contact, touches = stat("碰撞伤害"), 1.5
    if hero == "橙橙":
        # Companions that stay close to the character ram enemies; every 3 speed gives 1 more
        # contact damage, which the panel does not show
        contact, touches = purse.shared["碰撞伤害"] + speed / 3, 0.2 * purse.companions
    elif hero == "铠壳":
        # It avoids enemies, so it does not ram them itself; each coin collected rams a random enemy
        # and each heart rams the whole field
        touches = (coins + PICKUPS[i] * crowd) / seconds
    damage += build.arms[3] * max(0, contact) * bonus * (1 + critical / 100) * touches

    owned = purse.owned
    chests = _chests(treasure, rung)
    damage += (owned["安眠眼罩"] + owned["透光眼罩"]) * 0.2 * max(0, treasure) * crowd * chests / seconds
    damage += (owned["悲伤"] + owned["哀愁"]) * 0.2 * life / 3 * crowd
    damage += (owned["恐惧"] * 0.3 * max(0, luck) + owned["颤栗"] * 0.3 * max(0, wage)) * coins / seconds
    damage += (owned["虹彩光碟"] + owned["暗黑光碟"]) * 2 * max(0, stat("远程伤害")) * shots
    damage += owned["伪造工作证"] * 1.5 * max(0, wage) * min(1, range_)
    damage += (0.4 * owned["宇宙硬币"] + 0.4 * owned["热寂宇宙"] + 2 * owned["宇宙"]) * NEED[i] * level
    # Each time it is hurt, every mug has a 30% chance to fire 8 bullets forward. Health lost to
    # 寂静闹钟 counts as being hurt too; guides use the two together.
    struck = owned["寂静闹钟"] + owned["聒噪的闹钟"] + (0.15 if hero == "老顽童" else HITS[i] / seconds * (1 - max(0, stat("闪避")) / 100))
    damage += 0.3 * (owned["纪念马克杯"] + owned["赠品马克杯"]) * struck * hit * _volley(8) * range_
    if hero == "卡牌皇后":
        # Every hit blasts the whole field: small enemies are wiped out and bosses lose 500
        damage += HITS[i] / seconds * (health * crowd + 500 * boss)
    elif hero == "老顽童":
        # Every time it is hurt, nearby enemies explode, and 寂静闹钟 hurts it once per second
        damage += (0.15 + owned["寂静闹钟"]) * hit * 0.4 * crowd * (1 + 0.5 * purse.bonds()["四叶草"])
    elif hero == "哲":
        # Each 探梦者 bought raises enemy health by another 10%
        damage /= 1.1 ** sum(owned[name] for name in HEROES)
    # Enemies come from all sides, more than one can cover. At the same damage per second, real
    # fields in the first waves had more enemies without companions; with three or more there was no
    # difference. Those absorbed by 斗笠客 do not join the field.
    damage *= 1 - 0.5 * 0.55 ** (0 if hero == "斗笠客" else purse.companions)

    regen = stat("生命恢复")
    # Each heart restores 3 in real runs
    heart = 3 + 2 * owned["半夜12点"] + owned["正午12点"]
    healing = (0.2 + 0.089 * (regen - 1)) * seconds if regen >= 1 else 0
    healing += heart * PICKUPS[i]
    healing += 0.5 * owned["厨师帽"] * coins + 0.1 * (owned["毛线手套"] + owned["橡胶手套"]) * coins
    healing += 0.5 * heart * seconds * (purse.team["少女"] / 5 + purse.senior["少女"] / 2)
    # Killing an enemy has a 30% chance to heal, and one companion kills about 10% of them; once
    # absorbed by 斗笠客, every enemy counts as its own kill
    healing += (0.3 if hero == "斗笠客" else 0.03) * coins * (purse.team["迷桃"] + 2 * purse.senior["迷桃"])
    if hero == "阿吞":
        # Opening a chest restores half as much health as treasure hunting. Usually little is
        # missing at that moment, so count half.
        healing += 0.25 * treasure * chests
    healing += 0.15 * max(0, stat("闪避")) * (owned["降噪耳机"] + owned["噪音耳机"])
    # Alarm clocks drain health every second, so it is always hurt and healing is always useful
    drain = seconds * (owned["寂静闹钟"] + 2 * owned["聒噪的闹钟"])
    if hero == "大壶":
        # Each time it is hurt it gets 1 more health regeneration in this wave, useful for half a
        # wave on average
        healing += 0.089 * seconds / 2 * (HITS[i] + drain)
    # Healing at full health is wasted. It can make up for at most two more health bars; anything
    # beyond comes too late.
    life = max(1, life)
    # If healing cannot make up for the alarm clocks this becomes negative, and it does not survive
    # the wave
    pool = life - drain + 2 * life * (1 - exp(-(MEND[Stance.RAM] if drain else MEND[_footing(purse)]) * healing / (2 * life)))
    armor = stat("护甲")
    # Matches the line 「受到的伤害」 on the stats panel
    blow = BLOW[i] * FIERCENESS[purse.plan.difficulty] * (1 - armor / (15 + abs(armor)))
    # The health of 卡牌皇后 is fixed and any hit takes just 1 point, so armor and healing are useless
    lives = life if hero == "卡牌皇后" else pool / blow
    edge = BASE_SPEED * (100 + max(SLOWEST, speed)) / (MONSTER_SPEED * (100 + max(SLOWEST, stat("怪物速度"))))
    exposure = build.bruised * (1 - max(stat("闪避"), 0) / 100) * exp(0.006 * max(-60, stat("体型"))) * _outrun(edge, rung, _footing(purse))
    return Strength(max(damage, 0.1), lives, exposure, edge)


# About how many hearts can be collected per wave, derived from real periods of being hurt without
# other healing. From wave 6 on there are few samples; the endless waves are shorter and estimated
# separately.
PICKUPS = (1.7, 2.3, 3, 4.7, 9, 9, 10, 10, 10, 10, 4, 4)
# Share of healing that is useful. Those who dodge are mostly at full health and get hit in bursts;
# those who ram or stand still are hurt over 60% of the time and use nearly all of it. Chosen by
# which of 160 real waves were survived.
MEND = {Stance.KITE: 0.35, Stance.RAM: 0.85, Stance.HOLD: 0.85}
# How much steering depends on running: those who ram get hit anyway, and for those who stand still
# speed does not matter
FOOTWORK = {Stance.KITE: 1.0, Stance.RAM: 0.5, Stance.HOLD: 0.0}


# Extra hits per second for styles that do not avoid enemies, as (normal wave, boss wave),
# regardless of damage per second. For standing still there are only recordings of 袋袋. Ramming comes
# from 13 waves of 紫紫 and 铠壳, similar from 60% to 250% of the required damage.
# Those who do not shoot but dodge are not included: in 16 real waves on difficulty 5, 橙橙 and 安比
# took 71 hits in 4 runs, against 61 predicted without this and 140 with it.
LINGER = {Stance.KITE: (0, 0), Stance.RAM: (0.2, 0.2), Stance.HOLD: (0.1, 0.45)}


def _footing(purse: Purse) -> Stance:
    """Which steering style applies to healing and speed. Characters who do not shoot dodge as well,
    but have to get close to enemies to hit them and are hurt most of the time, like those who
    ram.
    """
    stance = stance_for(purse.plan.hero)
    return Stance.RAM if stance is Stance.KITE and purse.unarmed else stance


def _outrun(edge: float, rung: int, stance: Stance) -> float:
    """How many times more hits being slow costs. edge is the speed as a multiple of normal small
    enemies, 2.26 at speed 0 when enemies have no extra speed.

    Regression on real runs: speed -40 takes 80% more hits, while being faster than 0 shows no
    benefit: 阿工 at speed 65 still took 6 to 11 hits in boss waves. Only the spiked enemies of
    waves 8 and 9 charge straight ahead; in the movement simulation speed 50 nearly halves those
    hits, and 阿工 really took fewer in those two waves. At speed -56 it is as fast as small
    enemies and cannot shake them off if any slower: in the simulation -50 costs only 2.5 to 4
    times as many hits, but -60 over ten times. In three real waves 哲 had speed -60 with enemies
    20% slower, still over 10% faster than them, and took only twice as many hits.
    """
    lead = max(-80, min(100 * (edge * MONSTER_SPEED / BASE_SPEED - 1), 60))
    slope = 0.015 if lead < 0 else 0.01 * (rung in (8, 9))
    caught = max(0, min(4 * (1.1 - edge), 1))
    return exp((2 * caught - slope * lead) * FOOTWORK[stance])


# Random companions from candles, and random level 2 companions from merging three 小白菜, count as the
# average including their own bonuses
ANY_JUNIOR, ANY_SENIOR = Mate(None, 10, "近战", (), (), ""), Mate(None, 20, "近战", (), (), "")


def _attached(mate: Mate, stat: Callable[[str], float]) -> float:
    """What a bonus like 「攻击附加主角 20% 速度的伤害」 is worth now."""
    if "附加" not in mate.effect:
        return 0
    return sum(int(share) / 100 * max(0, stat(source)) for share, source in _ATTACH.findall(mate.effect))


# Attack also grows with bond levels: (which bond, points per level at level 1, points per level at
# level 2). Level 1 comes from the real cards 「5(400%)」 and 「5(300%)」, level 2 from the Japanese
# wiki.
LAYERED = {"酋长": ("原始皮裙", 4, 8), "海盗": ("宝箱", 3, 6)}
# 「战斗中，每有1名公主，此旅伴+1弹道」: which companions are counted
COUNTED = {"公主": "王子", "王子": "公主", "铁剑士": "铁剑士"}


def _mate_damage(name: str, mate: Mate, purse: Purse, stat: Callable[[str], float], shops: int, health: float, boss: bool, chasing: float | None, drill: float) -> float:
    """Damage per second of one companion. Only bonuses for the team and for companions apply, not
    the character's own attack speed or ranged damage. chasing is the attacks per second of those
    who fire along with the character, None for those who attack by themselves; drill is the
    damage gained by training in shops.
    """
    kind = {"近战": 1, "远程": 2}.get(mate.kind, 3)
    build = purse.build
    reach = build.arms[kind] if kind < 3 else min(build.arms[1], max(0.3, 0.5 * build.arms[3]))
    reach *= PROWESS.get(name, 1)
    flat = {1: "近程伤害", 2: "远程伤害", 3: "碰撞伤害"}[kind]
    # Battles fought since then when this wave starts
    battles = shops + 1

    def shared(stat: str) -> float:
        amount = purse.shared[stat] + battles * purse.swell["旅伴", stat]
        # About one drink more per shop, growing along with the character
        return amount + 3.6 * shops * (purse.owned["怪味饮料"] + purse.owned["诡道饮料"]) if stat == "攻击速度" else amount

    own = Counter({"额外伤害": drill})
    if name in COUNTED or name == "丛林人":
        layers = purse.bonds()
        count = layers["原始皮裙"] + layers["跳跳兔耳"] if name == "丛林人" else purse.team[COUNTED[name]] + purse.senior[COUNTED[name]]
        for sign, amount, _, _, boosted in _BONUS.findall(mate.effect):
            own[ALIASES.get(boosted, boosted)] += int(sign + amount) * count
    else:
        for effect in effects(mate.effect):
            if effect.target == "此旅伴":
                own[effect.stat] += effect.amount * (0.35 if effect.when == "偶发" else 1)
    for tag, extra in build.banner.items():
        if tag in mate.bonds:
            own.update(extra)
    # Chests opened on the way; those of this wave count half
    chests = purse.boxes(shops + 0.5) if purse.chested else 0
    for times, table in ((1, purse.banded), (battles, purse.swell), (chests, purse.chested)):
        for (tags, boosted), amount in table.items():
            if tags not in ("主角", "旅伴") and set(tags) & set(mate.bonds):
                own[boosted] += times * amount
    attack = (mate.attack or 30) + shared(flat) + own[flat] + _attached(mate, stat)
    if name in LAYERED:
        tag, junior, senior = LAYERED[name]
        attack += purse.bonds()[tag] * (senior if mate is UPGRADED[name] else junior)
    attack *= max(0.1, 1 + (shared("额外伤害") + own["额外伤害"]) / 100)
    # Extra shots and pierce apply only to bullets, while a melee swing stays a single hit; those
    # who fire along with the character all use bullets
    bullets = kind == 2 or chasing is not None
    shots = _volley(1 + own["弹道"] + shared("弹道")) + 0.9 * (1 - 0.6 ** max(0, shared("穿透") + own["穿透"])) if bullets else 1
    hit = _landed(max(1, attack), shared("暴击率"), health, boss)
    rate = _rate(shared("攻击速度") + own["攻击速度"]) if chasing is None else chasing
    return reach * hit * shots * rate * _span(shared("攻击范围") + own["攻击范围"])


# Coins after wave 1 that an e-fold better chance of surviving one more wave is worth
ALIVE_WORTH = 60
# Discount per wave of distance: later waves still have several shops to improve, but falling in the
# coming one loses everything. In full-run simulations with three seeds of 1488 runs, 106 were
# cleared with the discount and 76 without.
NEARER = 0.85
# Worth of a later shop having no level 1 items instead of only level 1 items
SHELF_WORTH = 120
# Usual growth of damage per second and survival (in logarithms) from one more shop, and how much it
# varies between runs. Averages of 25 real runs, recalculated shop by shop.
PACE = (0.3, 0.1)
DRIFT = 0.36
# Variation of hits taken with the same build (in logarithms). Set by the side with more hits than
# expected and by the number of falls in real runs; it varies more on the side with fewer hits, but
# that does not matter.
LUCK = 0.5
# Below this share of the required damage per second, even less does not cost more health
HOPELESS = 0.1
# Chance of surviving certain death (in logarithms), lower than any estimate with a sliver of health
# left
DOOMED = -100.0
# How much more later income counts in the shop after each wave. Early wages and treasure hunting
# pay off over several shops. From a regression of the final survival chance on the build at each
# shop in full-run simulations;
# there the chance of clearing rose from 2.5% to 3.8% (1024 runs), and more when saves can be
# reloaded. Tested only on the characters in hoards, without real data.
EARLY = {1: 3, 2: 3, 3: 3, 4: 2.5, 5: 1.5}
# After the shops of waves 3 and 4, restart if the chance of surviving to the end (in logarithms) is
# below this line; the time saved is enough for several more runs. Characters start very
# differently, so each has its own line.
# It drops about the worst 30%, set from real logs. For the 8 characters that were cleared and
# played more than four real runs, none of the cleared runs would have been dropped;
# after wave 2 it is too early to tell, and the run 铠壳 cleared was the lowest of 12. Characters not
# listed play to the end: since 盒壳, 滑滑 and 卡牌国王 buy by guides, the formula's chances are not
# reliable for them.
HOPE = {
    "瓷偶": (-5.9, -6.2), "绽壳": (-6.3, -6.2), "铃": (-7.0, -7.5), "安比": (-8.5, -7.7),
}


def _care(purse: Purse) -> float:
    """How much survival matters. Special goals also need survival to the end, so it matters as much
    as when going for a clear.
    """
    focus = {*purse.plan.focus}
    # Leave as soon as the goals are complete. Lowering health to 1 takes only a few shops, and
    # caring about survival gets in the way: in simulations 40 of 40 runs succeeded by going all in,
    # and only 31 when caring about survival
    if purse.finished or ONE_LIFE in focus:
        return 0
    # Falling in the endless waves counts as cleared, so unless score, coins or wave 12 are still
    # wanted, spend all remaining money on special goals
    return 0 if purse.wave >= WAVES[purse.plan.difficulty] and not {WAVE_12, *SCORE.values(), *GOLD.values()} & focus else 1


class Odds(NamedTuple):
    # Damage per second as a multiple of the requirement
    damage: float
    # Hits it can take
    lives: float
    # Hits it is expected to take
    hits: float
    # Speed as a multiple of normal small enemies
    edge: float


def _throng(purse: Purse, wave: int) -> float:
    """Number of enemies in this wave as a multiple of the normal one, counting only temporary
    additions. For 赤鳞 each drink adds 50% more enemies to the next wave.
    """
    return 1 + purse.brief[wave - 1, "怪物数量"] / 100


def _forecast(purse: Purse, wave: int) -> Odds:
    """What things will look like after buying at the usual pace up to the given wave."""
    now, i, shops = strength(purse, wave), purse.rung(wave) - 1, wave - purse.wave - 1
    damage = now.damage / (NEED[i] * TOUGHNESS[purse.plan.difficulty] * prod(purse.build.foes(wave)) * _throng(purse, wave)) * exp(PACE[0] * shops)
    hits = HITS[i] / hypot(damage, HOPELESS) + SCRAPES * max(0, i - 3) * (purse.plan.hero != "卡牌皇后") + LINGER[stance_for(purse.plan.hero)][i + 1 in BOSSES] * SECONDS[i]
    # The health of 卡牌皇后 cannot be raised
    lives = now.lives * exp(PACE[1] * shops * (purse.plan.hero != "卡牌皇后"))
    return Odds(damage, lives, hits * now.exposure, now.edge)


def _outlast(lives: float, hits: float, vary: float) -> float:
    """Chance (in logarithms) of surviving with lives hits to spare when about hits are expected.
    vary is the relative variance of the hits taken with the same build.

    The total health lost follows a gamma distribution, so taking more hits or expecting fewer
    never lowers the chance. The spread was set by survival in 147 real waves and health lost in
    56. Even waves that look safe are sometimes lost in real runs, more often than a lognormal
    suggests, and this comes closer.
    """
    # Single hits can differ by a factor of two or three, so the spread is twice that of counting
    # hits alone
    scale = 2 + vary * hits
    shape, room = hits / scale, lives / scale
    # Series of the lower incomplete gamma function
    term, total, n = 1.0, 1.0, shape
    while term > 1e-9 * total:
        n += 1
        term *= room / n
        total += term
    return min(0.0, shape * log(room) - room - lgamma(shape + 1) + log(total))


def _alive(purse: Purse, wave: int) -> float:
    """Chance (in logarithms) of surviving the given wave.

    Regression on real runs: twice the damage per second halves the hits. Enemies that are not
    killed pile up and push the character against the wall, which is how every run with only 30
    to 40% of the required damage ended. The farther away, the less certain.
    """
    _, lives, hits, _ = _forecast(purse, wave)
    if lives <= 0:
        # The bigger the shortfall, the more hopeless, or selling health for alarm clocks would look
        # like a good deal
        return DOOMED + lives
    if purse.plan.hero == "卡牌皇后":
        # Each hit takes one health for good, so it has to last through every wave before. The
        # spread grows with distance, so looked at alone a later wave could seem safer than an
        # earlier one.
        odds = total = 0.0
        for shops, sooner in enumerate(range(purse.wave + 1, wave + 1)):
            total += _forecast(purse, sooner).hits
            odds = min(odds, _outlast(lives, total, LUCK ** 2 + DRIFT ** 2 * shops))
        return odds
    return _outlast(lives, hits, LUCK ** 2 + DRIFT ** 2 * (wave - purse.wave - 1))


def _loot(purse: Purse, wave: int) -> float:
    """Share of this wave's coins that can be collected; enemies that are not killed drop nothing.
    Regression on 77 real waves on difficulty 5: normal waves with only 30% of the required
    damage give 25% less. In boss waves the same damage gives only 40%, just meeting the
    requirement a bit over half, and twice the requirement almost 80%.

    When over a third faster than small enemies (speed about -41) income shows no loss. In two
    real waves 哲, only a bit over 10% faster, collected just a third of what was due. In between
    it is estimated linearly.
    """
    share, ease = (0.65, 0.45) if purse.rung(wave) in BOSSES[:2] else (0.3, 2)
    odds = _forecast(purse, wave)
    if purse.plan.hero == "橙橙" and purse.rung(wave) in BOSSES[:2]:
        # Companions that stay close keep ramming the boss while on top of it; in 8 real tries at
        # waves 4 and 7 they got 0.71 to 1.25 times the full income, 0.97 on average
        share = 0
    stuck = max(0, min(5 * (4 / 3 - odds.edge), 1)) * FOOTWORK[_footing(purse)]
    return (1 - share / (1 + ease * odds.damage ** 2)) * (1 - 2 / 3 * stuck)


def _shelves(purse: Purse) -> float:
    """How much luck improves the shelves of each later shop: only when not everything is level 1
    can damage be put together. Luck that grows while shopping is in time for only half a shop.
    """
    return sum(SAVING ** shops * (1 - _tiers(purse.current("幸运") + purse.grown("幸运", shops - 0.5))[0]) for shops in range(1, purse.waves_left + 1))


def worth(purse: Purse) -> float:
    """Worth of everything owned in coins after wave 1, without the money at hand."""
    thrift = purse.build.thrift * (EARLY.get(purse.wave, 1) if purse.build.hoards else 1)
    total = thrift * _income(purse) + _ambition(purse, _urgency(purse)) + SHELF_WORTH * _shelves(purse)
    # The first waves are easy anyway, but damage and survival bought early last until the end, so
    # every remaining wave counts, with less weight the farther away it is
    total += _care(purse) * ALIVE_WORTH * sum(NEARER ** (wave - purse.wave - 1) * _alive(purse, wave) for wave in range(purse.wave + 1, purse.final + 1))
    for name, (count, extra) in purse.build.core.items():
        total += extra * min(count, purse.owned[name])
    return total


def _income(purse: Purse) -> float:
    """Later income converted by the prices at the time; the later it comes, the less it is worth."""
    markdown = purse.markdown
    wage, treasure = purse.expected("工资"), purse.expected("寻宝")
    pens, clocks = purse.owned["羽毛笔"], purse.owned["寂静闹钟"] + purse.owned["聒噪的闹钟"]
    # 紫紫 loses leftover money when the battle starts. Once discounts make things free, more coins do
    # not buy more, so discounts on leftover money do not count.
    total = 0.0
    if purse.plan.hero != "紫紫" and markdown < purse.inflation:
        total = 0.7 * purse.gold * (1 / (purse.inflation - markdown) - 1 / purse.inflation)
    for shops in range(1, purse.waves_left + 1):
        wave = purse.wave + shops
        chests = max(0, treasure + (purse.brief[purse.wave, "寻宝"] if shops == 1 else 0))
        # The first refresh costs about one and a half times the price level, and any number of pens
        # can only bring it down to zero
        saved = 4 * min(pens, 1.5 * PRICE_LEVEL[wave - 1]) + 4 * purse.refund
        earned = purse.income(wave) * _throng(purse, wave) * (1 + chests / 200) * _loot(purse, wave) + wage + (shops - 1) * purse.mounting("工资") + saved + _sideline(purse, wave)
        if markdown < PRICE_LEVEL[wave - 1]:
            total += earned / (PRICE_LEVEL[wave - 1] - markdown) * SAVING ** shops
        # An alarm clock gives 3 eggs at every battle start, which can be spent at the altar after
        # this wave
        total += 3 * clocks * EGG / PRICE_LEVEL[wave - 1] ** ALTAR_RISE * min(1, (purse.waves_left - shops + 1) / 3)
    return total


def _sideline(purse: Purse, wave: int) -> float:
    """Extra coins per wave from the character's traits."""
    if purse.plan.hero == "猫又":
        # Every 3 seconds of moving gives coins worth half the speed; it runs about 70% of the time
        return 0.7 * SECONDS[wave - 1] / 3 * max(0, purse.expected("速度")) / 2
    if purse.plan.hero == "紫紫":
        # When the battle starts, its coins become as many as its health
        return purse.life
    if purse.plan.hero == "卡牌皇后":
        # 50 coins per hit taken
        return 50 * HITS[wave - 1]
    return 0


# Further discount, besides rising prices, on money kept for the next shop: it may fall in the next
# wave, or the wanted item may not come up.
SAVING = 0.7
# About how many batches can be seen in each normal shop
SHOP_BATCHES = 8
# How choosy to be now: 1 means expecting average luck from every later batch
PATIENCE = 0.6
# Altar prices rise with the price level, but more slowly
ALTAR_RISE = 0.85
# Worth of an egg in coins after wave 1
EGG = 7
# After about how many of the same item more of them are worth less
ROOM = 3
# Worth of each wave a 终结路牌 saves, and of the endless signpost itself
SIGN = 25
# For characters who buy by a list, the cost of 1 health paid at an altar: a 果恋 gives 5 for 7 coins,
# and one on the list counts for four or five
LIFE_COST = 6
# How many companions are enough for 国王, and the factor for more. In a real run it had seven and
# spent over 500 coins on an eighth after wave 7; with only 48 health, it had to leave wave 8 after
# four hits.
ENOUGH, CROWDED = 6, 0.6


# Worth of getting an achievement that is wanted, and of completing one that was not asked for but
# is just one step away
QUEST, BONUS = 300, 150


def _urgency(purse: Purse) -> float:
    """How much special goals matter now. Build up first, and value them more the closer the last
    shop is: completing them early often costs damage.
    """
    return min(1, purse.wave / (purse.wave + purse.waves_left)) ** 2 if _care(purse) else 1


def _ambition(purse: Purse, urgency: float) -> float:
    """How much of the wanted achievements is complete."""
    total = 0.0
    for name in purse.plan.focus:
        if name not in CLEARING:
            share = _progress(name, purse)
            # Only really meeting it counts fully; when still short with no shops left, it is
            # probably out of reach
            total += QUEST * urgency * share * (1 if share == 1 else 0.6 if purse.waves_left else 0.3)
    return total + BONUS * sum(_progress(name, purse, growing=False) == 1 for name in purse.plan.also)


def _progress(name: str, purse: Purse, *, growing: bool = True) -> float:
    for stat, (goal, amount) in STAT.items():
        if goal == name:
            have = purse.current("弹道" if stat == "弹道数量" else stat)
            if growing:
                have += (purse.grown(stat, purse.waves_left) + purse.waves_left * purse.mounting(stat)) / 2
            # The score factor starts at 100
            start = 100 if stat == "分数倍率" else 0
            return min(1, max(0, have - start) / (amount - start))
    for count, goal in PARTY.items():
        if goal == name:
            return min(1, purse.companions / count)
    for amount, goal in GOLD.items():
        if goal == name:
            # Money collected in one wave, more in later ones
            last = purse.rung(purse.final)
            return min(1, (purse.income(last) * (1 + max(0, purse.expected("寻宝")) / 200) + _sideline(purse, last)) / amount)
    for amount, goal in SCORE.items():
        if goal == name:
            # Records of 16 runs lost on difficulty 5, with the score factor divided out, as a
            # logarithmic regression by wave. Estimates only up to the next wave and applies the
            # factor only to the newly gained score.
            growth = 0.56
            base = 84_000 * (1 + growth) ** purse.wave
            return min(1, base * (1 + growth * purse.current("分数倍率") / 100) / amount)
    if name == GIANT:
        return min(1, max(0, purse.current("体型")) / GIANT_SIZE)
    if name == ONE_LIFE:
        # Only reaching 1 counts, so the closer it is, the more all money should go into it
        return exp((1 - purse.life) / 8)
    # What remains is only surviving wave 12
    if purse.owned[ENDLESS]:
        return 1
    if purse.owned[LAST_WAVE]:
        return 0
    # 斗笠客 can see them without having an altar fusion first
    if purse.signposted or purse.plan.hero == "斗笠客":
        return 0.5
    stock = purse.materials
    return max(0.2 * (1 - (Counter(recipe.parts) - stock).total() / len(recipe.parts)) for recipe in FUSIONS)


def _banned(card: Card, purse: Purse) -> bool:
    name, build, hero, quest = identity(card), purse.build, purse.plan.hero, purse.quest
    if not card.companion and purse.owned[name] >= (ITEMS[name].limit if name in ITEMS else 5):
        return True
    if any(name in TOOLS.get(goal, ()) for goal in quest) and not (name in RUINOUS and purse.plan.clearing):
        return False
    if name in build.avoid:
        return True
    if hero == "哲" and name in HEROES:
        return name not in build.core or bool(purse.owned[name])
    if card.companion:
        if hero == "斗笠客":
            return purse.owned[name] >= (2 if name == "眯眼狐" else 5)
        return any(goal in quest for goal in PARTY.values()) and purse.merging(card)
    return purse.owned[name] >= build.core[name][0] if name in build.core else name in UNSURE


def value(card: Card, purse: Purse) -> float:
    """How much getting this for free raises the worth of everything owned, in coins of this wave.
    Things that must not be bought count 0.
    """
    free = Price("金币", 0, True)
    return max(0.0, _advantage(card, free, purse, worth(purse)) or 0) * purse.inflation


def _listed(card: Card, price: Price, purse: Purse) -> float | None:
    """For characters who buy by a list, what this is worth in coins after wave 1. Things not on the
    list, already bought often enough, or too early are not bought.
    """
    name = identity(card)
    build = purse.build
    count, times, since = build.menu.get(name, (0, 0, 0))
    if purse.owned[name] >= count or purse.wave < since:
        return None
    if build.recruits and purse.companions < len(build.starter) + 2 and not card.companion and price.currency == "金币" and name not in build.recruits:
        return None
    if card.companion:
        # Each companion costs 5 wages, so buying many early leaves no money later: only two in the
        # first two shops, including those owned from the start, and one more every other shop.
        # Merging into level 2 takes no extra place.
        most = purse.wave + 1 if build.recruits else (purse.wave + 3) // 2
        if purse.companions >= most and not purse.merging(card):
            return None
        # Characters who fight through companions buy their own health and armor first once damage
        # is enough
        times *= CROWDED if build.recruits and purse.companions >= ENOUGH else 1
        return times * (UPGRADED if _upgraded(card) else MATES)[name].price
    # Things sold only at altars are all level 3, so use the price of a level 3 item. When paid with
    # health, the health lost is charged at the price of health on the list.
    return times * (ITEMS[name].price or 28) - (LIFE_COST * price.amount if price.currency == "生命" else 0)


def _advantage(card: Card, price: Price, purse: Purse, before: float) -> float | None:
    """Change in the worth of everything owned after buying, None if it must not be bought. Health
    paid shows up directly in survival; coins and eggs are counted separately.
    """
    if purse.build.menu and not purse.quest:
        return _listed(card, price, purse)
    if _banned(card, purse):
        return None
    name = identity(card)
    trial = purse.copy()
    trial.take(card, replace(price, amount=0) if price.currency != "生命" else price)
    if trial.life < 2 and ONE_LIFE not in purse.plan.focus and purse.plan.hero != "卡牌皇后":
        return None
    if name == DONUT and GIANT in purse.quest:
        # Buying it makes the body almost four times as large, which is very hard to play. Buy it
        # only when the next wave is lost anyway, survival makes no difference, or the run is not
        # meant to be cleared and nothing else is left to go for.
        doomed = _alive(purse, purse.wave + 1) < log(0.3)
        idle = not purse.plan.clearing and (purse.quest == [GIANT] or not purse.waves_left and not purse.owned[ENDLESS])
        return QUEST if doomed or idle or not _care(purse) else None
    if name == ENDLESS:
        # Falling in the endless waves counts as cleared, altars no longer fill up with signposts,
        # and there is one more shop after wave 10
        urgency = _urgency(purse)
        return (0 if purse.owned[ENDLESS] else SIGN) + _ambition(trial, urgency) - _ambition(purse, urgency)
    if trial.waves_left < purse.waves_left:
        # 终结路牌: the next wave is the final boss battle, and winning it still counts as cleared. Do
        # not skip ahead while goals are incomplete or winning is doubtful.
        if trial.quest or purse.plan.clearing and _alive(trial, trial.final) < log(0.8):
            return None
        return SIGN * purse.waves_left + QUEST * len(purse.quest)
    return worth(trial) - before + _egg(purse) * (trial.eggs - purse.eggs) + (trial.gold - purse.gold) / purse.inflation


class Prospect(NamedTuple):
    """An item in the catalog: its worth, its current price and the chance of appearing in a batch."""

    gain: float
    price: Price
    chance: float
    # How many more can be bought
    room: int


def _tiers(luck: float) -> tuple[float, ...]:
    """Chance of an item in a normal shop being level 1 to 4."""
    if luck < 0:
        return 1, 0, 0, 0
    above = [1, *(1 / (1 + exp(-base - slope * log(1 + luck))) for base, slope in TIER_ODDS), 0]
    return tuple(more - less for more, less in zip(above, above[1:]))


@lru_cache(maxsize=1024)
def _stock(hero: str, luck: int, altar: bool) -> tuple[tuple[Card, str, int, float], ...]:
    """Chance of appearing and base price for each item in a batch of three."""
    pool = {}
    for name, item in ITEMS.items():
        if item.only_hero and item.only_hero != hero:
            continue
        if altar:
            egg, blood = item.altar
            if egg is not None:
                pool[name] = ("蛋", egg)
            elif blood is not None and ((hero == "妮可") == (item.only_hero == "妮可") or name == ENDLESS):
                # 妮可's altars offer only its own set of 「好心」, with no normal ones in 68 real
                # batches; anyone can find an endless signpost
                pool[name] = ("生命", blood)
        elif item.price and (hero == "妮可") == (item.only_hero == "妮可"):
            pool[name] = ("金币", item.price)
    stock = []
    sizes, tiers = Counter(ITEMS[name].tier for name in pool), _tiers(luck)
    for name, (currency, price) in pool.items():
        tier = ITEMS[name].tier
        odds = (3 * ALTAR_ODDS[tier - 1] if altar else (3 - MATE_CHANCE) * tiers[tier - 1]) / sizes[tier]
        stock.append((Card(name, False, None, (ITEMS[name].effect,)), currency, price, odds))
    if not altar:
        # 国王 buys level 2 directly and 铃 can buy both levels; the level 1 price decides whether one
        # is affordable. For characters seen often in real runs use the counts, leaving 10% for all
        # companions not seen; for others use the catalog, or all companions if it has none.
        everyone = {name: mate for name, mate in MATES.items() if mate.price is not None}
        seen = SEEN.get(hero)
        mates = {name: mate for name, mate in everyone.items() if hero in mate.pool and not seen} or everyone
        if hero == "卡牌国王":
            mates |= {name: UPGRADED[name] for name in mates if name in UPGRADED}
        for name, mate in mates.items():
            odds = MATE_CHANCE * (0.9 * seen.get(name, 0) / sum(seen.values()) + 0.1 / len(mates) if seen else 1 / len(mates))
            stock.append((Card(name, True, mate.attack, (mate.effect,)), "金币", ABSORBED.get(name, mate.price) if hero == "斗笠客" else mate.price, odds))
    return tuple(stock)


def prospects(purse: Purse, kind: str) -> list[Prospect]:
    """What to expect from another batch."""
    before, found = worth(purse), []
    signs = SIGN_CHANCE if kind == "祭坛" and purse.signposted else 0
    for card, currency, base, chance in _stock(purse.plan.hero, round(purse.current("幸运")), kind == "祭坛"):
        if card.name == ENDLESS and purse.plan.hero != "斗笠客":
            # Does not appear without an altar fusion in the team
            chance = 1 - (1 - signs) ** 3
        else:
            chance *= 1 - signs
        if not chance:
            continue
        level = purse.inflation ** ALTAR_RISE if kind == "祭坛" else purse.asking(card.companion)
        price = Price(currency, round(base * level), True)
        gain = _advantage(card, price, purse, before)
        if gain is not None and gain > 0:
            room = ROOM if card.companion else min(ROOM, ITEMS[card.name].limit - purse.owned[card.name])
            found.append(Prospect(gain, price, chance, room))
    return found


def _egg(purse: Purse) -> float:
    """Worth of keeping an egg for the next altar. Altars open only every few waves, and egg prices
    rise too.
    """
    if not purse.waves_left:
        return 0
    return EGG / PRICE_LEVEL[purse.wave] ** ALTAR_RISE * min(1, purse.waves_left / 3)


def _later(purse: Purse, kind: str, goods: list[Prospect]) -> dict[str, float]:
    """Worth of keeping a coin or an egg for later. Spreads leftover money and later income over the
    remaining shops and sees what the last coin buys.
    """
    if kind == "祭坛":
        # A normal shop of the same wave follows right after an altar
        shop = prospects(purse, "商店")
        floor = _later(purse, "商店", shop)["金币"]
        gold = max(shadow(shop, "金币", purse.gold, SHOP_BATCHES, floor), _browsing(shop, purse, floor))
    elif not purse.waves_left or purse.plan.hero == "紫紫":
        gold = 0
    else:
        future = sum((purse.income(wave) + purse.expected("工资") + purse.grown("工资", wave - purse.wave) + (wave - purse.wave - 1) * purse.mounting("工资")) / PRICE_LEVEL[wave - 1]
                     for wave in range(purse.wave + 1, purse.wave + purse.waves_left + 1))
        budget = purse.gold + max(0, future) * purse.inflation
        gold = shadow(goods, "金币", budget, SHOP_BATCHES * (purse.waves_left + 1), 0) * SAVING * purse.inflation / PRICE_LEVEL[purse.wave]
    return {"金币": gold, "蛋": _egg(purse), "生命": 0}


def _browsing(goods: list[Prospect], purse: Purse, floor: float) -> float:
    """When there is not enough money to refresh freely in normal shops, one more coin shows a bit
    more of the goods; count the average gain per coin of a batch.
    """
    wanted = [good for good in goods if good.price.amount <= purse.gold and good.gain > floor * good.price.amount]
    # The first refresh costs about one and a half times the price level; how many coins more it
    # costs on average when refreshing all the way
    cost = 1.5 * purse.inflation + 4 + sum(good.chance * good.price.amount for good in wanted)
    if purse.gold > PATIENCE * LIMIT * cost:
        return floor
    return sum(good.chance * good.gain for good in wanted) / cost


def shadow(goods: list[Prospect], currency: str, budget: float, batches: float, floor: float) -> float:
    """Rank the goods of the next batches by value for money and return what a coin buys at the item
    next in line when the money runs out. Anything worse is not bought for now.
    """
    spent = 0.0
    for gain, price, chance, room in sorted(goods, key=lambda good: good.gain / max(1, good.price.amount), reverse=True):
        if price.currency == currency and price.amount <= budget:
            rate = gain / max(1, price.amount)
            if rate <= floor or spent >= budget:
                return max(rate, floor)
            spent += min(batches * chance, room) * price.amount
    return floor


def _affordable_rolls(fee: float, step: int, refund: int, gold: float, rolls: int) -> int:
    """How many refreshes are possible with at most 40% of the money."""
    budget, count = 0.4 * gold, 0
    while count < rolls and budget >= fee - refund:
        budget -= max(0, fee - refund)
        fee += step
        count += 1
    return count


def pick(offers: list[Offer], purse: Purse, rates: dict[str, float], *, stocked: int = 3, spare: float = 0, buys: int = LIMIT) -> list[Offer]:
    """Try every order of purchases, since earlier ones change the worth of later ones.

    rates is the worth of keeping each currency, stocked the number of stalls that still have
    goods, spare the worth of the free restock after selling out, and buys how many more items
    this shop allows.
    """
    best, best_total = [], 0.0

    def visit(now: Purse, chosen: list[Offer], total: float) -> None:
        nonlocal best, best_total
        if len(chosen) == stocked:
            total += spare
        if total > best_total:
            best, best_total = chosen, total
        if len(chosen) == buys or ONE_LIFE in now.plan.focus and now.life == 1:
            return
        before, funds = worth(now), now.funds
        for offer in offers:
            price = offer.price
            if offer in chosen or not price.affordable or price.amount > funds[price.currency]:
                continue
            gain = _advantage(offer.card, price, now, before)
            # Buy worthless items only to sell out the shop, and harmful ones never
            if gain is None or gain < 0 or gain == 0 and not spare:
                continue
            trial = now.copy()
            trial.take(offer.card, price)
            visit(trial, [*chosen, offer], total + gain - price.amount * rates[price.currency])

    visit(purse, [], 0.0)
    return best


class Outlook(NamedTuple):
    # Net gain of another batch
    profit: float
    # The rate at which each currency should be spent now
    rates: dict[str, float]
    # How much more the free restock after selling out brings than it does now
    spare: float


def look_ahead(purse: Purse, kind: str, fee: int, rolls: int, posted: int) -> Outlook:
    """fee is what this refresh costs, posted the price when it is not free."""
    goods = prospects(purse, kind)
    later = _later(purse, kind, goods)
    if not rolls or fee and purse.wave == 1 and purse.build.recruits:
        return Outlook(float("-inf"), later, 0)
    altar = kind == "祭坛"
    currency, budget = ("蛋", purse.eggs) if altar else ("金币", max(0, purse.gold - fee))
    # Refresh fees and prices are charged at the worth of keeping the money, and the money at hand
    # limits what is affordable
    held = purse.funds | {"金币": 0 if altar else budget}
    # 皇后 loses no health when buying with it, but with little health left in real runs several
    # batches in a row had nothing to buy. Estimate the next batch by remaining health only, and use
    # the price tags for the goods in view.
    if altar and purse.plan.hero == "卡牌皇后":
        held["生命"] = purse.life
    gross, spent, missed = 0.0, Counter(), 1.0
    for net, price, chance in sorted(((gain - later[price.currency] * price.amount, price, chance) for gain, price, chance, _ in goods),
                                     key=lambda good: good[0], reverse=True):
        if net <= 0 or price.amount > held[price.currency]:
            continue
        if price.currency == "蛋":
            # Eggs usually buy only one item, so later ones matter only if none of the earlier ones
            # came up
            chance, missed = chance * missed, missed * (1 - chance)
        elif price.amount:
            chance = min(chance, max(0, held[price.currency] - spent[price.currency]) / price.amount)
            spent[price.currency] += chance * price.amount
        gross += net * chance
    rolled = purse.copy()
    rolled.roll(posted, kind)
    gross += worth(rolled) - worth(purse)
    profit = gross - later["金币"] * (fee - purse.refund) if fee <= purse.gold else float("-inf")
    # The free restock after selling out was confirmed only in normal shops
    spare = 0 if altar else gross + later["金币"] * purse.refund - max(0, profit)
    if profit <= 0:
        return Outlook(profit, later, max(0, spare))
    batches = PATIENCE * _affordable_rolls(fee, 5 if altar else 1, purse.refund, purse.gold, rolls)
    now = shadow(goods, currency, budget, batches, later[currency])
    if not altar:
        # Money can also go into refreshes, so buying too many worthless items leaves too little for
        # them
        now = max(now, _browsing(goods, purse, later["金币"]))
    return Outlook(profit, later | {currency: now}, max(0, spare))


def shop_around(shop: Shop, purse: Purse, *, log: Callable[[str], None]) -> None:
    """Look at the goods batch by batch. Estimate again after every round of purchases until
    refreshing no longer pays; then pick once more from what is left, by the worth of keeping the
    money.
    """

    def count() -> None:
        purse.gold, purse.eggs, purse.life = shop.gold(), shop.eggs(), shop.life()

    count()
    log(tr("第 {wave} 波后的{kind}：生命 {life} 金币 {gold} 蛋 {eggs}", wave=purse.wave, kind=tr(shop.kind), life=purse.life, gold=purse.gold, eggs=purse.eggs))
    log(tr("  {hero} · {style}", hero=purse.plan.hero, style=tr(purse.build.style)))
    rolls, buys, posted = LIMIT, LIMIT, 0
    while True:
        cards: dict[int, Card] = {}
        while True:
            if ONE_LIFE in purse.plan.focus and purse.life == 1:
                return
            offers, prices = [], shop.prices()
            for stand, price in enumerate(prices):
                if price is not None and price.affordable:
                    if stand not in cards:
                        cards[stand] = shop.inspect(stand)
                        log(tr("  {amount}{currency} {name} 值{value:.0f}", amount=price.amount, currency=tr(price.currency), name=cards[stand].name, value=value(cards[stand], purse)))
                    offers.append(Offer(stand, price, cards[stand]))
            fee = shop.refresh_cost()
            posted = fee or posted
            outlook = look_ahead(purse, shop.kind, fee, rolls if buys else 0, posted)
            chosen = pick(offers, purse, outlook.rates, stocked=len(prices) - prices.count(None), spare=outlook.spare, buys=buys)
            if not chosen:
                break
            for offer in chosen:
                purse.take(offer.card, offer.price)
                shop.buy(offer.stand, purse.body)
                buys -= 1
                log(tr("  买下 {name}", name=offer.card.name))
            # Money, health and discounts have changed, so something too expensive before may be
            # affordable now
            count()
        if outlook.profit <= 0:
            log(tr("  刷新要 {fee}，剩 {gold:.0f} 金币，不刷了", fee=fee, gold=purse.gold))
            return
        log(tr("  刷新要 {fee}，再刷一批约赚 {profit:.0f}", fee=fee, profit=outlook.profit * purse.inflation))
        shop.refresh()
        purse.roll(posted, shop.kind)
        count()
        posted += 1
        rolls -= 1

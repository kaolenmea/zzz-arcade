"""商店决策：把家底折算成一个数，商品值多少就看买下前后差多少。除特别说明外，价值都按第一波后的金币计。

伤害和生存都是连乘的，取对数后相加：攻速、弹道、百分比伤害各自越高越不值得再加，缺的那一项最值钱。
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

# 以下按波次排列。物价前九波取自真机不打折的几局，第 10 波的店只有买了无限路牌才有，按最近几波的涨幅外推；收入是真机各局去掉工资后的平均，后两波没打过。
PRICE_LEVEL = (1.0, 1.25, 1.88, 2.73, 3.75, 4.85, 6.7, 7.45, 8.6, 9.7)
INCOME = (58, 54, 110, 250, 260, 330, 600, 350, 690, 800, 800, 800)
SECONDS = (20, 25, 30, 30, 35, 35, 40, 40, 45, 60, 15, 15)
BOSSES = (4, 7, 10, 11)
# NEED 是每波要多少秒伤，用真机录像里怪群的面积和血条，按下面的算式反推。第 11、12 波只有一局真机，是外推的。
NEED = (7, 16, 28, 45, 52, 70, 100, 130, 170, 300, 290, 370)
# 秒伤刚好够、速度 0 时这一波大约挨几下，不算贴身和站桩另外多挨的。前 10 波取自怪不再认丢以后难 5 会躲的主角 36 波的总掉血；第 10 波只有一局，第 11、12 波是外推的。
# 第 3、4 波用全部真机日志重估过：有录像的 56 波量总掉血，卡牌皇后的 8 波数掉了几点生命，再拿死活校一遍
HITS = (0.3, 0.5, 1, 2.4, 3.1, 3.5, 5.3, 6.5, 5.7, 16, 12, 12)
# 秒伤再高也照样会挨打，而且越往后越多：从第 5 波起每波多这么多下。真机 237 波（卡牌皇后除外）按留一批的似然拟合，
# 比固定多 2 下好得多；固定的那种第 8~10 波预计挨 10 下，实际 15 下
# 卡牌皇后不算：TA 的命用一点少一点，走位从不拿血换金币，数过的 41 波比不加还少挨
SCRAPES = 1.86
# 挨一下掉多少血，难度 3、护甲 0，同一批遥测按掉血量加权的平均
BLOW = (2.5, 2.6, 2.7, 3.4, 4.1, 5, 6.8, 7.2, 7.5, 8, 9.5, 10)
# 各难度怪的生命、攻击相当于难度 3 的几倍。单次掉血是量出来的，生命倍率样本少。
TOUGHNESS = {1: 0.7, 2: 0.9, 3: 1.0, 4: 1.15, 5: 1.3}
FIERCENESS = {1: 0.7, 2: 0.9, 3: 1.0, 4: 1.15, 5: 1.4}

LAST_WAVE, ENDLESS, DONUT = "终结路牌", "无限路牌", "受潮甜甜圈"
# 一家店最多刷新 20 次、买 20 件，再点就是空点。
LIMIT = 20
# 寻宝 0 时每波开几个宝箱。真机 44 波数出来的：带万能钥匙的每开一个幸运多涨 3 点，阿吞每开一个生命多涨 1 点，
# 扣掉自动成长和买货，一共 50 个，次次都是整数。第 1 波没有样本，第 10 波起是外推的。那时走位还认不全宝箱，以后只会更多
CHESTS = (0.1, 0.1, 0.1, 0.7, 0.7, 0.7, 1.4, 1.4, 1.4, 2, 0.5, 0.5)
ROLL_GAIN = {"商店": 0.45, "祭坛": 0.2}
# 左右两个摊位总是道具，中间摊位约七成是旅伴。
MATE_CHANCE = 0.7
# 普通商店道具的品级只看幸运，和第几波无关：出二级以上、三级以上、四级的机会，各是 (截距, 每 ln(1+幸运) 加多少) 的逻辑回归。
# 真机 1036 件：幸运 0 时近七成是一级货，15 以上只剩两成，幸运是负数时 55 件全是一级
TIER_ODDS = ((-1.02, 0.66), (-2.98, 0.42), (-5.87, 0.58))
# 祭坛只摆三、四级道具，按真机看到的 91 件估算。
ALTAR_ODDS = (0, 0, 0.86, 0.14)
# 在祭坛合成过旅伴，祭坛每格约有这么大可能是无限路牌，直到买下为止。真机两家祭坛读到的 73 张卡里有 51 张，买不起的没读，所以折低一些
SIGN_CHANCE = 0.6

DRINKS = {
    "苏打茶", "桃子海", "怪草园", "午后惊醒", "氧泡", "午夜狂歌", "悠悠时光", "果恋", "黄燃料", "橙悦", "热咖啡",
    "清柠山泉", "摇滚桑葚", "半夜12点", "维C浪潮", "必醒", "玫瑰矿泉水", "胜道", "狂热颜料", "抹茶蜂蜜", "平和水",
    "无茶苏打茶", "桃子湖", "荒草园", "傍晚小憩", "纯氧", "午夜之音", "恍惚时刻", "禁止果恋", "灰燃料", "橙怨",
    "温咖啡", "柠檬精", "电音葡萄", "正午12点", "涓流维C", "别睡！", "荆棘之河", "输途", "冷酷颜料", "海苔蜂蜜", "安宁水",
}
# 每买一瓶饮料才涨一点的，买下以后按实际买的瓶数记账
PER_DRINK = {"怪味饮料", "诡道饮料", "清泉水", "纯净水"}
# 没写进算式的、说不准是好是坏的，以及会毁掉这一局的，只有路线点名要才买。
UNSURE = {
    "红色套娃", "香水", "香水小样", "图钉", "生锈图钉", "饺子", "露馅饺子", "营养三明治", "重口三明治", "机器人卡牌", "生日蜡烛",
    "沉默蜡烛", "土豆", "月亮纸徽章", "月亮折纸徽章", "胆怯", "胆怯（妮可版）", "灵魂天平", "残缺果核", "便当盒", "腐烂便当盒", "汇聚的希望",
    "缠绕的噩梦", "散落的希望", "失控的噩梦", "寂静闹钟", "聒噪的闹钟", "愤怒", "恼火", "谎言", "谣言", "睡莲", "枯萎睡莲", "酸味橘子",
    "苦涩青桔", "尖刺瑜伽球", "漏气瑜伽球", "谜之工作证", "掉毛羽毛笔", "干劲", "摆烂", "冰凉团扇", "狂暴团扇", "盒装鱼油", "袋装鱼油", "小房子", "沽名钓誉",
}
# 平时不买，追某项成就时才放行的。会拖垮后面几波的只在不求通关的局里买。
TOOLS = {
    "火力全开": ("灰燃料",), "致命打击": ("谣言", "谎言"), GIANT: (DONUT,),
    PARTY[10]: ("沉默蜡烛", "生日蜡烛"), PARTY[15]: ("沉默蜡烛", "生日蜡烛"),
    ONE_LIFE: ("散落的希望", "汇聚的希望", "月亮纸徽章", "月亮折纸徽章", "红色套娃", "小房子", "沉默蜡烛", "生日蜡烛"),
}
RUINOUS = {"灰燃料", "谣言", "谎言"}
# 一件受潮甜甜圈的体型，攻略说买下就能拿到「该减肥了」；游戏没写具体门槛
GIANT_SIZE = 300
# 逛店时越练越强的旅伴：每刷新一次、或每买一瓶饮料，自己的伤害多百分之几，(一级, 二级)
DRILLS = {"眯眼狐": ("刷新", 5, 15), "外星客": ("饮料", 5, 25)}
# 以后每家店大约刷新几次、买几瓶饮料，按真机全部主角的平均往少里取
HABITS = {"刷新": 4, "饮料": 1.2}
# 祭坛的“好心”卡片上羁绊是图标，读不出文字，看着像人人有份。按图鉴补出生效对象和给多少，不看卡片说明。
HEARTS = {
    "勇气": (("四叶草", "头套", "水果"), {"护甲": 1}), "莽撞": (("四叶草", "头套", "水果"), {"护甲": 1, "生命": -2}),
    "谦卑": (("瓜纹球", "炽红拳套", "跳跳兔耳"), {"生命": 2}), "羞怯": (("瓜纹球", "炽红拳套", "跳跳兔耳"), {"生命": 1, "工资": -1}),
}
# 祭坛合成旅伴加入时一起带来的：(谁, 几名)。杰克带的是随机两名，不知道是谁
ESCORTS = {"推来推去贝拉": ("充气大锤", 5), "宠物大师丽莎": ("怪物旅伴", 1), "志得意满杰克": ("二级旅伴", 2)}
# 买下以后一项属性按比例换出另一项：来源 -> (道具, 换出, 每点换多少)。比例为负表示来源要是负数才算。
LINKS = {
    "工资": (("幻灯片", "额外伤害", -1.0), ("故障拨片", "额外伤害", 1.0)),
    "近程伤害": (("硬面饼", "碰撞伤害", 0.5), ("发霉面饼", "碰撞伤害", 0.5)),
    "护甲": (("尖刺瑜伽球", "碰撞伤害", 1 / 3),),
    "幸运": (("昂贵水果", "生命", 0.5), ("临期水果", "生命", 0.5)),
    "速度": (("护颈环", "护甲", -0.5), ("迷你护颈环", "护甲", 0.5)),
}
# 同一张表反过来查：换出的属性 -> (来源, 道具, 每点换多少)
_DERIVED = {
    stat: tuple((source, item, ratio) for source, links in LINKS.items() for item, other, ratio in links if other == stat)
    for stat in {other for links in LINKS.values() for _, other, _ in links}
}
# 买下以后生命上限最多是多少；月亮纸徽章是不能再涨
CEILINGS = {"散落的希望": 1, "汇聚的希望": 2}
FROZEN = ("月亮纸徽章", "月亮折纸徽章")
CAPS = {"攻击速度": 90, "闪避": 60, "暴击率": 100}
# 属性面板上没有这几项，只能自己记账。
UNSEEN = {"穿透", "分裂", "反弹", "体型", "暴击伤害", "吸取范围", "怪物速度", "击退", "击飞距离"}

ALIASES = {
    "伤害": "额外伤害", "弹道数量": "弹道", "闪避率": "闪避", "子弹穿透": "穿透", "子弹分裂": "分裂", "子弹反弹": "反弹", "生命上限": "生命",
}
# 数字和属性名之间偶尔夹有 OCR 认出的图标。按最长词匹配，区分攻击速度与速度。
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
    # 主角、全队、旅伴、此旅伴、怪物
    target: str
    # 常驻：面板上看得到；战斗：进了战斗才有；每战：每打一场永久多一次；开箱：每开一个宝箱多一次；站定：站着不动才有；偶发：看运气；下场：只管下一波
    when: str
    # 只给带这几种羁绊的旅伴
    tags: tuple[str, ...] = ()


@lru_cache(maxsize=1024)
def effects(text: str) -> tuple[Effect, ...]:
    found = []
    for sentence in normalize("NFKC", text).split("。"):
        if re.search("(商店刷新|购买饮料)时,此旅伴", sentence):
            # 逛店时才涨的另外记账，见 DRILLS
            continue
        when, target, tags, counted = "常驻", "主角", (), False
        for clause in re.split("[,、;]", sentence):
            bonus = _BONUS.findall(clause)
            # 「被击飞时，全队+10攻击速度，持续5秒」的条件管到句末；「每-2速度会+1护甲」只管自己，折算见 LINKS。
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
    """名字里的数字、字母时常认丢，只比汉字；括号里是给同名商品加的注。"""
    return re.sub(r"（.*）|[^\u4e00-\u9fff]", "", name)


# 同一件商品的几种译名都登记，同名的不同商品靠说明区分。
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
    """名字在图鉴里就按名字认，不在就拿说明去对。都对不上时保留原名，按说明里的数字估价。"""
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
                # 只差数字的说明是两件不同的东西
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
    # 攻击力认不出时才查说明，数字相同的一级和二级不能靠说明区分。
    numbers, low, high = (re.findall(r"\d+", normalize("NFKC", text)) for text in (card.text, MATES[name].effect, UPGRADED[name].effect))
    if low != high and numbers in (low, high):
        return numbers == high
    raise Stop(tr("旅伴{name}的攻击力无法确定等级：{power}", name=name, power=card.power))


def _wording(card: Card) -> str:
    """商品说明。羁绊在卡片上是图标，读出来像是人人有份，点了名羁绊的改用图鉴里的原文。"""
    name = identity(card)
    info = (UPGRADED if _upgraded(card) else MATES).get(name) if card.companion else ITEMS.get(name)
    return info.effect if info and "」旅伴" in info.effect else card.text


def _afield(name: str, senior: bool) -> list[Effect]:
    """这名旅伴要在场上才有的加成。随机来的不知道是谁，当作没有。"""
    mate = (UPGRADED | ALTAR_MATES if senior else MATES).get(name)
    return [effect for effect in effects(mate.effect) if effect.when in ("战斗", "偶发", "每战", "开箱") or effect.target == "怪物"] if mate else []


@dataclass(frozen=True)
class Offer:
    stand: int
    price: Price
    card: Card


@dataclass
class Purse:
    """这一局的家底。owned 为累计购买，team、senior 为合成后的一级与高级旅伴。"""

    plan: Plan
    wave: int = 1
    life: float = 0
    gold: float = 0
    eggs: float = 0
    owned: Counter[str] = field(default_factory=Counter)
    team: Counter[str] = field(default_factory=Counter)
    senior: Counter[str] = field(default_factory=Counter)
    # 属性面板上的数，每波结束进第一家店时和离开普通商店前重新读
    stats: dict[str, float] = field(default_factory=dict)
    # 面板上看不到的主角属性
    hidden: Counter[str] = field(default_factory=Counter)
    # 打起来才有的加成大约值多少，只用来估战力，不算已经达到
    combat: Counter[str] = field(default_factory=Counter)
    # 旅伴吃得到的那部分属性，以及只给某几种羁绊的旅伴的，按（羁绊，属性）记
    shared: Counter[str] = field(default_factory=Counter)
    banded: Counter[tuple[tuple[str, ...], str]] = field(default_factory=Counter)
    # 每打一场就永久再多一次的，按（给谁，属性）记，给谁是「主角」「旅伴」或者一组羁绊；每开一个宝箱多一次的只有给羁绊的
    swell: Counter[tuple[str | tuple[str, ...], str]] = field(default_factory=Counter)
    chested: Counter[tuple[tuple[str, ...], str]] = field(default_factory=Counter)
    # 旅伴逛店时练出来的伤害，同名同级的合在一起，按（名字，是不是二级）记
    drilled: Counter[tuple[str, bool]] = field(default_factory=Counter)
    # 只管下一波的属性，按（波次，属性）记
    brief: Counter[tuple[int, str]] = field(default_factory=Counter)
    # 已经发过奖励的羁绊
    lit: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.shared.update(self.build.team)
        for name in self.build.starter:
            name, senior = name.removesuffix("二级"), name in ALTAR_MATES or name.endswith("二级")
            (self.senior if senior else self.team)[name] += 1
            # 常驻的已经在开局面板上了
            for effect in _afield(name, senior):
                self._feel(effect)
        layers = self.bonds()
        self.lit = {tag for tag, (need, _) in BONDS.items() if layers[tag] >= need}

    @property
    def build(self) -> Build:
        return BUILDS[self.plan.hero]

    @property
    def unarmed(self) -> bool:
        """主角自己不开火：特性如此，或者买了瑜伽球。"""
        return not self.build.fires or bool(self.owned["尖刺瑜伽球"] + self.owned["漏气瑜伽球"])

    @property
    def companions(self) -> int:
        return self.team.total() + self.senior.total()

    @property
    def final(self) -> int:
        """最后一波是第几波。买了无限路牌是冲着第 12 波去的。"""
        if self.owned[LAST_WAVE]:
            return self.wave + 1
        return 12 if self.owned[ENDLESS] else WAVES[self.plan.difficulty]

    @property
    def funds(self) -> dict[str, float]:
        """每种钱最多能付多少。生命要留 1 点，卡牌皇后付生命不掉血。"""
        return {"金币": self.gold, "蛋": self.eggs, "生命": float("inf") if self.plan.hero == "卡牌皇后" else self.life - 1}

    def income(self, wave: int) -> float:
        """第 wave 波能捡到多少金币，不含工资。难度 3 及以下从第 5 波起明显少，真机难度 3 的 9 波平均只有七成。"""
        # 袋袋站着不动，满场的金币自动吸过来，真机第 2、3 波比别人多两成半
        return INCOME[wave - 1] * (1 if self.plan.difficulty > 3 or wave < 5 else 0.7) * (1.25 if self.plan.hero == "袋袋" else 1)

    def rung(self, wave: int) -> int:
        """第 wave 波打的是第几档怪。买了终结路牌，下一波直接换成最后那场首领战，真机第 5、第 8 波后买都是这样。"""
        return WAVES[self.plan.difficulty] if self.owned[LAST_WAVE] else wave

    @property
    def markdown(self) -> float:
        """从物价倍数里减多少。袋袋和白菜羁绊按真机价牌，绿色表格、红色图表也按同样方式估算。"""
        return 0.4 * (self.plan.hero == "袋袋") + 0.2 * (self.owned["绿色表格"] + self.owned["红色图表"]) + 0.3 * (self.bonds()["翠玉白菜"] >= 5)

    def asking(self, companion: bool) -> float:
        """普通商店里旅伴、道具的价是基价的几倍。绽壳的旅伴越往后越便宜、道具越来越贵，按真机 3 局 15 家店的价牌拟合。"""
        level = max(0, self.inflation - self.markdown)
        if self.plan.hero == "绽壳":
            level *= 0.7 / (1 + 0.14 * (self.wave - 1)) if companion else 1.15 + 0.09 * (self.wave - 1)
        return level

    @property
    def waves_left(self) -> int:
        """以后还有几次普通商店能花钱。进无尽波次之前还有一家，无尽波次之间没有。"""
        return min(self.final - 1, WAVES[self.plan.difficulty]) - self.wave

    @property
    def inflation(self) -> float:
        return PRICE_LEVEL[self.wave - 1]

    @property
    def quest(self) -> list[str]:
        """这一局要追、眼下没达标的成就，不含结算时才知道的通关类。金币、分数和第 12 波也要到最后才算数。"""
        return [name for name in self.plan.focus
                if name not in CLEARING and not (name in ON_LEAVING and _progress(name, self, growing=False) == 1)]

    @property
    def signposted(self) -> bool:
        """在祭坛合成过旅伴，又还没买路牌，祭坛会被无限路牌占满。铃的是自带或者在普通商店买的，不算，真机 6 批没见过一张。"""
        return not self.owned[ENDLESS] and self.plan.hero != "铃" and any(self.senior[name] for name in ALTAR_MATES)

    @property
    def finished(self) -> bool:
        """不求通关，要追的此刻全部达标，现在离开就能拿全。"""
        return not self.plan.clearing and not self.quest

    @property
    def hopeless(self) -> bool:
        """难度 5 求通关，前几家店没凑出像样的家底，不如重开。"""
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
        """下一波打完以后还要打多少秒。只有卡牌皇后的生命是一条命用到底的，别人每波回满，是 None。"""
        return sum(SECONDS[self.wave + 1 : self.final]) if self.plan.hero == "卡牌皇后" else None

    @property
    def paying(self) -> bool:
        """下一波捡的钱还有没有用。最后一波打完就没有店了，除非要凑一波里捡多少钱，或者像铠壳那样全靠捡金币打怪。"""
        return self.wave + 1 < self.final or self.plan.hero == "铠壳" or any(goal in self.quest for goal in GOLD.values())

    def read(self, stats: Mapping[str, float]) -> None:
        """抄下属性面板。卡牌皇后的生命在店里不会变，面板上又写成「8|8」，认不准，以血条上的为准。"""
        self.stats = dict(stats)
        if self.plan.hero != "卡牌皇后":
            self.life = stats["生命"]

    @property
    def refund(self) -> int:
        """刷新一次眯眼狐返多少金币。"""
        return 3 * self.team["眯眼狐"] + 5 * self.senior["眯眼狐"]

    def roll(self, fee: float, kind: str) -> None:
        """妮可每刷新一次，幸运和工资都按刷新价涨，买空后免费的那次也照原价算。涨几成是真机两局量出来的，离店时再以面板为准。"""
        self.drill("刷新")
        if self.plan.hero == "妮可":
            for stat in ("幸运", "工资"):
                self.gain(stat, ROLL_GAIN[kind] * fee)

    def drill(self, habit: str) -> None:
        """刷新了一次或买了一瓶饮料，靠这个变强的旅伴各涨一截。斗笠客吸收了能力，涨在自己身上。"""
        for name, (when, low, high) in DRILLS.items():
            if when == habit:
                if self.plan.hero == "斗笠客":
                    self.gain("额外伤害", low * self.team[name])
                else:
                    self.drilled[name, False] += low * self.team[name]
                    self.drilled[name, True] += high * self.senior[name]

    def drilling(self, name: str, senior: bool, shops: float) -> float:
        """再逛几家店，这名旅伴的伤害一共多出百分之几。先来后到练得不一样，按平均算。"""
        if name not in DRILLS:
            return 0
        habit, low, high = DRILLS[name]
        count = (self.senior if senior else self.team)[name]
        return self.drilled[name, senior] / count + shops * HABITS[habit] * (high if senior else low)

    def current(self, stat: str) -> float:
        """此刻是多少。"""
        if stat == "生命":
            return self.life
        if stat in UNSEEN:
            return self.hidden[stat]
        return self.stats["弹道数量" if stat == "弹道" else stat]

    def expected(self, stat: str) -> float:
        """打起来以后平均大约是多少。每层羁绊给主角的加成也是开战才有，真机铠壳、瓷偶的面板上都看不到。"""
        amount = self.current(stat) + self.combat[stat] + self.mounting(stat)
        for tag, (other, each) in self.build.ranks.items():
            if other == stat:
                amount += each * self.bonds()[tag] * self.build.gain.get(stat, 1)
        return amount

    def mounting(self, stat: str) -> float:
        """每打一场，主角的这项属性永久多多少。"""
        total = self.swell.get(("主角", stat), 0)
        for tag, (other, each) in self.build.accrues.items():
            if other == stat:
                total += each * self.bonds()[tag]
        return total and total * self.build.gain.get(stat, 1)

    def fought(self, wave: int) -> None:
        """打完了第 wave 波。「战斗开始时」的加成每打一场就永久再加一次：真机卡牌皇后买贪婪以后，面板的伤害每波涨 5，奇怪饭团每波掉 2 点护甲。"""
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
        """体型是平常的几倍。"""
        return 1 + self.current("体型") / 100

    @property
    def reach(self) -> float:
        """吸取范围是平常的几倍，减到底就得走到跟前才捡得到。"""
        return max(0, 1 + (self.current("吸取范围") + self.build.innate.get("吸取范围", 0)) / 100)

    @property
    def jackpot(self) -> float:
        """战斗中开一个宝箱抵捡几枚金币，不算箱子里的钱。眼罩炸得死全场时，等于替自己解一次围；愤怒开箱回 12 点生命；钥匙每把多 3 点幸运。"""
        health = 5 * 1.35 ** self.wave * TOUGHNESS[self.plan.difficulty]
        blast = 0.2 * max(0, self.expected("寻宝")) * (self.owned["安眠眼罩"] + self.owned["透光眼罩"])
        return 60 * min(1, blast / health) + 20 * (self.owned["愤怒"] + self.owned["恼火"]) + 3 * self.owned["万能钥匙"]

    @property
    def haste(self) -> float:
        """怪走得比平常快几倍。真机大壶、阿吞的怪快一成半和三成，量出来和特性写的一致。"""
        return 1 + max(SLOWEST, self.build.innate.get("怪物速度", 0) + self.current("怪物速度")) / 100

    def merging(self, card: Card) -> bool:
        name = identity(card)
        return name in MERGES and self.team[name] == 2 and not _upgraded(card) and self.plan.hero != "斗笠客"

    def bonds(self) -> Counter[str]:
        bonds = Counter()
        if self.plan.hero == "斗笠客":
            return bonds
        # 二级旅伴一名抵三层，合成不会丢羁绊
        for team, catalogue, layers in ((self.team, MATES, 1), (self.senior, UPGRADED, 3), (self.senior, ALTAR_MATES, 1)):
            for name, n in team.items():
                if name in catalogue:
                    for bond in catalogue[name].bonds:
                        bonds[bond] += n * layers
        if self.senior["万事通沃尔特"]:
            bonds.update(dict.fromkeys(BONDS, 1))
        return bonds

    def boxes(self, waves: float) -> float:
        """往后这几波大约一共开几个宝箱。"""
        treasure = self.expected("寻宝")
        return sum(min(1, waves - n) * _chests(treasure, self.rung(self.wave + n + 1)) for n in range(ceil(waves)))

    def grown(self, stat: str, shops: float) -> float:
        """再过几家店，自动成长会让这项属性多出多少，连同从别的属性折算来的。"""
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
        """试算用的副本。不能用 replace，它会再发一遍开局的旅伴和属性。"""
        other = copy(self)
        for name in ("owned", "team", "senior", "stats", "hidden", "combat", "shared", "banded", "swell", "chested", "drilled", "brief", "lit"):
            setattr(other, name, getattr(self, name).copy())
        return other

    def gain(self, stat: str, amount: float) -> None:
        """主角的一项属性变了多少，连同按它折算的其他属性。"""
        amount *= self.build.gain.get(stat, 1)
        before = self.current(stat)
        if stat == "生命":
            if self.plan.hero != "卡牌皇后" and not (amount > 0 and any(self.owned[name] for name in FROZEN)):
                # 没见过减到 1 以下，按最低停在 1 算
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
        """成交或试算一步。资源以每批开头重新读到的数为准。"""
        name = identity(card)
        if price.currency == "金币":
            self.gold -= price.amount
        elif price.currency == "蛋":
            self.eggs -= price.amount
        elif self.plan.hero != "卡牌皇后":
            self.life = max(1, self.life - price.amount)
        bonds = self.bonds()
        # 第三名一来就合成二级，按二级的说明发加成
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
                # 先涨的 1 点生命也算在内，真机 5 家店里 4 家的收支对得上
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
            # 原来多低都直接提到上限，算战力时会按上限截住
            self.brief[self.wave, "攻击速度"] = inf

    def _recruit(self, name: str, card: Card) -> None:
        if name in HEROES:
            return
        if self.plan.hero == "斗笠客":
            # 能力直接吸收到主角身上，不上场，也不合成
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
            # 铃在普通商店直接买成品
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
            # 旅伴被祭坛吃掉，层数掉下去再凑齐，不会多发一次：真机卡牌皇后把跳跳兔耳从 2 层吃到 1 层又补回来，闪避没变
            if after[tag] >= need and tag not in self.lit:
                self.lit.add(tag)
                for stat, amount in stats.items():
                    self.gain(stat, amount)
                    self._spread(tag, stat, amount)

    def _spread(self, tag: str, stat: str, amount: float) -> None:
        """凑齐羁绊的加成旅伴也有：卡片上只有晨星写明「主角」。"""
        if tag != "晨星" or stat in self.build.lends:
            self.shared[stat] += amount

    @property
    def materials(self) -> Counter[str]:
        """祭坛合成拿得出来的旅伴，写法和配方一致。"""
        return self.team + Counter({f"{name}二级": n for name, n in self.senior.items()}) + Counter({"二级旅伴": self.senior.total()})

    def _melt(self, name: str, card: Card) -> None:
        """祭坛合成会吃掉材料。真机买下沃尔特，炽红拳套当场从 5 层掉到 3 层：少了三名，沃尔特又给所有羁绊各加一层。"""
        recipes, stock = [one.parts for one in FUSIONS if one.result == name], self.materials
        parts = min(recipes, key=lambda recipe: (Counter(recipe) - stock).total())
        if name.endswith("○○"):
            # 「驯兽万事通沃尔特」用掉的是名字里那一名
            base = "刺球" if card.name.endswith("刺球") else (get_close_matches(card.name, self.senior, 1) or ["二级旅伴"])[0] + "二级"
            parts = (base, parts[-1])
        for part in parts:
            squad, one, stranger = (self.senior, part.removesuffix("二级"), "二级旅伴") if part.endswith("二级") else (self.team, part, "随机旅伴")
            # 蜡烛、小白菜送的不知道是谁，账上没有的材料就是 TA 们
            self._retire(squad, one if squad[one] else stranger, 1)

    def _retire(self, squad: Counter[str], name: str, count: int) -> None:
        """旅伴被合成吃掉，要 TA 在场上才触发的加成跟着没了，新来的会照自己的说明再给。

        加入时发下来的常驻加成不收回：真机赤鳞的第三名绒绒合成二级，前两名给的生命和护甲都还在；卡牌皇后把鼓舞兔合成掉，速度也没少。
        """
        squad -= Counter({name: count})
        for effect in _afield(name, squad is self.senior):
            self._feel(effect._replace(amount=-count * effect.amount))

    def _welcome(self, count: int) -> None:
        """每来一名旅伴都要多发工资，三合一以后也不会少发。"""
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
    # 秒伤
    damage: float
    # 扛得住几下
    lives: float
    # 挨打的次数是平常的几倍
    exposure: float
    # 跑得有普通小怪几倍快
    edge: float


def _rate(speed: float) -> float:
    """每秒打几次。录像里攻速 10、25、37、49 的间隔是 0.55、0.45、0.40、0.35 秒，其余按同一条曲线外推。

    往下也有底：妮可连买三瓶 -75 攻速的灰燃料，面板停在 -88。
    """
    return exp(0.011 * max(-CAPS["攻击速度"], min(speed, CAPS["攻击速度"]))) / 0.6


def _chests(treasure: float, rung: int) -> float:
    """打第 rung 档怪的那一波大约开几个宝箱。"""
    return CHESTS[rung - 1] * (1 + max(0, treasure) / 100)


def _volley(shots: float) -> float:
    """一次齐射平均打中几下。正中一发必中，旁边的约中一半；只有两发时正前方是空的。"""
    return max(1, 0.55 + 0.45 * shots - 0.3 * (round(shots) == 2))


def _span(extra: float) -> float:
    """攻击范围让实际打到怪的机会变成几倍。真机 85 波按怪群面积和挨打次数回归：范围 -150 的妮可后几波怪堆到 300 格、挨几十下，+115 时只有 50 格。"""
    return exp(max(-150, min(extra, 100)) / 100)


def _landed(damage: float, critical: float, health: float, boss: bool) -> float:
    """每一下的有效伤害。打小怪时超过剩余血量的部分是浪费的，首领不会。"""
    chance = min(max(critical, 0), CAPS["暴击率"]) / 100
    useful = sum(p * hit / hypot(1, hit / health) for p, hit in ((1 - chance, damage), (chance, 2 * damage)))
    return (useful + damage * (1 + chance)) / 2 if boss else useful


def strength(purse: Purse, wave: int) -> Strength:
    """按现有家底打第 wave 波时的秒伤，连回血、护甲在内扛得住几下，以及比平常容易挨打多少。"""
    now = _strength(purse, wave)
    if purse.plan.hero != "盒壳":
        return now
    # 开战 25 秒后，全队 1 点远程伤害换成 4 点近程伤害，到这一波打完
    turned = purse.copy()
    for stats in (turned.stats, turned.combat, turned.shared):
        stats["近程伤害"] = stats.get("近程伤害", 0) + 4 * stats.get("远程伤害", 0)
        stats["远程伤害"] = 0
    late = max(0, 1 - 25 / SECONDS[purse.rung(wave) - 1])
    # 预计挨打次数和秒伤成反比，前后两段要按挨打次数平均，直接平均秒伤会低估后半段火力塌掉时挨的打
    return now._replace(damage=1 / ((1 - late) / now.damage + late / _strength(turned, wave).damage))


def _strength(purse: Purse, wave: int) -> Strength:
    build, hero = purse.build, purse.plan.hero
    rung, shops = purse.rung(wave), wave - purse.wave - 1
    level, i = TOUGHNESS[purse.plan.difficulty], rung - 1
    boss, crowd, seconds = rung in BOSSES, 4 + rung, SECONDS[i]
    health = 5 * 1.35 ** i * level * build.foes(wave)[0]
    caps = CAPS | build.caps

    def stat(name: str) -> float:
        # 皇后受伤损失的生命上限无法恢复，打起来才涨的生命和以后买饮料涨的都不计。
        if name == "生命" and hero == "卡牌皇后":
            return purse.life
        amount = purse.expected(name) + build.innate.get(name, 0) + (shops and purse.grown(name, shops) + shops * purse.mounting(name))
        if not shops:
            amount += purse.brief[purse.wave, name]
        if name == "攻击速度":
            # 每店大约买一瓶多饮料
            amount += 3.6 * shops * (purse.owned["怪味饮料"] + purse.owned["诡道饮料"])
        elif name == "生命":
            amount += 1.2 * shops * (purse.owned["清泉水"] + purse.owned["纯净水"]) + (purse.boxes(shops) if hero == "阿吞" else 0)
        return min(amount, caps.get(name, amount))

    luck, treasure, wage, speed, life = map(stat, ("幸运", "寻宝", "工资", "速度", "生命"))
    bonus = max(0.1, 1 + stat("额外伤害") / 100)
    critical = min(max(stat("暴击率"), 0), CAPS["暴击率"])
    # 一枚金币响一次，寻宝越高掉得越多，负的不会少掉。首领波的金币四分之三是首领倒下才掉的，打的时候用不上
    treasure = max(0, treasure)
    coins = purse.income(rung) * (0.25 if boss else 1) / 1.6 * (1 + treasure / 200)

    # 安比靠击飞打，每 3 点攻速让击飞间隔短 1%
    shots = _rate(stat("攻击速度")) if hero != "安比" else _rate(0) / (1 - stat("攻击速度") / 300)
    if hero == "斗笠客":
        # 基础间隔短两成，和攻速相乘，不占攻速的上限
        shots /= 0.8
    base = 6 + sum(ratio * stat(name) for name, ratio in build.blow.items())
    if hero == "斗笠客":
        base += sum(n * _attached(MATES[name], stat) for name, n in purse.team.items() if name in MATES)
    hit = _landed(max(1, base) * bonus, critical, health, boss)
    if hero == "阿吞":
        # 毒每秒扣十分之一生命上限。小怪几下就死，毒来不及发作，对首领才明显
        hit += (0.3 if boss else 0.1) * health
    pierce, split = stat("穿透"), stat("分裂")
    volley = _volley(stat("弹道"))
    if hero == "比利":
        # 多出来的两条弹道挨一下就没了，下一波才补回来，闪避掉的不算。平均要挨几下，就能算出平均有多少时间带着
        struck = HITS[i] * (1 - max(0, stat("闪避")) / 100)
        volley += (_volley(stat("弹道") + 2) - volley) * (1 - exp(-struck)) / struck
    reach = volley + 0.9 * (1 - 0.6 ** max(0, pierce)) + 0.17 * split + 0.005 * stat("反弹")
    range_ = _span(stat("攻击范围"))
    damage = 0 if build.fires and purse.unarmed else build.arms[0] * shots * hit * reach * range_

    # 旅伴各打各的，人越多越常一起打快死的那只，差不多强的 n 名合起来只有一名的 √n 倍；强弱不一时按平方和开方，添一名弱的也不会拖累别人。
    # 真机难度 5 的 50 多波，按场上怪数和挨打次数两头反推，旅伴的秒伤都只有主角同样秒伤的一半上下
    squad = []
    for team, catalogue, anyone, senior in ((purse.team, MATES, ANY_JUNIOR, False), (purse.senior, UPGRADED | ALTAR_MATES, ANY_SENIOR, True)):
        for name, n in team.items():
            if n:
                # 猎魔人跟着主角开火，不看自己的攻速
                chasing = shots * (not purse.unarmed) if name == "猎魔人" else None
                if hero == "比利":
                    # 旅伴自己不动手，比利暴击时才有一半机会补一枪
                    chasing = (chasing or 0) + 0.5 * critical / 100 * shots
                squad += [_mate_damage(name, catalogue.get(name, anyone), purse, stat, shops, health, boss, chasing, purse.drilling(name, senior, shops))] * n
    damage += 0.9 * hypot(*squad)

    contact, touches = stat("碰撞伤害"), 1.5
    if hero == "橙橙":
        # 紧贴主角的旅伴去撞，每 3 点速度多 1 点碰撞伤害，面板上不显示
        contact, touches = purse.shared["碰撞伤害"] + speed / 3, 0.2 * purse.companions
    elif hero == "铠壳":
        # 躲着怪走，自己撞不到；每捡一枚金币就撞随机一只怪，每捡一颗心心撞全场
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
    # 每受一次伤，每只马克杯三成机会向前发 8 颗子弹。寂静闹钟扣的血也算受伤，攻略里这两样是一套
    struck = owned["寂静闹钟"] + owned["聒噪的闹钟"] + (0.15 if hero == "老顽童" else HITS[i] / seconds * (1 - max(0, stat("闪避")) / 100))
    damage += 0.3 * (owned["纪念马克杯"] + owned["赠品马克杯"]) * struck * hit * _volley(8) * range_
    if hero == "卡牌皇后":
        # 每挨一下就炸全场，小怪直接清空，首领掉 500
        damage += HITS[i] / seconds * (health * crowd + 500 * boss)
    elif hero == "老顽童":
        # 每次受伤都引爆身边的怪，寂静闹钟每秒让他受伤一次
        damage += (0.15 + owned["寂静闹钟"]) * hit * 0.4 * crowd * (1 + 0.5 * purse.bonds()["四叶草"])
    elif hero == "哲":
        # 每买一名探梦者，怪的生命再涨一成
        damage /= 1.1 ** sum(owned[name] for name in HEROES)
    # 怪从四面来，一个人顾不过来。同样的秒伤，真机头几波没有旅伴的场上怪更多，三名以后就没差别了。斗笠客吸收的旅伴不上场
    damage *= 1 - 0.5 * 0.55 ** (0 if hero == "斗笠客" else purse.companions)

    regen = stat("生命恢复")
    # 真机每颗心心回 3 点
    heart = 3 + 2 * owned["半夜12点"] + owned["正午12点"]
    healing = (0.2 + 0.089 * (regen - 1)) * seconds if regen >= 1 else 0
    healing += heart * PICKUPS[i]
    healing += 0.5 * owned["厨师帽"] * coins + 0.1 * (owned["毛线手套"] + owned["橡胶手套"]) * coins
    healing += 0.5 * heart * seconds * (purse.team["少女"] / 5 + purse.senior["少女"] / 2)
    # 杀死怪物三成机会回血，一名旅伴大约杀一成的怪；斗笠客吸收以后，每只怪都是自己杀的
    healing += (0.3 if hero == "斗笠客" else 0.03) * coins * (purse.team["迷桃"] + 2 * purse.senior["迷桃"])
    if hero == "阿吞":
        # 开宝箱回一半寻宝那么多的生命，开的时候多半没掉多少血，按一半算
        healing += 0.25 * treasure * chests
    healing += 0.15 * max(0, stat("闪避")) * (owned["降噪耳机"] + owned["噪音耳机"])
    # 闹钟每秒扣主角的血，一直带着伤，回血就都用得上了
    drain = seconds * (owned["寂静闹钟"] + 2 * owned["聒噪的闹钟"])
    if hero == "大壶":
        # 每受伤一次，这一波多 1 点生命恢复，平均只剩半波能用
        healing += 0.089 * seconds / 2 * (HITS[i] + drain)
    # 满血时回的都浪费了。最多再顶两条命，再多也来不及
    life = max(1, life)
    # 闹钟扣的血补不回来就会是负数，活不到这一波打完
    pool = life - drain + 2 * life * (1 - exp(-(MEND[Stance.RAM] if drain else MEND[_footing(purse)]) * healing / (2 * life)))
    armor = stat("护甲")
    # 和属性面板上「受到的伤害」那一行一致
    blow = BLOW[i] * FIERCENESS[purse.plan.difficulty] * (1 - armor / (15 + abs(armor)))
    # 卡牌皇后生命固定，不论多重的一下都只扣 1 点，护甲和回血都没用
    lives = life if hero == "卡牌皇后" else pool / blow
    edge = BASE_SPEED * (100 + max(SLOWEST, speed)) / (MONSTER_SPEED * (100 + max(SLOWEST, stat("怪物速度"))))
    exposure = build.bruised * (1 - max(stat("闪避"), 0) / 100) * exp(0.006 * max(-60, stat("体型"))) * _outrun(edge, rung, _footing(purse))
    return Strength(max(damage, 0.1), lives, exposure, edge)


# 每波大约能捡几颗心心，按真机没有别的回血手段、带着伤的时段折算。第 6 波起样本少，无尽波次较短，另估。
PICKUPS = (1.7, 2.3, 3, 4.7, 9, 9, 10, 10, 10, 10, 4, 4)
# 回血有几成用得上：会躲的多半满着血，挨打是一阵一阵的；贴身和站桩的六成以上时间带着伤，几乎都用得上。按真机 160 波的死活挑的
MEND = {Stance.KITE: 0.35, Stance.RAM: 0.85, Stance.HOLD: 0.85}
# 走位有多靠跑：贴身撞怪的本来就在挨打，站桩的跑不跑得动无所谓
FOOTWORK = {Stance.KITE: 1.0, Stance.RAM: 0.5, Stance.HOLD: 0.0}


# 不躲怪的打法每秒另外多挨几下：（普通波，首领波），和秒伤高低无关。站桩的只有袋袋的录像；贴身的取自紫紫、铠壳 13 波，秒伤从要求的六成到两倍半都差不多。
# 自己不开火但在躲的不算：真机难度 5 的橙橙、安比 4 局 16 波一共挨了 71 下，不加这一项算出来 61 下，加上就是 140 下
LINGER = {Stance.KITE: (0, 0), Stance.RAM: (0.2, 0.2), Stance.HOLD: (0.1, 0.45)}


def _footing(purse: Purse) -> Stance:
    """回血和腿脚按哪种走位算。自己不开火的主角也在躲，但要凑到怪跟前才打得到，大半时间带着伤，和贴身撞怪的一样。"""
    stance = stance_for(purse.plan.hero)
    return Stance.RAM if stance is Stance.KITE and purse.unarmed else stance


def _outrun(edge: float, rung: int, stance: Stance) -> float:
    """跑得慢要多挨几倍的打。edge 是跑得有普通小怪几倍快，速度 0、怪没有额外速度时是 2.26。

    真机回归：速度 -40 多挨八成；比 0 快却看不出好处，速度 65 的阿工在首领波照样挨 6 到 11 下。
    只有第 8、9 波的尖刺怪会直冲，走位模拟里速度 50 能少挨近一半，真机阿工那两波也确实挨得少。
    速度掉到 -56 就和小怪一样快，再慢便甩不开了：走位模拟里 -50 只多挨一倍半到三倍，-60 就是十几倍。
    真机哲速度 -60 的三波，怪也慢两成，比怪还快一成多，只比平常多挨一倍。
    """
    lead = max(-80, min(100 * (edge * MONSTER_SPEED / BASE_SPEED - 1), 60))
    slope = 0.015 if lead < 0 else 0.01 * (rung in (8, 9))
    caught = max(0, min(4 * (1.1 - edge), 1))
    return exp((2 * caught - slope * lead) * FOOTWORK[stance])


# 蜡烛送的随机旅伴，和小白菜三合一送的随机二级旅伴，都按连自带加成的平均算
ANY_JUNIOR, ANY_SENIOR = Mate(None, 10, "近战", (), (), ""), Mate(None, 20, "近战", (), (), "")


def _attached(mate: Mate, stat: Callable[[str], float]) -> float:
    """「攻击附加主角 20% 速度的伤害」这类加成现在值多少。"""
    if "附加" not in mate.effect:
        return 0
    return sum(int(share) / 100 * max(0, stat(source)) for share, source in _ATTACH.findall(mate.effect))


# 攻击力另按羁绊层数加：(哪种羁绊, 一级每层几点, 二级每层几点)。一级取自真机卡片「5(400%)」「5(300%)」，二级取自日文维基
LAYERED = {"酋长": ("原始皮裙", 4, 8), "海盗": ("宝箱", 3, 6)}
# 「战斗中，每有1名公主，此旅伴+1弹道」：数的是谁
COUNTED = {"公主": "王子", "王子": "公主", "铁剑士": "铁剑士"}


def _mate_damage(name: str, mate: Mate, purse: Purse, stat: Callable[[str], float], shops: int, health: float, boss: bool, chasing: float | None, drill: float) -> float:
    """一名旅伴的秒伤。只吃全队和旅伴加成，主角专属的攻速、远程伤害不算。chasing 是跟着主角开火的每秒打几次，自己动手的为 None；
    drill 是逛店时练出来的伤害。"""
    kind = {"近战": 1, "远程": 2}.get(mate.kind, 3)
    build = purse.build
    reach = build.arms[kind] if kind < 3 else min(build.arms[1], max(0.3, 0.5 * build.arms[3]))
    reach *= PROWESS.get(name, 1)
    flat = {1: "近程伤害", 2: "远程伤害", 3: "碰撞伤害"}[kind]
    # 到这一波开打时已经又开战了几场
    battles = shops + 1

    def shared(stat: str) -> float:
        amount = purse.shared[stat] + battles * purse.swell["旅伴", stat]
        # 每店大约买一瓶多饮料，和主角一起涨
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
    # 路上开的宝箱，这一波的只算一半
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
    # 弹道和穿透只管子弹，近战挥一下还是一下；跟着主角开火的都是子弹
    bullets = kind == 2 or chasing is not None
    shots = _volley(1 + own["弹道"] + shared("弹道")) + 0.9 * (1 - 0.6 ** max(0, shared("穿透") + own["穿透"])) if bullets else 1
    hit = _landed(max(1, attack), shared("暴击率"), health, boss)
    rate = _rate(shared("攻击速度") + own["攻击速度"]) if chasing is None else chasing
    return reach * hit * shots * rate * _span(shared("攻击范围") + own["攻击范围"])


# 每多活一波，赢面翻 e 倍值多少第一波金币
ALIVE_WORTH = 60
# 每隔一波打几折：后面的波次还有好几家店能补，眼前这波倒下就什么都没了。整局模拟三批种子各 1488 局，打折通关 106 局，不打折 76 局
NEARER = 0.85
# 以后一家店的道具从全是一级货变成没有一级货，值多少
SHELF_WORTH = 120
# 再逛一家店，秒伤、承伤通常各涨多少（取对数），各局相差多大。真机 25 局逐店重算的平均
PACE = (0.3, 0.1)
DRIFT = 0.36
# 同样的家底，挨打次数相差多大（取对数）。按真机多挨的那一侧和倒下的次数定的，少挨的时候差得更多，但那不要紧
LUCK = 0.5
# 秒伤不到要求的几成时，再低也不会多掉血
HOPELESS = 0.1
# 必死无疑时活下来的把握（取对数），比还剩一丝血时的任何估计都低
DOOMED = -100.0
# 第几波后的店里，以后的进账再多看重几倍。早早到手的工资和寻宝要滚好几家店，拿整局模拟里每家店的家底和活到最后的把握回归出来的；
# 模拟里通关把握 2.5% 涨到 3.8%（1024 局），能读档重来时涨得更多。只在 hoards 的主角上测过，没有真机数据
EARLY = {1: 3, 2: 3, 3: 3, 4: 2.5, 5: 1.5}
# 逛完第 3、4 波后的店，活到最后的把握（取对数）低于这条线就重开，省下的时间够多开几局。各主角起步差得多，各有各的线，
# 大约扔掉最差的三成，按真机日志定。真机 8 名打过四局以上又通关了的，通关那局都不会被扔；
# 第 2 波后还说不准，铠壳通关那局在 12 局里垫底。没列的主角打到底：盒壳、滑滑、卡牌国王改成照攻略买以后，算式的把握做不得准
HOPE = {
    "瓷偶": (-5.9, -6.2), "绽壳": (-6.3, -6.2), "铃": (-7.0, -7.5), "安比": (-8.5, -7.7),
}


def _care(purse: Purse) -> float:
    """活下来有多要紧。专项也要活到最后才凑得齐，和求通关的一样要紧。"""
    focus = {*purse.plan.focus}
    # 要追的凑齐了就当场离开。把生命压到 1 是几家店里的事，顾着生存反而凑不够，模拟里全力压 40 局成 40 局，顾着生存只成 31 局
    if purse.finished or ONE_LIFE in focus:
        return 0
    # 倒在无尽波次里也算通关，除非还要分数、金币或第 12 波，剩下的钱全拿去凑专项
    return 0 if purse.wave >= WAVES[purse.plan.difficulty] and not {WAVE_12, *SCORE.values(), *GOLD.values()} & focus else 1


class Odds(NamedTuple):
    # 秒伤是要求的几倍
    damage: float
    # 扛得住几下
    lives: float
    # 大约要挨几下
    hits: float
    # 跑得有普通小怪几倍快
    edge: float


def _throng(purse: Purse, wave: int) -> float:
    """这一波的怪是平常的几倍，只算临时加的。赤鳞每喝一瓶饮料，下一波的怪多半成。"""
    return 1 + purse.brief[wave - 1, "怪物数量"] / 100


def _forecast(purse: Purse, wave: int) -> Odds:
    """照平常的势头一路买到第 wave 波，会是什么光景。"""
    now, i, shops = strength(purse, wave), purse.rung(wave) - 1, wave - purse.wave - 1
    damage = now.damage / (NEED[i] * TOUGHNESS[purse.plan.difficulty] * prod(purse.build.foes(wave)) * _throng(purse, wave)) * exp(PACE[0] * shops)
    hits = HITS[i] / hypot(damage, HOPELESS) + SCRAPES * max(0, i - 3) * (purse.plan.hero != "卡牌皇后") + LINGER[stance_for(purse.plan.hero)][i + 1 in BOSSES] * SECONDS[i]
    # 卡牌皇后的生命买不高
    lives = now.lives * exp(PACE[1] * shops * (purse.plan.hero != "卡牌皇后"))
    return Odds(damage, lives, hits * now.exposure, now.edge)


def _outlast(lives: float, hits: float, vary: float) -> float:
    """大约要挨 hits 下，撑得过 lives 下的把握，取对数。vary 是家底相同时挨打次数的相对方差。

    总共掉多少血按伽马分布算：扛得住的越多、要挨的越少，把握只增不减。散布由真机 147 波的死活和 56 波的掉血量一起定；
    看着十拿九稳的波次真机也偶尔会倒，比对数正态估的多，这样算更接近。
    """
    # 每一下轻重能差两三倍，散布比单数次数大一倍
    scale = 2 + vary * hits
    shape, room = hits / scale, lives / scale
    # 下不完全伽马函数的级数
    term, total, n = 1.0, 1.0, shape
    while term > 1e-9 * total:
        n += 1
        term *= room / n
        total += term
    return min(0.0, shape * log(room) - room - lgamma(shape + 1) + log(total))


def _alive(purse: Purse, wave: int) -> float:
    """活过第 wave 波的把握，取对数。

    真机回归：秒伤翻倍，挨打少一半；怪杀不完就越堆越多，把人挤到墙边，秒伤只有要求三四成的几局都是这样倒下的。
    隔得越远越说不准。
    """
    _, lives, hits, _ = _forecast(purse, wave)
    if lives <= 0:
        # 差得越多越没救，免得卖血买闹钟反而显得划算
        return DOOMED + lives
    if purse.plan.hero == "卡牌皇后":
        # 挨一下少一点生命，再也不回来，得撑过前面每一波。隔得越远散布越大，单算后一波会比前一波还有把握
        odds = total = 0.0
        for shops, sooner in enumerate(range(purse.wave + 1, wave + 1)):
            total += _forecast(purse, sooner).hits
            odds = min(odds, _outlast(lives, total, LUCK ** 2 + DRIFT ** 2 * shops))
        return odds
    return _outlast(lives, hits, LUCK ** 2 + DRIFT ** 2 * (wave - purse.wave - 1))


def _loot(purse: Purse, wave: int) -> float:
    """这一波的金币能捡到几成，杀不掉的怪不掉钱。真机难度 5 的 77 波回归：普通波秒伤只有要求的三成时少拿两成半，
    首领波同样的秒伤只拿得到四成，刚好达标也才一半出头，两倍才有近八成。

    跑得比小怪快三分之一以上（速度约 -41），进账看不出变少；真机哲只快一成多的两波，只捡到该得的三分之一。中间按直线估。
    """
    share, ease = (0.65, 0.45) if purse.rung(wave) in BOSSES[:2] else (0.3, 2)
    odds = _forecast(purse, wave)
    if purse.plan.hero == "橙橙" and purse.rung(wave) in BOSSES[:2]:
        # 紧贴着的旅伴叠在首领身上一直撞，真机第 4、7 波 8 次实得是整份进账的 0.71~1.25 倍，平均 0.97
        share = 0
    stuck = max(0, min(5 * (4 / 3 - odds.edge), 1)) * FOOTWORK[_footing(purse)]
    return (1 - share / (1 + ease * odds.damage ** 2)) * (1 - 2 / 3 * stuck)


def _shelves(purse: Purse) -> float:
    """幸运让以后每家店的货架好多少：不全是一级货，才凑得出伤害。边逛边涨的那部分幸运只赶得上半家店。"""
    return sum(SAVING ** shops * (1 - _tiers(purse.current("幸运") + purse.grown("幸运", shops - 0.5))[0]) for shops in range(1, purse.waves_left + 1))


def worth(purse: Purse) -> float:
    """整份家底值多少第一波金币，不含手上的钱。"""
    thrift = purse.build.thrift * (EARLY.get(purse.wave, 1) if purse.build.hoards else 1)
    total = thrift * _income(purse) + _ambition(purse, _urgency(purse)) + SHELF_WORTH * _shelves(purse)
    # 前几波本来就不难，早早买下的伤害和生存却一直带到最后，所以剩下的每一波都算上，越远的越轻
    total += _care(purse) * ALIVE_WORTH * sum(NEARER ** (wave - purse.wave - 1) * _alive(purse, wave) for wave in range(purse.wave + 1, purse.final + 1))
    for name, (count, extra) in purse.build.core.items():
        total += extra * min(count, purse.owned[name])
    return total


def _income(purse: Purse) -> float:
    """以后每波的进账按当时的物价折算，越晚拿到越不值钱。"""
    markdown = purse.markdown
    wage, treasure = purse.expected("工资"), purse.expected("寻宝")
    pens, clocks = purse.owned["羽毛笔"], purse.owned["寂静闹钟"] + purse.owned["聒噪的闹钟"]
    # 紫紫的余钱一开战就没了。折到免费时，多带金币也买不到更多货，不计余钱的折扣收益。
    total = 0.0
    if purse.plan.hero != "紫紫" and markdown < purse.inflation:
        total = 0.7 * purse.gold * (1 / (purse.inflation - markdown) - 1 / purse.inflation)
    for shops in range(1, purse.waves_left + 1):
        wave = purse.wave + shops
        chests = max(0, treasure + (purse.brief[purse.wave, "寻宝"] if shops == 1 else 0))
        # 刷新起价大约等于物价的一倍半，笔再多也只能减到零
        saved = 4 * min(pens, 1.5 * PRICE_LEVEL[wave - 1]) + 4 * purse.refund
        earned = purse.income(wave) * _throng(purse, wave) * (1 + chests / 200) * _loot(purse, wave) + wage + (shops - 1) * purse.mounting("工资") + saved + _sideline(purse, wave)
        if markdown < PRICE_LEVEL[wave - 1]:
            total += earned / (PRICE_LEVEL[wave - 1] - markdown) * SAVING ** shops
        # 闹钟每次开战给 3 个蛋，打完这一波的祭坛就能花
        total += 3 * clocks * EGG / PRICE_LEVEL[wave - 1] ** ALTAR_RISE * min(1, (purse.waves_left - shops + 1) / 3)
    return total


def _sideline(purse: Purse, wave: int) -> float:
    """主角特性每波另外带来的金币。"""
    if purse.plan.hero == "猫又":
        # 每移动 3 秒得速度一半的金币，约七成时间在跑
        return 0.7 * SECONDS[wave - 1] / 3 * max(0, purse.expected("速度")) / 2
    if purse.plan.hero == "紫紫":
        # 开战时金币变成和生命一样多
        return purse.life
    if purse.plan.hero == "卡牌皇后":
        # 每挨一下得 50 金币
        return 50 * HITS[wave - 1]
    return 0


# 钱留到下一店，除了涨价还要再打的折扣：下一波可能死，也可能刷不到想要的。
SAVING = 0.7
# 每家普通店大约能看几批
SHOP_BATCHES = 8
# 眼下挑剔到什么程度：1 表示指望后面每一批都按平均运气出货
PATIENCE = 0.6
# 祭坛价随物价涨，但涨得慢一些
ALTAR_RISE = 0.85
# 一个蛋值多少第一波金币
EGG = 7
# 同一件货大约买几件以后就不再那么值钱
ROOM = 3
# 终结路牌每让人少打一波，和无限路牌本身，都值这么多
SIGN = 25
# 照单子买的主角，祭坛上每付 1 点生命算多少：果恋 7 枚涨 5 点，单子上一枚当四五枚花
LIFE_COST = 6
# 国王带到几名旅伴算够，再买按几折算。真机一局带着七名，第 7 波后又花五百多枚买第八名，自己只有 48 点生命，第 8 波挨四下就要退
ENOUGH, CROWDED = 6, 0.6


# 要追的成就拿到一项值多少；没点名要追的，差一步能凑齐时值多少
QUEST, BONUS = 300, 150


def _urgency(purse: Purse) -> float:
    """眼下有多看重凑专项。先把家底滚起来，越接近最后一家店越看重：早早凑的往往要牺牲伤害。"""
    return min(1, purse.wave / (purse.wave + purse.waves_left)) ** 2 if _care(purse) else 1


def _ambition(purse: Purse, urgency: float) -> float:
    """要追的成就完成了几成。"""
    total = 0.0
    for name in purse.plan.focus:
        if name not in CLEARING:
            share = _progress(name, purse)
            # 真达标了才算全数，后面没有店还差一截的多半拿不到了
            total += QUEST * urgency * share * (1 if share == 1 else 0.6 if purse.waves_left else 0.3)
    return total + BONUS * sum(_progress(name, purse, growing=False) == 1 for name in purse.plan.also)


def _progress(name: str, purse: Purse, *, growing: bool = True) -> float:
    for stat, (goal, amount) in STAT.items():
        if goal == name:
            have = purse.current("弹道" if stat == "弹道数量" else stat)
            if growing:
                have += (purse.grown(stat, purse.waves_left) + purse.waves_left * purse.mounting(stat)) / 2
            # 分数倍率从 100 起步
            start = 100 if stat == "分数倍率" else 0
            return min(1, max(0, have - start) / (amount - start))
    for count, goal in PARTY.items():
        if goal == name:
            return min(1, purse.companions / count)
    for amount, goal in GOLD.items():
        if goal == name:
            # 一波里捡到的钱，越往后越多
            last = purse.rung(purse.final)
            return min(1, (purse.income(last) * (1 + max(0, purse.expected("寻宝")) / 200) + _sideline(purse, last)) / amount)
    for amount, goal in SCORE.items():
        if goal == name:
            # 难度 5 的 16 局阵亡记录，扣除分数倍率后按波次对数回归。只估到下一波，倍率只算在新增的分数上。
            growth = 0.56
            base = 84_000 * (1 + growth) ** purse.wave
            return min(1, base * (1 + growth * purse.current("分数倍率") / 100) / amount)
    if name == GIANT:
        return min(1, max(0, purse.current("体型")) / GIANT_SIZE)
    if name == ONE_LIFE:
        # 压到 1 才算数，越接近越该把钱全押上
        return exp((1 - purse.life) / 8)
    # 剩下的只有打过第 12 波
    if purse.owned[ENDLESS]:
        return 1
    if purse.owned[LAST_WAVE]:
        return 0
    # 斗笠客不用先有祭坛合成的旅伴也能见到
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
    """白拿这件东西能让家底涨多少，单位为这一波的金币。不该买的记 0。"""
    free = Price("金币", 0, True)
    return max(0.0, _advantage(card, free, purse, worth(purse)) or 0) * purse.inflation


def _listed(card: Card, price: Price, purse: Purse) -> float | None:
    """照单子买的主角，这件货值多少第一波金币。单子上没有的、买够了的、还没到时候的都不买。"""
    name = identity(card)
    build = purse.build
    count, times, since = build.menu.get(name, (0, 0, 0))
    if purse.owned[name] >= count or purse.wave < since:
        return None
    if build.recruits and purse.companions < len(build.starter) + 2 and not card.companion and price.currency == "金币" and name not in build.recruits:
        return None
    if card.companion:
        # 旅伴每名少 5 工资，早早买多了后面没钱：头两家店连自带的只带两名，往后每隔一家店多带一名。合成二级的不占名额
        most = purse.wave + 1 if build.recruits else (purse.wave + 3) // 2
        if purse.companions >= most and not purse.merging(card):
            return None
        # 靠旅伴打的主角，伤害够了以后先补主角自己的生命和护甲
        times *= CROWDED if build.recruits and purse.companions >= ENOUGH else 1
        return times * (UPGRADED if _upgraded(card) else MATES)[name].price
    # 只在祭坛出的都是三级货，按三级货的标价算。付生命的，掉的生命也按单子上买生命的价扣
    return times * (ITEMS[name].price or 28) - (LIFE_COST * price.amount if price.currency == "生命" else 0)


def _advantage(card: Card, price: Price, purse: Purse, before: float) -> float | None:
    """买下以后家底的变化，不许买的为 None。付的生命直接体现在生存里，金币和蛋另算。"""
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
        # 买下就变成近四倍大，后面很难再打。反正打不过下一波、活不活都一样、或者不求通关又没有别的可凑时才买
        doomed = _alive(purse, purse.wave + 1) < log(0.3)
        idle = not purse.plan.clearing and (purse.quest == [GIANT] or not purse.waves_left and not purse.owned[ENDLESS])
        return QUEST if doomed or idle or not _care(purse) else None
    if name == ENDLESS:
        # 倒在无尽波次里也算通关，祭坛从此不再被路牌占满，第 10 波后还多一趟店
        urgency = _urgency(purse)
        return (0 if purse.owned[ENDLESS] else SIGN) + _ambition(trial, urgency) - _ambition(purse, urgency)
    if trial.waves_left < purse.waves_left:
        # 终结路牌：下一波就打最后那场首领战，过了照样算通关。要追的还没凑齐、或者没把握打过，就不能跳
        if trial.quest or purse.plan.clearing and _alive(trial, trial.final) < log(0.8):
            return None
        return SIGN * purse.waves_left + QUEST * len(purse.quest)
    return worth(trial) - before + _egg(purse) * (trial.eggs - purse.eggs) + (trial.gold - purse.gold) / purse.inflation


class Prospect(NamedTuple):
    """目录里的一件货：买下值多少、现在什么价、一批里出现的概率。"""

    gain: float
    price: Price
    chance: float
    # 还能买几件
    room: int


def _tiers(luck: float) -> tuple[float, ...]:
    """普通商店的一件道具是一到四级货的机会各有多大。"""
    if luck < 0:
        return 1, 0, 0, 0
    above = [1, *(1 / (1 + exp(-base - slope * log(1 + luck))) for base, slope in TIER_ODDS), 0]
    return tuple(more - less for more, less in zip(above, above[1:]))


@lru_cache(maxsize=1024)
def _stock(hero: str, luck: int, altar: bool) -> tuple[tuple[Card, str, int, float], ...]:
    """一批三件里每种货的出现概率和基价。"""
    pool = {}
    for name, item in ITEMS.items():
        if item.only_hero and item.only_hero != hero:
            continue
        if altar:
            egg, blood = item.altar
            if egg is not None:
                pool[name] = ("蛋", egg)
            elif blood is not None and ((hero == "妮可") == (item.only_hero == "妮可") or name == ENDLESS):
                # 妮可的祭坛只摆 TA 自己那一套「好心」，真机 68 批没见过普通的；无限路牌谁都会遇到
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
        # 国王直接买二级，铃两级都能买，一级价用于判断入手门槛。真机见得多的主角按见到的次数算，没见过的合起来留一成；其余按图鉴，图鉴也没有就按全部旅伴。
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
    """再刷一批能指望些什么。"""
    before, found = worth(purse), []
    signs = SIGN_CHANCE if kind == "祭坛" and purse.signposted else 0
    for card, currency, base, chance in _stock(purse.plan.hero, round(purse.current("幸运")), kind == "祭坛"):
        if card.name == ENDLESS and purse.plan.hero != "斗笠客":
            # 队里没有祭坛合成的旅伴就不会出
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
    """一个蛋留到下次祭坛值多少。祭坛隔几波才开一次，蛋价也在涨。"""
    if not purse.waves_left:
        return 0
    return EGG / PRICE_LEVEL[purse.wave] ** ALTAR_RISE * min(1, purse.waves_left / 3)


def _later(purse: Purse, kind: str, goods: list[Prospect]) -> dict[str, float]:
    """一枚金币、一个蛋留着以后用值多少。把余钱和以后的进账一起摊到剩下的商店里，看最后一枚能换回多少。"""
    if kind == "祭坛":
        # 祭坛后面紧跟着同一波的普通商店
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
    """钱不够在普通商店里刷个痛快时，多一枚金币就能多看一点货，按一批货平均每枚能赚多少算。"""
    wanted = [good for good in goods if good.price.amount <= purse.gold and good.gain > floor * good.price.amount]
    # 刷新起价约为物价的一倍半，一路刷下去平均再贵几枚
    cost = 1.5 * purse.inflation + 4 + sum(good.chance * good.price.amount for good in wanted)
    if purse.gold > PATIENCE * LIMIT * cost:
        return floor
    return sum(good.chance * good.gain for good in wanted) / cost


def shadow(goods: list[Prospect], currency: str, budget: float, batches: float, floor: float) -> float:
    """把接下来几批货按划算程度排队，钱花完时排在下一位的那件一枚钱能换回多少。比它还不划算的先不买。"""
    spent = 0.0
    for gain, price, chance, room in sorted(goods, key=lambda good: good.gain / max(1, good.price.amount), reverse=True):
        if price.currency == currency and price.amount <= budget:
            rate = gain / max(1, price.amount)
            if rate <= floor or spent >= budget:
                return max(rate, floor)
            spent += min(batches * chance, room) * price.amount
    return floor


def _affordable_rolls(fee: float, step: int, refund: int, gold: float, rolls: int) -> int:
    """最多拿四成的钱去刷新，能刷几次。"""
    budget, count = 0.4 * gold, 0
    while count < rolls and budget >= fee - refund:
        budget -= max(0, fee - refund)
        fee += step
        count += 1
    return count


def pick(offers: list[Offer], purse: Purse, rates: dict[str, float], *, stocked: int = 3, spare: float = 0, buys: int = LIMIT) -> list[Offer]:
    """穷举购买顺序，先买的会改变后买的价值。

    rates 是每种钱留着的价值，stocked 是还摆着货的摊位数，spare 是买空后免费换货值多少，buys 是这家店还能买几件。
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
            # 不值钱的只有凑买空时才买，有害的不买
            if gain is None or gain < 0 or gain == 0 and not spare:
                continue
            trial = now.copy()
            trial.take(offer.card, price)
            visit(trial, [*chosen, offer], total + gain - price.amount * rates[price.currency])

    visit(purse, [], 0.0)
    return best


class Outlook(NamedTuple):
    # 再刷一批的净收益
    profit: float
    # 眼下每种钱该按什么价花
    rates: dict[str, float]
    # 买空后那次免费换货比现在多赚多少
    spare: float


def look_ahead(purse: Purse, kind: str, fee: int, rolls: int, posted: int) -> Outlook:
    """fee 是这次刷新要付的钱，posted 是不免费时的价。"""
    goods = prospects(purse, kind)
    later = _later(purse, kind, goods)
    if not rolls or fee and purse.wave == 1 and purse.build.recruits:
        return Outlook(float("-inf"), later, 0)
    altar = kind == "祭坛"
    currency, budget = ("蛋", purse.eggs) if altar else ("金币", max(0, purse.gold - fee))
    # 刷新费和标价都按钱留到以后的价值算，买得起多少由手上的钱封顶
    held = purse.funds | {"金币": 0 if altar else budget}
    # 皇后买生命货不扣血，但真机残血时常连刷几批都没货可买。只按余命估下一批，眼前的货仍看价格牌。
    if altar and purse.plan.hero == "卡牌皇后":
        held["生命"] = purse.life
    gross, spent, missed = 0.0, Counter(), 1.0
    for net, price, chance in sorted(((gain - later[price.currency] * price.amount, price, chance) for gain, price, chance, _ in goods),
                                     key=lambda good: good[0], reverse=True):
        if net <= 0 or price.amount > held[price.currency]:
            continue
        if price.currency == "蛋":
            # 蛋通常只够买一件，后面的只有前面都没刷到才轮得上
            chance, missed = chance * missed, missed * (1 - chance)
        elif price.amount:
            chance = min(chance, max(0, held[price.currency] - spent[price.currency]) / price.amount)
            spent[price.currency] += chance * price.amount
        gross += net * chance
    rolled = purse.copy()
    rolled.roll(posted, kind)
    gross += worth(rolled) - worth(purse)
    profit = gross - later["金币"] * (fee - purse.refund) if fee <= purse.gold else float("-inf")
    # 只在普通商店确认过买空后免费换货
    spare = 0 if altar else gross + later["金币"] * purse.refund - max(0, profit)
    if profit <= 0:
        return Outlook(profit, later, max(0, spare))
    batches = PATIENCE * _affordable_rolls(fee, 5 if altar else 1, purse.refund, purse.gold, rolls)
    now = shadow(goods, currency, budget, batches, later[currency])
    if not altar:
        # 钱还能拿去刷新，不值钱的货买多了就刷不动了
        now = max(now, _browsing(goods, purse, later["金币"]))
    return Outlook(profit, later | {currency: now}, max(0, spare))


def shop_around(shop: Shop, purse: Purse, *, log: Callable[[str], None]) -> None:
    """一批一批看货。每买一轮都重新估，直到再刷不划算；不再刷时，剩下的货按钱留到以后的价值再挑一次。"""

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
            # 钱、生命和折扣都变了，刚才买不起的可能买得起了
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

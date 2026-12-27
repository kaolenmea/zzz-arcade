"""Shopping routes of the main characters, item data and companion recipes. Prices are in coins
after the first wave.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

# Share of the potential of the character's bullets, melee companions, ranged companions and
# collisions that is really used. While circling enemies the character does not touch them.
# The results screen lists the damage of the character and each companion over a run; these come
# from comparing 81 real runs on difficulty 5 with the formula: one melee swing hits several enemies
# while ranged shots often miss, so both are about equally strong
KITE = (1.0, 0.5, 0.47, 0.0)
# Even within a kind some are especially strong or weak; these are multiplied on top. The fewer the
# runs, the closer to 1
PROWESS = {"酋长": 1.45, "运动员": 1.4, "眯眼狐": 1.8, "公主": 1.5, "海盗": 0.4, "猛力士": 0.6}


@dataclass(frozen=True)
class Build:
    style: str
    # Companions the character starts with
    starter: tuple[str, ...]
    # Stats that grow with each wave, taken from the character screen
    growth: dict[str, float]
    # Extra value in first-wave coins beyond the damage formula: (target count, bonus each). The
    # target count applies if it is below the ownership limit
    core: dict[str, tuple[int, float]] = field(default_factory=dict)
    # Items not to buy. Only drawbacks the formula does not know are listed; those it can calculate,
    # such as less speed or dodge, are not needed
    avoid: tuple[str, ...] = ()
    arms: tuple[float, float, float, float] = KITE
    # Whether the character shoots. Those that do not must get close to enemies, and the yoga ball's
    # ceasefire does not affect them
    fires: bool = True
    # Stat modifiers: bonuses bought are multiplied by this
    gain: dict[str, float] = field(default_factory=dict)
    # Traits not shown on the panel, added to the stat of the same name
    innate: dict[str, float] = field(default_factory=dict)
    caps: dict[str, int] = field(default_factory=dict)
    # Team stats from the start, which companions get as well
    team: dict[str, float] = field(default_factory=dict)
    # How much another stat grows when a stat grows by 1
    links: dict[str, tuple[tuple[str, float], ...]] = field(default_factory=dict)
    # Stats given only to the character that companions share anyway
    lends: tuple[str, ...] = ()
    # Damage each point of a stat adds to the normal attack, on top of its base of 6
    blow: dict[str, float] = field(default_factory=lambda: {"远程伤害": 1})
    # How the character's stats change with each companion
    per_mate: dict[str, float] = field(default_factory=lambda: {"工资": -5})
    # How the character's stats change with each bond level
    ranks: dict[str, tuple[str, float]] = field(default_factory=dict)
    # Permanent gain of the character's stats per bond level in every battle
    accrues: dict[str, tuple[str, float]] = field(default_factory=dict)
    # Extra bonuses of companions with this bond
    banner: dict[str, dict[str, float]] = field(default_factory=dict)
    # Health and number of enemies compared with other characters, and how much more per wave
    tough: float = 1
    horde: float = 1
    surge: tuple[float, float] = (0, 0)
    # Hits taken compared with others who have the same build
    bruised: float = 1
    # Value of future income. 1 counts a coin as just a coin; characters who can turn it into more
    # than its price get a higher value
    thrift: float = 1
    # Keeps running into its own companions: an athlete sent flying gives the team attack speed, a
    # gambler shoots extra bullets
    bumps: bool = False
    # Characters who buy by a guide follow this list only and nothing else, ignoring the formula:
    # {item: (at most how many, what one coin of price counts as, from the shop after which wave)}
    menu: dict[str, tuple[int, float, int]] = field(default_factory=dict)
    # Characters who fight through companions save first: no paid refreshes in the shop after wave
    # 1, and until two new companions are bought only these other items. The companion limit is also
    # looser, with one more per wave
    recruits: tuple[str, ...] = ()
    # Items the guide requires before wave 3, as (item, count); without them the run is restarted
    staple: tuple[str, int] | None = None
    # The first few shops value future income more; see strategy.EARLY for each shop's factor
    hoards: bool = False

    def foes(self, wave: int) -> tuple[float, float]:
        return self.tough + self.surge[0] * (wave - 1), self.horde + self.surge[1] * (wave - 1)


@dataclass(frozen=True)
class Product:
    # Without a coin price it is not sold in the normal shop. Altar prices are eggs, then health
    price: int | None
    limit: int
    tier: int
    effect: str
    altar: tuple[int | None, float | None] = (None, None)
    only_hero: str | None = None


@dataclass(frozen=True)
class Mate:
    price: int | None
    attack: int | None
    kind: str
    bonds: tuple[str, ...]
    # Only lists the characters in whose shops it has been confirmed to appear
    pool: tuple[str, ...]
    effect: str


@dataclass(frozen=True)
class Fusion:
    result: str
    parts: tuple[str, ...]


# Coin and altar prices are base prices; the price tag on the spot decides.
ITEMS = {
    "苏打茶": Product(9, 5, 1, "全队+1远程伤害，子弹+10%反弹"),
    "桃子海": Product(8, 5, 1, "主角+2生命恢复，-2生命"),
    "怪草园": Product(8, 5, 1, "主角+8%闪避，+3幸运"),
    "午后惊醒": Product(10, 5, 1, "全队+2近程伤害，+6%暴击率"),
    "氧泡": Product(14, 5, 1, "全队+10%伤害，-4攻击速度"),
    "午夜狂歌": Product(8, 5, 1, "主角+4碰撞伤害，-5速度"),
    "悠悠时光": Product(10, 5, 1, "主角+1护甲，+3寻宝"),
    "果恋": Product(7, 5, 1, "主角+5生命，-2工资"),
    "黄燃料": Product(15, 5, 2, "全队+30攻击范围，主角+1弹道，-25攻击速度"),
    "橙悦": Product(11, 5, 2, "主角-10%体型，+15幸运"),
    "热咖啡": Product(14, 5, 2, "主角+12攻击速度，-1碰撞伤害"),
    "清柠山泉": Product(16, 5, 2, "+2%怪物数量，全队+3远程伤害"),
    "摇滚桑葚": Product(14, 5, 2, "主角-3护甲，+25工资，+15寻宝"),
    "半夜12点": Product(17, 5, 2, "主角-5速度，+2心心恢复生命"),
    "清泉水": Product(18, 5, 2, "主角-1碰撞伤害，购买饮料时+1生命"),
    "维C浪潮": Product(16, 5, 2, "全队+20速度，+2近程伤害，主角-2护甲，+2生命恢复"),
    "必醒": Product(26, 5, 3, "主角+10碰撞伤害，+30%击飞距离，-20攻击速度", altar=(1, None)),
    "玫瑰矿泉水": Product(26, 5, 3, "主角+30生命，-5生命恢复", altar=(1, None)),
    "胜道": Product(26, 5, 3, "全队+20%暴击率，-20%伤害，+10%子弹飞行距离", altar=(1, None)),
    "狂热颜料": Product(26, 5, 3, "全队+15速度，+3近程伤害，-3远程伤害", altar=(1, None)),
    "抹茶蜂蜜": Product(21, 1, 3, "怪物+7速度，主角+15寻宝，+5生命恢复", altar=(1, None)),
    "平和水": Product(54, 5, 4, "全队+20%伤害，+20%暴击率，+20攻击范围，主角+6护甲", altar=(None, 7)),
    "勇气": Product(None, 5, 3, "每个「四叶草」「头套」「水果」羁绊立刻使主角+1护甲", altar=(None, 2.7)),
    "求知": Product(None, 5, 3, "「帝国」「骑士」旅伴+10碰撞伤害", altar=(None, 2.7)),
    "忍耐": Product(None, 5, 3, "「神秘符咒」「宝箱」「鞋」旅伴+100%击退，+10攻击速度", altar=(None, 2.7)),
    "谦卑": Product(None, 5, 3, "每个「瓜纹球」「炽红拳套」「跳跳兔耳」羁绊立刻使主角+2生命", altar=(None, 2.7)),
    "宽容": Product(None, 5, 3, "「齿轮」「原始皮裙」旅伴击杀怪物时20%掉落1金币", altar=(None, 2.7)),
    "慷慨": Product(None, 5, 3, "「诡面具」「胡萝卜」旅伴每7秒产生1个心心", altar=(None, 2.7)),
    "毅力": Product(None, 5, 3, "「弓箭」「晨星」旅伴+50%伤害", altar=(None, 2.7)),
    "胆怯": Product(None, 5, 3, "战斗开始时失去20%当前金币的金币。战斗开始时，每持有5金币使全队+1%伤害，战斗结束时清空", altar=(1, None)),
    "绝望": Product(None, 5, 3, "主角-8速度，站立不动时+5生命恢复，+10碰撞伤害", altar=(1, None)),
    "贪婪": Product(None, 5, 3, "战斗开始时，全队+2近程伤害，+2远程伤害，+5%伤害", altar=(1, None)),
    "恐惧": Product(None, 5, 3, "拾取金币时，对随机敌人造成30%幸运的伤害", altar=(1, None)),
    "愤怒": Product(None, 5, 3, "开启宝箱时恢复12生命，无法通过生命恢复属性和心心来恢复生命", altar=(1, None)),
    "悲伤": Product(None, 5, 3, "主角-20%吸取范围，战斗中每3秒对所有怪物造成20%主角生命的伤害", altar=(1, None)),
    "谎言": Product(None, 5, 4, "全队+100%伤害，主角受到伤害时全队-5%伤害", altar=(None, 6)),
    "汇聚的希望": Product(0, 1, 4, "+20%分数倍率，主角+100生命恢复，主角生命上限无法超过2", altar=(None, 0)),
    "缠绕的噩梦": Product(0, 1, 4, "+20%分数倍率，+100%怪物数量，+300%怪物生命", altar=(None, 0)),
    "毛线手套": Product(17, 5, 1, "主角-2生命恢复。拾取金币时，10%恢复1生命"),
    "鲨鱼纽扣": Product(10, 5, 1, "主角+100%击退，+15攻击速度"),
    "走音磁带": Product(10, 5, 1, "全队+7攻击速度，+10%下场战斗怪物数量"),
    "羽毛笔": Product(2, 10, 2, "-1刷新价格"),
    "镀金戒指": Product(34, 5, 2, "全队+2远程伤害，下场战斗主角+30寻宝"),
    "遮阳帽": Product(24, 5, 2, "主角+12生命，受伤时5%吸收所有掉落物"),
    "凝视": Product(18, 5, 2, "主角+4生命恢复，下场战斗-10护甲"),
    "廉价吹风机": Product(19, 5, 2, "全队+12%伤害，+10%击退"),
    "万能钥匙": Product(18, 5, 2, "全队-5%伤害，主角+5寻宝。开宝箱时，+3幸运"),
    "安眠眼罩": Product(22, 5, 2, "主角+5寻宝，-5幸运，开宝箱时对所有怪物造成20%寻宝的伤害"),
    "便当盒": Product(22, 2, 2, "主角+20%吸取范围，-25工资，战斗开始时获得10%当前金币的金币"),
    "射击靶": Product(18, 5, 2, "全队+1子弹穿透，+15%暴击率，-3近程伤害"),
    "奇怪台球": Product(18, 5, 2, "主角+10幸运，全队-6%伤害，子弹+25%反弹"),
    "纪念马克杯": Product(18, 5, 2, "主角+3护甲，-6幸运，受伤时，30%向前发射8颗子弹"),
    "虹彩光碟": Product(18, 5, 2, "全队-10攻击范围。主角攻击时，对随机怪物造成200%远程伤害的伤害"),
    "砖头": Product(18, 5, 2, "主角+25工资，+2子弹分裂"),
    "早点睡": Product(22, 5, 2, "全队+20%伤害，-20速度，怪物-20速度"),
    "怪味饮料": Product(18, 5, 2, "+5%出现饮料概率，购买饮料时全队+3攻击速度"),
    "篝火": Product(16, 5, 2, "主角-6寻宝。在战斗中不动时，每10秒+1生命恢复。拥有3个篝火后，商店可能出现「宇宙」"),
    "盒装鱼油": Product(20, 5, 3, "主角+4生命，本回合-15%商品价格，向商店随机大量洗入一种饮料"),
    "硬面饼": Product(28, 5, 3, "全队-10%暴击率，主角每2近程伤害会+1碰撞伤害"),
    "睡莲": Product(28, 5, 3, "战斗中全队+60%暴击率，主角受到伤害或进入下一波时重置"),
    "错乱日历": Product(28, 5, 3, "主角+25~75工资，全队-5%伤害"),
    "酸味橘子": Product(28, 5, 3, "下场战斗旅伴不攻击，主角攻击速度提高至上限，主角每杀死20个怪物会+1生命"),
    "奇怪饭团": Product(16, 5, 3, "立刻获得3个蛋，战斗开始时，主角-2护甲", altar=(None, 1.7)),
    "护颈环": Product(32, 5, 3, "主角+10碰撞伤害，每-2速度会+1护甲，全队-20速度", altar=(1, None)),
    "冰箱贴纸": Product(28, 5, 3, "全队+3远程伤害，主角+30%吸取范围，旅伴更紧贴主角", altar=(1, None)),
    "幻灯片": Product(28, 2, 3, "主角-10工资，每-1工资会使主角+1%伤害", altar=(1, None)),
    "寂静闹钟": Product(28, 5, 3, "战斗开始时获得3个蛋。战斗中，主角每秒受到1点伤害", altar=(1, None)),
    "尖刺瑜伽球": Product(28, 5, 3, "主角不攻击，+6护甲，+10速度，每3护甲使主角+1碰撞伤害", altar=(1, None)),
    "降噪耳机": Product(36, 5, 3, "主角+5%暴击率，+5%闪避。闪避时，恢复1生命", altar=(1, None)),
    "灵魂天平": Product(21, 5, 3, "每购买1个好心立刻使主角+5生命、全队-5%伤害；每购买1个坏心立刻使主角-3生命、全队+10%伤害", altar=(1, None)),
    "红色套娃": Product(24, 5, 3, "获得一个主角的复制作为旅伴，它的属性与主角当前的属性一致，并且可吸引一些怪物。主角-50%生命"),
    "残缺果核": Product(None, 5, 3, "主角+6生命恢复，战斗开始时-50%生命", altar=(1, None)),
    "厨师帽": Product(None, 5, 3, "主角+10碰撞伤害，击杀怪物时恢复1生命。旅伴-100碰撞伤害", altar=(1, None)),
    "几何猫": Product(None, 5, 3, "全队+100%击退，+25攻击范围，怪物+100%碰撞伤害", altar=(1, None)),
    "小房子": Product(None, 5, 3, "主角-20%生命，-20%祭坛价格。无伤通过一波可令本波必定开启祭坛", altar=(1, None)),
    "干劲": Product(56, 5, 4, "战斗中全队+8近程伤害、+8远程伤害、+8碰撞伤害，主角移动或进入下一波时重置"),
    "谜之工作证": Product(63, 5, 4, "被主角命中的怪物中毒，每秒造成相当于-150%工资的伤害"),
    "饺子": Product(54, 5, 4, "全队属性不会低于当前值"),
    "炸鸡": Product(54, 5, 4, "主角-30%闪避，+10%体型，+10生命，+2生命恢复；购买食物时+5%体型，+5生命，+1生命恢复"),
    "香水": Product(54, 5, 4, "+30%怪物速度，主角-10护甲，主角受到伤害时永久提升1项随机属性"),
    "甜甜圈": Product(51, 5, 4, "主角+30%体型，+2子弹穿透，主角的子弹变得又大又慢，伤害很高。子弹穿透不再降低伤害，但子弹无法再分裂", altar=(None, 6)),
    "好友的信件": Product(62, 5, 4, "旅伴不再跟随主角，全队+30%暴击率，主角-7护甲", altar=(None, 9)),
    "冰凉团扇": Product(52, 5, 4, "全队+7碰撞伤害，旅伴可阻挡子弹", altar=(None, 6)),
    "防护头盔": Product(56, 5, 4, "全队-10远程伤害，主角+15碰撞伤害，提升碰撞伤害触发频率", altar=(None, 6)),
    "宇宙硬币": Product(88, 5, 4, "全队-30%伤害，每3秒对所有怪物造成其生命上限10%的伤害", altar=(None, 9)),
    "营养三明治": Product(40, 5, 4, "主角-2护甲，战斗中每3秒随机使生命上限+10或-8", altar=(None, 6)),
    "图钉": Product(56, 5, 4, "旅伴-1000速度，+100攻击范围，+3子弹穿透", altar=(None, 6)),
    "昂贵水果": Product(56, 5, 4, "主角-15工资，+8幸运。每2幸运会+1生命", altar=(None, 6)),
    "绿色表格": Product(80, 5, 4, "-20%商品价格，全队-20%伤害", altar=(None, 8)),
    "机器人卡牌": Product(30, 5, 4, "全队+5%暴击率，主角-10工资，向商店洗入大量机器人旅伴，购买机器人时66%概率获得1个电球"),
    "骨头": Product(29, 5, 4, "主角+7生命，-40工资，每波第18/36/54秒每名旅伴50%概率生成1个心心"),
    "生日蜡烛": Product(56, 5, 4, "随机获得2名旅伴，主角-1生命，-5工资", altar=(None, 6)),
    "土豆": Product(None, 5, 4, "随机获得6把武器，主角与旅伴不再攻击", altar=(None, 8)),
    "宇宙": Product(0, 5, 4, "战斗中每22秒消灭所有怪物"),
    "月亮纸徽章": Product(None, 5, 4, "立刻获得50金币，之后生命上限无法再提高"),
    "无限路牌": Product(None, 5, 4, "+20%分数倍率。通关最终波次后开启无尽波次，无尽波次之间没有商店阶段", altar=(None, 0)),
    "终结路牌": Product(None, 5, 4, "+20%分数倍率，全队+10%伤害，令下一波变为最后一波", altar=(None, 1)),
    "无茶苏打茶": Product(2, 5, 1, "全队-1远程伤害，子弹+5%反弹", only_hero="妮可"),
    "桃子湖": Product(2, 5, 1, "主角+2生命恢复，-5生命", only_hero="妮可"),
    "荒草园": Product(2, 5, 1, "主角+8%闪避，-14幸运", only_hero="妮可"),
    "傍晚小憩": Product(2, 5, 1, "全队+2近程伤害，-6%暴击率", only_hero="妮可"),
    "纯氧": Product(2, 5, 1, "全队+10%伤害，-10攻击速度", only_hero="妮可"),
    "午夜之音": Product(2, 5, 1, "主角+1碰撞伤害，-5速度", only_hero="妮可"),
    "恍惚时刻": Product(2, 5, 1, "主角-1护甲，+3寻宝", only_hero="妮可"),
    "禁止果恋": Product(2, 5, 1, "主角+5生命，-8工资", only_hero="妮可"),
    "灰燃料": Product(2, 5, 2, "全队+30攻击范围，主角+1弹道，-75攻击速度", only_hero="妮可"),
    "橙怨": Product(2, 5, 2, "主角-10%体型，+3幸运", only_hero="妮可"),
    "温咖啡": Product(2, 5, 2, "主角+12攻击速度，-3碰撞伤害", only_hero="妮可"),
    "柠檬精": Product(2, 5, 2, "+2%怪物数量，全队-1远程伤害", only_hero="妮可"),
    "电音葡萄": Product(2, 5, 2, "主角-3护甲，+5工资，+3寻宝", only_hero="妮可"),
    "正午12点": Product(2, 5, 2, "主角-5速度，+1心心恢复生命", only_hero="妮可"),
    "纯净水": Product(2, 5, 2, "主角-3碰撞伤害，购买饮料时+1生命", only_hero="妮可"),
    "涓流维C": Product(2, 5, 2, "全队+20速度，+2近程伤害，主角-10生命", only_hero="妮可"),
    "别睡！": Product(3, 5, 3, "主角+10碰撞伤害，+30%击飞距离，-5护甲", only_hero="妮可"),
    "荆棘之河": Product(3, 5, 3, "主角+15生命，-5生命恢复", only_hero="妮可"),
    "输途": Product(3, 5, 3, "全队+20%暴击率，-20%伤害，-10%子弹飞行距离", only_hero="妮可"),
    "冷酷颜料": Product(3, 5, 3, "全队-1速度，+3近程伤害，-3远程伤害", only_hero="妮可"),
    "海苔蜂蜜": Product(3, 1, 3, "怪物+25速度，主角+15寻宝，+5生命恢复", only_hero="妮可"),
    "安宁水": Product(4, 5, 4, "全队+20%伤害，-20%暴击率，+20攻击范围，主角-6护甲", only_hero="妮可"),
    "莽撞": Product(None, 5, 3, "每个「四叶草」「头套」「水果」羁绊立刻使主角+1护甲、-2生命", altar=(None, 1), only_hero="妮可"),
    "沽名钓誉": Product(None, 5, 3, "「帝国」「骑士」旅伴+10碰撞伤害、-100速度", altar=(None, 1), only_hero="妮可"),
    "放任": Product(None, 5, 3, "「神秘符咒」「宝箱」「鞋」旅伴+100%击退", altar=(None, 1), only_hero="妮可"),
    "羞怯": Product(None, 5, 3, "每个「瓜纹球」「炽红拳套」「跳跳兔耳」羁绊立刻使主角+1生命、-1工资", altar=(None, 1), only_hero="妮可"),
    "苛刻": Product(None, 5, 3, "「齿轮」「原始皮裙」旅伴击杀怪物时10%概率获得1金币", altar=(None, 1), only_hero="妮可"),
    "吝啬": Product(None, 5, 3, "「诡面具」「胡萝卜」旅伴每30秒产生1个心心", altar=(None, 1), only_hero="妮可"),
    "勉强": Product(None, 5, 3, "「弓箭」「晨星」旅伴+50%伤害、-50攻击速度", altar=(None, 1), only_hero="妮可"),
    "胆怯（妮可版）": Product(None, 5, 3, "战斗中每持有1个蛋，全队+2%伤害", altar=(None, 1), only_hero="妮可"),
    "沮丧": Product(None, 5, 3, "主角-20速度，站立不动时+5生命恢复，+10碰撞伤害", altar=(None, 1), only_hero="妮可"),
    "怠惰": Product(None, 5, 3, "战斗开始时，全队+2近程伤害，-2远程伤害，-2碰撞伤害，+5%伤害", altar=(None, 1), only_hero="妮可"),
    "颤栗": Product(16, 5, 3, "拾取金币时，对随机怪物造成30%工资的伤害", only_hero="妮可"),
    "恼火": Product(None, 5, 3, "开启宝箱时恢复10生命，无法通过生命恢复属性和心心来恢复生命", altar=(None, 1), only_hero="妮可"),
    "哀愁": Product(None, 5, 3, "主角-50%吸取范围，战斗中每3秒对所有怪物造成20%主角生命的伤害", altar=(None, 2.7), only_hero="妮可"),
    "谣言": Product(4, 5, 4, "全队+100%伤害，主角受到伤害时全队-20%伤害", only_hero="妮可"),
    "散落的希望": Product(4, 1, 4, "+20%分数倍率，主角生命上限无法高于1", only_hero="妮可"),
    "失控的噩梦": Product(4, 1, 4, "+20%分数倍率，+300%怪物数量，+1000%怪物生命", only_hero="妮可"),
    "橡胶手套": Product(2, 5, 1, "主角-5生命恢复。拾取金币时，10%恢复1生命", only_hero="妮可"),
    "金鱼纽扣": Product(2, 5, 1, "主角+100%击退，-10攻击速度", only_hero="妮可"),
    "破烂磁带": Product(2, 5, 1, "全队-3攻击速度，+10%下场战斗怪物数量", only_hero="妮可"),
    "掉毛羽毛笔": Product(2, 10, 2, "-1~+1刷新价格", only_hero="妮可"),
    "黄铜戒指": Product(2, 5, 2, "全队+2远程伤害，下场战斗主角+30寻宝但无法击飞", only_hero="妮可"),
    "胀胀帽": Product(2, 5, 2, "主角-3生命，受伤时5%吸收所有掉落物", only_hero="妮可"),
    "偷瞄": Product(2, 5, 2, "主角+4生命恢复，下场战斗-100护甲", only_hero="妮可"),
    "费电吹风机": Product(2, 5, 2, "全队+12%伤害，-30%击退", only_hero="妮可"),
    "无用钥匙": Product(2, 5, 2, "全队-10%伤害，主角+5寻宝。开宝箱时，+3幸运", only_hero="妮可"),
    "透光眼罩": Product(2, 5, 2, "主角-5寻宝，-5幸运，开宝箱时对所有怪物造成20%寻宝的伤害", only_hero="妮可"),
    "腐烂便当盒": Product(2, 2, 2, "主角-60%吸取范围，-25工资，战斗开始时获得10%当前金币的金币", only_hero="妮可"),
    "旧靶子": Product(2, 5, 2, "全队+1子弹穿透，+15%暴击率，-6近程伤害", only_hero="妮可"),
    "褪色台球": Product(2, 5, 2, "主角+10幸运，全队-18%伤害，子弹+25%反弹", only_hero="妮可"),
    "赠品马克杯": Product(2, 5, 2, "主角+3护甲，-15幸运，受伤时30%向前发射8颗子弹", only_hero="妮可"),
    "暗黑光碟": Product(2, 5, 2, "全队-50攻击范围。主角攻击时，对随机怪物造成200%远程伤害的伤害", only_hero="妮可"),
    "手机碎片": Product(2, 5, 2, "主角-10工资，+2子弹分裂", only_hero="妮可"),
    "晚睡早起": Product(2, 5, 2, "全队+20%伤害，-20速度，怪物+20速度", only_hero="妮可"),
    "诡道饮料": Product(2, 5, 2, "-15%出现饮料概率，购买饮料时全队+3攻击速度", only_hero="妮可"),
    "袋装鱼油": Product(3, 5, 3, "主角-4生命，本回合-15%商品价格，向商店随机大量洗入一种饮料", only_hero="妮可"),
    "发霉面饼": Product(3, 5, 3, "全队-30%暴击率，主角每2近程伤害会+1碰撞伤害", only_hero="妮可"),
    "枯萎睡莲": Product(3, 5, 3, "全队+60%暴击率，主角受到伤害时重置", only_hero="妮可"),
    "空白日历": Product(3, 5, 3, "主角-25~+75工资，全队-5%伤害", only_hero="妮可"),
    "苦涩青桔": Product(3, 5, 3, "下场战斗旅伴不攻击，主角+20攻击速度，主角每杀死20个怪物会+1生命", only_hero="妮可"),
    "廉价饭团": Product(3, 5, 3, "立刻获得3个蛋，战斗开始时主角-5护甲", only_hero="妮可"),
    "迷你护颈环": Product(3, 5, 3, "主角+10碰撞伤害，每2速度+1护甲，全队-30速度", only_hero="妮可"),
    "劣质冰箱贴": Product(3, 5, 3, "全队+2远程伤害，主角+30%吸取范围，旅伴更远离主角", only_hero="妮可"),
    "故障拨片": Product(3, 2, 3, "主角-10工资，每+1工资使主角+1%伤害", only_hero="妮可"),
    "聒噪的闹钟": Product(3, 5, 3, "战斗开始时获得3个蛋。战斗中，主角每秒受到2点伤害", only_hero="妮可"),
    "漏气瑜伽球": Product(3, 5, 3, "主角不攻击，+6护甲，+10速度，每3护甲使主角-1碰撞伤害", only_hero="妮可"),
    "噪音耳机": Product(3, 5, 3, "主角-5%暴击率，-5%闪避，闪避时恢复1生命", only_hero="妮可"),
    "摆烂": Product(4, 5, 4, "战斗中全队+8近程伤害、-8远程伤害、+8碰撞伤害，主角移动或进入下一波时重置", only_hero="妮可"),
    "伪造工作证": Product(4, 5, 4, "被主角命中的怪物中毒，每秒造成相当于150%工资的伤害", only_hero="妮可"),
    "露馅饺子": Product(4, 5, 4, "全队属性不会低于当前值", only_hero="妮可"),
    "肉干炸鸡": Product(4, 5, 4, "主角-30%闪避，购买食物时+5%体型，+5%生命上限，+1生命恢复", only_hero="妮可"),
    "香水小样": Product(4, 5, 4, "+30%怪物速度，主角-30护甲，主角受到伤害时永久提升1项随机属性", only_hero="妮可"),
    "受潮甜甜圈": Product(4, 5, 4, "主角+300%体型，+2子弹穿透，子弹变得又大又慢、伤害提高，穿透不降低伤害但无法再分裂", only_hero="妮可"),
    "友人的废话": Product(4, 5, 4, "旅伴不再跟随主角，全队+30%暴击率，主角-14护甲", only_hero="妮可"),
    "狂暴团扇": Product(4, 5, 4, "全队-3碰撞伤害，旅伴可阻挡子弹", only_hero="妮可"),
    "易碎头盔": Product(4, 5, 4, "全队-30远程伤害，主角+15碰撞伤害，提升碰撞伤害触发频率", only_hero="妮可"),
    "热寂宇宙": Product(4, 5, 4, "全队-90%伤害，每3秒对所有怪物造成其生命上限10%的伤害", only_hero="妮可"),
    "重口三明治": Product(4, 5, 4, "主角-2护甲，战斗中每3秒随机使生命上限+10或-10", only_hero="妮可"),
    "生锈图钉": Product(4, 5, 4, "旅伴-1000速度，-50攻击范围，+3子弹穿透", only_hero="妮可"),
    "临期水果": Product(4, 5, 4, "主角-40工资，+8幸运。每2幸运会+1生命", only_hero="妮可"),
    "红色图表": Product(4, 5, 4, "-20%商品价格，全队-50%伤害", only_hero="妮可"),
    "沉默蜡烛": Product(4, 5, 4, "随机获得2名旅伴，主角-10生命，-50工资", only_hero="妮可"),
    "月亮折纸徽章": Product(4, 5, 4, "立刻获得50金币，之后生命上限无法再提高", only_hero="妮可"),
}

# The two levels of a companion are listed separately.
MATES = {
    "魅影": Mate(32, 5, "近战", ("跳跳兔耳",), ("铃", "阿工"), "主角-2护甲。拾取心心时，「跳跳兔耳」旅伴+4攻击范围"),
    "眯眼狐": Mate(26, 5, "近战", ("跳跳兔耳", "弓箭"), ("铃", "阿工", "妮可"), "商店刷新时，此旅伴+5%伤害，并获得3金币"),
    "鼓舞兔": Mate(24, 5, "远程", ("跳跳兔耳", "胡萝卜"), ("铃", "阿工"), "攻击附加主角20%速度的伤害。全队+10速度"),
    "猛力士": Mate(35, 5, "近战", ("炽红拳套",), ("阿工", "铃", "凝视汪", "卡牌国王", "妮可"), "此旅伴暴击时50%产生爆炸，对周围怪物造成100%伤害"),
    "摔跤假面": Mate(33, 5, "近战", ("炽红拳套", "鞋"), ("阿工", "铃", "妮可"), "被击飞时，「炽红拳套」旅伴+3攻击速度，战斗结束时清空"),
    "运动员": Mate(24, 5, "近战", ("炽红拳套", "瓜纹球"), ("橙橙", "铃", "阿工", "凝视汪", "妮可", "安比"), "被击飞时，全队+10攻击速度，持续5秒"),
    "学生": Mate(35, 5, "远程", ("瓜纹球",), ("橙橙", "铃", "阿工", "妮可", "安比"), "此旅伴-50%伤害、子弹大小，+3弹道"),
    "少女": Mate(33, 5, "近战", ("四叶草", "晨星"), ("铃", "卡牌国王"), "每5秒生成1个心心"),
    "裁判长": Mate(34, 5, "近战", ("四叶草",), ("铃",), "此旅伴攻击时，附加主角10%工资和10%幸运的伤害"),
    "迷彩菇": Mate(34, 5, "远程", ("四叶草",), ("铃",), "被此旅伴命中的怪物-50速度"),
    "猎魔人": Mate(32, 5, "远程", ("头套", "神秘符咒"), ("铃", "妮可", "安比"), "主角攻击时，此旅伴发射1颗子弹"),
    "灰法师": Mate(32, 5, "远程", ("神秘符咒", "头套"), ("铃", "卡牌国王", "妮可"), "「神秘符咒」旅伴-40攻击速度，+50%子弹大小，+2子弹穿透"),
    "苹果头": Mate(27, 5, "近战", ("水果",), ("铃", "阿工"), "战斗中，「水果」旅伴+15攻击速度"),
    "迷桃": Mate(26, 5, "远程", ("水果",), ("铃", "阿工", "卡牌国王"), "杀死怪物时，30%为主角恢复1生命"),
    "智造体": Mate(25, 5, "近战", ("齿轮",), ("铃", "凝视汪", "妮可", "安比"), "战斗开始时，「齿轮」旅伴+4攻击速度"),
    "电视头": Mate(25, 5, "远程", ("齿轮", "宝箱"), ("铃", "凝视汪", "妮可", "安比"), "此旅伴暴击时25%概率获得1金币。战斗中每持有20金币，此旅伴+1%暴击率"),
    "丛林人": Mate(31, 5, "近战", ("原始皮裙",), ("铃", "凝视汪", "妮可"), "战斗中，每层「原始皮裙」和「跳跳兔耳」羁绊使此旅伴+5攻击范围、+10%伤害、-3攻击速度"),
    "牛角族": Mate(28, 5, "近战", ("原始皮裙",), ("铃", "凝视汪", "妮可"), "战斗开始时，「原始皮裙」旅伴+10速度、+10攻击速度"),
    "酋长": Mate(34, 5, "近战", ("原始皮裙", "炽红拳套"), ("铃", "凝视汪", "妮可", "安比"), "此旅伴+100%伤害，-80攻击速度"),
    "绒绒": Mate(34, 5, "近战", ("原始皮裙", "弓箭"), ("铃", "阿工", "凝视汪", "卡牌国王", "妮可"), "攻击时附加主角10%生命的伤害。主角+5生命、+1护甲"),
    "木乃伊": Mate(34, 5, "近战", ("诡面具",), ("铃", "妮可"), "受此旅伴攻击的怪物若中毒，1秒后受到75点伤害"),
    "蹦蹦僵尸": Mate(32, 5, "近战", ("诡面具", "神秘符咒"), ("铃", "卡牌国王", "妮可"), "主角+4生命。每击杀8个怪物，「诡面具」旅伴+1攻击速度"),
    "外星客": Mate(33, 5, "远程", ("诡面具",), ("铃", "妮可"), "购买饮料时，此旅伴+5%伤害"),
    "赌徒": Mate(33, 5, "远程", ("神秘符咒", "晨星"), ("铃", "妮可", "安比"), "此旅伴被击飞时，生成更多子弹"),
    "尖帽巫": Mate(26, 5, "远程", ("宝箱", "弓箭"), ("铃", "阿工", "凝视汪", "安比"), "开启宝箱时，「弓箭」旅伴+2%伤害"),
    "海盗": Mate(34, 5, "近战", ("宝箱", "鞋"), ("铃", "凝视汪", "卡牌国王", "安比"), "开启宝箱时，「宝箱」旅伴+1攻击速度"),
    "猿王": Mate(34, 5, "近战", ("鞋",), ("铃", "妮可", "安比"), "「鞋」「跳跳兔耳」「瓜纹球」旅伴+25速度、+25攻击速度"),
    "公主": Mate(35, 5, "近战", ("帝国", "晨星"), ("铃", "阿工", "卡牌国王"), "战斗中，每有1名王子，此旅伴+50攻击范围"),
    "王子": Mate(34, 5, "远程", ("帝国", "晨星"), ("铃", "阿工", "卡牌国王"), "战斗中，每有1名公主，此旅伴+1弹道"),
    "小丑": Mate(34, 5, "近战", ("帝国", "诡面具"), ("铃", "阿工", "卡牌国王"), "被击飞时，为主角恢复1生命"),
    "铁剑士": Mate(27, 5, "近战", ("帝国", "胡萝卜"), ("铃", "阿工", "卡牌国王"), "战斗中，每有1名铁剑士，此旅伴+15攻击速度"),
    "小马": Mate(20, 10, "远程", ("骑士",), ("阿工", "橙橙", "铃", "卡牌国王", "妮可"), "持续发射子弹。只能在蚀梦祭坛合成"),
    "魅魔": Mate(16, 10, "碰撞", ("骑士",), ("铃", "卡牌国王", "妮可", "安比"), "吸引怪物，通过碰撞造成伤害。只能在蚀梦祭坛合成"),
    "邪魔": Mate(None, 10, "远程", ("尖角头颅",), ("橙橙", "铃", "卡牌国王", "妮可", "安比"), "不能三合一。战斗开始时，主角-5生命。商店出现更多邪魔"),
    "小白菜": Mate(20, 6, "碰撞", ("翠玉白菜",), ("玉菜", "铃"), "通过碰撞造成伤害。合成时随机获得1个二级旅伴"),
    "电球": Mate(16, 5, "远程", ("诡面具",), ("铃",), "向周围怪物释放电击，暴击时造成2.5倍伤害"),
    "刺球": Mate(None, 6, "碰撞", ("神秘符咒",), ("紫紫",), "通过碰撞造成伤害。主角生命上限变化时，此旅伴+1碰撞伤害"),
    "充气大锤": Mate(21, 1, "近战", ("诡面具",), (), "只会把该处理的东西推来推去，由祭坛合成旅伴「推来推去」贝拉附带加入"),
    "怪物旅伴": Mate(21, 10, "碰撞", ("诡面具",), (), "由祭坛合成旅伴「宠物大师」丽莎附带加入"),
}
UPGRADED = {
    "魅影": Mate(67, 15, "近战", ("跳跳兔耳",), ("卡牌国王", "铃"), "主角-2护甲。拾取心心时，「跳跳兔耳」旅伴+8攻击范围"),
    "眯眼狐": Mate(74, 15, "近战", ("跳跳兔耳", "弓箭"), ("卡牌国王", "铃"), "商店刷新时，此旅伴+15%伤害，并获得5金币"),
    "鼓舞兔": Mate(58, 10, "远程", ("跳跳兔耳", "胡萝卜"), ("卡牌国王", "铃"), "攻击附加主角50%速度的伤害。全队+20速度"),
    "猛力士": Mate(82, 15, "近战", ("炽红拳套",), ("卡牌国王", "铃"), "此旅伴暴击时60%产生爆炸，对周围怪物造成100%伤害"),
    "摔跤假面": Mate(77, 15, "近战", ("炽红拳套", "鞋"), ("卡牌国王", "铃"), "被击飞时，「炽红拳套」旅伴+5攻击速度，战斗结束时清空"),
    "运动员": Mate(65, 15, "近战", ("炽红拳套", "瓜纹球"), ("卡牌国王", "铃"), "被击飞时，全队+25攻击速度，持续5秒"),
    "学生": Mate(93, 10, "远程", ("瓜纹球",), ("卡牌国王", "铃"), "此旅伴+3弹道"),
    "少女": Mate(77, 15, "近战", ("四叶草", "晨星"), ("卡牌国王", "铃"), "每2秒生成1个心心"),
    "裁判长": Mate(86, 15, "近战", ("四叶草",), ("卡牌国王", "铃"), "此旅伴攻击时，附加主角25%工资和25%幸运的伤害"),
    "迷彩菇": Mate(64, 15, "远程", ("四叶草",), ("卡牌国王", "铃"), "被此旅伴命中的怪物-90速度"),
    "猎魔人": Mate(50, 10, "远程", ("头套", "神秘符咒"), ("卡牌国王", "铃"), "主角攻击时，此旅伴发射1颗子弹"),
    "灰法师": Mate(76, 10, "远程", ("神秘符咒", "头套"), ("卡牌国王", "铃"), "「神秘符咒」旅伴-40攻击速度，+100%子弹大小，+100子弹穿透"),
    "苹果头": Mate(62, 15, "近战", ("水果",), ("卡牌国王", "铃"), "战斗中，「水果」旅伴+35攻击速度"),
    "迷桃": Mate(88, 10, "远程", ("水果",), ("卡牌国王", "铃"), "杀死怪物时，30%为主角恢复2生命"),
    "智造体": Mate(64, 15, "近战", ("齿轮",), ("卡牌国王", "铃"), "战斗开始时，「齿轮」旅伴+8攻击速度"),
    "电视头": Mate(84, 10, "远程", ("齿轮", "宝箱"), ("卡牌国王", "铃"), "此旅伴暴击时25%概率获得2金币。战斗中每持有20金币，此旅伴+1%暴击率"),
    "丛林人": Mate(65, 15, "近战", ("原始皮裙",), ("卡牌国王", "铃"), "战斗中，每层「原始皮裙」和「跳跳兔耳」羁绊使此旅伴+20攻击范围、+10%伤害、-3攻击速度"),
    "牛角族": Mate(67, 15, "近战", ("原始皮裙",), ("卡牌国王", "铃"), "战斗开始时，「原始皮裙」旅伴+30速度、+30攻击速度"),
    "酋长": Mate(67, 15, "近战", ("原始皮裙", "炽红拳套"), ("卡牌国王", "铃"), "此旅伴+200%伤害，-90攻击速度"),
    "绒绒": Mate(62, 15, "近战", ("原始皮裙", "弓箭"), ("卡牌国王", "铃"), "攻击时附加主角20%生命的伤害。主角+12生命、+3护甲"),
    "木乃伊": Mate(76, 15, "近战", ("诡面具",), ("卡牌国王", "铃"), "受此旅伴攻击的怪物若中毒，1秒后受到400点伤害"),
    "蹦蹦僵尸": Mate(88, 15, "近战", ("诡面具", "神秘符咒"), ("卡牌国王", "铃"), "主角+10生命。每击杀5个怪物，「诡面具」旅伴+1攻击速度"),
    "外星客": Mate(74, 10, "远程", ("诡面具",), ("卡牌国王", "铃"), "购买饮料时，此旅伴+25%伤害"),
    "赌徒": Mate(64, 10, "远程", ("神秘符咒", "晨星"), ("卡牌国王", "铃"), "此旅伴被击飞时，生成更多子弹"),
    "尖帽巫": Mate(66, 10, "远程", ("宝箱", "弓箭"), ("卡牌国王", "铃"), "开启宝箱时，「弓箭」旅伴+8伤害"),
    "海盗": Mate(76, 15, "近战", ("宝箱", "鞋"), ("卡牌国王", "铃"), "开启宝箱时，「宝箱」旅伴+3攻击速度"),
    "猿王": Mate(67, 15, "近战", ("鞋",), ("卡牌国王", "铃"), "「鞋」「跳跳兔耳」「瓜纹球」旅伴+50速度、+50攻击速度"),
    "公主": Mate(70, 15, "近战", ("帝国", "晨星"), ("卡牌国王", "铃"), "战斗中，每有1名王子，此旅伴+100攻击范围"),
    "王子": Mate(70, 10, "远程", ("帝国", "晨星"), ("卡牌国王", "铃"), "战斗中，每有1名公主，此旅伴+2弹道"),
    "小丑": Mate(74, 15, "近战", ("帝国", "诡面具"), ("卡牌国王", "铃"), "被击飞时，为主角恢复2生命"),
    "铁剑士": Mate(61, 15, "近战", ("帝国", "胡萝卜"), ("卡牌国王", "铃"), "战斗中，每有1名铁剑士，此旅伴+30攻击速度"),
    "大白菜": Mate(None, 6, "碰撞", ("翠玉白菜",), ("铃",), "通过碰撞造成伤害"),
}
ALTAR_MATES = {
    "色彩幻想粉红": Mate(None, 30, "近战", ("决心！",), ("铃",), "幻想成为屠龙勇者的保险公司普通职员"),
    "万事通沃尔特": Mate(None, 30, "远程", ("决心！",), ("铃",), "+1所有羁绊"),
    "志得意满杰克": Mate(None, None, "其他", ("决心！",), ("铃",), "额外附带2名随机祭坛合成旅伴一起加入"),
    "快速产出阿涛": Mate(None, None, "远程", ("决心！",), ("铃",), "主角、旅伴、怪物+40速度，+100%伤害"),
    "命名恶魔言": Mate(None, 30, "近战", ("决心！",), ("铃",), "因命名错误导致武器资源索引报错"),
    "倒霉蛋艾米丽": Mate(None, 30, "近战", ("决心！",), ("铃",), "被击飞时，主角-1生命上限，同时受到1点伤害，获得15金币"),
    "重回巅峰丹尼尔": Mate(None, None, "远程", ("决心！",), ("铃",), "公司前会计，工作前先冥想30秒"),
    "推来推去贝拉": Mate(None, 30, "远程", ("决心！",), ("铃",), "附带5名「充气大锤」旅伴加入"),
    "加班王菲利普": Mate(None, None, "其他", ("决心！",), ("铃",), "+200工资。战斗中每5秒，主角有1%概率受到1000点伤害"),
    "饱受压迫索菲亚": Mate(None, None, "其他", ("决心！",), ("铃",), "被鞭策时没有怨言，还会加倍干活"),
    "爱车如子克里斯": Mate(None, 30, "远程", ("决心！",), ("铃",), "可同时驾驶多辆车，每辆车使克里斯+100%额外伤害、+15碰撞伤害"),
    "一往无前保罗": Mate(None, 30, "近战", ("决心！",), ("铃",), "吸引所有仇恨，对怪物造成100碰撞伤害"),
    "创世神罗杰": Mate(None, 30, "近战", ("决心！",), ("铃",), "立刻获得500金币"),
    "食物艺术罗西": Mate(None, 30, "近战", ("决心！",), ("铃",), "购买食物时全队获得一些属性，但需注意肠胃大爆炸"),
    "悠闲自在玛丽": Mate(None, None, "其他", ("决心！",), ("铃",), "-15刷新价格"),
    "宠物大师丽莎": Mate(None, None, "其他", ("决心！",), ("铃",), "带怪物宠物上班，加入时附带「怪物旅伴」"),
    "GLHF尼雅": Mate(None, None, "其他", ("决心！",), ("铃",), "会随机胡乱更改全队属性"),
    "耐受苦难多萝西": Mate(None, None, "其他", ("决心！",), ("铃",), "祭坛合成旅伴"),
    "排版妖精昆汀": Mate(None, None, "其他", ("决心！",), ("铃",), "缩小场上所有东西"),
    "雏鸡鉴定师黛西": Mate(None, None, "其他", ("决心！",), ("铃",), "祭坛合成旅伴"),
    "怨灵": Mate(None, 50, "近战", ("决心！",), ("铃",), "高攻近战特殊祭坛合成旅伴"),
    "泣宝": Mate(None, 50, "远程", ("决心！",), ("铃",), "高攻远程特殊祭坛合成旅伴"),
    "驯兽师○○": Mate(None, 30, "其他", ("决心！",), (), "继承原Lv.2旅伴效果，并附加吸引怪物与碰撞伤害提升效果"),
    "骑兵○○": Mate(None, 30, "其他", ("决心！",), (), "继承原Lv.2旅伴效果，并附加额外发射子弹效果"),
    "恶魔○○": Mate(None, 30, "其他", ("决心！",), (), "继承原Lv.2旅伴效果，并附加攻击速度大幅提升效果"),
}

# Other translations of the same item in different sources. Some people call the witch hunter 「灰法师」,
# which is also the name of another companion in the catalog, so the description must tell them
# apart.
SPELLINGS = {
    "砖头": ("碎裂手机",), "迷彩菇": ("伪装菇",), "好友的信件": ("友人的信息", "朋友的信"), "炸鸡": ("多汁炸鸡", "鲜嫩炸鸡"), "土豆": ("马铃薯",),
    "偷瞄": ("偷看",), "热寂宇宙": ("寂热宇宙",), "涓流维C": ("微弱维C",), "颤栗": ("战栗",), "月亮折纸徽章": ("折纸月徽章",),
    "故障拨片": ("故障播片",), "露馅饺子": ("漏馅饺子",), "劣质冰箱贴": ("粗糙贴纸",), "谎言": ("虚言",),
    "外星客": ("外星人",), "蹦蹦僵尸": ("僵尸",), "灰法师": ("小女巫",), "赌徒": ("火柴头", "火柴人"), "猎魔人": ("灰法师",), "裁判长": ("裁决官",),
    "加班王菲利普": ("残业王菲利普",), "悠闲自在玛丽": ("闲庭信步索玛丽",),
}

# Companions in 斗笠客's shop have their own base prices, taken from the tags of 25 shops in 5 real
# runs divided by that wave's price level; repeated sightings always agree. Those never seen use the
# catalog
ABSORBED = {
    "迷桃": 35, "鼓舞兔": 14, "绒绒": 28, "电视头": 40, "酋长": 14, "外星客": 18, "眯眼狐": 26, "学生": 24, "蹦蹦僵尸": 17,
    "迷彩菇": 10, "木乃伊": 14, "少女": 10, "猛力士": 16,
}

# Which companions each character was offered in real normal shops and how often, only for
# characters with more than 25 sightings. The odds differ widely and cannot be assumed equal for
# everyone
SEEN = {
    "妮可": {"运动员": 30, "电视头": 29, "酋长": 24, "智造体": 24, "尖帽巫": 9, "海盗": 8, "猛力士": 8, "摔跤假面": 5, "魅魔": 5, "学生": 4, "猿王": 4, "灰法师": 3, "小马": 2, "眯眼狐": 2, "鼓舞兔": 1, "魅影": 1, "猎魔人": 1, "牛角族": 1},
    "玉菜": {"小白菜": 67, "迷桃": 13, "苹果头": 8, "铁剑士": 5, "公主": 1, "迷彩菇": 1, "王子": 1},
    "凝视汪": {"电视头": 8, "运动员": 8, "酋长": 7, "丛林人": 6, "尖帽巫": 4, "牛角族": 3, "摔跤假面": 2, "海盗": 2, "绒绒": 1},
    "橙橙": {"运动员": 9, "智造体": 8, "电视头": 6, "酋长": 3, "尖帽巫": 3, "学生": 2, "小马": 2, "迷彩菇": 1, "牛角族": 1, "猛力士": 1, "魅魔": 1, "邪魔": 1},
    "斗笠客": {"鼓舞兔": 14, "迷桃": 12, "绒绒": 11, "电视头": 11, "酋长": 11, "外星客": 6, "眯眼狐": 6, "学生": 3, "蹦蹦僵尸": 3, "迷彩菇": 2, "木乃伊": 2, "裁判长": 2, "少女": 1, "猛力士": 1},
    "猫骑士": {"尖帽巫": 16, "鼓舞兔": 15, "眯眼狐": 9, "绒绒": 8, "铁剑士": 7, "小马": 4, "灰法师": 2, "少女": 2, "迷彩菇": 2, "裁判长": 2, "牛角族": 1, "魅影": 1, "魅魔": 1},
    "绽壳": {"苹果头": 5, "眯眼狐": 4, "铁剑士": 3, "鼓舞兔": 3, "绒绒": 3, "少女": 3, "赌徒": 2, "丛林人": 2, "摔跤假面": 2, "迷桃": 2, "尖帽巫": 2, "酋长": 2, "木乃伊": 2, "电视头": 2, "牛角族": 1, "小丑": 1, "王子": 1, "运动员": 1, "魅影": 1, "魅魔": 1},
    "阿工": {"运动员": 6, "眯眼狐": 4, "苹果头": 4, "迷桃": 4, "铁剑士": 4, "鼓舞兔": 4, "魅影": 2, "小马": 1, "公主": 1},
}

# Three level 1 companions of the same name in the shop merge into one of level 2; only 小白菜 gives a
# random result.
MERGES = {name: name for name in UPGRADED if name in MATES} | {"小白菜": "大白菜"}

# Bond: (levels needed, stats the character gains when complete)
BONDS = {
    "决心！": (2, {}), "尖角头颅": (3, {}), "骑士": (2, {"碰撞伤害": 15}), "帝国": (4, {"额外伤害": 30, "速度": -10}),
    "翠玉白菜": (5, {}), "鞋": (3, {"速度": 20}), "宝箱": (3, {"寻宝": 10}), "神秘符咒": (3, {}),
    "胡萝卜": (2, {"生命": 5, "速度": 5}), "诡面具": (4, {}), "原始皮裙": (4, {"护甲": 4, "近程伤害": 4}),
    "齿轮": (4, {"工资": 20}), "水果": (4, {"生命恢复": 3}), "头套": (2, {"闪避": 8, "暴击率": 8}),
    "四叶草": (3, {"幸运": 20, "额外伤害": -5}), "晨星": (3, {"额外伤害": 30}), "弓箭": (3, {"攻击范围": 15}),
    "瓜纹球": (5, {"碰撞伤害": 2}), "炽红拳套": (3, {"攻击速度": 10, "暴击率": 25}), "跳跳兔耳": (2, {"闪避": 15, "护甲": -4}),
}


def _trios(result: str, bond: str) -> tuple[Fusion, ...]:
    """Any three different companions of the same bond will do."""
    return tuple(Fusion(result, parts) for parts in combinations([name for name, mate in MATES.items() if bond in mate.bonds], 3))


# Companions an altar fusion needs, which are consumed when buying it. "Any three different ones"
# comes from guides; on a real machine 运动员, 酋长 and 猛力士 produced 沃尔特. The others list known
# combinations only.
FUSIONS = (
    *_trios("色彩幻想粉红", "跳跳兔耳"), *_trios("万事通沃尔特", "炽红拳套"), *_trios("志得意满杰克", "炽红拳套"),
    *_trios("倒霉蛋艾米丽", "原始皮裙"), *_trios("爱车如子克里斯", "帝国"), *_trios("创世神罗杰", "帝国"), *_trios("食物艺术罗西", "帝国"),
    *_trios("一往无前保罗", "诡面具"),
    Fusion("快速产出阿涛", ("运动员", "学生", "学生")),
    Fusion("快速产出阿涛", ("运动员", "运动员", "学生")),
    Fusion("命名恶魔言", ("迷桃", "迷桃", "苹果头")),
    Fusion("重回巅峰丹尼尔", ("智造体", "电视头", "电视头")),
    Fusion("推来推去贝拉", ("鼓舞兔", "铁剑士", "铁剑士")),
    Fusion("加班王菲利普", ("尖帽巫", "海盗", "电视头")),
    Fusion("饱受压迫索菲亚", ("猿王", "海盗", "摔跤假面")),
    Fusion("悠闲自在玛丽", ("迷桃", "苹果头", "苹果头")),
    Fusion("宠物大师丽莎", ("少女", "裁判长", "迷彩菇")),
    Fusion("GLHF尼雅", ("尖帽巫", "眯眼狐", "绒绒")),
    Fusion("耐受苦难多萝西", ("猎魔人", "猎魔人", "灰法师")),
    Fusion("排版妖精昆汀", ("丛林人", "牛角族", "绒绒")),
    Fusion("雏鸡鉴定师黛西", ("蹦蹦僵尸", "小丑", "外星客")),
    Fusion("怨灵", ("铁剑士二级", "王子")),
    Fusion("泣宝", ("公主二级", "王子二级")),
    Fusion("驯兽师○○", ("二级旅伴", "魅魔")),
    Fusion("驯兽师○○", ("刺球", "魅魔")),
    Fusion("骑兵○○", ("二级旅伴", "小马")),
    Fusion("骑兵○○", ("刺球", "小马")),
    Fusion("恶魔○○", ("二级旅伴", "邪魔")),
)

BUILDS = {
    "阿工": Build(
        "远程伤害和攻速养主角弹幕", ("苹果头",), {"生命": 3, "幸运": 3},
        avoid=("甜甜圈",),
    ),
    "凝视汪": Build(
        "移速转满闪避暴击，弹幕吃满暴击", ("智造体",), {"生命": 5, "幸运": 3},
        {"降噪耳机": (3, 8)}, avoid=("甜甜圈", "炸鸡"),
        links={"速度": (("闪避", 1), ("暴击率", 1))},
    ),
    "玉菜": Build(
        "小白菜叠弹道打折，主角弹幕清屏", ("小白菜",), {"生命": 3, "幸运": 1},
        avoid=("甜甜圈",),
    ),
    "大壶": Build(
        "受击回血反击，开箱清场", ("公主",), {"碰撞伤害": 2, "幸运": 2},
        {"寂静闹钟": (1, 60), "纪念马克杯": (4, 15)},
        innate={"怪物速度": 15}, ranks={"晨星": ("护甲", 1)},
        arms=(0.7, 0.5, 0.47, 0.0),
    ),
    "瓷偶": Build(
        "原始皮裙旅伴横扫，回血不死", ("丛林人",), {"生命": 2, "幸运": 4},
        {"凝视": (4, 0), "维C浪潮": (4, 0)},
        arms=(1.0, 0.84, 0.47, 0.0), gain={"生命恢复": 2.5, "护甲": 0.5}, ranks={"原始皮裙": ("生命恢复", 1)},
    ),
    "滑滑": Build(
        "寻宝开箱清场，拿到鼓舞兔绕着跑", ("智造体",), {"生命": 3, "幸运": 4},
        team={"额外伤害": -80, "碰撞伤害": -100}, accrues={"齿轮": ("工资", 5)},
        # Surviving until time runs out is enough, without killing: the earlier the 眼罩 the better,
        # three 鼓舞兔 merge into level 2 for speed, then stack treasure hunting, dodge, armor and
        # health. Make up for the damage penalty once the early waves are safe
        menu={
            "安眠眼罩": (5, 7, 1), "鼓舞兔": (3, 7, 1), "电视头": (1, 5, 1), "少女": (1, 4, 2), "怪草园": (5, 6, 1), "万能钥匙": (5, 6, 1), "愤怒": (1, 6, 1), "悲伤": (5, 6, 1),
            "摇滚桑葚": (3, 5.5, 1), "悠悠时光": (5, 5, 1), "果恋": (5, 5, 1), "遮阳帽": (5, 5, 1), "尖刺瑜伽球": (2, 4.5, 1), "恐惧": (3, 4.5, 2), "厨师帽": (2, 4.5, 1),
            "玫瑰矿泉水": (3, 4, 1), "降噪耳机": (3, 4, 1), "毛线手套": (3, 4, 1), "维C浪潮": (3, 4, 1), "昂贵水果": (3, 4, 3), "橙悦": (2, 4, 1),
            "狂热颜料": (2, 3.5, 1), "镀金戒指": (5, 3.5, 1), "抹茶蜂蜜": (1, 3.5, 1), "廉价吹风机": (3, 4, 4),
        },
    ),
    "卡牌国王": Build(
        "主角属性共享给二级旅伴", ("铁剑士二级",), {"生命": 3, "幸运": 3},
        arms=(0.0, 0.7, 0.54, 0.2),
        # Companions also get the 5% critical chance the character starts with
        team={"暴击率": 5}, lends=("额外伤害", "攻击速度", "碰撞伤害", "暴击率", "弹道"),
        fires=False, horde=1.3,
        # After wave 1 buy only a little health and save, or the next shop's level 2 companions are
        # out of reach. In one real run the first two shops cost fifty coins each, and there was
        # still no companion after wave 4. Companions also get attack speed and critical chance
        # given only to the character, which is cheaper than giving it to the team
        recruits=("果恋",),
        menu={
            "猛力士": (3, 7, 2), "灰法师": (2, 5, 2), "小马": (3, 6, 2), "魅魔": (2, 5, 2), "少女": (1, 5, 2), "绒绒": (2, 5, 2), "迷桃": (1, 5, 2),
            "果恋": (5, 5, 1), "贪婪": (5, 7, 1), "胆怯": (1, 5, 1), "冰凉团扇": (1, 5, 2), "毛线手套": (4, 5, 2), "遮阳帽": (5, 5, 2), "玫瑰矿泉水": (3, 5, 2), "怪草园": (5, 5, 2),
            "降噪耳机": (3, 4.5, 2), "尖刺瑜伽球": (3, 4.5, 2), "平和水": (3, 5, 2), "热咖啡": (4, 4, 2), "鲨鱼纽扣": (4, 4, 2), "好友的信件": (1, 3, 5), "香水": (1, 3.5, 5),
        },
    ),
    "老顽童": Build(
        # Each heart collected permanently adds 2 luck. In three waves of a real run it grew by 8, 4
        # and 7 beyond what was bought
        "受伤爆炸，幸运增伤", ("少女",), {"生命": 4, "幸运": 6},
        {"寂静闹钟": (1, 0), "尖刺瑜伽球": (5, 0)},
        arms=(0.0, 0.49, 0.47, 0.3), blow={"幸运": 0.5},
        fires=False,
    ),
    "袋袋": Build(
        "站桩叠甲，回血磨怪", ("学生", "猎魔人"), {"生命": 7, "幸运": 3},
        {"篝火": (3, 45), "护颈环": (2, 25), "早点睡": (3, 10), "绝望": (2, 25), "干劲": (1, 40)},
        arms=(1.0, 0.98, 0.67, 0.3), gain={"寻宝": 0, "闪避": 0},
    ),
    "猫骑士": Build(
        # Treasure hunting grows by 3, plus a permanent 2 per dodge: over 24 waves of 7 real runs,
        # an average of 1.6 dodges per wave after subtracting items
        "闪避叠寻宝，开箱清场", ("灰法师",), {"寻宝": 6, "幸运": 10}, avoid=("炸鸡",),
        gain={"生命": 0.5}, caps={"闪避": 90}, banner={"骑士": {"额外伤害": 100, "碰撞伤害": 10}},
    ),
    "赤鳞": Build(
        "喝饮料涨血，闪避速射", ("少女",), {"生命": 5, "幸运": 2},
        {"怪味饮料": (4, 10), "清泉水": (3, 10), "盒装鱼油": (3, 20)}, avoid=("炸鸡",),
    ),
    "咬咬": Build(
        "单人弹幕，杀怪吸血", ("蹦蹦僵尸",), {"额外伤害": 10, "幸运": 3}, gain={"生命恢复": 0}, horde=1.2,
        # Constantly loses health and heals only when it or its starting companion kills, so buy no
        # other companions. The 毛线手套 is the core: two are needed before wave 3 or the run is
        # restarted, so look for nothing else after wave 1.
        # Maximum health is the time left to live. Losing health counts as being hurt, so the 马克杯
        # keeps shooting and the 香水 keeps raising stats. Low health regeneration and luck do not
        # matter
        staple=("毛线手套", 2),
        menu={
            "毛线手套": (5, 8, 1), "香水": (1, 8, 1), "厨师帽": (3, 7, 1), "愤怒": (1, 7, 1), "玫瑰矿泉水": (5, 6, 2), "果恋": (5, 6, 2), "纪念马克杯": (5, 6, 2),
            "遮阳帽": (5, 5, 2), "酸味橘子": (3, 5, 2), "热咖啡": (5, 5, 2), "鲨鱼纽扣": (5, 5, 2), "廉价吹风机": (5, 5, 2), "氧泡": (5, 5, 2), "早点睡": (2, 4.5, 2),
            "平和水": (3, 5, 2), "贪婪": (5, 5, 2), "怪草园": (5, 4.5, 2), "清柠山泉": (5, 5, 2), "苏打茶": (5, 5, 2), "砖头": (3, 5, 2), "射击靶": (5, 5, 2),
        },
    ),
    "紫紫": Build(
        "堆血换金币，刺球碰撞", ("迷桃",), {"生命": 6, "幸运": 3},
        {"尖刺瑜伽球": (5, 10), "悲伤": (4, 10), "寂静闹钟": (1, 30)},
        arms=(1.0, 0.49, 0.47, 1.0), team={"额外伤害": -50},
    ),
    "橙橙": Build(
        "堆血堆速度，带旅伴撞怪", ("运动员",), {"速度": 10, "幸运": 4},
        {"冰箱贴纸": (2, 6), "尖刺瑜伽球": (5, 0), "冰凉团扇": (5, 0), "生日蜡烛": (5, 0)}, avoid=("好友的信件",),
        arms=(0.0, 0.35, 0.7, 1.0), gain={"生命": 2}, innate={"吸取范围": -50}, team={"攻击速度": -50},
        fires=False,
    ),
    "阿吞": Build(
        "弹幕挂毒，开箱清场", ("蹦蹦僵尸",), {"生命": 4, "寻宝": 2},
        innate={"怪物速度": 30},
    ),
    "冰宝": Build(
        "跑动速射，旅伴叠伤", ("学生",), {"生命": 4, "幸运": 3},
        avoid=("甜甜圈",), arms=(1.0, 0.14, 0.17, 0.0), innate={"分裂": 3},
        per_mate={"额外伤害": 25, "体型": 5},
    ),
    "斗笠客": Build(
        "吸收旅伴能力，单人弹幕", (), {"生命": 2, "幸运": 6},
        {"酸味橘子": (5, 15)}, avoid=("甜甜圈",), arms=(1.0, 0.0, 0.0, 0.0),
        gain={"额外伤害": 2}, per_mate={},
    ),
    "卡牌皇后": Build(
        "怪草园和兔耳羁绊叠闪避，鼓舞兔提速，王子补弹道", ("海盗",), {"幸运": 5},
        # Every hit permanently costs a little health. While luck is still low, buy the level 1 怪草园;
        # 眯眼狐 and 鼓舞兔 also complete two levels of 跳跳兔耳.
        {"冰凉团扇": (1, 8), "怪草园": (5, 90), "眯眼狐": (1, 30), "鼓舞兔": (2, 30), "橙悦": (5, 12), "王子": (1, 15)},
        arms=(0.8, 0.56, 0.67, 0.0), banner={"帝国": {"弹道": 1, "攻击范围": 10}},
    ),
    "铠壳": Build(
        "捡钱捡心打碰撞伤害", ("猛力士",), {"生命": 4, "幸运": 4},
        {"硬面饼": (2, 10), "必醒": (3, 0)}, arms=(1.0, 0.49, 0.4, 1.0),
        ranks={"炽红拳套": ("碰撞伤害", 3)},
    ),
    "盒壳": Build(
        "电视头加运动员开路，攒固定远程伤害", ("赌徒",), {"生命": 2, "幸运": 5}, team={"远程伤害": 5, "近程伤害": -10},
        arms=(0.65, 0.5, 0.47, 0.0), bumps=True,
        # After 25 s of battle ranged damage turns into melee damage, and the second half relies on
        # the area damage of 悲伤. Buy income early, but each companion costs 5 wages, so do not rush
        # them:
        # the real run that had three 电视头 by the 3rd shop had wages of -25 and only 24 health in
        # wave 7. Very fragile, so buy dodge and health from the 1st shop on
        menu={
            "电视头": (3, 5.5, 1), "运动员": (2, 5, 1), "悲伤": (4, 6.5, 1), "胆怯": (1, 5, 1), "砖头": (3, 6, 1), "摇滚桑葚": (2, 5, 1),
            "射击靶": (5, 5.5, 1), "苏打茶": (5, 5, 1), "清柠山泉": (5, 5, 1), "冰箱贴纸": (5, 4.5, 1), "镀金戒指": (5, 3, 3), "降噪耳机": (3, 5, 1), "热咖啡": (4, 4.5, 2),
            "怪草园": (5, 5, 1), "遮阳帽": (5, 5, 1), "玫瑰矿泉水": (5, 5, 1), "果恋": (5, 4.5, 1), "毛线手套": (3, 4.5, 1), "纪念马克杯": (5, 3.5, 1),
            "赌徒": (2, 2.5, 5), "尖帽巫": (2, 2, 5), "灰法师": (1, 2, 5), "猎魔人": (1, 2, 5), "小马": (1, 2, 5),
        },
    ),
    "绽壳": Build(
        "便宜旅伴堆数量，负工资增伤", ("猎魔人",), {"生命": 5, "幸运": 15},
        {"幻灯片": (2, 10)}, arms=(0.6, 0.28, 0.34, 0.0), team={"碰撞伤害": -10},
    ),
    "铃": Build(
        "小白菜打折，低价刷二级旅伴", ("万事通沃尔特",), {"生命": 3, "幸运": 3},
        {"小白菜": (5, 10), "冰凉团扇": (1, 20)}, avoid=("加班王菲利普", "厨师帽"), arms=(1.0, 0.63, 0.54, 0.0),
        tough=1.6, horde=1.3, surge=(0.1, 0.05),
        # Even the last coin in a shop returns twice its worth in build value, but wages would count
        # only once, making them negative for the whole run. 4 was chosen among 2, 4 and 7 in
        # simulations; there is no data from real runs
        thrift=4,
    ),
    "哲": Build(
        "吸收探梦者，弹幕配开箱", ("小马",), {"生命": 3, "幸运": 3},
        {"阿吞": (1, 90), "玉菜": (1, 60), "冰宝": (1, 80), "凝视汪": (1, 80), "斗笠客": (1, 80), "猫骑士": (1, 60), "阿工": (1, 40),
         "盒壳": (1, 40), "饺子": (1, 20)},
        gain=dict.fromkeys(("生命", "生命恢复", "护甲", "闪避", "速度", "攻击速度", "额外伤害", "近程伤害", "远程伤害", "暴击率", "幸运", "寻宝",
                            "工资", "弹道", "碰撞伤害"), 1.5),
    ),
    "妮可": Build(
        # Luck and wages grow by 3 and 8 on their own; the rest comes from refreshing in each shop
        "刷新涨工资，工资转伤害", ("魅魔",), {"生命": 3, "幸运": 23, "工资": 28},
        {"露馅饺子": (1, 25)},
        ("受潮甜甜圈", "灰燃料", "偷瞄", "热寂宇宙", "红色图表", "友人的废话"),
    ),
    "安比": Build(
        "闪避击飞，高甲反击", ("赌徒",), {"闪避": 2, "幸运": 3},
        {"尖刺瑜伽球": (3, 20), "降噪耳机": (3, 15), "怪草园": (5, 8), "纪念马克杯": (4, 12)}, ("炸鸡", "黄燃料"),
        arms=(1.05, 0.49, 0.47, 0.3), blow={"近程伤害": 2},
        # It hits only enemies that get close, and takes more hits for it. In 17 waves of 6 real
        # runs on difficulty 5, the normal estimate expects 1.6 deaths but all 6 died, which fits a
        # factor of 2 or more; other characters are all around 1
        fires=False, bruised=1.8, hoards=True,
    ),
    "比利": Build(
        "高速穿透，闪避保弹道", ("公主",), {"攻击速度": 3, "暴击率": 3},
        {"降噪耳机": (3, 8), "怪草园": (5, 6), "冰凉团扇": (1, 25)}, avoid=("炸鸡",),
        arms=(0.65, 0.98, 0.47, 0.0), gain={"暴击率": 1.25, "分裂": 0},
    ),
    "猫又": Build(
        "跑动产金，少旅伴速射", ("鼓舞兔",), {"额外伤害": 14, "幸运": 7},
        {"维C浪潮": (4, 5)}, per_mate={"工资": -20},
    ),
    "邦堡堡": Build(
        "分裂鞭炮，开箱清场", (), {"寻宝": 3, "幸运": 3},
        # Health does not grow on its own. A real run died in wave 5 with 20 health, so buy it in
        # the first few shops
        {"冰箱贴纸": (3, 10), "果恋": (5, 8), "遮阳帽": (5, 15), "玫瑰矿泉水": (3, 30)}, avoid=("甜甜圈",),
        # The trait says monster speed +75%, but small enemies tracked in waves 2 to 5 of real runs
        # were 2.3 times as fast as others'
        arms=(0.7, 0.49, 0.47, 0.0), gain={"速度": 2, "穿透": 0}, innate={"怪物速度": 128, "吸取范围": -50}, caps={"弹道": 2, "速度": 250},
    ),
}

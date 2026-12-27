from __future__ import annotations

from collections import Counter
from dataclasses import replace
import unittest
from math import exp, isfinite, log, prod
from unittest.mock import Mock, patch

import numpy as np

from zzz_arcade.core.runtime import Stop
from zzz_arcade.games.brigade import runner, strategy
from zzz_arcade.games.brigade.builds import ALTAR_MATES, BONDS, BUILDS, ITEMS, MATES, UPGRADED
from zzz_arcade.games.brigade.card import Card
from zzz_arcade.games.brigade.goals import GIANT, HEROES, ONE_LIFE, PARTY, SCORE, WAVE_12, Plan
from zzz_arcade.games.brigade.shop import PANEL_FIRST, PANEL_LAST, Price
from zzz_arcade.games.brigade.strategy import Effect, Offer, effects, identity, look_ahead, pick, shop_around, strength, value

FREE = {"金币": 0.0, "蛋": 0.0, "生命": 0.0}
PANEL = dict.fromkeys(PANEL_FIRST | PANEL_LAST, 0) | {"弹道数量": 1, "分数倍率": 100}


def Purse(plan: Plan, *, stats=None, **kwargs) -> strategy.Purse:
    """Give only the stats each test cares about; the rest start from a full panel without bonuses."""
    return strategy.Purse(plan, stats=PANEL | (stats or {}), **kwargs)


def item(name: str, text: str | None = None) -> Card:
    return Card(name, False, None, (text or ITEMS[name].effect,))


def mate(name: str, senior: bool = False) -> Card:
    info = (UPGRADED if senior else MATES)[name]
    return Card(name, True, info.attack, (info.effect,))


def coins(amount: int) -> Price:
    return Price("金币", amount, True)


class Stall:
    """A shop with the given batches of items that charges like the real one: after selling out the
    next refresh is free, but the price still rises afterwards.
    """

    def __init__(self, purse: strategy.Purse, batches: list[list[tuple[Card, Price] | None]], *, fee: int = 0, kind: str = "商店"):
        self.kind, self.fee, self.batches = kind, fee, batches
        # A real build from the game, where purchases take effect at once
        self.owner = purse.copy()
        self.bought, self.paid, self.refreshes = [], [], 0

    wallet = property(lambda self: {"金币": self.owner.gold, "蛋": self.owner.eggs, "生命": self.owner.life})
    gold = property(lambda self: lambda: self.owner.gold)
    eggs = property(lambda self: lambda: self.owner.eggs)
    life = property(lambda self: lambda: self.owner.life)

    def prices(self):
        return [good and Price(good[1].currency, good[1].amount, good[1].amount <= self.wallet[good[1].currency]) for good in self.batches[0]]

    def inspect(self, stand):
        return self.batches[0][stand][0]

    def buy(self, stand, _body):
        card, price = self.batches[0][stand]
        self.owner.take(card, price)
        self.batches[0][stand] = None
        self.bought.append(card.name)

    def refresh_cost(self):
        return self.fee if any(self.batches[0]) else 0

    def refresh(self):
        self.paid.append(self.refresh_cost())
        self.owner.gold -= self.refresh_cost()
        self.fee += 5 if self.kind == "祭坛" else 1
        self.refreshes += 1
        self.batches = self.batches[1:] or [[None, None, None]]


class EffectTest(unittest.TestCase):
    def test_condition_covers_the_rest_of_the_sentence_only(self):
        self.assertEqual(effects("被击飞时，全队+10攻击速度，持续5秒。"), (Effect("攻击速度", 10, False, "全队", "偶发"),))
        self.assertEqual(effects("主角-2生命恢复。拾取金币时，10%恢复1生命。"), (Effect("生命恢复", -2, False, "主角", "常驻"),))

    def test_counting_clause_does_not_swallow_the_penalty_after_it(self):
        self.assertEqual(
            [effect[:4] for effect in effects("主角+10碰撞伤害，每-2速度会+1护甲，全队-20速度")],
            [("碰撞伤害", 10, False, "主角"), ("速度", -20, False, "全队")],
        )

    def test_only_shared_bonuses_help_companions(self):
        purse = Purse(Plan("阿工", 3), life=20)
        purse.take(item("鲨鱼纽扣"), coins(0))
        self.assertEqual((purse.current("攻击速度"), purse.shared["攻击速度"]), (15, 0))
        purse.take(item("走音磁带"), coins(0))
        self.assertEqual((purse.current("攻击速度"), purse.shared["攻击速度"]), (22, 7))

    def test_next_wave_bonus_is_gone_afterwards(self):
        purse = Purse(Plan("阿工", 3), wave=4, life=20)
        purse.owned["安眠眼罩"] = 5
        plain = purse.copy()
        plain.shared["远程伤害"] += 2
        plain.stats["远程伤害"] = 2
        purse.take(item("镀金戒指"), coins(0))
        self.assertGreater(strength(purse, 5).damage, strength(plain, 5).damage)
        self.assertEqual(strength(purse, 6).damage, strength(plain, 6).damage)


class IdentityTest(unittest.TestCase):
    def test_every_product_is_recognised_by_its_own_name(self):
        # Level 1 and 2 companions share a name but not a description, so keep them apart
        for catalogue, companion in ((ITEMS, False), (MATES, True), (UPGRADED, True), (ALTAR_MATES, True)):
            for name, info in catalogue.items():
                if name.endswith("○○"):
                    continue
                with self.subTest(name, attack=getattr(info, "attack", None)):
                    card = Card(name.split("（")[0], companion, getattr(info, "attack", None), (info.effect,))
                    self.assertEqual(identity(card), name)
                    if companion and name in MATES and name in UPGRADED:
                        self.assertEqual(strategy._upgraded(card), catalogue is UPGRADED)

    def test_same_name_companions_can_be_identified_by_either_description(self):
        # When the name is not read, the descriptions of both levels must still match the catalog.
        for senior in (False, True):
            fox = mate("眯眼狐", senior)
            card = Card("", True, fox.power, fox.lines)
            self.assertEqual(identity(card), "眯眼狐")
            self.assertEqual(strategy._upgraded(card), senior)

    def test_characters_lost_by_the_reader(self):
        for shown, name in (("维浪潮", "维C浪潮"), ("维C浪潮", "维C浪潮"), ("半夜点", "半夜12点"), ("命名恶魔言", "命名恶魔言")):
            self.assertEqual(identity(Card(shown, name == "命名恶魔言", 30, ("",))), name)

    def test_other_translations_are_the_same_product(self):
        self.assertEqual(identity(item("碎裂手机", "主角+25工资，+2子弹分裂")), "砖头")
        self.assertEqual(identity(Card("伪装菇", True, 5, ("被此旅伴命中的怪物-50速度。",))), "迷彩菇")
        self.assertEqual(identity(item("没见过的译名", "主角+12攻击速度，-3碰撞伤害")), "温咖啡")

    def test_shared_name_is_told_apart_by_its_effect(self):
        self.assertEqual(identity(Card("灰法师", True, 5, ("主角攻击时，此旅伴发射1颗子弹。",))), "猎魔人")
        self.assertEqual(identity(Card("灰法师", True, 5, ("旅伴-40攻击速度，+50%子弹大小，+2子弹穿透。",))), "灰法师")
        self.assertEqual(identity(item("胆怯", "战斗中每持有1个蛋，全队+2%伤害")), "胆怯（妮可版）")

    def test_unknown_product_is_priced_by_its_numbers(self):
        hat = item("新帽子", "主角+40生命")
        self.assertEqual(identity(hat), "新帽子")
        self.assertGreater(value(hat, Purse(Plan("阿工", 3), wave=7, life=30)), 0)

    def test_companion_level_comes_from_the_attack(self):
        purse = Purse(Plan("阿工", 3), life=20)
        purse.take(mate("眯眼狐", senior=True), coins(0))
        self.assertEqual((purse.team["眯眼狐"], purse.senior["眯眼狐"]), (0, 1))
        with self.assertRaises(Stop):
            purse.take(Card("眯眼狐", True, 7, ("",)), coins(0))


class StrengthTest(unittest.TestCase):
    def test_bonuses_multiply(self):
        def damage(**stats):
            return strength(Purse(Plan("比利", 3), wave=7, life=40, stats=stats), 8).damage

        base, fast, wide, both = damage(), damage(攻击速度=40), damage(弹道数量=5), damage(攻击速度=40, 弹道数量=5)
        self.assertAlmostEqual(both / base, (fast / base) * (wide / base), delta=0.01 * both / base)

    def test_more_of_the_same_is_worth_less(self):
        tea = item("清柠山泉")
        few = Purse(Plan("阿工", 3), wave=5, life=30)
        many = Purse(Plan("阿工", 3), wave=5, life=30, stats={"远程伤害": 20})
        self.assertGreater(value(tea, few), value(tea, many))

    def test_short_range_costs_damage(self):
        """In real runs 妮可 with attack range -150 had piles of enemies in the last waves, while the
        run with +115 was empty in the same waves.
        """
        far, near = (strength(Purse(Plan("妮可", 5), wave=8, life=60, stats={"攻击范围": reach}), 9).damage for reach in (50, -100))
        self.assertGreater(far, 2 * near)

    def test_capped_attack_speed_is_worthless(self):
        button = item("鲨鱼纽扣")
        self.assertGreater(value(button, Purse(Plan("阿工", 3), life=20)), 0)
        self.assertEqual(value(button, Purse(Plan("阿工", 3), life=20, stats={"攻击速度": 90})), 0)

    def test_firepower_keeps_the_crowd_away(self):
        """Regression on real runs: twice the damage per second halves the hits."""
        few, many = (strategy._forecast(Purse(Plan("阿工", 3), wave=6, life=30, stats={"攻击速度": 40, "远程伤害": 6, "弹道数量": shots}), 7) for shots in (2, 8))
        self.assertGreater(many.damage, 2 * few.damage)
        self.assertLess(many.hits, 0.7 * few.hits)

    def test_first_companions_matter_most(self):
        """Enemies come from all sides, and the first two companions cover the back; more often
        finish off the same dying enemy together.
        """
        alone, one, two, six = (Purse(Plan("比利", 5), life=20) for _ in range(4))
        for purse, count in ((one, 1), (two, 2), (six, 6)):
            purse.team["猎魔人"] = count
        a, b, c, d = (strength(purse, 2).damage for purse in (alone, one, two, six))
        self.assertGreater(b / a, 1.4)
        self.assertGreater(b / a, c / b)
        self.assertGreater(c / b, (d / c) ** 0.25)

    def test_negative_dodge_turns_the_headphones_off(self):
        """Headphones heal by dodge; with negative dodge they just do not heal."""
        deaf, bare = (Purse(Plan("妮可", 2), wave=2, life=5, stats={"闪避": -35}) for _ in range(2))
        deaf.owned["噪音耳机"] = 1
        self.assertEqual(strength(deaf, 3), strength(bare, 3))

    def test_hopeless_damage_turns_to_survival(self):
        """Not clearing enemies costs about ten hits at most, so when far behind, a little more
        damage is useless compared with surviving a few more hits.
        """
        weak = Purse(Plan("滑滑", 5), life=15, stats={"寻宝": 30, "额外伤害": -80})
        self.assertGreater(value(item("果恋"), weak), value(item("鲨鱼纽扣"), weak))

    def test_trial_does_not_touch_the_purse(self):
        purse = Purse(Plan("橙橙", 3), life=20, gold=50)
        before = repr(purse)
        value(mate("小马"), purse)
        pick([Offer(0, coins(10), item("果恋"))], purse, FREE)
        self.assertEqual(repr(purse), before)


class ValueTest(unittest.TestCase):
    def test_wage_is_worth_more_early(self):
        calendar = item("错乱日历")
        self.assertGreater(value(calendar, Purse(Plan("阿工", 3), wave=1, life=20)), 28)
        self.assertEqual(value(calendar, Purse(Plan("阿工", 3), wave=9, life=20)), 0)

    def test_last_shop_ignores_money_and_treasure(self):
        with_treasure, without = item("镀金戒指"), item("新戒指", "全队+2远程伤害")
        last = Purse(Plan("阿工", 3), wave=9, life=60)
        self.assertAlmostEqual(value(with_treasure, last), value(without, last), delta=0.5)
        self.assertEqual(value(item("羽毛笔"), last), 0)

    def test_skips_items_that_stop_the_hero_from_attacking(self):
        ball = item("尖刺瑜伽球")
        self.assertEqual(value(ball, Purse(Plan("阿工", 3), life=20)), 0)
        self.assertGreater(value(ball, Purse(Plan("老顽童", 3), life=20)), 0)

    def test_vegetable_prefers_its_own_kind(self):
        purse = Purse(Plan("玉菜", 5), life=14, stats={"弹道数量": 2})
        greens, runner = value(mate("小白菜"), purse), value(mate("运动员"), purse)
        self.assertGreater(greens / MATES["小白菜"].price, runner / MATES["运动员"].price)

    def test_vegetables_keep_paying_beyond_eight_shots(self):
        purse = Purse(Plan("玉菜", 5), wave=7, life=50, stats={"弹道数量": 9, "攻击速度": 50, "远程伤害": 8})
        self.assertGreater(value(mate("小白菜"), purse), 0)

    def test_companions_are_weighed_not_capped(self):
        """There is no limit on companions. Each costs 猫又 20 wages, which is still worth it when
        damage is short, but not at full price once damage and survival are enough.
        """
        price = 90
        poor, strong = (Purse(Plan("猫又", 5), wave=5, life=life, stats={"速度": 40, "攻击速度": 60} | stats) for life, stats in ((60, {}), (200, {"弹道数量": 6, "远程伤害": 20, "额外伤害": 150, "暴击率": 60})))
        self.assertGreater(value(mate("运动员"), poor), price)
        self.assertLess(value(mate("运动员"), strong), price)

    def test_item_limits(self):
        purse = Purse(Plan("大壶", 5), life=60)
        alarm = item("寂静闹钟")
        self.assertGreater(value(alarm, purse), 0)
        purse.take(alarm, coins(28))
        self.assertEqual(value(alarm, purse), 0)

    def test_signs_follow_the_plan(self):
        last, strong = item(strategy.LAST_WAVE), {"life": 250, "stats": {"攻击速度": 90, "远程伤害": 50, "弹道数量": 7, "护甲": 15}}
        self.assertGreater(value(last, Purse(Plan("阿工", 5), wave=5, **strong)), 0)
        # The next wave is the last anyway, so all that remains is the team's ten percent damage
        self.assertLess(value(last, Purse(Plan("阿工", 5), wave=9, **strong)), strategy.SIGN)
        self.assertEqual(value(last, Purse(Plan("玉菜", 5, (WAVE_12,)), wave=6, **strong)), 0)

    def test_last_wave_sign_brings_the_final_boss_at_once(self):
        """In a real run 阿工 bought the 终结路牌 after wave 5, the next wave was the boss of wave 10, and
        it fell with the boss hardly hurt.
        """
        purse = Purse(Plan("阿工", 3), wave=5, life=32, stats={"速度": 5, "生命恢复": 2, "闪避": 16})
        self.assertEqual(value(item(strategy.LAST_WAVE), purse), 0)
        signed = purse.copy()
        signed.take(item(strategy.LAST_WAVE), Price("生命", 3, True))
        self.assertEqual((signed.final, signed.rung(6), purse.rung(6)), (6, 10, 6))

    def test_one_endless_sign_is_always_welcome(self):
        """Falling in the endless waves still counts as cleared, and after buying it the altar is no
        longer full of signposts.
        """
        endless, purse = item(strategy.ENDLESS), Purse(Plan("玉菜", 5), wave=6, life=40)
        self.assertGreater(value(endless, purse), 0)
        purse.take(endless, Price("生命", 0, True))
        self.assertEqual(value(endless, purse), 0)

    def test_buys_one_sign_and_leaves_the_flooded_altar(self):
        """At the altar after wave 7 of a real run, making 沃尔特 left almost only endless signposts,
        and 953 coins were refreshed down to 225.
        """
        fused = Purse(Plan("妮可", 3, ("致命打击",)), wave=7, gold=900, life=60)
        fused.senior["万事通沃尔特"] += 1
        shop = Stall(fused, [[(item(strategy.ENDLESS), Price("生命", 0, True))] * 3 for _ in range(20)], fee=25, kind="祭坛")
        shop_around(shop, fused, log=Mock())
        self.assertEqual(shop.bought, [strategy.ENDLESS])
        self.assertGreater(shop.wallet["金币"], 900 / 2)

    def test_bell_does_not_hunt_for_signs_that_never_come(self):
        """At the altar after wave 5 of a real run, 铃 spent 110 coins refreshing for an endless
        signpost without seeing one, leaving 1 coin for the normal shop after it.
        """
        bell = Purse(Plan("铃", 5), wave=5, gold=111, eggs=1, life=40)
        shop = Stall(bell, [[(item("宽容"), Price("生命", 9, True))] * 3 for _ in range(20)], fee=12, kind="祭坛")
        shop_around(shop, bell, log=Mock())
        self.assertEqual(shop.wallet["金币"], 111)

    def test_endless_sign_prepares_for_the_twelfth_wave(self):
        purse = Purse(Plan("玉菜", 5, (WAVE_12,)), wave=8, life=40)
        purse.take(item(strategy.ENDLESS), Price("生命", 0, True))
        self.assertEqual((purse.final, purse.waves_left), (12, 2))
        self.assertGreater(strength(purse, 11).damage, 0)

    def test_spends_everything_in_the_last_shop_before_the_endless_waves(self):
        """With an endless signpost, a real run has one more altar after wave 10. Test it with a
        normal shop following as usual; there are no shops after that.
        """
        names = ("清柠山泉", "鲨鱼纽扣", "果恋", "射击靶", "热咖啡", "毛线手套")
        purse = Purse(Plan("凝视汪", 5, (WAVE_12,)), wave=9, gold=1100, eggs=6, life=44, stats={"速度": 40, "闪避": 60, "暴击率": 60, "远程伤害": 4})
        purse.take(item(strategy.ENDLESS), Price("生命", 0, True))
        purse.wave = 10
        self.assertEqual(purse.waves_left, 0)
        for kind, price in (("祭坛", Price("蛋", 6, True)), ("商店", coins(150))):
            batches = [[(item(names[(batch + stand) % 6]), price) for stand in range(3)] for batch in range(20)]
            shop = Stall(purse, batches, fee=28 if kind == "祭坛" else 18, kind=kind)
            shop_around(shop, purse, log=Mock())
            self.assertTrue(shop.bought)
        self.assertLess(purse.gold, 150)
        self.assertEqual(purse.eggs, 0)

    def test_goal_makes_its_own_stat_valuable(self):
        coffee = item("热咖啡")
        chasing, plain = (value(coffee, Purse(Plan("阿工", 3, focus), wave=7, life=20)) for focus in (("极限出招",), ()))
        self.assertGreater(chasing - plain, strategy.BONUS / 2)
        donut = item("受潮甜甜圈")
        self.assertEqual(value(donut, Purse(Plan("妮可", 3), life=30)), 0)
        self.assertGreater(value(donut, Purse(Plan("妮可", 3, (GIANT,)), life=30)), 0)

    def test_goals_do_not_buy_harmful_goods_before_the_run_is_rolling(self):
        """For 「致命打击」, 妮可 bought 5 bottles of 纯氧 in the first four shops of a real run. Attack speed
        fell to -46, each bottle actually lowered damage per second, and it fell in wave 8.
        """
        oxygen, plan = item("纯氧"), Plan("妮可", 5, ("致命打击", "伙伴盛宴"))
        early, late = (value(oxygen, Purse(plan, wave=wave, life=20 + 5 * wave, stats={"幸运": 9 * wave})) for wave in (2, 8))
        self.assertEqual(early, 0)
        self.assertGreater(late, 0)

    def test_giant_donut_waits_for_the_other_goals(self):
        """In real runs a 受潮甜甜圈 makes the character almost four times as large, and the rest is
        hardly playable.
        """
        donut, strong = item("受潮甜甜圈"), {"攻击速度": 70, "额外伤害": 80, "弹道数量": 6, "远程伤害": 20, "护甲": 10}
        both = Purse(Plan("妮可", 3, (GIANT, "极限出招")), wave=6, life=80, stats=strong)
        self.assertGreater(value(donut, both), 0)
        both.stats["攻击速度"] = 60
        self.assertEqual(value(donut, both), 0)
        # It will not survive the next wave anyway, so take it now
        both.life, both.stats = 5, PANEL.copy()
        self.assertGreater(value(donut, both), 0)

    def test_giant_donut_waits_until_the_clear_is_safe(self):
        """Runs still to be cleared must not grow early, even if this is the only goal left; after
        wave 10 the run is cleared and there is still time to eat it.
        """
        purse = Purse(Plan("妮可", 5, ("盆满钵满", GIANT)), wave=4, life=80, stats={"远程伤害": 20, "暴击率": 60, "攻击速度": 60, "弹道数量": 5})
        donut = [Offer(0, coins(0), item("受潮甜甜圈"))]
        self.assertEqual(purse.quest, [GIANT])
        self.assertEqual(pick(donut, purse, FREE, stocked=1, spare=5), [])
        purse.take(item(strategy.ENDLESS), Price("生命", 0, True))
        purse.wave = 10
        self.assertEqual(pick(donut, purse, FREE), donut)

    def test_every_unfinished_goal_counts(self):
        coffee, gaze = item("热咖啡"), item("凝视")
        both = Purse(Plan("阿工", 3, ("极限出招", "无尽忍耐")), life=20)
        for card, goal, other in ((coffee, "极限出招", "无尽忍耐"), (gaze, "无尽忍耐", "极限出招")):
            alone, without = (value(card, Purse(Plan("阿工", 3, (one,)), life=20)) for one in (goal, other))
            self.assertGreater(alone, without)
            self.assertAlmostEqual(value(card, both), alone)

    def test_reached_goal_is_defended_until_the_end(self):
        """妮可's bonus damage reached 105 in a real run, but items bought later reduced it to 45 at
        the end, and 「致命打击」 was not awarded.
        """
        rich = {"wave": 8, "life": 150, "stats": {"额外伤害": 105, "攻击速度": 60, "弹道数量": 5, "远程伤害": 10, "暴击率": 60}}
        table = item("红色图表")
        plain, chasing = Purse(Plan("妮可", 3), **rich), Purse(Plan("妮可", 3, ("致命打击",)), **rich)
        # Look only at how much losing the achievement lowers the build value
        before = strategy.worth(chasing) - strategy.worth(plain)
        for purse in (plain, chasing):
            purse.take(table, coins(30))
        self.assertGreater(before - (strategy.worth(chasing) - strategy.worth(plain)), strategy.QUEST / 3)

    def test_side_goal_counts_only_when_one_purchase_completes_it(self):
        gaze, plan = item("凝视"), Plan("阿工", 3, (), ("无尽忍耐",))
        extra = {}
        for regen in (1, 6):
            plain, chasing = (Purse(one, life=20, stats={"生命恢复": regen}) for one in (Plan("阿工", 3), plan))
            extra[regen] = value(gaze, chasing) - value(gaze, plain)
        self.assertEqual(extra[1], 0)
        self.assertGreater(extra[6], strategy.BONUS / 2)

    def test_ruinous_goods_are_only_for_runs_that_need_no_clear(self):
        def worth_of_fuel(*focus):
            purse = Purse(Plan("妮可", 3, focus), wave=8, life=60, stats={"攻击速度": 60, "额外伤害": 90, "弹道数量": 3, "暴击率": 60, "远程伤害": 10})
            purse.team.update({"电视头": 2, "运动员": 2, "酋长": 2, "智造体": 2})
            return value(item("灰燃料"), purse)

        self.assertGreater(worth_of_fuel("火力全开"), 0)
        self.assertEqual(worth_of_fuel("火力全开", "精打细算"), 0)

    def test_party_run_keeps_companions_apart(self):
        party = Purse(Plan("妮可", 3, tuple(PARTY.values())), wave=8, life=100)
        party.team["学生"] = 2
        self.assertEqual(value(mate("学生"), party), 0)
        self.assertGreater(value(item("沉默蜡烛"), party), 0)
        plain = Purse(Plan("妮可", 3), wave=8, life=100)
        plain.team["学生"] = 2
        self.assertGreater(value(mate("运动员"), party), value(mate("运动员"), plain))

    def test_last_wave_sign_waits_for_unfinished_goals(self):
        sign = [Offer(0, Price("生命", 3, True), item(strategy.LAST_WAVE))]
        for focus, speed, wanted in ((("脱离噩梦", "极限出招"), 65, []), (("脱离噩梦", "极限出招"), 70, sign), (("脱离噩梦",), 65, sign)):
            purse = Purse(Plan("阿工", 5, focus), wave=5, life=300, stats={"攻击速度": speed, "远程伤害": 50, "弹道数量": 7, "护甲": 15})
            self.assertEqual(pick(sign, purse, FREE), wanted)

    def test_last_wave_sign_needs_a_beatable_boss_even_when_goals_are_met(self):
        """Even with all goals met, do not go to the boss early with a build that is sure to lose."""
        purse = Purse(Plan("玉菜", 5, ("白菜扎根", "精准扫射")), wave=4, life=20, stats={"弹道数量": 6})
        self.assertEqual(purse.quest, [])
        self.assertEqual(pick([Offer(0, Price("生命", 2, True), item(strategy.LAST_WAVE))], purse, FREE, stocked=1, spare=5), [])

    def test_waves_are_skipped_only_once(self):
        purse = Purse(Plan("阿工", 5), wave=5, life=300, stats={"攻击速度": 70, "远程伤害": 50, "弹道数量": 7, "护甲": 15})
        first = value(item(strategy.LAST_WAVE), purse)
        purse.take(item(strategy.LAST_WAVE), Price("生命", 3, True))
        self.assertLess(value(item(strategy.LAST_WAVE), purse), first / 10)

    def test_last_wave_sign_can_complete_the_score_goal(self):
        """The signpost brings a 20% score factor, just enough to complete 「所向无敌」."""
        purse = Purse(Plan("紫紫", 5, ("所向无敌",)), wave=5, life=40, stats={"分数倍率": 100})
        self.assertGreater(value(item(strategy.LAST_WAVE), purse), strategy.QUEST)

    def test_only_judges_a_game_hopeless_after_the_third_and_fourth_waves(self):
        """In the real run 铠壳 cleared, its chances after wave 2 were the lowest of 12 runs. Deciding
        too early throws away runs that can be won, and after wave 5 a restart saves little time.
        """
        self.assertEqual([wave for wave in range(1, 10) if Purse(Plan("安比", 5), wave=wave, life=2).hopeless], [3, 4])
        self.assertFalse(Purse(Plan("安比", 5, (ONE_LIFE,)), wave=3, life=2).hopeless)

    def test_heroes_bought_by_the_guides_play_to_the_end(self):
        for hero in ("盒壳", "滑滑", "卡牌国王"):
            self.assertFalse(any(Purse(Plan(hero, 5), wave=wave, life=2).hopeless for wave in range(1, 10)), hero)

    def test_bitey_starts_over_without_two_gloves_before_the_third_wave(self):
        """By the guide the 毛线手套 is 咬咬's core: two are needed before wave 3, or the run is
        restarted.
        """
        def hopeless(gloves: int) -> list[int]:
            return [wave for wave in range(1, 10) if Purse(Plan("咬咬", 5), wave=wave, life=100, owned=Counter({"毛线手套": gloves})).hopeless]
        self.assertEqual(hopeless(1), [2])
        self.assertEqual(hopeless(2), [])

    def test_score_targets_value_the_multiplier_until_the_estimate_reaches_them(self):
        easy, hard = (Purse(Plan("阿工", 5, (goal,)), wave=5, life=40) for goal in (SCORE[50_000], SCORE[5_000_000]))
        sign = item(strategy.ENDLESS)
        self.assertGreater(value(sign, hard), value(sign, easy))
        self.assertEqual(strategy._progress(easy.plan.focus[0], easy), 1)
        self.assertFalse(easy.finished)
        before = strategy._progress(hard.plan.focus[0], hard)
        hard.take(sign, Price("生命", 0, True))
        self.assertGreater(strategy._progress(hard.plan.focus[0], hard), before)

    def test_buying_the_last_wave_ends_the_economy(self):
        purse = Purse(Plan("阿工", 3), wave=5, life=100, stats={"攻击速度": 60, "远程伤害": 15, "弹道数量": 5})
        self.assertGreater(value(item("错乱日历"), purse), 0)
        purse.take(item(strategy.LAST_WAVE), Price("生命", 1, True))
        self.assertEqual((purse.final, purse.waves_left), (6, 0))
        self.assertEqual(value(item("错乱日历"), purse), 0)

    def test_guided_heroes_buy_only_what_is_on_the_list(self):
        """Characters who buy by a guide never buy items off the list, however much the formula
        likes them, nor when they have enough or it is too early.
        """

        for hero in ("盒壳", "滑滑", "卡牌国王", "咬咬"):
            purse = Purse(Plan(hero, 5), wave=5, life=30, gold=300, stats=PANEL)
            for card in [item(name) for name in ITEMS] + [mate(name) for name in MATES if MATES[name].price]:
                if card.name not in BUILDS[hero].menu:
                    self.assertEqual(value(card, purse), 0, (hero, card.name))
        shell = Purse(Plan("盒壳", 5), wave=1, life=14, gold=53, stats=PANEL)
        self.assertEqual(value(mate("尖帽巫"), shell), 0)
        shell.take(mate("运动员"), Price("金币", 24, True))
        self.assertEqual(value(mate("运动员"), shell), 0)

    def test_guided_heroes_take_on_companions_slowly(self):
        """Each companion costs 5 wages. In a real run 盒壳 had three 电视头 by the 3rd shop and only 24
        health in wave 7; merging into level 2 takes no extra place.
        """

        purse = Purse(Plan("盒壳", 5), wave=1, life=14, gold=53, stats=PANEL)
        self.assertGreater(value(mate("电视头"), purse), 0)
        purse.take(mate("电视头"), Price("金币", 25, True))
        self.assertEqual(value(mate("电视头"), purse), 0)
        purse.wave = 3
        self.assertGreater(value(mate("运动员"), purse), 0)
        purse.team["电视头"] = purse.owned["电视头"] = 2
        self.assertGreater(value(mate("电视头"), purse), 0)

    def test_the_king_saves_up_for_companions(self):
        """Level 2 companions start at seventy or eighty coins, so spending everything in the first
        shop leaves them out of reach. Before two new ones are bought, only a little health and
        no paid refreshes.
        """
        king = Purse(Plan("卡牌国王", 5), wave=1, life=18, gold=59, stats=PANEL)
        self.assertEqual(look_ahead(king, "商店", 1, 20, 1).profit, float("-inf"))
        king = Purse(Plan("卡牌国王", 5), wave=2, life=31, gold=110, stats=PANEL)
        self.assertGreater(value(item("果恋"), king), 0)
        self.assertEqual(value(item("毛线手套"), king), 0)
        king.take(mate("猛力士", senior=True), coins(102))
        self.assertEqual(value(item("毛线手套"), king), 0)
        self.assertGreater(value(mate("小马"), king), 0)
        king.take(mate("小马"), coins(25))
        self.assertGreater(value(item("毛线手套"), king), 0)

    def test_the_king_turns_to_his_own_life_once_he_has_enough_companions(self):
        """After wave 7 of a real run 国王 had 763 coins and spent them all on an eighth companion; 48
        health did not get it through wave 8.
        """
        def chosen(mates: int) -> set[str]:
            king = Purse(Plan("卡牌国王", 5), wave=7, life=48, gold=600, stats=PANEL, senior=Counter({"铁剑士": 1, "猛力士": mates}))
            offers = [Offer(0, coins(513), mate("灰法师", senior=True)), Offer(1, coins(162), item("遮阳帽")), Offer(2, coins(173), item("玫瑰矿泉水"))]
            return {offer.card.name for offer in pick(offers, king, FREE)}
        self.assertEqual(chosen(2), {"灰法师"})
        self.assertEqual(chosen(6), {"遮阳帽", "玫瑰矿泉水"})

    def test_bitey_takes_no_more_companions(self):
        """咬咬 heals only when it or its starting companion kills, so other companions taking kills
        do harm.
        """
        self.assertFalse(BUILDS["咬咬"].menu.keys() & MATES)

    def test_guided_heroes_pay_life_only_when_it_is_worth_it(self):
        """The altar's 平和水 costs health and its price rises with the waves: buy it while cheap, but
        not when it takes more than half the health.
        """
        purse = Purse(Plan("卡牌国王", 5), wave=3, life=60, stats=PANEL)
        water = item("平和水")
        self.assertEqual([offer.card.name for offer in pick([Offer(0, Price("生命", 10, True), water)], purse, FREE)], ["平和水"])
        self.assertEqual(pick([Offer(0, Price("生命", 45, True), water)], purse, FREE), [])

    def test_chests_are_worth_more_with_sleep_masks(self):
        """More 眼罩 and more treasure hunting make chests explode harder. Enemy health grows by wave,
        so the same build does less and less, and beyond killing the whole field more adds
        nothing.
        """
        def jackpot(wave: int, masks: int, treasure: int) -> float:
            return Purse(Plan("滑滑", 5), wave=wave, life=40, owned=Counter({"安眠眼罩": masks}), stats={"寻宝": treasure}).jackpot
        self.assertEqual(jackpot(3, 0, 100), 0)
        self.assertLess(jackpot(6, 1, 60), jackpot(6, 2, 60))
        self.assertLess(jackpot(8, 1, 60), jackpot(5, 1, 60))
        self.assertEqual(jackpot(3, 5, 200), jackpot(3, 5, 300))

    def test_shell_puts_income_and_dodging_first(self):
        purse = Purse(Plan("盒壳", 5), wave=1, life=14, gold=53, stats=PANEL)
        offers = [Offer(0, Price("金币", 18, True), item("砖头")), Offer(1, Price("金币", 8, True), item("怪草园")), Offer(2, Price("金币", 34, True), item("镀金戒指"))]
        rates = strategy.look_ahead(purse, "商店", 1, 20, 1).rates
        self.assertEqual({offer.card.name for offer in pick(offers, purse, rates)}, {"砖头", "怪草园"})

    def test_anbi_puts_wages_first_in_the_early_shops(self):
        """Early wages pay off over several shops. Only characters it was tested with value income
        more in the first shops; later it is the same as for others.
        """

        self.assertEqual({hero for hero, build in BUILDS.items() if build.hoards}, {"安比"})
        for wave, times in ((1, 3), (4, 2.5), (5, 1.5), (6, 1)):
            purse = Purse(Plan("安比", 5), wave=wave, life=30, gold=60, stats=PANEL | {"工资": 20})
            hoarding = strategy.worth(purse)
            with patch.dict(BUILDS, {"安比": replace(BUILDS["安比"], hoards=False)}):
                self.assertAlmostEqual(hoarding - strategy.worth(purse), (times - 1) * strategy._income(purse))


class PurseTest(unittest.TestCase):
    def test_merging_does_not_give_wages_back(self):
        # Real run: 玉菜 starts with one, buying two more merges them and gives another, and the panel
        # shows wages of -20
        purse = Purse(Plan("玉菜", 5), life=20, stats={"弹道数量": 2, "工资": -5})
        for _ in range(2):
            purse.take(mate("小白菜"), coins(20))
        self.assertEqual(purse.current("工资"), -20)

    def test_armor_matches_the_panel(self):
        def taken(armor: float) -> float:
            bare, clad = (strength(Purse(Plan("阿工", 3), life=40, stats={"护甲": value}), 2).lives for value in (0, armor))
            return bare / clad
        for armor, expected in ((1, 0.94), (3, 0.83), (10, 0.60), (20, 0.43), (-2, 1.12), (-6, 1.29)):
            self.assertAlmostEqual(taken(armor), expected, delta=0.006)

    def test_struggling_run_buys_firepower_before_income(self):
        # Real run: on difficulty 5 阿吞 bought only treasure hunting and 羽毛笔 in the first two shops
        # and was overrun in wave 3
        purse = Purse(Plan("阿吞", 5), gold=52, life=18, stats={"弹道数量": 1, "工资": -5})
        for weapon in ("鲨鱼纽扣", "苏打茶", "清柠山泉"):
            offers = [Offer(stand, coins(ITEMS[name].price), item(name)) for stand, name in enumerate(("便当盒", "羽毛笔", weapon))]
            self.assertIn(weapon, [offer.card.name for offer in pick(offers, purse, FREE | {"金币": 1})])
            self.assertEqual(value(item("便当盒"), purse), 0)

    def test_goals_must_hold_at_the_same_time(self):
        """Achievements depend on the panel at the moment of leaving, so reaching them midway does
        not count.
        """
        purse = Purse(Plan("阿工", 3, ("不可撼动", "极限出招")), life=20)
        stats = PANEL | {"生命": 20}
        purse.read(stats | {"护甲": 15})
        self.assertEqual((purse.quest, purse.finished), (["极限出招"], False))
        purse.read(stats | {"攻击速度": 70})
        self.assertEqual((purse.quest, purse.finished), (["不可撼动"], False))
        purse.read(stats | {"护甲": 15, "攻击速度": 70})
        self.assertEqual((purse.quest, purse.finished), ([], True))

    def test_goals_are_judged_by_the_panel_alone(self):
        """Bonuses from opening chests or getting hurt are only for estimating strength; whether a
        goal is met on leaving depends on the panel.
        """
        stats = PANEL | {"生命": 40}
        for goal, card, stat, need in (("时运来临", "无用钥匙", "幸运", 50), ("致命打击", "谣言", "额外伤害", 100)):
            purse = Purse(Plan("妮可", 5, (goal,)), wave=5, life=40)
            purse.take(item(card), coins(4))
            purse.read(stats | {stat: need - 1})
            self.assertFalse(purse.finished, goal)
            purse.read(stats | {stat: need})
            self.assertTrue(purse.finished, goal)

    def test_size_only_counts_what_really_grew(self):
        """Movement must use the real size, without estimates mixed in."""
        purse = Purse(Plan("妮可", 5), life=40)
        purse.take(item("新帽子", "受到伤害时，主角+50%体型"), coins(4))
        self.assertEqual(purse.body, 1)
        purse.take(item("受潮甜甜圈"), coins(4))
        self.assertEqual(purse.body, 4)

    def test_nicoles_drink_shrinks_the_hero(self):
        purse = Purse(Plan("妮可", 5), life=40)
        for _ in range(3):
            purse.take(item("橙怨"), coins(2))
        self.assertAlmostEqual(purse.body, 0.7)
        self.assertEqual(purse.current("幸运"), 9)

    def test_pickup_range_follows_the_hero_and_the_goods(self):
        purse = Purse(Plan("阿工", 5), life=40)
        self.assertEqual(purse.reach, 1)
        purse.take(item("冰箱贴纸"), coins(4))
        self.assertAlmostEqual(purse.reach, 1.3)
        self.assertEqual(Purse(Plan("邦堡堡", 5), life=40).reach, 0.5)

    def test_altar_fusion_uses_up_its_materials(self):
        """In a real run making 沃尔特 lowered 炽红拳套 from 5 levels to 3: three companions left, and 沃尔特
        added one level to every bond.
        """
        purse = Purse(Plan("妮可", 5), wave=6, life=60)
        purse.team.clear()
        purse.team.update({"运动员": 1, "酋长": 1, "猛力士": 1, "骑兵队长": 1})
        companions, layers = purse.companions, purse.bonds()["炽红拳套"]
        walter = ALTAR_MATES["万事通沃尔特"]
        purse.take(Card("万事通沃尔特", True, walter.attack, (walter.effect,)), Price("生命", 12, True))
        self.assertEqual(purse.companions, companions - 2)
        self.assertEqual(purse.bonds()["炽红拳套"], layers - 3 + 1)

    def test_a_merged_companion_adds_its_own_gift_to_those_already_given(self):
        """In a real run 赤鳞's third 绒绒 merged into level 2: the health and armor from the first two
        stayed, and the third gave 12 health and 3 armor by the level 2 description.
        """
        purse = Purse(Plan("赤鳞", 5), wave=5, life=85)
        # The first was bought after wave 3, and what it gave is already on the panel
        purse.team["绒绒"] = 1
        for life, armor in ((90, 1), (102, 4)):
            purse.take(mate("绒绒"), coins(34))
            self.assertEqual((purse.life, purse.current("护甲")), (life, armor))

    def test_bonuses_that_need_the_companion_on_the_field_leave_with_it(self):
        """In real runs the description of 「驯兽运动员」 repeats the attack speed when sent flying, so the
        ingredient's share must not stay.
        """
        def athletic(purse: strategy.Purse) -> tuple[float, float]:
            return purse.combat["攻击速度"], purse.shared["攻击速度"]

        purse = Purse(Plan("阿工", 5), wave=5, life=40)
        start = athletic(purse)
        for name in ("运动员", "酋长", "猛力士"):
            purse.take(mate(name), coins(30))
        self.assertGreater(athletic(purse), start)
        walter = ALTAR_MATES["万事通沃尔特"]
        purse.take(Card("万事通沃尔特", True, walter.attack, (walter.effect,)), Price("生命", 12, True))
        self.assertEqual(purse.team["运动员"], 0)
        # Three of them completed 炽红拳套, whose 10 attack speed goes to the whole team and stays after
        # the fusion; only this share may be extra
        np.testing.assert_allclose(athletic(purse), start + np.array([0, BONDS["炽红拳套"][1]["攻击速度"]]), atol=1e-9)
        merged, bought = Purse(Plan("阿工", 5), life=40), Purse(Plan("阿工", 5), life=40)
        for _ in range(3):
            merged.take(mate("运动员"), coins(30))
        bought.take(mate("运动员", senior=True), coins(90))
        np.testing.assert_allclose(athletic(merged), athletic(bought), atol=1e-9)
        # Only bonuses given on joining stay, such as the pierce of 灰法师; the fusion then gives the
        # level 2 share
        bell = Purse(Plan("铃", 5), life=40)
        for _ in range(3):
            bell.take(mate("灰法师"), coins(30))
        self.assertEqual((bell.senior["灰法师"], bell.banded[("神秘符咒",), "穿透"]), (1, 2 + 2 + 100))

    def test_a_bond_pays_only_once(self):
        """In a real run 卡牌皇后 used a 鼓舞兔 to make 贝拉, 兔耳 fell to 1 level, another one brought it back
        to 2, and dodge was still 31.
        """
        purse = Purse(Plan("卡牌皇后", 5), wave=8, life=4)
        for _ in range(2):
            purse.take(mate("鼓舞兔"), coins(24))
        purse.take(mate("铁剑士"), coins(24))
        dodge, speed = purse.current("闪避"), purse.current("速度")
        self.assertEqual(dodge, 15)
        bella = ALTAR_MATES["推来推去贝拉"]
        purse.take(Card("推来推去贝拉", True, bella.attack, (bella.effect,)), Price("生命", 12, True))
        self.assertEqual(purse.bonds()["跳跳兔耳"], 1)
        purse.take(mate("鼓舞兔"), coins(24))
        self.assertEqual((purse.current("闪避"), purse.current("速度")), (dodge, speed + 10))

    def test_fused_companion_is_made_from_the_one_in_its_name(self):
        """「骑兵眯眼狐」 uses up the level 2 眯眼狐, not the 刺球 in the team."""
        for base, left in (("眯眼狐", {"刺球": 1}), ("刺球", {"眯眼狐": 1})):
            purse = Purse(Plan("紫紫", 5), wave=4, life=30)
            purse.team.clear()
            purse.team["刺球"] = purse.team["小马"] = purse.senior["眯眼狐"] = 1
            purse.take(Card(f"骑兵{base}", True, 30, ("",)), Price("生命", 0, True))
            self.assertEqual(+purse.team + +purse.senior, {"骑兵○○": 1} | left)

    def test_fusion_uses_up_strangers_when_the_books_lack_a_material(self):
        """It is unknown which companion a 蜡烛 gives. If the altar offers a fusion the ingredients
        are complete, so whatever is missing in the records must be that one.
        """
        purse = Purse(Plan("阿工", 5), wave=5, life=40)
        purse.team.update({"运动员": 1, "酋长": 1, "随机旅伴": 2})
        purse.take(Card("万事通沃尔特", True, 30, ("+1所有羁绊",)), Price("生命", 0, True))
        self.assertEqual((purse.team["苹果头"], purse.team["随机旅伴"], purse.companions), (1, 1, 3))

    def test_altar_companions_bring_their_escorts_and_gold(self):
        purse = Purse(Plan("阿工", 5, tuple(PARTY.values())), wave=5, life=40)
        purse.team.update({"鼓舞兔": 1, "铁剑士": 2, "运动员": 2, "学生": 2})
        self.assertEqual(purse.companions, 8)
        purse.take(Card("推来推去贝拉", True, 30, (ALTAR_MATES["推来推去贝拉"].effect,)), Price("生命", 0, True))
        self.assertEqual((purse.companions, purse.quest), (8 - 3 + 1 + 5, [PARTY[15]]))
        purse.take(Card("创世神罗杰", True, 30, (ALTAR_MATES["创世神罗杰"].effect,)), Price("生命", 0, True))
        self.assertEqual(purse.gold, 500)

    def test_life_never_drops_below_one(self):
        purse = Purse(Plan("妮可", 2, (ONE_LIFE,)), life=8)
        purse.take(item("涓流维C"), coins(2))
        self.assertEqual((purse.life, purse.finished), (1, True))

    def test_hope_puts_a_ceiling_on_life(self):
        purse = Purse(Plan("妮可", 2, (ONE_LIFE,)), wave=3, life=25)
        purse.take(item("汇聚的希望"), Price("生命", 0, True))
        self.assertEqual(purse.life, 2)
        purse.gain("生命", 3)
        self.assertEqual(purse.life, 2)

    def test_merging_cabbages_brings_a_senior_companion(self):
        purse = Purse(Plan("玉菜", 3), life=20, stats={"弹道数量": 1})
        for _ in range(2):
            purse.take(mate("小白菜"), coins(20))
        self.assertEqual((purse.team["小白菜"], purse.senior["大白菜"], purse.companions), (0, 1, 2))
        self.assertEqual((purse.current("弹道"), purse.life), (3, 16))

    def test_merging_foxes_changes_the_refund(self):
        purse = Purse(Plan("阿工", 5), life=30)
        for _ in range(2):
            purse.take(mate("眯眼狐"), coins(26))
        self.assertEqual((purse.refund, purse.companions), (6, 3))
        purse.take(mate("眯眼狐"), coins(26))
        self.assertEqual((purse.refund, purse.companions, purse.current("工资")), (5, 2, -15))

    def test_linked_stats_follow_later_purchases(self):
        purse = Purse(Plan("阿吞", 3), life=20, stats={"工资": -20})
        purse.take(item("幻灯片"), coins(28))
        self.assertEqual((purse.current("工资"), purse.current("额外伤害")), (-30, 30))
        purse.take(item("果恋"), coins(7))
        self.assertEqual(purse.current("额外伤害"), 32)

    def test_bond_cards_only_help_the_named_companions(self):
        """On real cards bonds are icons, so the text reads as if everyone gets the bonus."""
        purse = Purse(Plan("阿工", 5), wave=5, life=40)
        grit = Card("毅力", False, None, ("旅伴+50%伤害",))
        purse.take(grit, Price("生命", 8, True))
        self.assertEqual(purse.shared["额外伤害"], 0)
        self.assertNotIn("弓箭", MATES["运动员"].bonds)
        bystander, archer = Purse(Plan("阿工", 5), life=40), Purse(Plan("阿工", 5), life=40)
        bystander.team.clear()
        bystander.take(mate("运动员"), coins(24))
        archer.take(mate("眯眼狐"), coins(26))
        self.assertEqual(value(grit, bystander), 0)
        self.assertGreater(value(grit, archer), 0)

    def test_cheap_bond_cards_also_charge_per_layer(self):
        """After wave 5 of a real run with four bond levels, buying four 自惭 gave 16 health and took
        16 wages.
        """
        purse = Purse(Plan("妮可", 5), wave=5, life=40)
        purse.take(mate("运动员"), coins(24))
        purse.take(mate("运动员"), coins(24))
        wage = purse.current("工资")
        purse.take(Card("羞怯", False, None, ("每个，羁绊立刻使主角+1❤生命，-1工资",)), Price("生命", 3, True))
        self.assertEqual((purse.life, purse.current("工资") - wage), (40 - 3 + 4, -4))

    def test_a_merged_companion_keeps_three_layers_of_bonds(self):
        """When 玉菜 merged three for the first time in a real run, the level 2 companion it got
        completed two bonds that need two or three levels.
        """
        purse = Purse(Plan("阿工", 5), life=40)
        for _ in range(3):
            purse.take(mate("猛力士"), coins(35))
        self.assertEqual((purse.senior["猛力士"], purse.bonds()["炽红拳套"]), (1, 3))
        self.assertEqual((purse.current("攻击速度"), purse.current("暴击率")), (10, 25))

    def test_a_starting_companion_counts_until_it_is_used_up(self):
        """橙橙 starts with 运动员, whose attack speed appears only in battle and not on the panel. After
        an altar fusion it can only drop to zero, not below.
        """
        fresh, bare = (Purse(Plan(hero, 5), life=40) for hero in ("橙橙", "妮可"))
        athlete = Purse(Plan("妮可", 5), life=40)
        athlete.take(mate("运动员"), coins(20))
        self.assertGreater(fresh.combat["攻击速度"], 0)
        self.assertEqual(fresh.combat["攻击速度"], athlete.combat["攻击速度"] - bare.combat["攻击速度"])
        fresh._retire(fresh.team, "运动员", 1)
        self.assertEqual((fresh.combat["攻击速度"], fresh.shared["攻击速度"]), (0, fresh.build.team["攻击速度"]))

    def test_nothing_slows_to_a_standstill(self):
        """Items that reduce speed and pull range can add up below -100, but enemies do not really
        stop and the range does not become negative.
        """
        purse = Purse(Plan("邦堡堡", 5), life=40)
        for _ in range(5):
            purse.take(item("早点睡"), coins(22))
            purse.take(item("悲伤"), coins(1))
        self.assertEqual(purse.reach, 0)
        purse = Purse(Plan("阿工", 5), life=40)
        for _ in range(5):
            purse.take(item("早点睡"), coins(22))
        self.assertAlmostEqual(purse.haste, 0.2)
        self.assertGreater(strength(purse, 2).edge, 0)

    def test_paying_with_life(self):
        purse, queen = Purse(Plan("阿工", 5), life=30), Purse(Plan("卡牌皇后", 5), life=12)
        for buyer in (purse, queen):
            buyer.take(item("毅力"), Price("生命", 9, True))
        self.assertEqual((purse.life, queen.life), (21, 12))


    def test_drinks_that_pay_per_drink_are_not_counted_twice(self):
        """Count the bottles really bought, without adding an estimate for occasional ones."""
        for hero, brew, drink, speed, life in (
            ("阿工", "怪味饮料", "苏打茶", 3, 0), ("妮可", "诡道饮料", "桃子湖", 3, 0), ("阿工", "清泉水", "苏打茶", 0, 1), ("妮可", "纯净水", "桃子湖", 0, 1),
        ):
            with self.subTest(brew):
                purse, plain = Purse(Plan(hero, 5), life=40), Purse(Plan(hero, 5), life=40)
                purse.take(item(brew), coins(18))
                for buyer in (purse, plain):
                    buyer.take(item(drink), coins(18))
                self.assertEqual(purse.expected("攻击速度") - plain.expected("攻击速度"), speed)
                self.assertEqual(purse.shared["攻击速度"] - plain.shared["攻击速度"], speed)
                self.assertEqual(purse.expected("生命") - plain.expected("生命"), life)
                # About one more bottle is expected per later shop, so the difference grows with
                # distance
                gains = [now.damage / bare.damage * now.lives / bare.lives for now, bare in ((strength(purse, w), strength(plain, w)) for w in (2, 5))]
                self.assertGreater(gains[1], 1.01 * gains[0])

    def test_sour_orange_lifts_any_attack_speed_to_the_cap(self):
        damage = []
        for speed in (-30, 0, 90):
            purse = Purse(Plan("斗笠客", 5), wave=4, life=120, stats={"攻击速度": speed})
            purse.take(item("酸味橘子"), coins(28))
            damage.append(strength(purse, 5).damage)
        self.assertEqual(damage, [damage[0]] * 3)


class PaceTest(unittest.TestCase):
    """Being slow means more hits."""

    @staticmethod
    def grit(hero: str, wave: int, speed: float, pursuit: float = 0) -> float:
        purse = Purse(Plan(hero, 5), wave=wave - 1, life=44, stats={"速度": speed})
        purse.gain("怪物速度", pursuit)
        now = strength(purse, wave)
        return now.lives / now.exposure

    def test_slow_legs_take_more_hits(self):
        self.assertLess(self.grit("妮可", 7, -40), 0.7 * self.grit("妮可", 7, 0))

    def test_legs_slower_than_the_monsters_cannot_shake_them_off(self):
        """Hits per wave in the movement simulation: 3 at speed 0, 5 at -40, 8 at -50 and 39 at -60.
        Small enemies move 135 pixels per second, as fast as the character at -56.
        """
        still = self.grit("阿工", 7, 0)
        self.assertGreater(self.grit("阿工", 7, -40), 0.5 * still)
        self.assertLess(self.grit("阿工", 7, -60), 0.1 * still)
        # In three waves of real runs 哲, at speed -60 with enemies 20% slower, took 15, 15 and 26
        # hits, twice the usual number
        self.assertAlmostEqual(self.grit("阿工", 7, -60, -20) / still, 0.49, delta=0.05)

    def test_slow_legs_leave_coins_behind(self):
        """In a real run 哲, at speed -60 with enemies 20% slower, collected only 45% and less than
        20% of the income in waves 7 and 8; 9 waves at -21 to -41 lost none.
        """
        def share(speed: float, pursuit: float = 0, hero: str = "阿工") -> float:
            purse = Purse(Plan(hero, 5), wave=6, life=44, stats={"速度": speed})
            purse.gain("怪物速度", pursuit)
            return strategy._loot(purse, 7)

        self.assertEqual(share(-40), share(0))
        self.assertAlmostEqual(share(-60, -20) / share(0), 0.32, delta=0.05)
        # 袋袋 stands still and the coins fly to it
        self.assertEqual(share(-60, hero="袋袋"), share(0, hero="袋袋"))

    def test_monsters_slowed_past_a_standstill_still_move(self):
        """At most five 早点睡 can be bought, each making enemies 20% slower."""
        self.assertEqual(self.grit("阿工", 7, -40, -100), self.grit("阿工", 7, 0))

    def test_extra_speed_only_helps_against_chargers(self):
        """In a real run 阿工 at speed 65 still took 6 and 11 hits from the bosses of waves 7 and 10,
        and fewer only in the two waves with spiked enemies.
        """
        self.assertEqual(self.grit("阿工", 7, 65), self.grit("阿工", 7, 0))
        self.assertGreater(self.grit("阿工", 8, 65), 1.3 * self.grit("阿工", 8, 0))

    def test_faster_monsters_are_as_bad_as_slower_legs(self):
        self.assertLess(self.grit("妮可", 7, 0, 40), self.grit("妮可", 7, 0))
        purse = Purse(Plan("妮可", 5), life=30)
        purse.take(item("海苔蜂蜜"), coins(9))
        self.assertEqual((purse.current("怪物速度"), purse.current("速度")), (25, 0))

    def test_standing_still_takes_more_hits_from_the_boss(self):
        """In a real run 袋袋 stood still and took 10 hits from the boss of wave 4 in 17 seconds, too
        much for 58 health and -8 armor. Characters who dodge take about three in that wave.
        """
        bag, walker = (Purse(Plan(hero, 5), wave=3, life=41, stats={"攻击速度": 60, "暴击率": 60, "远程伤害": 8, "弹道数量": 4}) for hero in ("袋袋", "阿工"))
        self.assertGreater(strategy._forecast(bag, 4).hits, 3 * strategy._forecast(walker, 4).hits)
        self.assertGreater(value(item("玫瑰矿泉水"), bag), 1.2 * value(item("玫瑰矿泉水"), walker))

    def test_standing_still_needs_no_legs(self):
        self.assertEqual(self.grit("袋袋", 7, -40), self.grit("袋袋", 7, 0))

    def test_companions_that_ram_expose_the_hero(self):
        """橙橙 dodges, but its companions must touch enemies to hit them. With 4 companions and 31
        health on difficulty 5 of a real run, wave 5 took more than its whole health.
        """
        purse = Purse(Plan("橙橙", 5), wave=4, life=31, stats={"速度": 70, "幸运": 16, "工资": 51, "暴击率": 17, "攻击速度": -50, "护甲": -3})
        purse.team.update({"智造体": 2, "电视头": 1})
        self.assertLess(exp(strategy._alive(purse, 5)), 0.6)

    def test_healing_is_wasted_on_heroes_who_are_seldom_hurt(self):
        """In real runs characters who do not shoot are hurt over 60% of the time and use nearly all
        hearts and regeneration, while those who dodge are mostly at full health, where healing
        is wasted.
        """
        def lives(hero, regen):
            purse = Purse(Plan(hero, 5), wave=4, life=30, stats={"生命恢复": regen})
            return strategy._forecast(purse, 5).lives

        self.assertGreater(lives("安比", 5) / lives("安比", 0), lives("阿工", 5) / lives("阿工", 0))
        self.assertGreater(lives("安比", 0), lives("阿工", 0))

    def test_monster_speed_follows_the_hero_and_the_goods(self):
        pot = Purse(Plan("大壶", 5), wave=3, life=40)
        self.assertAlmostEqual(pot.haste, 1.15)
        # Only enemies that are hit slow down, not the whole field
        pot.take(mate("迷彩菇"), coins(34))
        self.assertAlmostEqual(pot.haste, 1.15)
        pot.take(item("早点睡"), coins(22))
        self.assertAlmostEqual(pot.haste, 0.95)

    def test_alarm_drains_its_owner(self):
        """The 闹钟 costs 1 health per second, which is deadly at low health; 大壶 gains regeneration
        when hurt and profits from it once it has enough health.
        """
        def lives(hero, life, alarm):
            purse = Purse(Plan(hero, 5), wave=4, life=life)
            purse.owned["寂静闹钟"] = alarm
            return strategy._forecast(purse, 5).lives

        self.assertLess(lives("老顽童", 25, 1), lives("老顽童", 25, 0) / 3)
        self.assertEqual(value(item("寂静闹钟"), Purse(Plan("老顽童", 5), wave=1, life=14)), 0)
        self.assertGreater(lives("大壶", 60, 1) / lives("大壶", 60, 0), lives("阿工", 60, 1) / lives("阿工", 60, 0))

    def test_dodging_keeps_the_extra_shots_of_billy(self):
        """比利's two extra bullets are lost only when hurt, not when dodging."""
        def edge(hero):
            nimble, slow = (Purse(Plan(hero, 5), wave=4, life=30, stats={"闪避": dodge}) for dodge in (50, 0))
            return strategy._forecast(nimble, 5).damage / strategy._forecast(slow, 5).damage

        self.assertGreater(edge("比利"), 1.1)
        self.assertAlmostEqual(edge("阿工"), 1)

    def test_heroes_who_dodge_without_firing_are_not_mobbed(self):
        """One real run each of 橙橙 and 安比 on difficulty 5: what each shop sold them, the panel on
        leaving and the hits taken in the next wave. Not shooting still means dodging, so they
        must not get the extra for ramming.
        """
        orange = (
            ("果恋 运动员", 3.2, {"生命": 31, "暴击率": 5, "速度": 40, "幸运": 4, "攻击速度": -50, "工资": -12}),
            ("谦卑 抹茶蜂蜜 智造体 果恋", 4.0, {"生命": 54, "生命恢复": 5, "暴击率": 5, "速度": 50, "寻宝": 15, "幸运": 8, "攻击速度": -50, "工资": -19}),
            ("尖帽巫 午后惊醒", 4.9, {"生命": 54, "生命恢复": 5, "暴击率": 11, "速度": 60, "近程伤害": 2, "寻宝": 15, "幸运": 12, "攻击速度": -50, "工资": -24}),
            ("酋长 果恋 果恋", 7.9, {"生命": 74, "生命恢复": 5, "暴击率": 36, "速度": 70, "近程伤害": 2, "寻宝": 15, "幸运": 16, "攻击速度": -40, "工资": -33}),
        )
        anby = (
            ("午夜狂歌 怪草园 午夜狂歌 运动员", 1.9, {"生命": 10, "碰撞伤害": 8, "暴击率": 5, "速度": -10, "幸运": 6, "闪避": 30, "工资": -10}),
            ("怪草园 果恋 怪草园", 4.8, {"生命": 15, "碰撞伤害": 8, "暴击率": 5, "速度": -10, "幸运": 15, "闪避": 48, "工资": -12}),
            ("运动员 尖刺瑜伽球", 2.7, {"生命": 15, "碰撞伤害": 10, "暴击率": 5, "速度": 0, "护甲": 6, "幸运": 18, "闪避": 50, "工资": -17}),
            ("", 5.0, {"生命": 15, "碰撞伤害": 10, "暴击率": 5, "速度": 0, "护甲": 6, "幸运": 21, "闪避": 52, "工资": -17}),
            ("酋长 清柠山泉 果恋", 3.2, {"生命": 20, "碰撞伤害": 10, "暴击率": 30, "速度": 0, "护甲": 6, "远程伤害": 3, "幸运": 24, "闪避": 54, "攻击速度": 10, "工资": -24}),
            ("恐惧 橙悦 桃子海 果恋 羽毛笔", 7.9, {"生命": 23, "生命恢复": 2, "碰撞伤害": 10, "暴击率": 30, "速度": 0, "护甲": 6, "远程伤害": 3, "幸运": 42, "闪避": 56, "攻击速度": 10, "工资": -26}),
        )
        # Stats not listed are 0
        blank = {"弹道数量": 1, "分数倍率": 100} | dict.fromkeys(
            ("生命恢复", "碰撞伤害", "攻击范围", "暴击率", "速度", "护甲", "近程伤害", "远程伤害", "额外伤害", "寻宝", "幸运", "闪避", "攻击速度", "工资"), 0)
        taken = expected = 0
        for hero, waves in (("橙橙", orange), ("安比", anby)):
            purse = Purse(Plan(hero, 5), life=10, stats=dict(blank))
            taken += sum(hits for _, hits, _ in waves)
            for shop, (bought, _, panel) in enumerate(waves, 1):
                purse.wave = shop
                for name in bought.split():
                    purse.take(mate(name) if name in MATES else item(name), coins(0))
                purse.read(blank | panel)
                expected += strategy._forecast(purse, shop + 1).hits
        # Hits in a single wave are luck; only ten waves together are reliable
        self.assertLess(abs(log(expected / taken)), log(1.5))

    def test_survival_never_improves_by_losing_health_or_taking_more_hits(self):
        grid = [0.05 * 1.3 ** k for k in range(36)]
        for vary in (0.25, 0.6, 1.3):
            odds = np.array([[strategy._outlast(lives, hits, vary) for hits in grid] for lives in grid])
            self.assertTrue((np.diff(odds, axis=0) >= -1e-9).all())
            self.assertTrue((np.diff(odds, axis=1) <= 1e-9).all())

    def test_survival_matches_random_hits_of_random_weight(self):
        rng = np.random.default_rng(1)
        for lives, hits in ((5, 3), (20, 18), (1.4, 13), (8, 0.5)):
            scale = 2 + 0.25 * hits
            self.assertAlmostEqual(exp(strategy._outlast(lives, hits, 0.25)), (rng.gamma(hits / scale, scale, 200_000) < lives).mean(), delta=0.004)

    def test_firepower_alone_does_not_keep_a_frail_hero_alive(self):
        """Entering wave 7 of a real run, 猫又 had 3.8 times the required damage and could take 4.7
        hits, and fell in 25 seconds. Doubling the damage again is worth less than taking a few
        more hits.
        """
        def alive(damage, lives, hero="猫又"):
            purse = Purse(Plan(hero, 5), wave=6, life=47)
            now = strategy.Strength(damage * strategy.NEED[6] * strategy.TOUGHNESS[5], lives, 0.76, 2)
            with patch.object(strategy, "strength", return_value=now):
                return exp(strategy._alive(purse, 7))

        self.assertLess(alive(3.8, 4.7), 0.9)
        self.assertGreater(alive(3.8, 9.4), alive(7.6, 4.7))
        # 卡牌皇后 never trades health for coins, so with enough damage it really takes fewer hits
        self.assertGreater(alive(3.8, 4.7, "卡牌皇后"), 0.95)

    def test_certain_death_ranks_below_any_slim_chance(self):
        """Losing more to the 闹钟 than is healed is certain death. When only a few hits can be taken
        the chance is small too, but less health must always be worse and not suddenly better
        below zero.
        """
        odds = []
        for lives in (3, 1, 0.3, 0.05, 0.001, -0.001, -0.3, -3):
            with patch.object(strategy, "_forecast", return_value=strategy.Odds(0.2, lives, 80, 1)):
                odds.append(strategy._alive(Purse(Plan("大壶", 5), wave=9, life=20), 10))
        self.assertEqual(odds, sorted(odds, reverse=True))

    def test_a_doomed_hero_does_not_sell_health_for_nothing(self):
        """Selling health from 19 down to 2 for 谦卑 that brings no benefit must not raise the
        estimated chance.
        """
        purse = Purse(Plan("阿工", 5), wave=9, life=19)
        price, humble = Price("生命", 17, True), item("谦卑")
        poorer = purse.copy()
        poorer.take(humble, price)
        self.assertEqual(poorer.life, 2)
        self.assertLess(strategy._alive(poorer, 10), strategy._alive(purse, 10))
        self.assertEqual(pick([Offer(0, price, humble)], purse, FREE), [])

    def test_thin_health_is_a_gamble_even_on_easy_waves(self):
        """In real runs 比利 fell in wave 3 and 大壶 in wave 5 with 8 health each; even waves with less
        than one hit on average can have several in a row.
        """
        thin, stout = (strategy._alive(Purse(Plan("大壶", 5), wave=4, life=life, stats={"攻击速度": 20, "暴击率": 35, "弹道数量": 4}), 5) for life in (8, 25))
        self.assertLess(exp(thin), 0.9)
        self.assertGreater(exp(stout), exp(thin) + 0.1)

    def test_hopeless_damage_has_nothing_more_to_lose(self):
        """Real waves with less than 30% of the required damage did not cost more health than those
        with 30 to 40%.
        """
        def alive(speed):
            return strategy._alive(Purse(Plan("滑滑", 5), wave=6, life=60, stats={"额外伤害": -80, "攻击速度": speed}), 7)

        self.assertLess(alive(20) - alive(0), 0.1)

    def test_selling_speed_for_damage_is_refused_when_damage_is_enough(self):
        purse = Purse(Plan("妮可", 5), wave=6, life=44, stats={"速度": -20, "攻击速度": 45, "暴击率": 60, "额外伤害": 80, "弹道数量": 5})
        self.assertEqual(value(item("晚睡早起"), purse), 0)


class TraitTest(unittest.TestCase):
    """The character's traits must count in the value of items."""

    def test_speed_turns_into_dodge_and_critical(self):
        purse = Purse(Plan("凝视汪", 5), life=40)
        purse.gain("速度", 20)
        self.assertEqual((purse.current("闪避"), purse.current("暴击率")), (20, 20))

    def test_king_shares_his_own_bonuses_with_companions(self):
        king, worker = (Purse(Plan(hero, 5), life=40) for hero in ("卡牌国王", "阿工"))
        for purse in (king, worker):
            purse.take(item("鲨鱼纽扣"), coins(10))
        self.assertGreater(king.shared["攻击速度"], worker.shared["攻击速度"])

    def test_wanderer_absorbs_companions_instead_of_fielding_them(self):
        purse = Purse(Plan("斗笠客", 5), life=40, stats={"额外伤害": 100})
        before = strength(purse, 2).damage
        purse.take(mate("学生"), coins(35))
        self.assertGreater(strength(purse, 2).damage, before / 2)
        self.assertEqual(purse.current("弹道"), 1 + 3)
        self.assertEqual(purse.current("工资"), 0)

    def test_box_shell_trades_ranged_damage_for_melee_late_in_a_wave(self):
        """25 s into the battle, each point of the team's ranged damage becomes 4 melee damage."""
        def damage(name, seconds):
            purse = Purse(Plan("盒壳", 5), wave=8, life=40, stats={"远程伤害": 15, "近程伤害": -10})
            purse.team, purse.shared["远程伤害"] = Counter({name: 6}), 15
            with patch.object(strategy, "SECONDS", (seconds,) * 12):
                return strength(purse, 9).damage

        # The character and ranged companions lose, melee companions gain
        self.assertGreater(damage("猛力士", 45), 1.2 * damage("猛力士", 25))
        self.assertLess(damage("电视头", 45), 0.8 * damage("电视头", 25))

    def test_a_box_shell_that_goes_limp_halfway_is_hit_accordingly(self):
        """Hits are inversely proportional to damage per second: 100 in the first half and 25 in the
        second take as many hits as a constant 40, not 62.5.
        """
        halves = [strategy.Strength(damage, 10, 1, 2) for damage in (100, 25)]
        with patch.object(strategy, "SECONDS", (50,) * 12), patch.object(strategy, "_strength", side_effect=halves):
            self.assertAlmostEqual(strength(Purse(Plan("盒壳", 5), wave=4, life=40), 5).damage, 40)

    def test_porcelain_and_professor_profit_from_their_bonds(self):
        doll = Purse(Plan("瓷偶", 5), wave=3, life=30)
        before = doll.expected("生命恢复")
        doll.take(mate("牛角族"), coins(28))
        # It exists only in battle, and rereading the panel on leaving a shop must not forget it
        doll.read({"生命": 30, "生命恢复": 0})
        self.assertEqual(doll.expected("生命恢复") - before, 2.5)
        professor = Purse(Plan("老顽童", 5), wave=3, life=30, stats={"幸运": 60})
        rivals = [professor.copy() for _ in range(2)]
        for purse, name in zip(rivals, ("迷彩菇", "学生")):
            purse.team[name] += 1
        self.assertGreater(strength(rivals[0], 4).damage, strength(rivals[1], 4).damage)

    def test_scale_drinks_cost_armor_and_call_more_monsters(self):
        purse = Purse(Plan("赤鳞", 5), wave=3, life=40, gold=50)
        calm = strategy._forecast(purse, 5).damage
        before = strategy._forecast(purse, 4).damage
        purse.take(item("午后惊醒"), coins(10))
        self.assertEqual((purse.life, purse.gold), (41, 50 - 10 + 4))
        self.assertLess(strategy._forecast(purse, 4).damage / before, strategy._forecast(purse, 5).damage / calm)

    def test_a_yoga_ball_brings_purple_a_spike_ball(self):
        purple, worker = (Purse(Plan(hero, 5), wave=3, life=40) for hero in ("紫紫", "阿工"))
        count = purple.companions, worker.companions
        for purse in (purple, worker):
            purse.take(item("尖刺瑜伽球"), coins(20))
        self.assertEqual((purple.companions, worker.companions), (count[0] + 1, count[1]))

    def test_bosses_drop_most_coins_only_when_they_fall(self):
        """铠壳 deals damage only by collecting coins, and in boss waves most coins come after the
        boss has fallen.
        """
        shell = Purse(Plan("铠壳", 5), wave=8, life=80, stats={"碰撞伤害": 36})
        shell.team.clear()
        self.assertLess(strength(shell, 10).damage, 0.6 * strength(shell, 9).damage)

    def test_money_is_useless_in_the_last_wave(self):
        paying = lambda hero, wave, focus=(), **owned: strategy.Purse(Plan(hero, 5, focus), wave=wave, stats=PANEL, owned=Counter(owned)).paying
        self.assertTrue(paying("卡牌皇后", 8))
        self.assertFalse(paying("卡牌皇后", 9))
        # With an endless signpost it plays until wave 12, with a shop after wave 10
        self.assertTrue(paying("卡牌皇后", 9, 无限路牌=1))
        self.assertTrue(paying("猫又", 9, ("富可敌国",)))
        # 铠壳 fights entirely by collecting coins. For others it is not worth getting hit even with
        # an item that does this: in a real run 皇后 with 恐惧 and 4 health left fell in wave 10
        self.assertTrue(paying("铠壳", 9))
        self.assertFalse(paying("卡牌皇后", 9, 恐惧=1))

    def test_queen_has_one_life_for_the_whole_game(self):
        """Each hit takes a little health for good; the panel says "8|8", which is read as 818."""
        queen = Purse(Plan("卡牌皇后", 5), wave=3, life=8)
        queen.read(PANEL | {"生命": 818, "闪避": 16})
        self.assertEqual((queen.life, queen.current("闪避")), (8, 16))
        # Others refill every wave and have better odds in wave 9 than against the boss of wave 7;
        # this one continues with whatever health is left
        worker = Purse(Plan("阿工", 5), wave=3, life=30)
        self.assertGreater(strategy._alive(worker, 9), strategy._alive(worker, 7))
        left = [strategy._alive(queen, wave) for wave in range(4, 11)]
        self.assertEqual(left, sorted(left, reverse=True))
        self.assertGreater(queen.rest, Purse(Plan("卡牌皇后", 5), wave=8).rest)
        self.assertEqual(Purse(Plan("卡牌皇后", 5), wave=9).rest, 0)
        self.assertIsNone(Purse(Plan("阿工", 5)).rest)

    def test_wanderer_heals_on_every_kill_after_absorbing_the_peach(self):
        """For others 迷桃 only covers what it kills itself, while with 斗笠客 every enemy counts as its
        own kill.
        """
        def gain(hero):
            purse = Purse(Plan(hero, 5), wave=5, life=40)
            before = strength(purse, 6).lives
            purse.take(mate("迷桃"), coins(26))
            return strength(purse, 6).lives / before

        self.assertGreater(gain("斗笠客") - 1, 3 * (gain("阿工") - 1))

    def test_billy_companions_shoot_only_when_he_crits(self):
        """比利's companions do not attack by themselves but have a 50% chance to shoot when it lands
        a critical hit; the 猎魔人 follows the character's fire anyway.
        """
        def damage(name, critical):
            purse = Purse(Plan("比利", 5), wave=3, life=30, stats={"暴击率": critical})
            purse.team[name] = 1
            return strength(purse, 4).damage

        self.assertEqual(damage("学生", 0), damage("赌徒", 0))
        self.assertGreater(damage("猎魔人", 0), damage("赌徒", 0))
        self.assertGreater(damage("学生", 100), damage("赌徒", 100))

    def test_trait_multipliers_apply_to_losses_too(self):
        """瓷偶 has a health regeneration modifier of +150%, so the -2 of 毛线手套 becomes -5; its armor
        modifier of -50% halves losses too. Health paid at the altar is not a stat change.
        """
        doll = Purse(Plan("瓷偶", 5), life=40)
        doll.take(item("毛线手套"), coins(9))
        self.assertEqual(doll.current("生命恢复"), -5)
        doll.gain("护甲", -4)
        self.assertEqual(doll.current("护甲"), -2)
        orange = Purse(Plan("橙橙", 5), life=40)
        orange.take(item("凝视"), Price("生命", 6, True))
        self.assertEqual(orange.life, 34)

    def test_chests_feed_the_glutton(self):
        """Each chest gives 阿吞 1 health, and more treasure hunting opens more of them."""
        poor, rich = (Purse(Plan("阿吞", 5), wave=2, life=30, stats={"寻宝": treasure}) for treasure in (0, 100))
        self.assertAlmostEqual(rich.boxes(4), 2 * poor.boxes(4))
        self.assertGreater(strategy._forecast(rich, 6).lives, strategy._forecast(poor, 6).lives + 1)

    def test_battle_start_gifts_pile_up_wave_after_wave(self):
        """After 卡牌皇后 bought 贪婪 in a real run, bonus damage on the panel grew by wave as 0, 5, 10,
        15, 20 instead of a single 5.
        """
        queen = Purse(Plan("卡牌皇后", 5), wave=3, life=12, stats={"额外伤害": 0, "寻宝": 0})
        queen.take(item("贪婪"), Price("蛋", 0, True))
        seen = [queen.current("额外伤害")]
        for wave in (4, 5, 6, 7):
            queen.fought(wave)
            seen.append(queen.current("额外伤害"))
        self.assertEqual(seen, [0, 5, 10, 15, 20])
        self.assertEqual(queen.wave, 7)

    def test_companions_that_count_heads_get_stronger_together(self):
        """Princess card: 「战斗中，每有1名王子，此旅伴……」, so more princes make princesses stronger."""
        def damage(**team: int) -> float:
            purse = Purse(Plan("阿工", 5), wave=5, life=40, stats={"暴击率": 5, "寻宝": 0})
            purse.team.clear()
            purse.team.update(team)
            return strength(purse, 6).damage

        self.assertGreater(damage(公主=1, 王子=2) - damage(王子=2), damage(公主=1) - damage())

    def test_the_fox_grows_with_every_restock(self):
        """Card of 眯眼狐: 「商店刷新时，此旅伴+5%伤害」. Earlier ones have trained more, so later ones are averaged
        in.
        """
        purse = Purse(Plan("阿工", 5), wave=3, life=30, stats={"暴击率": 5, "寻宝": 0})
        purse.team["眯眼狐"] = 1
        before = strength(purse, 4).damage
        for _ in range(4):
            purse.roll(3, "商店")
        self.assertEqual(purse.drilling("眯眼狐", False, 0), 20)
        self.assertGreater(strength(purse, 4).damage, before)

    def test_the_wanderer_has_his_own_companion_prices(self):
        """Price tags of 斗笠客 in 25 shops of real runs: companions have their own base prices, 迷桃 35
        and 鼓舞兔 14.
        """
        stock = {card.name: base for card, _, base, _ in strategy._stock("斗笠客", 10, False) if card.companion}
        self.assertEqual((stock["迷桃"], stock["鼓舞兔"]), (35, 14))

    def test_faster_monsters_catch_the_glutton(self):
        """Enemies of 阿吞 are 30% faster. Both real runs on difficulty 5 were overrun within the
        first three waves.
        """
        glutton, worker = (strength(Purse(Plan(hero, 5), life=18), 2).exposure for hero in ("阿吞", "阿工"))
        self.assertGreater(glutton, 1.2 * worker)

    def test_a_weak_companion_never_weakens_the_squad(self):
        """铃 brings 沃尔特. With the old average per head, weak companions lowered the damage per
        second, and one real run bought only one and fell in wave 6.
        """
        bell = Purse(Plan("铃", 5), wave=2, life=21)
        alone = strength(bell, 3).damage
        for name in ("眯眼狐", "丛林人", "小白菜", "少女"):
            joined = bell.copy()
            joined.take(mate(name), coins(0))
            self.assertGreater(strength(joined, 3).damage, alone, name)

    def test_equal_companions_pull_together_as_measured(self):
        """137 real waves: nine companions of similar strength together equal a bit over five of
        them.
        """
        def squad(count: int) -> float:
            purse = Purse(Plan("阿工", 5), wave=5, life=40, stats={"暴击率": 5})
            purse.team.clear()
            # 丛林人 and 公主 cannot be used to measure this, since they get stronger in numbers by
            # themselves
            purse.team["牛角族"] = count
            # Divide out the character's own share and the discount for not covering every side
            lonely = purse.copy()
            lonely.team.clear()
            return strength(purse, 6).damage / (1 - 0.5 * 0.55 ** count) - strength(lonely, 6).damage / 0.5

        self.assertAlmostEqual(squad(4) / squad(1), 2, delta=0.1)

    def test_piercing_given_to_one_bond_adds_to_its_damage(self):
        """灰法师 has the bond 神秘符咒 itself, so the pierce of its two levels applies to it, while
        companions without that bond are not affected.
        """
        for name, helped in (("灰法师", True), ("铁剑士", False)):
            with self.subTest(name):
                purse = Purse(Plan("铃", 5), wave=4, life=60)
                purse.team.clear()
                purse.senior.clear()
                purse.senior[name] = 1
                plain = strength(purse, 5).damage
                purse.banded[("神秘符咒",), "穿透"] = 100
                (self.assertGreater if helped else self.assertEqual)(strength(purse, 5).damage, plain)

    def test_bell_faces_a_growing_horde(self):
        self.assertGreater(prod(BUILDS["铃"].foes(9)), 1.8 * prod(BUILDS["铃"].foes(1)))

    def test_leftover_gold_is_lost_on_the_blood_hero(self):
        """When a battle starts, 紫紫's coins become as many as its health, so anything left over is
        wasted.
        """
        def extra(hero: str) -> float:
            broke, rich = (Purse(Plan(hero, 5), wave=3, life=40, gold=gold) for gold in (0, 200))
            # Discount cards are worth more with money at hand
            for purse in (broke, rich):
                purse.owned["绿色表格"] = 1
            return strategy._income(rich) - strategy._income(broke)

        self.assertEqual(extra("紫紫"), 0)
        self.assertGreater(extra("阿工"), 0)

    def test_companions_strengthen_the_ice_hero(self):
        purse = Purse(Plan("冰宝", 5), life=40)
        purse.take(mate("运动员"), coins(24))
        self.assertEqual((purse.current("额外伤害"), purse.current("工资")), (25, 0))

    def test_running_speed_of_the_ice_hero_is_already_on_the_panel(self):
        """In a real run 冰宝's panel said 40 without any attack speed items. Adding it again would
        treat 60 as the cap and make later attack speed items worthless.
        """
        slow, fast = (strength(Purse(Plan("冰宝", 5), wave=5, life=40, stats={"攻击速度": speed}), 6).damage for speed in (60, 90))
        self.assertGreater(fast, 1.2 * slow)

    def test_everything_is_cheaper_for_the_bag(self):
        """袋袋's 桃子海, 8 coins for others after wave 1, sold for 5 in a real run, and 12 after wave 3."""
        for wave, price in ((1, 5), (3, 12)):
            purse = Purse(Plan("袋袋", 5), wave=wave)
            self.assertEqual(round(ITEMS["桃子海"].price * (purse.inflation - purse.markdown)), price)

    def test_full_discount_stops_adding_value_to_cash(self):
        # With only two cards bought, the refresh forecast tries out a third.
        bag = Purse(Plan("袋袋", 5), life=17, gold=50)
        bag.owned["绿色表格"] = 2
        self.assertTrue(isfinite(look_ahead(bag, "商店", 1, 10, 1).profit))
        bag.take(item("绿色表格"), coins(16))
        self.assertEqual(bag.markdown, bag.inflation)
        income = strategy._income(bag)
        bag.gold = 0
        self.assertEqual(strategy._income(bag), income)
        # Everything is free, so it can be taken without any money
        self.assertGreater(look_ahead(bag, "商店", 0, 10, 1).profit, 0)
        goods = strategy.prospects(bag, "商店")
        self.assertTrue(goods)
        self.assertEqual({good.price.amount for good in goods}, {0})

    def test_running_earns_gold(self):
        shoes = item("维C浪潮")
        self.assertGreater(value(shoes, Purse(Plan("猫又", 5), life=40)), value(shoes, Purse(Plan("阿工", 5), life=40)))

    def test_refreshing_raises_wage_and_luck(self):
        """After wave 4 of a real run the refresh price rose from 9 to 15 with two free ones in
        between, and luck grew by 39 in total, including 3 from automatic growth.
        """
        purse = Purse(Plan("妮可", 5), life=40)
        for posted in range(9, 16):
            purse.roll(posted, "商店")
        self.assertAlmostEqual(purse.current("幸运"), 39 - 3, delta=2)
        self.assertEqual(purse.current("工资"), purse.current("幸运"))

    def test_altar_refreshes_raise_less_per_coin(self):
        shop, altar = (Purse(Plan("妮可", 5), life=40) for _ in range(2))
        shop.roll(20, "商店")
        altar.roll(20, "祭坛")
        self.assertLess(altar.current("工资"), shop.current("工资"))

    def test_free_refresh_still_raises_wage(self):
        purse = Purse(Plan("妮可", 5), wave=3, gold=30, life=25)
        good = [(item(name), coins(4)) for name in ("禁止果恋", "费电吹风机", "旧靶子")]
        shop = Stall(purse, [good, [(item("平和水"), coins(300))] * 3], fee=30)
        shop_around(shop, purse, log=Mock())
        self.assertEqual(shop.paid, [0])
        self.assertAlmostEqual(purse.current("工资"), -8 + 0.45 * 30)

    def test_growing_wage_makes_the_wage_plectrum_worth_buying_early(self):
        """After wave 3 of a real run wages were only 2, a 故障拨片 for 6 coins was valued at 0, and it
        never came up again.
        """
        purse = Purse(Plan("妮可", 5), wave=3, life=31, stats={"工资": 2})
        self.assertGreater(value(item("故障拨片"), purse), 6)


class ShelfTest(unittest.TestCase):
    """What to expect on the shelves, recorded item by item in real runs."""

    @staticmethod
    def share(purse: Purse, wanted, kind: str = "商店") -> float:
        """Share of the items in a batch that meet a condition."""
        goods = {card.name: chance for card, _, _, chance in strategy._stock(purse.plan.hero, round(purse.current("幸运")), kind == "祭坛") if not card.companion}
        return sum(chance for name, chance in goods.items() if wanted(ITEMS[name])) / sum(goods.values())

    def test_negative_luck_leaves_only_plain_goods(self):
        """All 55 items seen in real runs with negative luck were level 1, while in runs with high
        luck most in the same wave were level 2 or higher.
        """
        unlucky, lucky = (Purse(Plan("妮可", 5), wave=3, stats={"幸运": luck}) for luck in (-10, 40))
        self.assertEqual(self.share(unlucky, lambda product: product.tier > 1), 0)
        self.assertGreater(self.share(lucky, lambda product: product.tier > 1), 0.6)

    def test_goods_that_cannot_appear_are_not_expected(self):
        """With negative luck everything is level 1, so nobody should save money for the level 4
        宇宙硬币.
        """
        purse = Purse(Plan("比利", 5), wave=3, life=40, gold=39, stats={"幸运": -5, "工资": -5, "暴击率": 5})
        goods = strategy.prospects(purse, "商店")
        self.assertTrue(goods)
        self.assertTrue(all(good.chance > 0 for good in goods))
        self.assertNotIn(ITEMS["宇宙硬币"].price, {round(good.price.amount / (purse.inflation - purse.markdown)) for good in goods})
        self.assertGreater(look_ahead(purse, "商店", 19, 3, 19).profit, 0)

    def test_giving_up_luck_early_costs_the_later_shelves(self):
        purse = Purse(Plan("妮可", 5), wave=1, life=20, stats={"幸运": 7})
        self.assertLess(value(item("荒草园"), purse), 0.6 * value(item("荒草园", "主角+8%闪避"), purse))

    def test_retired_hero_only_sees_her_own_blood_offers(self):
        blood = {card.name for card, currency, _, _ in strategy._stock("妮可", 0, True) if currency == "生命"} - {strategy.ENDLESS}
        self.assertTrue(blood)
        self.assertEqual({ITEMS[name].only_hero for name in blood}, {"妮可"})

    def test_common_companions_are_expected_more_often(self):
        """In 161 sightings 妮可 got 运动员 30 times and 猎魔人 once in real runs."""
        chances = {card.name: chance for card, _, _, chance in strategy._stock("妮可", 0, False) if card.companion}
        self.assertGreater(chances["运动员"], 5 * chances["猎魔人"])

    def test_monsters_only_pay_when_they_die(self):
        """Real runs on difficulty 5: 12 boss waves below 70% of the required damage collected 44%
        on average, 12 above it 59%; of the normal waves from wave 5 on, 10 below 70% collected
        72% and 24 above it 95%.
        """
        def share(wave: int, damage: float) -> float:
            with patch.object(strategy, "_forecast", return_value=strategy.Odds(damage, 5, 5, 2)):
                return strategy._loot(Purse(Plan("阿工", 5), wave=wave - 1), wave)

        for wave, damage, seen in ((4, 0.52, 0.44), (4, 1.26, 0.59), (6, 0.5, 0.72), (6, 1.55, 0.95)):
            self.assertAlmostEqual(share(wave, damage), seen, delta=0.1)


class ShoppingTest(unittest.TestCase):
    def test_pair_of_cheap_goods_beats_one_expensive_item(self):
        purse = Purse(Plan("阿工", 3), gold=25, life=25)
        offers = [Offer(0, coins(25), item("氧泡")), Offer(1, coins(10), item("鲨鱼纽扣")), Offer(2, coins(15), item("清柠山泉"))]
        self.assertCountEqual(pick(offers, purse, FREE), offers[1:])

    def test_spends_scarce_eggs_on_the_better_offer(self):
        purse = Purse(Plan("阿工", 3), wave=5, life=30, eggs=3)
        egg = Price("蛋", 3, True)
        offers = [Offer(0, egg, item("狂热颜料")), Offer(1, egg, item("厨师帽"))]
        self.assertEqual(pick(offers, purse, FREE), offers[1:])

    def test_never_pays_with_its_last_life(self):
        """Buy the same good item if 2 health is left after paying, but not if only 1 is left."""
        purse = Purse(Plan("阿工", 5), wave=2, life=10)
        for cost, wanted in ((8, True), (9, False), (10, False)):
            offer = Offer(0, Price("生命", cost, True), item("平和水"))
            self.assertEqual(pick([offer], purse, FREE), [offer] * wanted, cost)

    def test_life_from_a_purchase_cannot_pay_for_it(self):
        """The 昂贵水果 raises health after buying, but the last point must still be left when paying."""
        purse = Purse(Plan("阿工", 5), life=10)
        for cost, wanted in ((9, True), (10, False)):
            offer = Offer(0, Price("生命", cost, True), item("昂贵水果"))
            self.assertEqual(pick([offer], purse, FREE), [offer] * wanted, cost)

    def test_never_buys_out_the_stands_with_its_last_life(self):
        """Not even buying everything for a free refresh may bring health down to 1."""
        purse = Purse(Plan("妮可", 3, ("精打细算",)), wave=1, life=11, gold=20)
        self.assertEqual(pick([Offer(0, coins(2), item("涓流维C"))], purse, FREE, stocked=1, spare=50), [])

    def test_buys_out_the_stands_when_that_is_cheaper_than_refreshing(self):
        purse = Purse(Plan("阿工", 3), wave=5, gold=100, life=30)
        junk = [Offer(0, coins(5), item("午夜狂歌", "主角+4碰撞伤害"))]
        rates = FREE | {"金币": 0.2}
        self.assertEqual(pick(junk, purse, rates, stocked=1, spare=3), junk)
        self.assertEqual(pick(junk, purse, rates, stocked=1, spare=0), [])
        self.assertEqual(pick(junk, purse, rates, stocked=2, spare=3), [])

    def test_buying_out_is_only_known_to_help_in_the_shop(self):
        purse = Purse(Plan("阿工", 3), wave=5, gold=200, life=30, eggs=3)
        self.assertGreater(look_ahead(purse, "商店", 9, 10, 9).spare, 0)
        self.assertEqual(look_ahead(purse, "祭坛", 9, 10, 9).spare, 0)

    def test_does_not_burn_the_shop_money_on_altar_refreshes(self):
        purse = Purse(Plan("玉菜", 4), wave=8, gold=405, life=48, stats={"弹道数量": 8, "远程伤害": 10, "攻击速度": 54})
        shop = Stall(purse, [[(item("绝望"), Price("蛋", 5, True))] * 3 for _ in range(20)], fee=23, kind="祭坛")
        shop_around(shop, purse, log=Mock())
        self.assertGreater(shop.wallet["金币"], 405 / 2)

    def test_buys_affordable_goods_then_leaves(self):
        purse = Purse(Plan("阿工", 3), gold=17, life=20)
        shop = Stall(purse, [[(item("清柠山泉"), coins(10)), None, (item("平和水"), coins(90))]], fee=9)
        shop_around(shop, purse, log=Mock())
        self.assertEqual((shop.bought, shop.refreshes), (["清柠山泉"], 0))
        self.assertEqual(purse.owned["清柠山泉"], 1)

    def test_scarce_bargains_do_not_make_money_precious(self):
        """Cheap items with a purchase limit run out, so they must not set the value of every later
        coin, or nothing would ever seem worth buying now.
        """
        purse = Purse(Plan("比利", 5), wave=1, gold=57, life=10, stats={"暴击率": 18})
        goods = strategy.prospects(purse, "商店")
        endless = [good._replace(room=99) for good in goods]
        self.assertLess(strategy._later(purse, "商店", goods)["金币"], strategy._later(purse, "商店", endless)["金币"])

    def test_every_hero_spends_the_first_shops_on_staying_alive(self):
        """In the fourth version 比利 and 大壶 bought neither companions nor health in the first two
        shops of real runs, started with 8 health and fell in waves 3 and 5.
        """
        for hero in ("比利", "大壶", "瓷偶", "猫骑士", "阿吞", "安比"):
            purse = Purse(Plan(hero, 5), wave=1, gold=57, life=8)
            shelves = [[(item("羽毛笔"), coins(2)), (mate("运动员"), coins(24)), (item("苏打茶"), coins(9))], [(item("果恋"), coins(7)), (mate("鼓舞兔"), coins(24)), None]]
            shop = Stall(purse, shelves, fee=1)
            shop_around(shop, purse, log=Mock())
            self.assertIn("果恋", shop.bought, hero)
            # 猫骑士 brings enough damage for the first waves. 比利 brings 公主, and further companions
            # shoot only half the time when it lands a critical hit, so companions are optional for
            # these two
            if hero not in ("猫骑士", "比利"):
                self.assertTrue({"运动员", "鼓舞兔"} & {*shop.bought}, hero)

    def test_empty_stands_are_refreshed_for_free(self):
        purse = Purse(Plan("阿工", 3), wave=3, gold=100, life=25)
        good = [(item(name), coins(10)) for name in ("鲨鱼纽扣", "清柠山泉", "射击靶")]
        shop = Stall(purse, [good, [(item("平和水"), coins(300))] * 3], fee=6)
        shop_around(shop, purse, log=Mock())
        self.assertCountEqual(shop.bought, ["鲨鱼纽扣", "清柠山泉", "射击靶"])
        self.assertEqual(shop.paid[0], 0)

    def test_last_shop_spends_instead_of_hoarding(self):
        purse = Purse(Plan("阿工", 3), wave=9, gold=700, life=60, stats={"攻击速度": 40, "远程伤害": 6})
        goods = [[(item(name), coins(90)) for name in ("清柠山泉", "鲨鱼纽扣", "果恋")] for _ in range(12)]
        shop = Stall(purse, goods, fee=13)
        shop_around(shop, purse, log=Mock())
        self.assertLess(shop.wallet["金币"], 90)

    def test_keeps_money_when_later_shops_will_use_it_better(self):
        purse = Purse(Plan("阿工", 3), wave=3, gold=60, life=25)
        shop = Stall(purse, [[(item("廉价吹风机"), coins(58)), None, None]], fee=60)
        shop_around(shop, purse, log=Mock())
        self.assertEqual(shop.bought, [])

    def test_refresh_limit(self):
        purse = Purse(Plan("阿工", 1), wave=3, gold=100_000, life=20)
        shop = Stall(purse, [[(item("平和水"), coins(10 ** 6))] * 3 for _ in range(40)], fee=0)
        shop_around(shop, purse, log=Mock())
        self.assertLessEqual(shop.refreshes, strategy.LIMIT)

    def test_purchase_limit(self):
        purse = Purse(Plan("阿工", 5), wave=9, gold=100_000, life=60, stats={"攻击速度": 30})
        names = ("清柠山泉", "果恋", "射击靶", "热咖啡", "玫瑰矿泉水", "遮阳帽", "怪草园", "午后惊醒")
        shop = Stall(purse, [[(item(names[(batch + stand) % 8]), coins(1)) for stand in range(3)] for batch in range(20)])
        shop_around(shop, purse, log=Mock())
        self.assertEqual(len(shop.bought), strategy.LIMIT)

    def test_special_run_puts_staying_alive_first(self):
        """In two real runs with special goals 妮可 spread its money over companions and bits of
        damage, and fell in waves 7 and 8 with twenty-odd health and speed -20.
        """
        purse = Purse(Plan("妮可", 3, (PARTY[15],)), wave=6, gold=120, life=27, stats={"速度": -20, "攻击速度": 40, "弹道数量": 4, "额外伤害": 56, "暴击率": 60, "远程伤害": 8})
        offers = [Offer(0, coins(100), item("玫瑰矿泉水")), Offer(1, coins(100), mate("运动员"))]
        self.assertEqual(pick(offers, purse, FREE), offers[:1])

    def test_money_goes_to_goals_once_the_run_counts_as_a_clear(self):
        """Falling in the endless waves counts as cleared, so shops after wave 10 only serve special
        goals.
        """
        stats = {"攻击速度": 60, "额外伤害": 90, "弹道数量": 4, "暴击率": 60, "远程伤害": 10}
        purse = Purse(Plan("妮可", 5, ("盆满钵满", PARTY[15])), wave=9, gold=120, life=27, stats=stats)
        purse.take(item(strategy.ENDLESS), Price("生命", 0, True))
        offers = [Offer(0, coins(100), item("玫瑰矿泉水")), Offer(1, coins(100), mate("运动员"))]
        self.assertEqual(pick(offers, purse, FREE), offers[:1])
        purse.wave = 10
        self.assertEqual(pick(offers, purse, FREE), offers[1:])

    def test_one_life_goal_gets_keener_as_it_gets_closer(self):
        """Not reaching 1 gives nothing, so the last points are worth more than the first, and money
        should be kept to refresh for items that lower health.
        """
        drink = item("桃子海")
        near, far = (value(drink, Purse(Plan("玉菜", 2, (ONE_LIFE,)), wave=4, life=life)) for life in (4, 20))
        self.assertGreater(near, 2 * far)
        purse = Purse(Plan("妮可", 2, (ONE_LIFE,)), wave=2, gold=40, life=14)
        shop = Stall(purse, [[(mate("运动员"), coins(30)), (item("热咖啡"), coins(10)), None], [(item("涓流维C"), coins(3)), (item("桃子湖"), coins(3)), None]], fee=5)
        shop_around(shop, purse, log=Mock())
        self.assertEqual(purse.life, 1)
        self.assertLessEqual({"涓流维C", "桃子湖"}, set(shop.bought))

    def test_does_not_refresh_an_altar_it_cannot_pay(self):
        """After wave 5 of a real run with only 7 health, every 好心 cost 8 or more, yet all 268 coins
        went into refreshing.
        """
        purse = Purse(Plan("玉菜", 2, (ONE_LIFE,)), wave=5, gold=280, life=7, eggs=1, stats={"弹道数量": 6})
        shop = Stall(purse, [[(item("求知"), Price("生命", 8, True))] * 3 for _ in range(20)], fee=16, kind="祭坛")
        shop_around(shop, purse, log=Mock())
        self.assertGreater(shop.wallet["金币"], 200)

    def test_one_life_goal_sheds_life_and_stops(self):
        purse = Purse(Plan("玉菜", 3, (ONE_LIFE,)), gold=30, life=3)
        shop = Stall(purse, [[(mate("小白菜"), coins(20)), (item("果恋"), coins(7)), None]])
        shop_around(shop, purse, log=Mock())
        self.assertEqual((shop.bought, purse.life, shop.refreshes), (["小白菜"], 1, 0))


class ClimbTest(unittest.TestCase):
    def test_reads_the_panel_before_the_first_purchase_after_a_wave(self):
        """Finishing a wave brings automatic growth, so buying by the panel from before the battle
        misjudges the shelves and special goals. The shop right after an altar need not read it
        again.
        """
        before, grown, bought = (PANEL | {"生命": 40, "幸运": luck} for luck in (47, 50, 62))
        seen = []
        with (
            patch.object(runner, "read_stats", side_effect=[before, grown, bought]) as read, patch.object(runner, "fighting", side_effect=[True, True]),
            patch.object(runner, "fight", return_value=False), patch.object(runner, "after_wave", side_effect=["商店", "结算"]), patch.object(runner, "expect"),
            patch.object(runner, "result", return_value=(True, 1)), patch.object(runner, "wave_number", return_value=1), patch.object(runner, "Shop") as shop,
            patch.object(runner, "shop_around", side_effect=lambda place, purse, log: seen.append((place.kind, purse.current("幸运"), read.call_count))),
        ):
            shop.return_value.kind = "祭坛"

            def leave():
                altar, shop.return_value.kind = shop.return_value.kind == "祭坛", "商店"
                return altar

            shop.return_value.leave.side_effect = leave
            runner.climb(Mock(), Mock(), Plan("阿工", 5), log=Mock())
        self.assertEqual(seen, [("祭坛", 50, 2), ("商店", 50, 2)])


class BuildTest(unittest.TestCase):
    def test_all_heroes_have_routes_with_known_names(self):
        self.assertEqual(set(BUILDS), set(HEROES))
        known = ITEMS.keys() | MATES.keys() | ALTAR_MATES.keys()
        for hero, build in BUILDS.items():
            with self.subTest(hero):
                self.assertFalse(set(build.core) & set(build.avoid))
                self.assertLessEqual({*build.avoid}, known)
                self.assertLessEqual({name.removesuffix("二级") for name in build.starter}, known)
                for name, (count, _) in build.core.items():
                    if name in ITEMS:
                        self.assertLessEqual(count, ITEMS[name].limit)
                    else:
                        self.assertIn(name, known | set(HEROES))

    def test_every_hero_finds_something_worth_buying(self):
        for hero in HEROES:
            for wave in (1, 4, 7):
                with self.subTest(hero, wave=wave):
                    purse = Purse(Plan(hero, 5), wave=wave, life=20 + 5 * wave, gold=100 * wave)
                    # Those who save for companions first use only the free refresh in the first
                    # shop
                    fee = 0 if BUILDS[hero].recruits and wave == 1 else 1
                    self.assertGreater(look_ahead(purse, "商店", fee, 10, 1).profit, 0)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from collections import Counter
import itertools
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from zzz_arcade.core.arcade import achievement_counter, goal_name
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.games.brigade import moves, pilot, runner, strategy
from zzz_arcade.games.brigade.card import Card, read_card
from zzz_arcade.games.brigade.field import GATE, Point, Scene, boss_life, boss_spot, field_of, fighting, health, player, rug_corner, scan
from zzz_arcade.games.brigade.moves import Floor
from zzz_arcade.games.brigade.goals import (
    ALL, CLEAR, DIFFICULTY, GIANT, GOLD, HEROES, MASTERY, ONE_LIFE, PARTY, SCORE, SPECIALIST, STAT, TITLE, UNLOCK, WAVE_12, Plan, schedule,
)
from zzz_arcade.games.brigade.shop import (
    EGG_BOX, GOLD_BOX, PANEL_FIRST, PANEL_LAST, PRICES, Blocked, Price, Shop, _signed, read_count, read_price, shop_kind,
)
from zzz_arcade.games.brigade.stances import Stance
from zzz_arcade.games.brigade.steering import CENTER, KEYS, MAGNET, SCROLL, Compass, choose

SHOTS_DIR = Path(__file__).parent / "testdata" / "brigade"


def load_shot(name: str) -> np.ndarray:
    return cv2.imdecode(np.fromfile(SHOTS_DIR / f"{name}.jpg", np.uint8), cv2.IMREAD_COLOR)


def full_screen(img: np.ndarray) -> np.ndarray:
    """Pastes pictures that contain only the battle area back into a full screen."""
    if img.shape[0] == 1080:
        return img
    full = np.zeros((1080, 1920, 3), np.uint8)
    field_of(full)[:] = img
    return full


class BrigadeGoalsTest(unittest.TestCase):
    def test_achievement_table_is_complete(self):
        self.assertEqual(len(ALL), 63)
        self.assertEqual(len(HEROES), 28)
        self.assertEqual(set(MASTERY), set(HEROES))
        self.assertLessEqual(set(CLEAR), set(HEROES))
        self.assertLessEqual(set(UNLOCK), set(HEROES))
        self.assertLessEqual(set(UNLOCK.values()) | set(SPECIALIST), ALL)
        self.assertLessEqual({hero for heroes in SPECIALIST.values() for hero in heroes}, set(HEROES))

    def test_every_goal_can_be_scheduled_on_its_own(self):
        for name in ALL:
            with self.subTest(name):
                self.assertIn(name, schedule({name}, Counter()).focus)

    def test_twelfth_wave_goes_along_with_a_clear_from_difficulty_three(self):
        """Falling in the endless waves counts as cleared too, so no extra run is needed."""
        self.assertEqual(schedule({WAVE_12}, Counter()).difficulty, 3)
        self.assertNotIn(WAVE_12, schedule({WAVE_12, DIFFICULTY[2]}, Counter()).focus)
        self.assertIn(WAVE_12, schedule({WAVE_12, *MASTERY.values()}, Counter()).focus)

    def test_shopping_goals_prefer_the_higher_income(self):
        self.assertEqual(schedule({GIANT}, Counter()).difficulty, 5)

    def test_opens_difficulties_one_by_one(self):
        pending = set(ALL)
        for level in range(2, 6):
            plan = schedule(pending, Counter())
            self.assertLessEqual(plan.difficulty, level)
            self.assertIn(DIFFICULTY[level], plan.focus)
            pending.remove(DIFFICULTY[level])

    def test_waits_for_the_hero_to_be_unlocked(self):
        # 玉菜 is available only after 阿工 has cleared once
        self.assertEqual(schedule({ONE_LIFE, "入睡"}, Counter()).focus, ("入睡",))
        self.assertEqual(schedule({ONE_LIFE}, Counter()), Plan("玉菜", 2, (ONE_LIFE,)))

    def test_chases_several_goals_in_one_run(self):
        plan = schedule({DIFFICULTY[5], MASTERY["凝视汪"], "弱点瞄准", "闪避大师"}, Counter())
        self.assertEqual((plan.hero, plan.difficulty), ("凝视汪", 5))
        self.assertEqual(set(plan.focus), {DIFFICULTY[5], MASTERY["凝视汪"], "弱点瞄准", "闪避大师"})

    def test_goals_that_wreck_a_run_are_not_mixed_with_clearing(self):
        for wrecking in (ONE_LIFE, "火力全开"):
            pending, focuses = {wrecking, *MASTERY.values()}, []
            while wrecking in pending:
                focuses.append(schedule(pending, Counter()))
                pending -= set(focuses[-1].focus)
            self.assertFalse(focuses[-1].clearing)

    def test_turns_to_another_hero_after_failures(self):
        failed = schedule({"弱点瞄准"}, Counter())
        self.assertNotEqual(schedule({"弱点瞄准"}, Counter({failed: 3})).hero, failed.hero)
        plan = schedule({MASTERY["大壶"], MASTERY["瓷偶"]}, Counter({Plan("大壶", 5): 1}))
        self.assertEqual((plan.hero, plan.difficulty, plan.focus), ("瓷偶", 5, (MASTERY["瓷偶"],)))

    def test_finishes_everything_in_few_runs(self):
        ladders = [list(ladder.values()) for ladder in (SCORE, GOLD, PARTY)]
        for luck, limit in ((1, 34), (2, 90)):
            pending, attempts, tries = set(ALL), Counter(), Counter()
            while plan := schedule(pending, attempts):
                self.assertNotIn(UNLOCK.get(plan.hero), pending)
                attempts[plan] += 1
                tries.update(plan.focus)
                # Each goal succeeds only at the luck-th try
                got = {name for name in plan.focus if tries[name] >= luck}
                for ladder in ladders:
                    got.update(name for i, name in enumerate(ladder) if got & set(ladder[i:]))
                pending -= got
            self.assertFalse(pending)
            self.assertLessEqual(attempts.total(), limit)

    def test_skips_a_hero_found_locked(self):
        pending = {MASTERY["咬咬"]}
        self.assertEqual(schedule(pending, Counter()).hero, "咬咬")
        self.assertIsNone(schedule(pending, Counter(), {"咬咬"}))

    def test_finishes_when_nothing_is_left(self):
        self.assertIsNone(schedule(set(), Counter()))

    def test_matches_names_with_one_misread_character(self):
        self.assertEqual(goal_name("清扫梦魔", ALL), "清扫梦魇")
        self.assertEqual(goal_name("入睡", ALL), "入睡")
        self.assertIsNone(goal_name("怪奇旅伴", ALL))


class BrigadeRecognitionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader()

    def test_recognizes_pages(self):
        expected = {
            "选角页": "选角", "难度页": "难度", "失败结算": "结算", "通关结算": "结算", "成就页": "成就", "商店": "对局", "祭坛": "对局",
            "存档弹窗": "存档",
        }
        for name, state in expected.items():
            with self.subTest(name):
                self.assertEqual(runner.screen(load_shot(name), self.reader), state)

    def test_does_not_confirm_a_locked_hero(self):
        g = Mock()
        g.frame.return_value = load_shot("未解锁主角")
        self.assertFalse(runner.pick_hero(g, self.reader, "凝视汪"))
        g.key.assert_not_called()

    def test_confirms_the_hero_again_when_the_first_key_is_swallowed(self):
        """On a real machine, entering from the arcade leaves the cursor on 盒壳. The game swallowed
        the first confirmation and it stayed on the character screen.
        """
        g = Mock()
        with patch.object(runner, "expect", side_effect=["选角", "难度"]):
            self.assertTrue(runner.pick_hero(g, Mock(**{"line.return_value": "盒壳"}), "盒壳"))
        self.assertEqual([call.args[0] for call in g.key.call_args_list], ["j", "j"])

    def test_sees_the_chosen_difficulty(self):
        self.assertEqual(runner.chosen_difficulty(load_shot("难度页")), 2)

    def test_reads_results(self):
        self.assertEqual(runner.result(load_shot("失败结算"), self.reader), (False, 94350))
        self.assertEqual(runner.result(load_shot("通关结算"), self.reader), (True, 662700))

    def test_reads_achievement_progress(self):
        self.assertEqual(achievement_counter(load_shot("成就页"), self.reader, TITLE, total=len(ALL)), 7)

    def read_prices(self, name: str):
        img = load_shot(name)
        kind, corner = shop_kind(img), rug_corner(field_of(img))
        x, y = int(corner.x), int(corner.y)
        return kind, [read_price(img, (x + a, y + b, x + c, y + d), kind, self.reader) for a, b, c, d in PRICES[kind]]

    def test_reads_shop_prices_and_affordability(self):
        self.assertEqual(self.read_prices("商店"), ("商店", [Price("金币", 66, True), Price("金币", 132, False), Price("金币", 66, True)]))

    def test_reads_three_digit_life(self):
        shop = Shop(Mock(), self.reader, 1)
        shop.g.frame.return_value = full_screen(load_shot("三位数生命"))
        self.assertEqual(shop.life(), 134)

    def test_waits_for_the_altar_to_light_up(self):
        altar = load_shot("祭坛")
        shop = Shop(Mock(), self.reader, 1)
        # Still bright when the demon appears, then dark, then bright again
        shop.g.frame.side_effect = [altar] * 2 + [altar // 4 * 3] * 6 + [altar] * 5
        with patch.object(shop.floor, "settle"):
            shop.arrive()
        self.assertEqual(shop.kind, "祭坛")
        self.assertEqual(shop.g.frame.call_count, 13)

    def test_reads_altar_prices_in_eggs_and_life(self):
        self.assertEqual(self.read_prices("祭坛"), ("祭坛", [None, Price("蛋", 3, True), Price("生命", 3, True)]))
        self.assertEqual(self.read_prices("祭坛红心"), ("祭坛", [Price("生命", 9, True), Price("蛋", 3, False), Price("生命", 9, True)]))

    def test_waits_for_a_companion_to_clear_the_price_tag(self):
        clear = load_shot("商店")
        shop = Shop(Mock(), self.reader, 1)
        shop.kind, shop.floor.corner = "商店", rug_corner(field_of(clear))
        # A companion stands in front of the number on the first price tag
        left, top, right, bottom = PRICES["商店"][0]
        x, y = int(shop.floor.corner.x), int(shop.floor.corner.y)
        blocked = clear.copy()
        blocked[y + top : y + bottom, x + left + 52 : x + right] = (60, 80, 220)
        shop.g.frame.side_effect = [blocked, clear, clear]
        with patch.object(shop.floor, "walk"):
            self.assertEqual([price.amount for price in shop.prices()], [66, 132, 66])

    def test_number_covered_completely_is_not_a_price(self):
        img = load_shot("商店")
        corner = rug_corner(field_of(img))
        left, top, right, bottom = PRICES["商店"][0]
        box = int(corner.x) + left, int(corner.y) + top, int(corner.x) + right, int(corner.y) + bottom
        img[box[1] : box[3], box[0] + 52 : box[2]] = 0
        with self.assertRaises(Blocked):
            read_price(img, box, "商店", self.reader)

    def test_does_not_take_a_companion_for_a_coin(self):
        # The stall is already empty, and the yellow horn of the new companion reaches into the
        # price tag
        with self.assertRaises(Blocked):
            self.read_prices("旅伴挡价格牌")

    def test_an_empty_stall_behind_a_golden_weapon_is_still_empty(self):
        """After wave 8 of a real run: the right stall was just sold out and a companion's golden
        trident lay over the tag, not moving away in eight seconds of waiting.
        """
        self.assertEqual(self.read_prices("三叉戟挡空摊"), ("商店", [Price("金币", 120, True), Price("金币", 552, False), None]))

    def test_reads_price_through_floating_text(self):
        # The left item was just bought, and the 「+2」 popup passes over the middle price tag
        self.assertEqual(self.read_prices("飘字挡价格牌"), ("商店", [None, Price("金币", 47, True), Price("金币", 15, True)]))

    def test_reads_repeated_digits(self):
        # The recognition model merges "11" into "1"
        self.assertEqual(self.read_prices("祭坛重复数字"), ("祭坛", [Price("生命", 11, True), Price("蛋", 2, False), Price("生命", 14, True)]))

    def test_tells_seven_from_one(self):
        self.assertEqual(self.read_prices("祭坛七生命"), ("祭坛", [Price("生命", 9, True), Price("生命", 8, True), Price("生命", 7, True)]))

    def test_reads_purse(self):
        img = load_shot("商店")
        self.assertEqual((read_count(img, GOLD_BOX, self.reader), read_count(img, EGG_BOX, self.reader)), (80, 2))

    def test_reads_purse_through_companions(self):
        # Only the small part in the top left with coins and eggs was saved
        for name, counts in {"海盗挡金币": (62, 0), "少女挡金币": (198, 0), "飘字挡蛋数": (252, 0), "智造体挡金币": (64, 1)}.items():
            with self.subTest(name):
                img = np.zeros((1080, 1920, 3), np.uint8)
                img[150:270, 480:660] = cv2.imdecode(np.fromfile(SHOTS_DIR / f"{name}.png", np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual((read_count(img, GOLD_BOX, self.reader), read_count(img, EGG_BOX, self.reader)), counts)

    def test_reads_cards(self):
        item = read_card(load_shot("道具卡"), self.reader)
        self.assertEqual((item.name, item.companion, item.text), ("降噪耳机", False, "主角+5%暴击率，+5%闪避。闪避时，恢复1生命。"))
        mate = read_card(load_shot("旅伴卡"), self.reader)
        self.assertEqual((mate.name, mate.companion, mate.power), ("运动员", True, 5))
        self.assertIsNone(read_card(load_shot("商店"), self.reader))

    def test_reads_pirate_power_without_scaling_suffix(self):
        pirate = read_card(load_shot("海盗卡"), self.reader)
        self.assertEqual((pirate.name, pirate.companion, pirate.power), ("海盗", True, 5))

    def test_reads_short_and_alphanumeric_card_names(self):
        self.assertEqual(read_card(load_shot("半夜12点卡"), self.reader).name, "半夜12点")
        self.assertEqual(read_card(load_shot("毅力卡"), self.reader).name, "毅力")

    def test_reads_wrapped_green_line_and_masks_armor_icon(self):
        collar = read_card(load_shot("护颈环卡"), self.reader)
        self.assertIn("+1护甲", collar.text)
        self.assertNotIn("+10护甲", collar.text)
        sadness = read_card(load_shot("悲伤卡"), self.reader)
        self.assertTrue(sadness.text.endswith("生命的伤害"), sadness.text)

    def test_reads_card_while_the_border_glows(self):
        card = read_card(load_shot("卡片发光"), self.reader)
        self.assertEqual((card.name, card.companion, card.power), ("小白菜", True, 6))

    def test_ignores_card_while_sliding_in(self):
        self.assertIsNone(read_card(load_shot("卡片动画"), self.reader))

    def test_sees_boss_and_ring_of_bullets_while_boss_flashes(self):
        field = load_shot("战斗弹幕")
        scene = scan(field, 1)
        self.assertTrue(fighting(field))
        # There are 24 in the ring; with the tighter HUD mask in the top left, 23 are recognized
        self.assertGreaterEqual(len(scene.bullets), 22)
        self.assertGreater(scene.heavy.sum(), 80)
        self.assertAlmostEqual(health(field), 1.0, delta=0.02)

    def test_sees_the_boss_once_it_turns_black_again_and_not_pink_hair(self):
        """After flashing white the boss returns to pure black; 妮可's pink hair, cut up by popup text
        and effects, is about the size of an orb.
        """
        scene = scan(load_shot("首领变黑"), 1)
        body = scene.threats[scene.heavy]
        inside = ((body > (140, 730)) & (body < (380, 910))).all(axis=1)
        self.assertGreater(inside.sum(), 60)
        self.assertEqual(len(scene.bullets), 5)
        self.assertGreater(np.linalg.norm(scene.bullets - (scene.me - (0, 45)), axis=1).min(), 60)

    def test_sees_monsters_that_are_not_black(self):
        # Cyan one-eyed enemies are fast and marked separately; purplish red flower enemies do not
        # move
        for name, box, swift in (("青怪", (255, 425, 385, 520), True), ("花怪", (140, 90, 320, 270), False)):
            with self.subTest(name):
                scene = scan(load_shot(name), 1.0)
                inside = ((scene.threats > box[:2]) & (scene.threats < box[2:])).all(axis=1)
                self.assertGreater(inside.sum(), 8)
                self.assertEqual(scene.swift[inside].mean() > 0.9, swift)
        self.assertFalse(scan(load_shot("普通战斗"), 1.0).swift.any())

    def test_monsters_stay_visible_while_a_hit_whitens_them(self):
        """Hit enemies flash white, turn gray and then black again, and poisoned ones are purplish;
        touching them hurts just the same.
        """
        for name, what, *spots in (
            ("怪闪灰", "牛头怪", (320, 800), (420, 790), (510, 800), (360, 850), (480, 850)), ("怪闪灰", "青怪", (690, 100), (680, 150)),
            ("怪闪白", "牛头怪", (700, 480), (790, 480), (870, 480), (750, 530), (840, 530)),
            ("首领闪灰", "首领", (640, 660), (720, 700), (660, 800), (720, 800)), ("中毒的怪", "左边的", (458, 684)), ("中毒的怪", "右边的", (520, 655)),
        ):
            with self.subTest(name, what=what):
                away = np.linalg.norm(scan(load_shot(name), 1).threats[:, None] - np.array(spots), axis=2).min(axis=0)
                # With a sample point every 24 pixels, no part of the body is farther than half a
                # diagonal from the nearest one
                self.assertLess(away.max(), 17, away)

    def test_white_things_that_are_not_monsters(self):
        for name, what, (left, top, right, bottom) in (
            ("怪闪白", "兔子", (756, 169, 829, 257)), ("怪闪白", "兔子", (499, 595, 579, 692)), ("怪闪灰", "分数框", (800, 40, 985, 115)),
            ("主角闪白", "主角", (475, 470, 555, 575)), ("首领闪灰", "名字和血条", (100, 925, 930, 990)), ("战斗真宝箱", "宝箱", (740, 275, 830, 340)),
            ("中毒的怪", "光圈", (945, 790, 1010, 850)),
        ):
            with self.subTest(name, what=what):
                threats = scan(load_shot(name), 1).threats
                self.assertFalse(((threats > (left, top)) & (threats < (right, bottom))).all(axis=1).any())

    def test_a_cyan_hero_is_not_a_flashing_monster(self):
        # When 绽壳 kicks, the body leans to one side and the shell swings out of it
        for cyan in (False, True):
            with self.subTest(cyan=cyan):
                scene = scan(load_shot("青身主角"), 1, cyan=cyan)
                near = np.linalg.norm(scene.threats - (scene.me - (0, 45)), axis=1) < 110
                self.assertNotEqual(near.any(), cyan)
        # A real cyan enemy beside it is not affected
        field = load_shot("青怪")
        self.assertTrue(np.array_equal(scan(field, 1, cyan=True).threats, scan(field, 1).threats))

    def test_a_black_hero_is_not_a_monster_but_the_bull_beside_it_is(self):
        field = load_shot("黑身主角")
        for feet in (None, scan(field, 1).me):
            with self.subTest(marker=feet is None):
                if feet is not None:
                    # The triangle is hidden, so only the estimated position is available
                    field = field.copy()
                    field[round(feet[1]) - 135 : round(feet[1]) - 100, round(feet[0]) - 25 : round(feet[0]) + 25] = (107, 82, 48)
                scene = scan(field, 1, black=True, feet=feet)
                self.assertEqual(scene.me is None, feet is not None)
                away = scene.threats - ((909, 643) - np.array([0, 45]))
                self.assertGreater(np.linalg.norm(away, axis=1).min(), 60)
                # The bull enemy on the left is only about 70 pixels from the body center, and the
                # tail is on the right
                self.assertGreater((np.linalg.norm(away, axis=1) < 95).sum(), 3)
                self.assertLess(away[np.linalg.norm(away, axis=1) < 95, 0].max(), 0)

    def test_sees_bullets_at_the_small_end_of_their_pulse(self):
        # Six in the picture, one of them on top of the weapon's glow
        self.assertGreaterEqual(len(scan(load_shot("光球缩小"), 1).bullets), 5)

    def test_reads_stats_at_their_cap(self):
        img = load_shot("闪避到上限")
        read = {name: _signed(name, self.reader.line(img, box)) for name, box in PANEL_LAST.items()}
        self.assertEqual(read, {"闪避": 60, "攻击速度": 29, "工资": 119})
        self.assertEqual(_signed("暴击率", "1001100"), 100)
        # The speed cap of 邦堡堡 is 250
        for text, value in (("6060", 60), ("60160", 60), ("250|250", 250), ("2501250", 250), ("119", 119), ("-20", -20)):
            with self.subTest(text):
                self.assertEqual(_signed("速度", text), value)

    def test_fighting_only_during_a_wave(self):
        for name in ("选角页", "未解锁主角", "商店", "祭坛", "通关结算"):
            with self.subTest(name):
                self.assertFalse(fighting(field_of(load_shot(name))))
        # The score box is translucent and strong effects shine through from below
        for name in ("普通战斗", "残血", "强光分数框"):
            with self.subTest(name):
                self.assertTrue(fighting(load_shot(name)))

    def test_marker_scales_with_the_body(self):
        # Three 橙怨 make it 0.7 times, and a 受潮甜甜圈 on top 3.7 times; the shadow shows where the feet
        # are
        for name, body, feet in (
            ("体型变小", 0.7, (1006, 485)), ("体型变大", 3.7, (1190, 777)), ("体型变大弹起", 3.7, (1191, 780)),
        ):
            with self.subTest(name):
                field = load_shot(name)
                me = player(field, body)
                self.assertAlmostEqual(me.x, feet[0], delta=8)
                self.assertAlmostEqual(me.y, feet[1], delta=16)
                self.assertIsNone(player(field, 1))

    def test_finds_slightly_clipped_player_marker(self):
        me = player(load_shot("商店定位略遮挡"), 1)
        self.assertIsNotNone(me)
        self.assertAlmostEqual(me.x, 1075, delta=8)
        self.assertAlmostEqual(me.y, 547, delta=8)

    def test_bottled_water_is_not_the_player_marker(self):
        """The liquid in the bottle is cyan too and happens to look like the triangle. This was
        misread once on a real machine, which bought the wrong item before reaching the stall.
        """
        me = player(load_shot("饮料像三角"), 1)
        self.assertAlmostEqual(me.x, 844, delta=8)
        self.assertAlmostEqual(me.y, 529, delta=8)

    def test_distinguishes_real_chests_and_eggs_from_weapons_and_sparkles(self):
        self.assertEqual(len(scan(load_shot("战斗假宝箱"), 1).chests), 0)
        self.assertEqual(len(scan(load_shot("战斗真宝箱"), 1).chests), 1)
        # Chests hop now and then, which widens the silver band; damage numbers above a robot's head
        # also have wood color and silver
        self.assertEqual(len(scan(load_shot("宝箱弹起"), 1).chests), 1)
        self.assertEqual(len(scan(load_shot("机器人像宝箱"), 1).chests), 0)
        self.assertEqual(len(scan(load_shot("战斗假蛋"), 1).eggs), 0)
        self.assertEqual(len(scan(load_shot("战斗真蛋"), 1).eggs), 1)

    def test_finds_the_magnet_and_the_candy_among_coins(self):
        scene = scan(load_shot("磁铁糖果"), 1)
        np.testing.assert_allclose(scene.magnets, [(808, 161)], atol=4)
        np.testing.assert_allclose(scene.candies, [(898, 342)], atol=6)
        for name in ("普通战斗", "战斗弹幕", "首领变黑", "残血"):
            with self.subTest(name):
                scene = scan(load_shot(name), 1)
                self.assertEqual((len(scene.magnets), len(scene.candies)), (0, 0))

    def test_reads_how_much_life_the_boss_has_left(self):
        for name in ("战斗弹幕", "首领变黑"):
            field = load_shot(name)
            left = boss_life(field)
            with self.subTest(name):
                # The bar spans 104 to 926, and the red part shows how much is left
                end = 104 + round(822 * left)
                self.assertTrue((field[978, 110:end - 10, 2] > 150).all())
                self.assertTrue((field[978, end + 10:920, 2] < 60).all())
                # Enemies at the bottom cover a small part of the bar, which must not look like the
                # boss has fallen
                field[960:1000, 400:700] = field[500:540, 400:700]
                self.assertAlmostEqual(boss_life(field), left, delta=0.25)
        for name in ("普通战斗", "磁铁糖果"):
            with self.subTest(name):
                self.assertIsNone(boss_life(load_shot(name)))

    def test_finds_the_body_of_the_boss(self):
        np.testing.assert_allclose(boss_spot(load_shot("首领变黑")), (260, 810), atol=40)
        # A group of bull enemies is not a boss either
        self.assertIsNone(boss_spot(load_shot("磁铁糖果")))

    def test_dark_vignette_at_low_health_is_not_a_monster(self):
        field = load_shot("残血")
        self.assertLess(health(field), 0.2)
        # Dark background all over the bottom right, with only a few small enemies
        threats = scan(field, 1).threats
        corner = (threats > (700, 760)).all(axis=1)
        self.assertLess(corner.sum(), 25)

    def test_finds_player_and_coins(self):
        field = load_shot("胜利横幅")
        me = player(field, 1)
        self.assertAlmostEqual(me.x, 959, delta=6)
        self.assertGreater(len(scan(field, 1).coins), 12)
        self.assertFalse(fighting(field))

    def test_sees_what_comes_after_a_wave(self):
        for name, then in {"胜利横幅": "结算", "通关结算": "结算", "普通战斗": "战斗", "商店": "商店"}.items():
            game = Mock()
            game.frame.return_value = full_screen(load_shot(name))
            with self.subTest(name):
                self.assertEqual(runner.after_wave(game, self.reader, endless=False), then)

    def test_waits_out_the_gap_between_endless_waves(self):
        game, gap = Mock(), np.zeros((1080, 1920, 3), np.uint8)
        with patch.object(runner, "monotonic", side_effect=itertools.count(0, 0.5)):
            game.frame.side_effect = [gap] * 6 + [full_screen(load_shot("普通战斗"))]
            self.assertEqual(runner.after_wave(game, self.reader, endless=True), "战斗")
            game.frame.side_effect = itertools.repeat(gap)
            with self.assertRaises(Stop):
                runner.after_wave(game, self.reader, endless=True)


def scene_of(threats=(), heavy=()) -> Scene:
    empty = np.zeros((0, 2), np.float32)
    points = lambda items: np.array(items, np.float32).reshape(-1, 2)
    return Scene(None, points(threats), np.array(heavy, bool), *[empty] * 7, np.zeros(len(threats), bool))


class BrigadeSteeringTest(unittest.TestCase):
    def go(self, scene=None, bullets=(), spot=CENTER + SCROLL / 2, loot=()) -> str:
        compass = Compass()
        compass.spot = np.array(spot, np.float32)
        shots = np.array(bullets, np.float32).reshape(-1, 4)
        way, _ = choose(
            scene or scene_of(), shots, 320.0, 0, compass.feet(), compass.spot, loot=np.array(loot, np.float32).reshape(-1, 4),
            greed=2.0, stance=Stance.KITE, charges=None, drift=np.zeros(2, np.float32), storm=0.0, haste=1.0,
        )
        return KEYS[way]

    def test_steps_out_of_the_way_of_a_bullet(self):
        # A bullet comes straight at the body from the right and arrives in 0.3 s, so move up or
        # down at once
        keys = self.go(bullets=[(CENTER[0] + 170, CENTER[1] - 45, -430, 0)])
        self.assertTrue(set(keys) & set("ws"), keys)

    def test_runs_away_from_the_boss(self):
        boss = [(CENTER[0] - 200 + dx, CENTER[1] - 45 + dy) for dx in range(-96, 97, 24) for dy in range(-96, 97, 24)]
        self.assertIn("d", self.go(scene_of(boss, [True] * len(boss))))

    def test_does_not_run_into_a_corner(self):
        # Standing near the top left corner with the boss coming from the right, go around below
        # instead of into the corner
        spot = np.array([200.0, 230.0])
        boss = [(600 + dx, 230 + dy) for dx in range(-96, 97, 24) for dy in range(-96, 97, 24)]
        self.assertIn("s", self.go(scene_of(boss, [True] * len(boss)), spot=spot))

    def test_collects_coins_when_safe(self):
        x, y = CENTER + SCROLL / 2
        self.assertIn("a", self.go(loot=[(x - 250, y - 25, 5.0, MAGNET)]))

    def test_compass_corrects_itself_at_the_edges(self):
        compass = Compass()
        compass.advance(np.array([-300.0, 40.0]))
        compass.correct(np.array([300.0, CENTER[1]], np.float32))
        self.assertAlmostEqual(compass.spot[0], 300, delta=6)
        self.assertAlmostEqual(compass.feet()[0], 300, delta=6)
        compass.correct(np.array([800.0, CENTER[1]], np.float32))
        self.assertAlmostEqual(compass.spot[0], 800 + SCROLL[0], delta=6)


class ShopFloor:
    """A shop with only the character, the carpet and the shopkeeper: the character walks where the
    held keys point and cannot cross the shopkeeper.
    """

    CORNER = Point(1383, 806)

    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = x, y
        self.held: set[str] = set()
        self.now = 0.0

    def hold(self, key: str) -> None:
        self.held.add(key)

    def release(self, key: str) -> None:
        self.held.discard(key)

    def frame(self, _box) -> None:
        self.now += 0.03
        x = self.x + 10 * (("d" in self.held) - ("a" in self.held))
        y = self.y + 10 * (("s" in self.held) - ("w" in self.held))
        if not (-763 < x < -6 and -480 < y < -363) and -840 < x <= 15:
            self.x, self.y = x, y

    def player(self, _field, _body) -> Point | None:
        # The wave text, the portrait in the top left and the bond icons in the top right cover the
        # triangle above the head
        if (-487 < self.x < -357 or self.x < -780 or self.x > -260) and -640 < self.y < -560:
            return None
        return Point(self.CORNER.x + self.x, self.CORNER.y + self.y)


class BrigadeFloorTest(unittest.TestCase):
    def test_walks_around_the_shopkeeper(self):
        # At the end of a wave the character may be right behind the shopkeeper with the triangle
        # hidden by text
        for x, y in ((-740, -620), (-455, -620), (-380, -650), (-30, -620), (-30, -650)):
            g = ShopFloor(x, y)
            floor = Floor(g, 1)
            floor.corner = g.CORNER
            with self.subTest(x=x, y=y), patch.object(moves, "player", g.player), patch.object(moves, "card_open", return_value=False), \
                    patch.object(moves, "rug_corner", return_value=g.CORNER), patch.object(moves, "monotonic", lambda: g.now):
                floor.walk(GATE)
                self.assertLess(abs(g.x - GATE[0]) + abs(g.y - GATE[1]), 40)
                self.assertFalse(g.held)

    def test_does_not_settle_halfway_after_misreading_the_rug(self):
        # On a real machine the carpet was misread once while the camera was still following, which
        # looked like reaching the circle and fixed the carpet's position halfway
        class Entrance(ShopFloor):
            """Entering the shop from below, the camera follows the character until it reaches the
            circle.
            """

            misread = True

            def wait(self, seconds: float) -> None:
                self.now += seconds

            def scroll(self) -> float:
                return max(0, self.y - GATE[1] - 20)

            def player(self, field, body) -> Point | None:
                me = super().player(field, body)
                return me and Point(me.x, me.y - self.scroll())

            def rug_corner(self, _field) -> Point:
                corner = Point(self.CORNER.x, self.CORNER.y - self.scroll())
                if self.misread and self.y < 345:
                    self.misread = False
                    return Point(corner.x, corner.y + 223)
                return corner

        g = Entrance(-400, 600)
        floor = Floor(g, 1)
        with patch.object(moves, "player", g.player), patch.object(moves, "card_open", return_value=False), \
                patch.object(moves, "rug_corner", g.rug_corner), patch.object(moves, "monotonic", lambda: g.now):
            floor.settle()
        self.assertFalse(g.misread)
        self.assertEqual(floor.corner, g.CORNER)
        self.assertLess(abs(g.x - GATE[0]) + abs(g.y - GATE[1]), 40)


class BrigadeRunnerTest(unittest.TestCase):
    def test_play_schedules_until_nothing_is_pending(self):
        ctx = Mock(spec=RunContext)
        pending = [{DIFFICULTY[3]}, {DIFFICULTY[3]}, set()]
        with (
            patch.object(runner, "inspect_goals", side_effect=pending) as inspect,
            patch.object(runner, "start") as start,
            patch.object(runner, "climb", side_effect=[(False, 1), (True, 2)]),
        ):
            self.assertEqual(runner.play(Mock(), Mock(), 5, ctx), set())
        self.assertEqual(inspect.call_count, 3)
        plans = [call.args[2] for call in start.call_args_list]
        self.assertEqual([(plan.difficulty, plan.focus) for plan in plans], [(3, (DIFFICULTY[3],))] * 2)
        self.assertNotEqual(plans[0].hero, plans[1].hero)
        self.assertEqual(ctx.set_status.call_args.args[0], RunState.DONE)

    def test_drops_the_old_save_before_a_new_run(self):
        g = Mock()
        with (
            patch.object(runner, "open_start_page"),
            patch.object(runner, "expect", side_effect=["存档", "选角"]),
            patch.object(runner, "pick_hero") as hero,
            patch.object(runner, "pick_difficulty") as difficulty,
        ):
            runner.start(g, Mock(), Plan("玉菜", 3))
        self.assertEqual(g.click.call_args.args[:2], runner.DROP_SAVE)
        self.assertEqual(hero.call_args.args[2], "玉菜")
        self.assertEqual(difficulty.call_args.args[2], 3)

    def test_keeps_the_old_save_while_checking_goals(self):
        g = Mock()
        with (
            patch.object(runner, "expect", side_effect=["存档", "对局", "退出", "开始"]),
            patch.object(runner, "open_achievements"),
            patch.object(runner, "scan", return_value=set()),
        ):
            self.assertEqual(runner.inspect_goals(g, Mock()), set())
        self.assertNotIn(runner.DROP_SAVE, [call.args[:2] for call in g.click.call_args_list])

    def test_confirms_again_when_the_exit_click_is_lost(self):
        g = Mock()
        pages = iter(["对局", "退出", "退出", "开始"])

        def expect(g, r, *allowed):
            page = next(pages)
            if page not in allowed:
                raise Stop(f"{page} 不在 {allowed}")
            return page

        with patch.object(runner, "expect", side_effect=expect), patch.object(runner, "open_achievements") as opened, patch.object(runner, "scan", return_value=set()):
            self.assertEqual(runner.inspect_goals(g, Mock()), set())
        self.assertEqual([call.args[:2] for call in g.click.call_args_list], [(1264, 628)] * 2)
        self.assertEqual(opened.call_args.args[1], "开始")

    def test_the_queen_knows_how_much_is_left_from_the_very_first_wave(self):
        """Its health has to last to the end, so the remaining time must be right from wave 1 on;
        there is no shop between endless waves, and those count as well.
        """
        for wave, after, left in ((None, ["结算"], [340]), (10, ["商店", "战斗", "结算"], [340, 15, 0])):
            with (
                self.subTest(wave), patch.object(runner, "read_stats", return_value=dict.fromkeys(STAT, 5) | {"寻宝": 0}), patch.object(runner, "fighting", return_value=True),
                patch.object(runner, "fight", return_value=False) as fight, patch.object(runner, "after_wave", side_effect=after), patch.object(runner, "expect"),
                patch.object(runner, "result", return_value=(True, 1)), patch.object(runner, "wave_number", return_value=wave), patch.object(runner, "Shop") as shop,
                patch.object(runner, "shop_around", side_effect=lambda shop, purse, log: purse.owned.update([strategy.ENDLESS])),
            ):
                shop.return_value.configure_mock(kind="商店", **{"leave.return_value": False})
                runner.climb(Mock(), Mock(), Plan("卡牌皇后", 5), log=Mock())
            self.assertEqual([call.kwargs["rest"] for call in fight.call_args_list], left)

    def test_rewinds_when_about_to_fall(self):
        """When about to fall, reload and start again from the shop. The same wave is retried only
        this often, counting anew for each wave; the first wave, endless waves and 卡牌皇后 are not
        retried.
        """

        def run(hero: str, wave: int, fled: list[bool], then: list[str]):
            with (
                patch.object(runner, "read_stats", return_value=dict.fromkeys(STAT, 5) | {"寻宝": 0}), patch.object(runner, "fighting", side_effect=[False] + [True] * 30),
                patch.object(runner, "fight", side_effect=fled) as fight, patch.object(runner, "after_wave", side_effect=then), patch.object(runner, "expect"),
                patch.object(runner, "result", return_value=(True, 1)), patch.object(runner, "rewind", return_value="商店") as rewind,
                patch.object(runner, "wave_number", side_effect=[wave] * (1 + sum(fled)) + [wave + 1] * 30), patch.object(runner, "shop_around"), patch.object(runner, "Shop") as shop,
            ):
                shop.return_value.configure_mock(kind="商店", **{"leave.return_value": False})
                self.assertEqual(runner.climb(Mock(), Mock(), Plan(hero, 5), log=Mock()), (True, 1))
                return [call.kwargs["flee"] for call in fight.call_args_list], rewind.call_count

        most = runner.RETRIES
        self.assertEqual(run("大壶", 5, [True, False], ["结算"]), ([True, True], 1))
        self.assertEqual(run("大壶", 5, [True] * most + [False, False], ["商店", "结算"]), ([True] * most + [False, True], most))
        # Getting back to wave 7 takes too long, so allow more tries from there on
        late = runner.LATE_RETRIES
        self.assertEqual(run("大壶", 6, [True] * late + [False, False], ["商店", "结算"]), ([True] * late + [False, True], late))
        self.assertEqual(run("大壶", 10, [False], ["结算"]), ([False], 0))
        self.assertEqual(run("卡牌皇后", 5, [False], ["结算"]), ([False], 0))

    def test_the_first_wave_has_nothing_to_go_back_to(self):
        with (
            patch.object(runner, "read_stats", return_value=dict.fromkeys(STAT, 5) | {"寻宝": 0}), patch.object(runner, "fighting", return_value=True), patch.object(runner, "expect"),
            patch.object(runner, "fight", return_value=False) as fight, patch.object(runner, "after_wave", return_value="结算"), patch.object(runner, "result", return_value=(False, 1)),
        ):
            runner.climb(Mock(), Mock(), Plan("大壶", 5), log=Mock())
        self.assertFalse(fight.call_args.kwargs["flee"])

    def test_rewind_loads_the_save_and_never_drops_it(self):
        for pages, back, last in (
            (["退出", "开始", "存档", "对局"], "商店", runner.LOAD_SAVE),
            (["退出", "退出", "电玩店", "开始", "存档", "对局"], "商店", runner.LOAD_SAVE),
            # On a real machine, leaving the character screen takes three clicks on confirm
            (["退出", "退出", "退出", "开始", "存档", "对局"], "商店", runner.LOAD_SAVE),
            # On a real machine the click on start did nothing and had to be repeated
            (["退出", "开始", "开始", "存档", "对局"], "商店", runner.LOAD_SAVE),
            (["结算"], "结算", None),
            (["开始"], "开始", None),
            # On a real machine health was already 0/29 when the dialog appeared, and clicking start
            # went straight to the character screen
            (["退出", "开始", "选角"], "选角", (1710, 1029)),
        ):
            g, left = Mock(), iter(pages)

            def expect(g, r, *allowed, left=left):
                page = next(left)
                self.assertIn(page, allowed)
                return page

            with self.subTest(pages), patch.object(runner, "expect", side_effect=expect):
                self.assertEqual(runner.rewind(g, Mock()), back)
                clicks = [call.args[:2] for call in g.click.call_args_list]
                self.assertEqual(clicks[-1] if clicks else None, last)
                self.assertNotIn(runner.DROP_SAVE, clicks)

    def test_flees_only_at_low_health_with_time_to_go(self):
        low, over = load_shot("残血"), np.zeros((1028, 1030, 3), np.uint8)
        fine = load_shot("战斗弹幕")
        # With 40% of eighty health, the last three seconds can be sat out but a longer time cannot.
        # 盒壳 left for nothing this way in wave 7 of a real run
        self.assertTrue(pilot.doomed(0.38, 20, False, 40, False))
        self.assertFalse(pilot.doomed(0.38, 3, False, 40, False))
        self.assertTrue(pilot.doomed(0.15, 3, False, 40, False))
        self.assertFalse(pilot.doomed(0.45, 40, False, 40, False))
        # In a real run 盒壳 with 90 health left wave 8 with 11 seconds and 36 health to go, though it
        # could have taken three more hits; boss hits are harder, so leave a bit earlier there
        self.assertFalse(pilot.doomed(0.3, 11, False, 90, False))
        self.assertTrue(pilot.doomed(0.3, 11, False, 90, True))
        self.assertTrue(pilot.doomed(0.2, 11, False, 90, False))
        # 咬咬 loses health steadily and would have made it from 40% with 11 seconds to go in a real
        # run
        self.assertFalse(pilot.doomed(0.38, 11, True, 40, False))
        self.assertTrue(pilot.doomed(0.2, 11, True, 40, False))

        def flees(shot: np.ndarray, flee: bool, left: float) -> bool:
            g, r, clock = Mock(), Mock(), itertools.count()
            g.frame.side_effect = lambda box=None: shot if next(clock) < 12 else over
            r.number.return_value = None
            with patch.object(pilot.Clock, "left", return_value=left), patch.object(pilot, "perf_counter", side_effect=itertools.count(0.0, 0.1)):
                return pilot.fight(
                    g, r, speed=0, haste=1, body=1, reach=1, stance=Stance.KITE, rest=None, paying=True, collector=False, jackpot=0, bumps=False, bleeds=False, flee=flee,
                )

        self.assertTrue(flees(low, True, 20.0))
        self.assertFalse(flees(low, False, 20.0))
        self.assertFalse(flees(low, True, 1.0))
        self.assertFalse(flees(fine, True, 20.0))

    def leave_shop(self, plan: Plan, stats: dict[str, int]):
        """Continue a run from the shop: the panel on leaving is stats, and the results follow after
        one wave.
        """
        with (
            patch.object(runner, "read_stats", side_effect=[dict.fromkeys(STAT, 5) | {"寻宝": 0}, stats | {"寻宝": 0}]),
            patch.object(runner, "fighting", side_effect=[False, True]),
            patch.object(runner, "fight", return_value=False), patch.object(runner, "after_wave", return_value="结算"), patch.object(runner, "expect"),
            patch.object(runner, "result", return_value=(True, 1)), patch.object(runner, "wave_number", return_value=3),
            patch.object(runner, "shop_around"), patch.object(runner, "Shop") as shop,
        ):
            shop.return_value.kind = "商店"
            shop.return_value.leave.return_value = False
            return runner.climb(Mock(), Mock(), plan, log=Mock())

    def test_stops_early_only_when_every_goal_is_reached(self):
        both = Plan("大壶", 3, ("不可撼动", "无尽忍耐"))
        self.assertIsNone(self.leave_shop(both, dict.fromkeys(STAT, 15)))
        self.assertEqual(self.leave_shop(both, dict.fromkeys(STAT, 14)), (True, 1))
        self.assertEqual(self.leave_shop(Plan("大壶", 5, ("不可撼动", MASTERY["大壶"])), dict.fromkeys(STAT, 15)), (True, 1))
        self.assertEqual(self.leave_shop(Plan("大壶", 3), dict.fromkeys(STAT, 999)), (True, 1))

    def test_gives_up_a_hard_game_that_started_badly(self):
        """A build that is still the starting one after wave 3 means a restart; with a decent build,
        below difficulty 5, or for characters without a set line, play on.
        """
        weak, strong = (dict.fromkeys(PANEL_FIRST | PANEL_LAST, amount) for amount in (1, 40))
        self.assertIsNone(self.leave_shop(Plan("瓷偶", 5), weak))
        self.assertEqual(self.leave_shop(Plan("瓷偶", 5), strong), (True, 1))
        self.assertEqual(self.leave_shop(Plan("瓷偶", 4), weak), (True, 1))
        self.assertEqual(self.leave_shop(Plan("大壶", 5), weak), (True, 1))

    def test_wave_number_waits_for_a_readable_frame(self):
        reader = Mock()
        reader.line.side_effect = ["第了波", "第7波"]
        self.assertEqual(runner.wave_number(Mock(), reader), 7)

    def test_clock_ignores_a_single_misread(self):
        clock = pilot.Clock()
        for now, left in ((0, 30), (2, 28), (4, 260), (6, 24), (8, 22)):
            clock.update(left, now)
        self.assertEqual(clock.deadline, 30)
        # When "11" is merged into "1", do not assume the wave is about to end
        clock.update(1, 19)
        self.assertEqual(clock.deadline, 30)

    def test_clock_counts_the_whole_of_a_long_wave(self):
        clock = pilot.Clock()
        clock.update(55, 0.0)
        self.assertEqual(clock.left(0.0), pilot.Clock.UNKNOWN)
        clock.update(53, 2.0)
        self.assertEqual(clock.left(3.0), 52)
        self.assertEqual(clock.left(60.0), 0)

    def test_life_reading_survives_a_misread_slash(self):
        reader = Mock()
        shop = Shop(Mock(), reader, 1)
        for text in ("27/27", "27127", "8/8", "120/120"):
            reader.line.return_value = text
            self.assertEqual(shop.life(), int(text[: (len(text) - 1) // 2]))
        # The maximum grew again after refilling
        for text, full in (("48/50", 50), ("48150", 50), ("98/104", 104)):
            reader.line.return_value = text
            self.assertEqual(shop.life(), full)
        for text in ("2727", "50/48", "134/13"):
            reader.line.return_value = text
            with self.assertRaises(Stop):
                shop.life()


if __name__ == "__main__":
    unittest.main()

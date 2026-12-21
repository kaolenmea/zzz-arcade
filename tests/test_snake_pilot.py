"""蛇对蛇实机录帧回归。"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from zzz_arcade.core.capture import Game
from zzz_arcade.core.runtime import Stop
from zzz_arcade.games.snake import pilot
from zzz_arcade.games.snake.board import (
    Head,
    View,
    _gems,
    advance,
    ended,
    find_head,
    popup_head,
    read_board,
    see,
)
from zzz_arcade.games.snake.brain import (
    _enemy_danger,
    _normal_targets,
    _pick_safe_target,
    choose,
    should_boost,
)
from zzz_arcade.games.snake.goals import Plan


def frame(name: str) -> np.ndarray:
    return cv2.imread(str(Path(__file__).parent / "testdata" / "snake" / "pilot" / f"{name}.jpg"))


class SnakePilotTests(unittest.TestCase):
    def view(self, name: str) -> View:
        view = see(frame(name))
        self.assertIsNotNone(view)
        return view

    def test_boost(self) -> None:
        view = self.view("boost")
        self.assertEqual(view.head.key, "d")
        self.assertEqual(view.head.next_cell, (14, 2))
        self.assertEqual(view.body, {(x, 2) for x in range(9, 15)})
        self.assertEqual(view.beans, {(22, 16)})
        self.assertEqual(view.items, {(16, 7): "绿箭头", (15, 15): "宝石"})
        self.assertEqual({(h.next_cell, h.key) for h in view.heads}, {
            ((16, 4), "s"), ((22, 6), "s"), ((24, 16), "a")
        })
        # 正前方第二格是紫蛇身，需在相撞前离开这一行。
        self.assertIn(choose(view, "加速"), {"w", "s"})

    def test_head_during_flash(self) -> None:
        view = self.view("shine")
        self.assertEqual(view.head.key, "w")
        self.assertEqual(view.head.next_cell, (21, 8))
        self.assertEqual(view.body, {(21, y) for y in range(8, 13)})

    def test_rainbow_body(self) -> None:
        view = self.view("rainbow")
        self.assertTrue(view.head.rainbow)
        self.assertEqual(view.head.key, "a")
        self.assertEqual(view.body, {(x, 22) for x in range(7, 13)})
        self.assertFalse(view.body & view.enemies)

    def test_rainbow_turn(self) -> None:
        view = self.view("rainbow_turn")
        self.assertEqual(view.body, {(13, 1), (14, 1), (12, 2), (13, 2), (14, 2)})

    def test_yellow_snake_is_not_food(self) -> None:
        view = self.view("yellow")
        self.assertTrue({(23, 13), (24, 13)} <= view.enemies)
        self.assertIn(((23, 13), "a"), [(h.next_cell, h.key) for h in view.heads])
        self.assertFalse(view.beans & view.enemies)
        self.assertFalse(view.items.keys() & view.enemies)

    def test_collision(self) -> None:
        view = self.view("meeting")
        self.assertEqual(view.head.next_cell, (9, 10))
        self.assertEqual(len(view.body), 5)
        self.assertIn(((8, 10), "w"), [(h.next_cell, h.key) for h in view.heads])
        self.assertEqual(choose(view, "缩短"), "w")
        self.assertEqual(self.view("short").body, {(5, 13)})

    def test_red_enemy_and_spikes(self) -> None:
        view = self.view("spikes")
        self.assertEqual(len(view.body), 12)
        self.assertIn((27, 9), view.enemies)
        self.assertIn((25, 22), view.enemies)
        self.assertTrue({(0, 5), (1, 5), (0, 6), (1, 6)} <= view.obstacles)
        self.assertEqual(view.items[4, 1], "星星")

    def test_speedup_and_wall(self) -> None:
        view = self.view("speedup")
        self.assertEqual(view.head.key, "s")
        self.assertEqual(view.head.next_cell, (28, 15))
        self.assertEqual(len(view.body), 7)
        self.assertEqual(choose(view, "常规"), "a")

    def test_dead_end(self) -> None:
        view = self.view("speedup")
        # 在魔豆方向围出一个只有一格空间的死胡同。
        trap = {(26, 15), (27, 14), (27, 16)}
        enclosed = replace(view, obstacles=trap, beans={(27, 15)})
        key = choose(enclosed, "常规")
        self.assertEqual(advance(view.head.next_cell, key), (28, 16))

    def test_game_over(self) -> None:
        self.assertTrue(ended(cv2.cvtColor(frame("over"), cv2.COLOR_BGR2HSV)))
        self.assertFalse(ended(cv2.cvtColor(frame("spikes"), cv2.COLOR_BGR2HSV)))

    def test_turn_once_per_cell(self) -> None:
        game = Mock(spec=Game)
        approach, boost = frame("approach"), frame("boost")
        game.frame.side_effect = [approach, approach, boost, boost, boost, frame("over")]
        with patch.object(pilot, "choose", wraps=choose) as decide:
            outcome = pilot.play(game, None, Plan("常规"), log=Mock())
        self.assertEqual(decide.call_count, 1)
        self.assertEqual([call.args[0] for call in game.key.call_args_list], ["d", "s"])
        self.assertEqual(outcome, pilot.Outcome(6, 0.0, 6))

    def test_overlap_does_not_inflate_length(self) -> None:
        # 吃星星时玩家的彩虹蛇身和迎面来的粉蛇部分重合。
        game = Mock(spec=Game)
        game.frame.side_effect = [frame("before_star"), frame("overlap"), frame("over")]
        outcome = pilot.play(game, None, Plan("常规"), log=Mock())
        self.assertEqual(outcome.max_length, 28)
        self.assertEqual(outcome.length, 28)

    def test_release_boost_on_stop(self) -> None:
        game = Mock(spec=Game)
        game.frame.side_effect = [frame("approach"), frame("boost"), Stop("F10")]
        with patch.object(pilot, "monotonic", side_effect=[0, 0, 0, 0.4, 0.4]):
            with self.assertRaisesRegex(Stop, "F10"):
                pilot.play(game, None, Plan("加速"), log=Mock())
        game.hold.assert_called_once_with("j")
        game.release.assert_called_once_with("j")

    def test_find_head_right_and_bottom_edge_safe(self) -> None:
        # 白色像素恰好贴在最右/最底像素上时 round(959.5)==960，不得抛出 IndexError。
        hsv = np.zeros((836, 960, 3), dtype=np.uint8)
        hsv[100:108, 959] = (0, 0, 255)
        hsv[112:120, 959] = (0, 0, 255)
        hsv[835, 200:208] = (0, 0, 255)
        hsv[835, 212:220] = (0, 0, 255)
        self.assertIsNone(find_head(hsv))

    def test_l_shaped_enemy_heads_and_grey_blocks(self) -> None:
        red_l = self.view("red_l_head")
        self.assertEqual(
            {(h.next_cell, h.key) for h in red_l.heads},
            {((12, 9), "s"), ((19, 2), "d")},
        )
        grey = self.view("grey_blocks")
        self.assertTrue({(0, 1), (5, 0), (2, 4), (16, 1), (28, 7), (2, 22)} <= grey.obstacles)

    def test_wall_bean_and_ambush_avoidance(self) -> None:
        wall = self.view("wall_bean")
        self.assertEqual(choose(wall, "常规", trail=list(pilot._init_trail(wall))), "a")
        ambush = self.view("ambush_bean")
        self.assertEqual(
            {(h.next_cell, h.key) for h in ambush.heads},
            {((17, 13), "d"), ((18, 15), "w")},
        )
        self.assertEqual(choose(ambush, "常规", trail=list(pilot._init_trail(ambush))), "s")

    def test_wall_entry_and_moving_gem(self) -> None:
        # 直抵右墙的前置格后才能沿墙吃豆。在内侧提前下转会反复错过同一颗豆。
        entry = self.view("wall_entry")
        self.assertIn((28, 5), entry.beans)
        self.assertEqual(entry.head.next_cell, (27, 4))
        self.assertEqual(choose(entry, "常规", trail=pilot._init_trail(entry), fast=True), "d")
        gem = self.view("wall_gem")
        self.assertEqual(gem.items[(28, 7)], "宝石")
        self.assertEqual(gem.head.next_cell, (28, 9))
        self.assertEqual(choose(gem, "常规", trail=pilot._init_trail(gem)), "w")

    def test_horizontal_popup_and_crossing_enemy(self) -> None:
        hsv = cv2.cvtColor(frame("popup_edge"), cv2.COLOR_BGR2HSV)
        self.assertIsNone(find_head(hsv))
        head = popup_head(hsv, (11, 24), "d")
        self.assertEqual(head.next_cell, (12, 24))
        # 弹字遮住直行部分时不能绕到上一排已经走过的身体上。
        self.assertEqual(pilot._bridge((26, 20), (24, 20), "a"), [(25, 20), (24, 20)])
        crossing = self.view("enemy_crossing")
        self.assertIn(((18, 4), "w"), {(h.next_cell, h.key) for h in crossing.heads})

    def test_virtual_tail_check_refuses_self_trap_and_chases_tail(self) -> None:
        # 构造一个向右进入就被自身和障碍封死的狭小口袋，放一颗诱饵魔豆在口袋里。
        # 蛇头在 (5, 5) 朝上，尾巴在 (3, 7)，左侧开阔且可追尾，右侧仅剩 3 格死口袋。
        trail = [
            (5, 5), (5, 6), (5, 7), (5, 8), (6, 8), (7, 8), (8, 8),
            (8, 7), (8, 6), (8, 5), (8, 4), (7, 4), (6, 4), (5, 4),
            (4, 4), (3, 4), (3, 5), (3, 6), (3, 7),
        ]
        view = View(
            head=Head(5.0, 5.0, "w"),
            body=set(trail),
            enemies=set(),
            heads=[],
            beans={(6, 5)},
            items={},
            obstacles={(7, 5), (7, 6), (7, 7), (6, 7)},
        )
        # 吃 (6, 5) 后只能困在 2 格口袋里无法追尾，应转向左进入开阔区/追尾。
        self.assertEqual(choose(view, "常规", trail=trail), "a")

    def test_consecutive_beans_blind_runway_and_green_arrow_avoidance(self) -> None:
        # 连续两颗豆 (23, 4) 与 (22, 4) 正前方 (20, 4) 是自身蛇身，吃豆连盲会直撞自身。
        trail = [(24, 4), (25, 4), (26, 4), (27, 4), (27, 3), (26, 3), (25, 3), (24, 3), (23, 3), (22, 3), (21, 3), (20, 3), (20, 4)]
        view = View(
            head=Head(24.0, 4.0, "a"),
            body=set(trail),
            enemies=set(),
            heads=[],
            beans={(23, 4), (22, 4)},
            items={(24, 5): "绿箭头"},
            obstacles=set(),
        )
        # 左侧是连豆盲撞蛇身，上方是自身，下方有绿箭头，但相比盲撞自身应选下方避险；
        # 当下方无敌且左/下可比时，常规模式不把绿箭头当目标去主动吃。
        open_view = View(
            head=Head(14.0, 12.0, "d"),
            body={(14, 12), (13, 12), (12, 12), (11, 12), (10, 12)},
            enemies=set(),
            heads=[],
            beans={(20, 12)},
            items={(15, 12): "绿箭头"},
            obstacles=set(),
        )
        self.assertNotEqual(choose(open_view, "常规", trail=[(14, 12), (13, 12), (12, 12), (11, 12), (10, 12)]), "d")
        self.assertEqual(choose(view, "常规", trail=trail), "s")

    def test_should_boost_on_open_straightaway_only(self) -> None:
        trail = [(10, 12), (9, 12), (8, 12), (7, 12), (6, 12)]
        base = View(
            head=Head(10.0, 12.0, "d"),
            body=set(trail),
            enemies=set(),
            heads=[],
            beans={(22, 12)},
            items={},
            obstacles=set(),
        )
        self.assertTrue(should_boost(base, "d", trail=trail))
        # 转弯、距豆 <= 3 格或附近有敌蛇头时必须松键回常速。
        self.assertFalse(should_boost(base, "w", trail=trail))
        self.assertFalse(should_boost(replace(base, beans={(13, 12)}), "d", trail=trail))
        self.assertFalse(should_boost(replace(base, heads=[Head(14.0, 10.0, "s")]), "d", trail=trail))

    def test_trail_bridges_popup_gap_and_rainbow_flash(self) -> None:
        trail = deque([(10, 10), (9, 10), (8, 10), (7, 10), (6, 10)])
        view = View(
            head=Head(12.0, 10.0, "d", rainbow=False),
            body={(12, 10)},
            enemies={(10, 10), (9, 10), (8, 10)},
            heads=[],
            beans={(11, 10), (7, 10)},
            items={},
            obstacles=set(),
        )
        pilot._update_trail(trail, (12, 10), view, length=5, in_rainbow=True)
        self.assertEqual(list(trail), [(12, 10), (11, 10), (10, 10), (9, 10), (8, 10)])
        self.assertEqual(view.body, set(trail))
        self.assertEqual(view.enemies, set())
        self.assertEqual(view.beans, {(7, 10)})

    def test_popup_fake_eyes_and_folded_enemy_head(self) -> None:
        # 得分弹字 +13500 压在橙蛇身上时不得抢占真蛇头识别。
        popup = self.view("popup_fake_eyes")
        self.assertEqual(popup.head.key, "d")
        self.assertEqual(popup.head.next_cell, (19, 1))
        # 粉蛇自身折叠贴身逼近顶墙时仍应通过头颈饱和度梯度检出蛇头。
        folded = self.view("folded_pink_head")
        self.assertIn(((13, 0), "w"), {(h.next_cell, h.key) for h in folded.heads})

    def test_voronoi_open_escape_and_chain_intercept(self) -> None:
        # 大红蛇临时隔断通往蛇尾的路时，面对 554 格开阔地应选 s 脱困而非钻进红蛇口袋。
        esc = self.view("voronoi_escape")
        self.assertEqual(choose(esc, "常规", trail=[(19, 11)] + [(17, 0)] * 25), "s")
        # 37 节长蛇面对前方连排魔豆与迎面粉蛇，连豆盲滑会被敌蛇拐入截杀，应提前转向避开直冲 d。
        chain = self.view("chain_intercept")
        self.assertIn(choose(chain, "常规"), {"w", "s"})
        early = replace(chain, heads=[Head(19.0, 7.0, "a")])
        self.assertIn(choose(early, "常规"), {"w", "s"})

    def test_just_ate_and_wall_bean_staging_and_self_slot(self) -> None:
        # 刚吃完豆子（just_ate=True）不得立刻加速，且不得拐入前方 1 格即撞障碍的盲滑方向。
        trail = [(23, 13), (23, 12), (22, 12), (21, 12)]
        view = View(
            head=Head(23.0, 13.0, "s"),
            body=set(trail),
            enemies=set(),
            heads=[],
            beans={(25, 10)},
            items={},
            obstacles={(25, 13)},
        )
        self.assertFalse(should_boost(replace(view, head=Head(10.0, 12.0, "d"), beans={(22, 12)}), "d", just_ate=True))
        self.assertNotEqual(choose(view, "常规", trail=trail, just_ate=True), "d")

        # 贴左墙的豆子 (0, 5) 无法水平直吃，应自动规划先绕到侧向安全前置格 (0, 4) 或 (0, 6)。
        wall_view = View(
            head=Head(9.0, 3.0, "d"),
            body={(9, 3), (8, 3), (7, 3), (6, 3)},
            enemies=set(),
            heads=[],
            beans={(0, 5)},
            items={},
            obstacles=set(),
        )
        st, fw = wall_view.head.next_cell, wall_view.head.key
        hb = wall_view.body | {st, advance(st, fw, -1)}
        d1, d2 = _enemy_danger(wall_view)
        stage, _ = _pick_safe_target(
            wall_view, st, hb, d1, d2, _normal_targets(wall_view, 4), (), 4, False
        )
        self.assertIn(stage, {(0, 4), (0, 6)})

        # 三面被自身蛇身包夹的死槽应被高风险拒绝。
        slot_trail = [
            (10, 10), (10, 9), (10, 8), (11, 8), (12, 8), (12, 9), (12, 10), (12, 11), (11, 11),
        ]
        slot_view = View(
            head=Head(10.0, 10.0, "s"),
            body=set(slot_trail),
            enemies=set(),
            heads=[],
            beans={(11, 10)},
            items={},
            obstacles=set(),
        )
        self.assertNotEqual(choose(slot_view, "常规", trail=slot_trail), "d")

    def test_rainbow_tracked_and_clash_timeout(self) -> None:
        # 彩虹态传入已知 tracked 时，紧邻的红/粉敌蛇不会被连通域吞并而隐身。
        hsv = cv2.cvtColor(frame("overlap"), cv2.COLOR_BGR2HSV)
        head = find_head(hsv)
        self.assertIsNotNone(head)
        tracked = {head.next_cell}
        view = read_board(hsv, head, tracked=tracked)
        self.assertEqual(view.body, tracked)
        self.assertTrue(len(view.enemies) > 0)

        # 对撞拼刀无双眼 4 秒后恢复时应继续对局，超过 8 秒才报丢失蛇头。
        blank = np.full((836, 960, 3), (180, 160, 20), dtype=np.uint8)
        game = Mock(spec=Game)
        game.frame.side_effect = [frame("approach"), blank, frame("boost"), frame("over")]
        with patch.object(pilot, "monotonic", side_effect=[0.0, 0.0, 0.0, 4.5, 4.6, 4.7]):
            outcome = pilot.play(game, None, Plan("常规"), log=Mock())
        self.assertEqual(outcome.length, 6)

        game_timeout = Mock(spec=Game)
        game_timeout.frame.side_effect = [frame("approach"), blank]
        with patch.object(pilot, "monotonic", side_effect=[0.0, 0.0, 0.0, 8.5]):
            with self.assertRaisesRegex(Stop, "丢失玩家蛇头"):
                pilot.play(game_timeout, None, Plan("常规"), log=Mock())

    def test_bomb_and_navy_enemy_detection(self) -> None:
        # 第二波深蓝长蛇与清场球同时出现：深蓝蛇归入敌蛇而非障碍，且正确检出头部与清场球。
        view = self.view("bomb_and_navy")
        self.assertEqual(view.items.get((25, 10)), "清场球")
        self.assertIn(((21, 22), "s"), {(h.next_cell, h.key) for h in view.heads})
        navy_sample = {(21, 19), (21, 20), (21, 21), (21, 22)}
        self.assertTrue(navy_sample <= view.enemies)
        self.assertFalse(navy_sample & view.obstacles)

    def test_wall_star_corner_pulsing_gem_and_wall_escape(self) -> None:
        # 顶墙 2×2 星星：在 (16, 2) 应上转进入 y=1 贴边进场，不被 room 惩罚逼着沿 y=2 擦肩而过。
        star = self.view("wall_star")
        self.assertEqual(
            choose(star, "常规", trail=list(pilot._init_trail(star)), fast=True),
            "w",
        )

        # 角落脉动缩小的青色宝石（26×14 像素）仍应被 _gems 检出。
        gem_hsv = cv2.cvtColor(frame("wall_corner_gem"), cv2.COLOR_BGR2HSV)
        self.assertEqual(_gems(gem_hsv), {(0, 24)})

        # 右侧敌蛇逼近时，在 (1, 4) 应向下脱困，不向最外圈 (0, 4) 角落死槽退缩。
        esc = self.view("wall_escape")
        self.assertEqual(choose(esc, "常规", trail=list(pilot._init_trail(esc))), "s")

        # 角落豆 (0, 0) 出角方向 3 格处另有豆子 (3, 0)，不应把远端豆子当墙导致放弃角落豆。
        corner_view = View(
            head=Head(0.0, 3.0, "w"),
            body={(0, 3), (0, 4), (0, 5), (0, 6)},
            enemies=set(),
            heads=[],
            beans={(0, 0), (3, 0)},
            items={},
            obstacles=set(),
        )
        st, fw = corner_view.head.next_cell, corner_view.head.key
        hb = corner_view.body | {st, advance(st, fw, -1)}
        d1, d2 = _enemy_danger(corner_view)
        goal, step = _pick_safe_target(
            corner_view, st, hb, d1, d2, _normal_targets(corner_view, 4), (), 4, False
        )
        self.assertEqual(goal, (0, 0))
        self.assertEqual(step, (0, 2))

        # 长蛇（>=20 节）不主动以绿箭头为目标，避免被迫进入失控高速。
        arrow_view = replace(corner_view, beans=set(), items={(10, 10): "绿箭头"})
        self.assertIn((10, 10), _normal_targets(arrow_view, 15))
        self.assertNotIn((10, 10), _normal_targets(arrow_view, 20))

    def test_rainbow_hunt_flicker_vertical_popup_and_fast_release(self) -> None:
        # 构造连续步进序列验证：
        # 1) 单帧彩虹闪光不触发 hunt；
        # 2) 纵向进食后 0.4s 出现 180° 反向假头时被丢弃而非翻向；
        # 3) 真正彩虹期间出现短暂 rainbow=False 闪断时不重置 rainbow_start，6.2s 后按时停猎；
        # 4) 连续高速步后首格恢复常速（dt=0.18s）立即解除 fast。
        dummy = np.zeros((16, 16, 3), dtype=np.uint8)
        opening_head = Head(10.0, 10.0, "s")
        opening_body = {(10, 10), (10, 9), (10, 8), (10, 7), (10, 6)}
        opening_view = View(opening_head, opening_body, set(), [], {(10, 11)}, {}, set())

        # 每步对应 (now, head, view, ended_flag)
        steps = [
            # 1) t=1.08: 吃 (10, 11) 且单帧误判 rainbow=True -> rainbow_steps=1，不得开启 hunt
            (1.08, Head(10.0, 11.0, "s", rainbow=True), View(Head(10.0, 11.0, "s", True), {(10, 11), (10, 10), (10, 9), (10, 8), (10, 7)}, set(), [], set(), {}, set()), False),
            # 2) t=1.48: 纵向吃豆弹字 0.4s 后把 's' 翻转成 'w' -> 必须丢弃，不调用 choose
            (1.48, Head(10.0, 12.0, "w", rainbow=False), None, False),
            # 3) t=1.56: 恢复正确 's'，dt=(1.56-1.08)/1=0.48s（常速）-> 经过此步进入常规
            (1.56, Head(10.0, 12.0, "s", rainbow=False), View(Head(10.0, 12.0, "s"), {(10, 12), (10, 11), (10, 10), (10, 9), (10, 8)}, set(), [], set(), {}, set()), False),
            # 4) t=4.20 (>2.5s 后): 清理上次误判，随后高速两步 (dt=0.09, 0.09) -> fast=True
            (4.20, Head(10.0, 13.0, "s", rainbow=False), View(Head(10.0, 13.0, "s"), {(10, 13), (10, 12), (10, 11), (10, 10), (10, 9)}, set(), [], set(), {}, set()), False),
            (4.29, Head(10.0, 14.0, "s", rainbow=False), View(Head(10.0, 14.0, "s"), {(10, 14), (10, 13), (10, 12), (10, 11), (10, 10)}, set(), [], set(), {}, set()), False),
            (4.38, Head(10.0, 15.0, "s", rainbow=False), View(Head(10.0, 15.0, "s"), {(10, 15), (10, 14), (10, 13), (10, 12), (10, 11)}, set(), [], set(), {}, set()), False),
            # 5) t=4.56: 首格恢复常速 (dt=0.18s) -> fast 立即回落为 False
            (4.56, Head(10.0, 16.0, "s", rainbow=False), View(Head(10.0, 16.0, "s"), {(10, 16), (10, 15), (10, 14), (10, 13), (10, 12)}, set(), [], set(), {}, set()), False),
            # 6) t=10.0, 10.2: 真正彩虹连续 2 步 -> 第 2 步开启 hunt=True (rainbow_start=10.0)
            (10.0, Head(10.0, 17.0, "s", rainbow=True), View(Head(10.0, 17.0, "s", True), {(10, 17)}, set(), [], set(), {}, set()), False),
            (10.2, Head(10.0, 18.0, "s", rainbow=True), View(Head(10.0, 18.0, "s", True), {(10, 18)}, set(), [], set(), {}, set()), False),
            # 7) t=11.8: 短暂闪断 in_rainbow=False (距离 last_rainbow=1.6s <= 2.5s)，不应重置 rainbow_start
            (11.8, Head(10.0, 19.0, "s", rainbow=False), View(Head(10.0, 19.0, "s"), {(10, 19), (10, 18), (10, 17), (10, 16), (10, 15)}, set(), [], set(), {}, set()), False),
            # 8) t=16.5: 仍在彩虹但已超过 10.0 + 6.2 = 16.2s -> 必须保持 hunt=False，避免无敌结束前夕仍撞敌蛇
            (16.5, Head(10.0, 20.0, "s", rainbow=True), View(Head(10.0, 20.0, "s", True), {(10, 20)}, set(), [], set(), {}, set()), False),
            # 9) t=16.7: 结束
            (16.7, None, None, True),
        ]
        times = [0.0, 0.0, 1.0] + [t for t, _, _, _ in steps]
        heads = [opening_head] + [h for _, h, _, _ in steps]
        views = [opening_view] + [v for _, _, v, _ in steps if v is not None]
        ended_flags = [flag for _, _, v, flag in steps if v is None]

        calls: list[tuple[tuple[int, int], bool, bool]] = []

        def fake_choose(view: View, mode: str, **kwargs) -> str:
            calls.append((view.head.next_cell, kwargs["fast"], kwargs["hunt"]))
            return "s"

        game = Mock(spec=Game)
        game.frame.return_value = dummy
        with (
            patch.object(pilot, "monotonic", side_effect=times),
            patch.object(pilot, "find_head", side_effect=heads),
            patch.object(pilot, "read_board", side_effect=views),
            patch.object(pilot, "rainbow_segment", return_value=True),
            patch.object(pilot, "ended", side_effect=ended_flags),
            patch.object(pilot, "choose", side_effect=fake_choose),
            patch.object(pilot, "should_boost", return_value=False),
        ):
            pilot.play(game, None, Plan("常规"), log=Mock())

        # (10, 12) 的 'w' 假头被丢弃，calls 仅包含合法步进
        by_cell = {cell: (fast, hunt) for cell, fast, hunt in calls}
        self.assertEqual(len(calls), 10)
        self.assertEqual(by_cell[(10, 11)], (False, False))  # 单帧彩虹闪光不开启 hunt
        self.assertEqual(by_cell[(10, 15)], (True, False))   # 连续高速步 -> fast=True
        self.assertEqual(by_cell[(10, 16)], (False, False))  # 首格常速立即降回 fast=False
        self.assertEqual(by_cell[(10, 17)], (False, False))  # 彩虹第 1 步尚未满 2 步
        self.assertEqual(by_cell[(10, 18)], (False, True))   # 彩虹第 2 步正式开启 hunt
        self.assertEqual(by_cell[(10, 19)], (False, False))  # 闪断帧不狩猎但不重置计时
        self.assertEqual(by_cell[(10, 20)], (False, False))  # 超过 6.2s 停猎（未被闪断重置）

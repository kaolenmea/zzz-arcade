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
    Cell,
    Head,
    Statics,
    View,
    _gems,
    advance,
    ended,
    find_head,
    popup_head,
    rainbow_head,
    read_board,
    see,
)
from zzz_arcade.games.snake.brain import choose
from zzz_arcade.games.snake.enemies import EnemyTracker, Snake, pinpoint
from zzz_arcade.games.snake.goals import Plan
from zzz_arcade.games.snake.planner import Planner


def heads(view: View) -> set[tuple[tuple[int, int], str]]:
    """单看这一帧，追踪器给出的敌蛇头和朝向。"""
    return {(s.cells[0], s.key) for s in EnemyTracker().update(view.shades, view.covered, 0.0)}


def frame(name: str) -> np.ndarray:
    return cv2.imread(str(Path(__file__).parent / "testdata" / "snake" / "pilot" / f"{name}.jpg"))


class Clock:
    """假时钟：每取一帧就把时间拨到那一帧的时刻，异常则在取帧时抛出。"""

    def __init__(self, frames) -> None:
        self.frames = iter(frames)
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def frame(self, box=None):
        self.now, image = next(self.frames)
        if isinstance(image, Exception):
            raise image
        return image


class FakePlanner:
    """代替推演库：记下每次规划收到的蛇头和局势，按给定规则出招，默认直行。"""

    def __init__(self, decide=lambda view, **_: view.head.key) -> None:
        self.decide = decide
        self.calls: list[tuple[View, dict]] = []
        self.trails: list[list[Cell]] = []

    def plan(self, view, trail, snakes, **situation):
        self.calls.append((view, situation))
        self.trails.append(list(trail))
        return self.decide(view, **situation), False

    def close(self) -> None:
        pass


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
        # 正前方第二格是紫蛇身，需在相撞前离开这一行。
        view.heads = [Head(16.0, 4.0, "s"), Head(22.0, 6.0, "s"), Head(24.0, 16.0, "a")]
        self.assertIn(choose(view, "加速"), {"w", "s"})

    def test_head_during_flash(self) -> None:
        view = self.view("shine")
        self.assertEqual(view.head.key, "w")
        self.assertEqual(view.head.next_cell, (21, 8))
        self.assertEqual(view.body, {(21, y) for y in range(8, 13)})

    def test_rainbow_head_behind_sparkles(self) -> None:
        # 实机：彩虹期间四成的步子靠推算，星光和弹字粘住眼睛；有一次 2.5 秒没认出来，彩虹结束时正顶着自己的身体。
        for name, near, head in (
            ("rainbow_popup", (18, 2), (17.2, 2.0, "a")),
            ("rainbow_sparkle", (20, 7), (19.0, 6.8, "w")),
        ):
            with self.subTest(name):
                hsv = cv2.cvtColor(frame(name), cv2.COLOR_BGR2HSV)
                self.assertIsNone(find_head(hsv))
                found = rainbow_head(hsv, near, set("wasd"))
                self.assertEqual(found.key, head[2])
                self.assertAlmostEqual(found.x, head[0], delta=0.1)
                self.assertAlmostEqual(found.y, head[1], delta=0.1)
        self.assertIsNone(rainbow_head(cv2.cvtColor(frame("lit_blocks"), cv2.COLOR_BGR2HSV), (14, 12), set("wasd")))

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
        self.assertFalse(view.beans & view.enemies)
        self.assertFalse(view.items.keys() & view.enemies)

    def test_collision(self) -> None:
        view = self.view("meeting")
        self.assertEqual(view.head.next_cell, (9, 10))
        self.assertEqual(len(view.body), 5)
        self.assertIn(((8, 10), "w"), heads(view))
        view.heads = [Head(8.0, 10.0, "w")]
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

    def test_game_over(self) -> None:
        self.assertTrue(ended(cv2.cvtColor(frame("over"), cv2.COLOR_BGR2HSV)))
        self.assertFalse(ended(cv2.cvtColor(frame("spikes"), cv2.COLOR_BGR2HSV)))

    def test_turn_once_per_cell(self) -> None:
        game = Mock(spec=Game)
        approach, boost = frame("approach"), frame("boost")
        clock = Clock([
            (0.0, approach), (0.0, approach), (0.55, boost), (0.57, boost), (0.59, boost), (0.65, frame("over")),
        ])
        game.frame.side_effect = clock.frame
        planner = FakePlanner(lambda view, **_: "s")
        with patch.object(pilot, "perf_counter", clock), patch.object(pilot, "Planner", return_value=planner):
            outcome = pilot.play(game, None, Plan("常规"), log=Mock())
        self.assertEqual(len(planner.calls), 1)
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
        clock = Clock([(0.0, frame("approach")), (0.55, frame("boost")), (0.55, Stop("F10"))])
        game.frame.side_effect = clock.frame
        with patch.object(pilot, "perf_counter", clock):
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
        self.assertEqual(heads(red_l), {((12, 9), "s"), ((19, 2), "d")})
        ambush = self.view("ambush_bean")
        self.assertEqual(heads(ambush), {((17, 13), "d"), ((18, 15), "w")})
        grey = self.view("grey_blocks")
        self.assertTrue({(0, 1), (5, 0), (2, 4), (16, 1), (28, 7), (2, 22)} <= grey.obstacles)

    def test_horizontal_popup_and_crossing_enemy(self) -> None:
        hsv = cv2.cvtColor(frame("popup_edge"), cv2.COLOR_BGR2HSV)
        self.assertIsNone(find_head(hsv))
        head = popup_head(hsv, (11, 24), "d", {(x, 24) for x in range(5, 12)})
        self.assertEqual(head.next_cell, (12, 24))
        # 弹字遮住直行部分时不能绕到上一排已经走过的身体上。
        self.assertEqual(pilot._bridge((26, 20), (24, 20), "a"), [(25, 20), (24, 20)])

    def test_popup_ignores_own_body_in_the_next_row(self) -> None:
        # 实机：沿上墙折返吃豆，弹字盖住蛇头，下一排紧贴着比蛇头多伸出一格的自身蛇身。
        # 把那排身体的末端当成蛇头前框会提前一格转弯，撞上自己。
        hsv = cv2.cvtColor(frame("popup_fold"), cv2.COLOR_BGR2HSV)
        self.assertIsNone(find_head(hsv))
        self.assertIsNone(popup_head(hsv, (24, 0), "a", {(x, 1) for x in range(23, 29)}))
        # 实机：弹字正好盖住上一排的身体，蛇头还在 (9, 22) 往下走，那排身体的边缘已经被当成 (10, 22) 的蛇头。
        hsv = cv2.cvtColor(frame("popup_row_above"), cv2.COLOR_BGR2HSV)
        self.assertIsNone(popup_head(hsv, (9, 22), "d", {(9, 21)} | {(10, y) for y in range(12, 22)}))

    def test_trail_bridges_popup_gap_and_rainbow_flash(self) -> None:
        trail = deque([(10, 10), (9, 10), (8, 10), (7, 10), (6, 10)])
        view = View(
            head=Head(12.0, 10.0, "d", rainbow=False),
            body={(12, 10)},
            enemies={(10, 10), (9, 10), (8, 10)},
            beans={(11, 10), (7, 10)},
            items={},
            obstacles=set(),
        )
        pilot._update_trail(trail, (12, 10), view, length=5, in_rainbow=True)
        self.assertEqual(list(trail), [(12, 10), (11, 10), (10, 10), (9, 10), (8, 10)])
        self.assertEqual(view.body, set(trail))
        self.assertEqual(view.enemies, set())
        self.assertEqual(view.beans, {(7, 10)})

    def test_tail_under_a_popup_is_kept(self) -> None:
        # 实机：吃豆的弹字盖住了蛇尾两节，轨迹把它们剪掉后，规划器以为马上会空出来的格子其实还是蛇身。
        trail = deque([(15, 9), (15, 10), (16, 10), (17, 10), (18, 10), (19, 10), (19, 9), (18, 9), (18, 8)])
        body = {(16, 9), (15, 9), (15, 10), (16, 10), (17, 10), (18, 10), (19, 10)}
        popup = {(18, 9), (19, 9), (20, 9), (21, 9)}
        view = View(Head(15.6, 9.0, "d"), set(body), set(), set(), {}, set(), covered=popup)
        pilot._update_trail(trail, (16, 9), view, length=7, in_rainbow=False)
        self.assertEqual(trail[-1], (18, 9))
        view = View(Head(15.6, 9.0, "d"), set(body), set(), set(), {}, set())
        pilot._update_trail(trail, (16, 9), view, length=7, in_rainbow=False)
        self.assertEqual(trail[-1], (19, 10))

    def test_popup_fake_eyes(self) -> None:
        # 得分弹字 +13500 压在橙蛇身上时不得抢占真蛇头识别。
        popup = self.view("popup_fake_eyes")
        self.assertEqual(popup.head.key, "d")
        self.assertEqual(popup.head.next_cell, (19, 1))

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
        clock = Clock([(0.0, frame("approach")), (4.5, blank), (4.6, frame("boost")), (4.7, frame("over"))])
        game.frame.side_effect = clock.frame
        with patch.object(pilot, "perf_counter", clock), patch.object(pilot, "Planner", return_value=FakePlanner()):
            outcome = pilot.play(game, None, Plan("常规"), log=Mock())
        self.assertEqual(outcome.length, 6)

        game_timeout = Mock(spec=Game)
        clock = Clock([(0.0, frame("approach"))] + [(8.5, blank)] * 5)
        game_timeout.frame.side_effect = clock.frame
        with patch.object(pilot, "perf_counter", clock), patch.object(pilot, "Planner", return_value=FakePlanner()):
            with self.assertRaisesRegex(Stop, "丢失玩家蛇头"):
                pilot.play(game_timeout, None, Plan("常规"), log=Mock())

    def test_bomb_and_navy_enemy_detection(self) -> None:
        # 第二波深蓝长蛇与清场球同时出现：深蓝蛇归入敌蛇而非障碍，且正确检出头部与清场球。
        view = self.view("bomb_and_navy")
        self.assertEqual(view.items.get((25, 10)), "清场球")
        self.assertIn(((21, 22), "s"), heads(view))
        navy_sample = {(21, 19), (21, 20), (21, 21), (21, 22)}
        self.assertTrue(navy_sample <= view.enemies)
        self.assertFalse(navy_sample & view.obstacles)

    def test_head_tinted_by_ice_snake(self) -> None:
        # 贴着冰蛇走时红头被映成粉红，既不能漏掉，也不能当成彩虹无敌。
        head = self.view("tinted_head").head
        self.assertEqual((head.next_cell, head.key, head.rainbow), ((13, 14), "s", False))

    def test_blocks_lit_by_ice_snake(self) -> None:
        # 冰蛇的亮光把灰块照得偏亮偏蓝，漏认就会一头撞上去。
        blocks = {(11, 1), (13, 4), (14, 5), (14, 6)} | {(x, 0) for x in range(12, 17)}
        self.assertLessEqual(blocks, self.view("lit_blocks").obstacles)

    def test_ice_snake_lit_by_red_snake(self) -> None:
        # 贴着红蛇的两节冰蛇被映得偏紫，漏认就会以为那里有路。
        self.assertLessEqual({(19, 13), (20, 13)}, self.view("red_lit_ice").enemies)

    def test_corner_pulsing_gem(self) -> None:
        # 角落脉动缩小的青色宝石（26×14 像素）仍应被 _gems 检出。
        gem_hsv = cv2.cvtColor(frame("wall_corner_gem"), cv2.COLOR_BGR2HSV)
        self.assertEqual(_gems(gem_hsv), {(0, 24)})
        gem = self.view("wall_gem")
        self.assertEqual(gem.items[(28, 7)], "宝石")
        self.assertEqual(gem.head.next_cell, (28, 9))

    def drive(
        self, steps, *, body: int = 5, items=None, beans=frozenset(), decide=lambda view, **_: "s",
        popup=None, shades=None, tinted=frozenset(),
    ):
        """让蛇头从 (10, 10) 出发朝下走，steps 每项是 (时刻, 蛇头或 None, 这一帧看到的豆)；返回规划器。

        tinted 是开局之后一直认不出颜色的蛇身格子。
        """
        dummy = np.zeros((16, 16, 3), dtype=np.uint8)

        def board(head: Head, food, unseen=tinted) -> View:
            x, y = head.next_cell
            cells = {(x, y)} if head.rainbow else {(x, y - i) for i in range(body)}
            return View(head, cells - unseen, set(shades or ()), set(food), {}, set(), shades or {})

        opening = board(Head(10.0, 10.0, "s"), beans, frozenset())
        opening.items = dict(items or {})
        clock = Clock([(0.0, dummy)] + [(t, dummy) for t, _, _ in steps])
        looks = iter([opening.head] + [head for _, head, _ in steps])
        now_beans = iter([beans] + [food for _, _, food in steps])
        current: list = []

        def find(hsv):
            current[:] = [next(now_beans)]
            return next(looks)

        boards = iter([opening])
        planner = FakePlanner(decide)
        game = Mock(spec=Game)
        game.frame.side_effect = clock.frame
        with (
            patch.object(pilot, "perf_counter", clock),
            patch.object(pilot, "Planner", return_value=planner),
            patch.object(pilot, "find_head", side_effect=find),
            patch.object(pilot, "read_board", side_effect=lambda hsv, head, **_: next(boards, None) or board(head, current[0])),
            patch.object(pilot, "popup_head", side_effect=lambda *_: popup and popup(clock.now)),
            patch.object(pilot, "rainbow_head", return_value=None),
            patch.object(pilot, "rainbow_segment", return_value=True),
            patch.object(pilot, "ended", side_effect=lambda hsv: clock.now >= steps[-1][0]),
        ):
            pilot.play(game, None, Plan("常规"), log=Mock())
        return planner

    def test_rainbow_flicker(self) -> None:
        # 单帧彩虹闪光不算无敌；真正的彩虹从第二格起算无敌，中途短暂闪断不重新计时。
        glow = lambda y: Head(10.0, float(y), "s", rainbow=True)  # noqa: E731
        plain = lambda y: Head(10.0, float(y), "s")  # noqa: E731
        planner = self.drive([
            (1.0, glow(11), ()),
            (1.2, plain(12), ()),
            (4.2, plain(13), ()),
            (10.0, glow(14), ()),
            (10.2, glow(15), ()),
            (11.8, plain(16), ()),
            (16.5, glow(17), ()),
            (16.7, None, ()),
        ])
        left = {view.head.next_cell[1]: round(s["rainbow"], 1) for view, s in planner.calls}
        self.assertEqual(left, {11: 0.0, 12: 0.0, 13: 0.0, 14: 0.0, 15: 8.3, 16: 0.0, 17: 2.0})

    def test_popup_hides_head(self) -> None:
        # 弹字把蛇头方向翻转 180° 时丢弃假头，按步速推算它到了下一格照常决策；重新看清后不重复决策。
        planner = self.drive([
            (1.00, Head(10.0, 10.1, "s"), {(10, 12)}),
            (1.18, Head(10.0, 11.1, "s"), set()),
            (1.37, Head(10.0, 11.0, "w"), set()),
            (1.40, Head(10.0, 12.3, "s"), set()),
            (1.55, Head(10.0, 13.1, "s"), set()),
            (1.70, None, set()),
        ])
        self.assertEqual([view.head.next_cell for view, _ in planner.calls], [(10, y) for y in (11, 12, 13, 14)])

    def test_pending_tail_growth(self) -> None:
        # 宝石让蛇尾停 5 步，豆子停 1 步，从吃到后的下一格停起，再往后每走一格少等一步。
        # 实机：吃到后的下一格就当蛇尾已经停完，再下一格拐进了还没让开的尾巴。
        planner = self.drive([
            (1.2, Head(10.0, 11.0, "s"), ()),
            (1.4, Head(10.0, 12.0, "s"), ()),
            (1.6, Head(10.0, 13.0, "s"), ()),
            (1.8, None, ()),
        ], body=4, beans={(10, 11)})
        self.assertEqual([s["grow"] for _, s in planner.calls], [1, 1, 0])
        planner = self.drive([
            (1.2, Head(10.0, 11.0, "s"), {(10, 13)}),
            (1.4, Head(10.0, 12.0, "s"), {(10, 13)}),
            (1.6, Head(10.0, 13.0, "s"), set()),
            (1.8, None, set()),
        ], body=4, items={(10, 11): "宝石"})
        self.assertEqual([s["grow"] for _, s in planner.calls], [5, 5, 5])

    def test_head_ahead_of_schedule_is_doubted(self) -> None:
        # 实机：弹字让双眼的位置一下子靠前一格，40 毫秒后又回到原处。按那一帧决策会提前一格转弯撞上自己。
        planner = self.drive([
            (1.00, Head(10.0, 10.2, "s"), ()),
            (1.04, Head(10.0, 11.4, "s"), ()),
            (1.08, Head(10.0, 10.66, "s"), ()),
            (1.20, Head(10.0, 11.35, "s"), ()),
            (1.24, None, ()),
        ])
        self.assertEqual([(round(s["now"], 2), v.head.next_cell) for v, s in planner.calls], [(1.0, (10, 11)), (1.2, (10, 12))])

    def test_head_cannot_face_a_way_never_pressed(self) -> None:
        # 实机：弹字盖住半个蛇头，朝下的头认成朝上，据此多按了一次上键，下一格就拐进自己身上。
        steps = [(1.0, Head(10.0, 10.2, "s"), ()), (1.16, Head(10.12, 11.0, "d"), ())]
        steps += [(1.16 + 0.02 * i, None, ()) for i in range(1, 28)]
        steps += [(1.72, Head(13.0, 11.4, "w"), ()), (1.76, Head(13.0, 11.65, "s"), ()), (1.85, Head(13.12, 12.0, "d"), ()), (1.87, None, ())]
        planner = self.drive(steps, decide=lambda view, **_: "s" if view.head.next_cell == (13, 11) else "d")
        cells = [view.head.next_cell for view, _ in planner.calls]
        self.assertEqual(cells, [(10, 11), (11, 11), (12, 11), (13, 11), (13, 12), (14, 12)])

    def test_guessed_cells_are_kept_when_the_head_reappears_ahead(self) -> None:
        # 实机：弹字连挡八格，推算四格（中间拐了弯）后停下，蛇头在推算的正前方露面。把推算的格子当错的退掉，
        # 蛇身就少了那几格，之后钻进自己围出的死洞。
        steps = [(1.0, Head(10.0, 10.2, "s"), ()), (1.16, Head(10.0, 11.12, "s"), ())]
        steps += [(1.16 + 0.02 * i, None, ()) for i in range(1, 50)]
        steps += [(2.22, Head(11.88, 11.0, "a"), ()), (2.24, None, ())]
        turns = {(10, 11): "s", (13, 12): "w", (13, 11): "a", (11, 11): "a"}
        planner = self.drive(steps, body=8, decide=lambda view, **_: turns.get(view.head.next_cell, "d"))
        cells = [view.head.next_cell for view, _ in planner.calls]
        self.assertEqual(cells, [(10, 11), (10, 12), (11, 12), (12, 12), (13, 12), (13, 11), (11, 11)])
        self.assertLessEqual({(12, 11), (13, 11), (13, 12), (12, 12), (11, 12), (10, 12)}, planner.calls[-1][0].body)

    def test_tinted_segments_do_not_shorten_the_trail(self) -> None:
        # 实机：冰蛇的光把贴着它的四节红身映成粉红，认不出来。按看得见的格数算蛇长会裁掉还没离开的尾巴，
        # 跟着尾巴走时就钻进去了。
        steps = [(1.0 + 0.18 * i, Head(10.0, 10.1 + i, "s"), ()) for i in range(8)] + [(2.3, None, ())]
        planner = self.drive(steps, body=16, tinted={(10, y) for y in range(5, 9)})
        for trail in planner.trails:
            x, y = trail[0]
            self.assertEqual(trail[:16], [(x, y - i) for i in range(16)])

    def test_short_snake_hidden_by_a_popup(self) -> None:
        # 对撞后可能只剩两三节，推算的格数不能超过蛇身轨迹。
        steps = [(1.0, Head(10.0, 10.2, "s"), ())] + [(1.0 + 0.02 * i, None, ()) for i in range(1, 50)]
        planner = self.drive(steps, body=2)
        self.assertEqual([view.head.next_cell for view, _ in planner.calls], [(10, 11), (10, 12)])

    def test_no_guessing_during_a_clash(self) -> None:
        # 实机：和金蛇迎头对撞时双方原地僵持约 0.4 秒，双眼被爆炸盖住。照常推算会连发转向键，僵持一结束就拐进自己身上。
        gold = {(10, 12): ("金", 250.0), (10, 13): ("金", 245.0), (10, 14): ("金", 240.0)}
        steps = [(1.0, Head(10.0, 10.2, "s"), ()), (1.16, Head(10.0, 11.12, "s"), ())]
        steps += [(1.16 + 0.03 * i, None, ()) for i in range(1, 20)]
        planner = self.drive(steps, shades=gold, decide=lambda view, **_: "d" if view.head.next_cell[1] == 12 else "s")
        self.assertEqual([view.head.next_cell for view, _ in planner.calls], [(10, 11), (10, 12)])

    def test_rainbow_passes_through_enemies_while_hidden(self) -> None:
        # 实机：彩虹状态穿过红蛇，击杀弹字盖住双眼。当成对撞停下推算会一直直走，三格后撞上自己。
        red = {(10, 12): ("红", 254.0), (10, 13): ("红", 254.0), (10, 14): ("红", 254.0)}
        steps = [(1.0, Head(10.0, 10.2, "s", rainbow=True), ()), (1.16, Head(10.0, 11.12, "s", rainbow=True), ())]
        steps += [(1.16 + 0.03 * i, None, ()) for i in range(1, 20)]
        planner = self.drive(steps, shades=red, decide=lambda view, **_: "d" if view.head.next_cell[1] == 13 else "s")
        self.assertEqual([view.head.next_cell for view, _ in planner.calls][:4], [(10, 11), (10, 12), (10, 13), (11, 13)])

    def test_own_body_is_never_an_enemy(self) -> None:
        # 实机：红蛇贴着我方身体，闪光让我方那一格读成红色，追踪器把它接成了红蛇的头。
        red = [(11, 9), (12, 9), (13, 9), (14, 9)]
        shades = {c: ("红", 254.0) for c in [(10, 9), *red]}
        with patch.object(EnemyTracker, "update", return_value=[]) as update:
            self.drive([(1.0, Head(10.0, 10.2, "s"), ()), (1.1, None, ())], shades=shades, items={(20, 20): "绿箭头"})
        self.assertEqual(set(update.call_args.args[0]), set(red))

    def test_head_catching_up_after_a_stutter_is_trusted(self) -> None:
        # 实机：加速时一格才 86 毫秒，画面卡一下再追上来就会超前半格多。这时改信推算反而落后一格，转弯转晚了。
        steps = [(1.0, Head(10.0, 10.2, "s"), ()), (1.02, Head(10.0, 10.4, "s"), ())]
        steps += [(1.20, Head(10.0, 13.05, "s"), ()), (1.22, None, ())]
        with patch.object(FakePlanner, "plan", autospec=True) as plan:
            plan.side_effect = lambda planner, view, trail, snakes, **s: planner.calls.append((view, s)) or ("s", True)
            planner = self.drive(steps)
        self.assertEqual([call[0].head.next_cell for call in planner.calls if call[1]["now"] == 1.20], [(10, 13)] * 2)

    def test_popup_edge_ahead_of_schedule_is_refused(self) -> None:
        # 实机：弹字压着上一排自己的蛇身，那排身体的下沿被当成刚拐弯的蛇头前框，36 毫秒就“走”了一格，
        # 之后按错位的位置出招撞上底墙。真的前框按步速走，照常采信。
        def edge(now: float) -> Head | None:
            if 1.0 < now < 1.10:
                return Head(11.09, 11.0, "d")
            return Head(10.0 + (now - 1.156) / 0.174, 11.0, "d") if now > 1.18 else None

        steps = [(1.0, Head(10.0, 10.2, "s"), ())] + [(1.0 + 0.036 * i, None, ()) for i in range(1, 13)]
        planner = self.drive(steps, decide=lambda view, **_: "d", popup=edge)
        calls = [(round(s["now"], 2), view.head.next_cell) for view, s in planner.calls]
        self.assertEqual([cell for _, cell in calls], [(10, 11), (11, 11), (12, 11)])
        self.assertGreater(calls[1][0], 1.15)

    def test_arrow_starts_at_the_cell_centre(self) -> None:
        # 实机：踏进箭头格后的第一格仍是常速。弹字盖住蛇头时按加速推算会早半格左右，提前转弯撞上自己。
        steps = [(1.0, Head(10.0, 10.1, "s"), ())] + [(1.0 + 0.02 * i, None, ()) for i in range(1, 19)]
        planner = self.drive(steps, items={(10, 11): "绿箭头"})
        first: dict[int, dict] = {}
        for view, s in planner.calls:
            first.setdefault(view.head.next_cell[1], s)
        self.assertEqual(list(first), [11, 12, 13])
        self.assertAlmostEqual(first[11]["arrow_wait"], 0.157, places=3)
        self.assertGreater(first[12]["now"] - first[11]["now"], 0.16)
        self.assertLess(first[13]["now"] - first[12]["now"], 0.13)

    def test_arrow_lasts_ten_seconds(self) -> None:
        # 实机：以为只有 9 秒，最后一秒按步速又补记了 1.5 秒，箭头失效后吃豆挡住蛇头，推算快了一格，提前拐进尖刺雷。
        times = [1.0, 1.157]
        times += [times[-1] + 0.118 * i for i in range(1, 11)]
        heads = [Head(10.0, 10.1 + i, "s") for i in range(12)]
        planner = self.drive([(t, h, ()) for t, h in zip(times, heads)] + [(2.4, None, ())], items={(10, 11): "绿箭头"})
        ends = {round(s["now"] + s["arrow"], 3) for _, s in planner.calls if s["arrow"]}
        self.assertEqual(ends, {11.157})

    def test_turning_is_not_an_arrow(self) -> None:
        # 实机：常速连续转弯时每格只要 0.14 秒左右，被认成绿箭头还在。
        steps, x, y = [], 10, 10
        for i in range(12):
            steps.append((1.0 + 0.138 * i, Head(x + 0.1, y, "d") if i % 2 else Head(x, y + 0.1, "s"), ()))
            x, y = (x + 1, y) if i % 2 else (x, y + 1)
        planner = self.drive(
            [*steps, (2.7, None, ())], decide=lambda view, lead=None, **_: {"s": "d", "d": "s"}[lead or view.head.key],
        )
        self.assertEqual(len({view.head.next_cell for view, _ in planner.calls}), 12)
        self.assertEqual({s["arrow"] for _, s in planner.calls}, {0.0})

    def test_late_sighting_is_not_an_arrow(self) -> None:
        # 实机：弹字让蛇头快走完一格才露出来，32 毫秒后又跨了一格，被当成吃了绿箭头，之后提前转弯撞上自己。
        planner = self.drive([
            (1.000, Head(10.0, 10.2, "s"), ()),
            (1.140, Head(10.0, 10.95, "s"), ()),
            (1.300, Head(10.0, 11.95, "s"), ()),
            (1.332, Head(10.0, 12.1, "s"), ()),
            (1.508, Head(10.0, 13.38, "s"), ()),
            (1.600, None, ()),
        ])
        self.assertEqual({s["arrow"] for _, s in planner.calls}, {0.0})

    def test_boost_takes_effect_after_a_delay(self) -> None:
        # 实机：按下加速键那一格要走 0.115 秒而不是 0.086 秒，按后者推算会赶在上一格之前按下转向键，拐进尖刺。
        # 松开后还会快 0.073 秒，那一格走 0.099 秒左右，下一格才是常速的 0.174 秒。
        steps = [(1.0, Head(10.0, 10.1, "s"), ())] + [(1.0 + 0.005 * i, None, ()) for i in range(1, 100)]
        times = {}
        for released in (False, True):
            with patch.object(FakePlanner, "plan", autospec=True) as plan:
                # 第一格按下，松开的那次由提前算好的第二格决定
                plan.side_effect = lambda planner, view, trail, snakes, **s: planner.calls.append((view, s)) or (
                    "s", not (released and ("lead" in s or view.head.next_cell[1] > 11))
                )
                planner = self.drive(steps)
            first = times[released] = {}
            for view, s in planner.calls:
                first.setdefault(view.head.next_cell[1], s["now"])
        pressed = times[False][12]
        self.assertTrue(0.103 < pressed - times[False][11] < 0.115)
        self.assertAlmostEqual(times[False][13] - pressed, 0.086, delta=0.006)
        self.assertGreater(times[True][13] - pressed, 0.155)
        self.assertLess(times[True][14] - pressed, 0.30)

    def test_arrow_noticed_by_speed(self) -> None:
        # 弹字下压过绿箭头时看不见它消失，但连续两格都快于常速就说明箭头生效；恢复常速后立即取消。
        times = [1.0 + 0.118 * i for i in range(6)]
        times += [times[-1] + 0.174 * i for i in range(1, 5)]
        planner = self.drive([(t, Head(10.0, 10.7 + i, "s"), ()) for i, t in enumerate(times)] + [(times[-1] + 0.05, None, ())])
        arrow = [s["arrow"] > 0 for _, s in planner.calls]
        self.assertFalse(arrow[0])
        self.assertTrue(arrow[4])
        self.assertFalse(arrow[-1])


class SnakeTrackerTests(unittest.TestCase):
    def shades(self, *snakes) -> dict[tuple[int, int], tuple[str, float]]:
        """每条蛇给 (色系, 从头到尾的格子)，颜色从头到尾逐节变浅。"""
        return {c: (kind, 250.0 - 5 * i) for kind, cells in snakes for i, c in enumerate(cells)}

    def test_follows_head_of_a_single_colored_snake(self) -> None:
        # 红蛇前半段是同一种纯色，单看一帧分不出头尾，要靠新长出来的格子认。
        tracker = EnemyTracker()
        cells = [(5, 5)]
        for i in range(8):
            snakes = tracker.update({c: ("红", 254.0) for c in cells}, set(), 0.15 * i)
            cells.insert(0, (6 + i, 5))
        self.assertEqual([s.cells for s in snakes], [cells[1:]])
        self.assertEqual(snakes[0].key, "d")
        self.assertEqual(snakes[0].moved, (0.15 * 6, 0.15 * 7))

    def test_popup_over_the_corner_does_not_cut_the_snake(self) -> None:
        # 实机：红蛇拐弯那一格被弹字盖住，前后接不上时真头会被当成不动的墙。
        tracker = EnemyTracker()
        body = [(20 - i, 0) for i in range(6)]
        tracker.update(self.shades(("红", body)), set(), 0.0)
        shades = self.shades(("红", [(21, 1), (21, 0), *body]))
        del shades[21, 0]
        snakes = tracker.update(shades, {(21, 0)}, 0.3)
        self.assertEqual([s.cells for s in snakes], [[(21, 1), (21, 0), *body]])

    def test_unseen_head_is_marked(self) -> None:
        tracker = EnemyTracker()
        body = [(10, 13), (10, 14), (10, 15)]
        tracker.update(self.shades(("粉", body)), set(), 0.0)
        self.assertTrue(tracker.update(self.shades(("粉", body)), {(10, 12)}, 0.2)[0].unseen)
        self.assertFalse(tracker.update(self.shades(("粉", body)), set(), 0.3)[0].unseen)

    def test_dying_snake_is_not_a_popup(self) -> None:
        # 死蛇从头部逐节消散，看不见的节数越来越多；弹字盖住的节数不会变多。
        body = [(10 + i, 5) for i in range(10)]
        for hidden, dying in (([2, 4], True), ([3, 3], False)):
            tracker = EnemyTracker()
            tracker.update(self.shades(("紫", body)), set(), 0.0)
            for i, n in enumerate(hidden, 1):
                snakes = tracker.update(self.shades(("紫", body[n:])), set(body[:n]) if not dying else set(), 0.1 * i)
            self.assertEqual(snakes[0].dying, dying)

    def test_tail_of_an_enemy_between_steps(self) -> None:
        # 实机：两次更新之间敌蛇没走动，就以为它在变长、蛇尾要停三步，刚跟着蛇尾拐进去又觉得必死，掉头钻进了死胡同。
        path = [(5 + i, 5) for i in range(20)]

        def follow(*steps):
            tracker, found = EnemyTracker(), []
            for t, tail, head in steps:
                [snake] = tracker.update(self.shades(("紫", path[tail:head + 1][::-1])), set(), t)
                found.append((snake.grow, snake.leaving))
            return found[-1]

        moving = [(0.0, 0, 5), (0.1, 0, 6), (0.2, 1, 6), (0.4, 1, 7), (0.5, 2, 7)]
        self.assertEqual(follow(*moving), (0, False))
        self.assertEqual(follow(*moving, (0.6, 2, 7)), (0, False))
        self.assertEqual(follow(*moving, (0.6, 2, 7), (0.7, 2, 8)), (0, True))
        self.assertEqual(follow(*moving, (0.7, 2, 8), (0.9, 2, 8)), (3, False))
        self.assertEqual(follow((0.0, 0, 2), (0.2, 0, 3), (0.4, 0, 4)), (3, False))
        # 实机：还在往外钻的红蛇有一次更新走了两格，之后每步都以为蛇尾要让开，一头拐进它的尾巴。
        self.assertEqual(follow((0.0, 0, 2), (0.2, 0, 3), (0.4, 0, 5), (0.5, 0, 6)), (3, False))

    def test_enemy_under_the_clear_ball(self) -> None:
        # 实机：紫蛇钻到清场球下面就跟丢了，从另一头出来时正好拐到面前。
        view = see(frame("ball_over_snake"))
        self.assertEqual(view.items[17, 3], "清场球")
        self.assertLessEqual({(17, 2), (17, 3), (18, 3)}, view.covered)
        self.assertNotIn((19, 3), view.covered)
        path = [(17, 7), (17, 6), (17, 5), (17, 4), (17, 3), (17, 2), (18, 2), (18, 3)]
        ball = {(17, 3), (17, 4), (18, 3), (18, 4)}
        tracker = EnemyTracker()
        steps = ((0, 2), (0, 3), (1, 3), (1, 4), (2, 4), (2, 5), (3, 5), (3, 6), (4, 6))
        for t, (tail, head) in enumerate(steps):
            seen = [c for c in path[tail:head + 1][::-1] if c not in ball]
            snakes = tracker.update(self.shades(("紫", seen)), ball, 0.15 * t)
        self.assertEqual([(s.cells, s.grow) for s in snakes], [([(18, 2), (17, 2), (17, 3)], 0)])
        # 全身都在球下面时也不丢
        [snake] = tracker.update({}, ball | {(18, 2), (17, 2)}, 1.3)
        self.assertEqual(snake.cells, [(18, 2), (17, 2), (17, 3)])

    def test_front_of_an_enemy_head(self) -> None:
        # 实机：冰蛇已经往右拐，伸进新格过半才认得出来，这段时间还以为它直走，一头撞上去。
        view = see(frame("enemy_fronts"))
        snakes = {s.kind: s for s in EnemyTracker().update(view.shades, view.covered | view.items.keys(), 0.0)}
        for kind, seen, entered, depth in (("冰", (7, 6), (7, 7), 0.36), ("紫", (16, 6), (15, 6), 0.24)):
            with self.subTest(kind):
                self.assertEqual(snakes[kind].cells[0], seen)
                sharp = pinpoint(snakes[kind], view.ground)
                self.assertEqual(sharp.cells[:2], [entered, seen])
                self.assertAlmostEqual(sharp.depth, depth, delta=0.05)

    def test_fragments_where_an_enemy_dissolved(self) -> None:
        # 实机：红蛇消散后，(11, 7) 上的碎片又被认成一格红蛇，本来要从那里出去的蛇掉头钻进了死胡同。
        body = [(10, 8), (11, 8), (11, 7), (11, 6), (11, 5), (12, 5), (13, 5), (13, 4), (14, 4), (15, 4)]
        tracker = EnemyTracker()
        found = []
        for t, hidden, extra in ((0.0, 0, []), (0.08, 2, []), (0.17, 4, []), (0.25, 5, [(11, 7), (20, 20)]), (0.33, 6, [(11, 7)])):
            snakes = tracker.update(self.shades(("红", body[hidden:]), ("红", extra)), set(), t)
            self.assertEqual([s.cells for s in snakes], [body[hidden:] if hidden > 2 else body])
            found.append(tracker.debris)
        # 离得远的不是碎片；同一格连着两帧都在，就是真有东西。
        self.assertEqual(found, [set(), set(), set(), {(11, 7)}, set()])

    def test_explosion_fragments(self) -> None:
        # 实机：打死紫蛇后，碎片被认成豆，还盖住了尖刺，两格深的死胡同看上去是通的。
        def view(beans, obstacles, covered=frozenset()) -> View:
            return View(Head(6.0, 9.0, "w"), {(6, 9)}, set(), set(beans), {}, set(obstacles), covered=set(covered))

        statics = Statics()
        walls = {(4, 8), (5, 8)}
        for t in (0.0, 0.1):
            statics.settle(view({(20, 3)}, walls), t)
        burst = view({(20, 3), (5, 8), (3, 6)}, {(4, 8)})
        statics.settle(burst, 0.3)
        self.assertEqual(burst.beans, {(20, 3)})
        self.assertEqual(burst.obstacles, walls)
        # 弹字的描边不是障碍；障碍真的没了（清场球）过一会儿就忘掉。
        popup = view({(20, 3)}, {(12, 12)}, {(12, 12)})
        statics.settle(popup, 2.0)
        self.assertEqual(popup.obstacles, set())

    def test_moving_mines_block_the_cells_ahead(self) -> None:
        # 实机：第三波的雷以每秒一格往上走，蛇头从它前面横过时被撞死。不动的雷只占原来的四格。
        found = sorted(see(frame("moving_mines")).mines)
        for (x, y), (u, v) in zip(found, [(7.5, 9.4), (20.5, 6.4)], strict=True):
            self.assertLess(abs(x - u) + abs(y - v), 0.3)
        statics = Statics()
        for i in range(8):
            t = i * 0.15
            view = View(Head(0.0, 0.0, "d"), set(), set(), set(), {}, set(), mines=[(20.5, 10.5 - t), (5.5, 3.5)])
            statics.settle(view, t)
        ahead = {(x, y) for x in (20, 21) for y in (7, 8, 9, 10)}
        self.assertLessEqual(ahead, view.obstacles)
        self.assertFalse({c for c in view.obstacles if c[0] < 20 or c[1] < 6})


class SnakePlannerTests(unittest.TestCase):
    """实机上出过事的局面，用原生推演库决策。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.planner = Planner()
        cls.addClassCleanup(cls.planner.close)

    def plan(self, view: View, trail=None, snakes=None, **situation) -> str:
        if trail is None:
            trail = pilot._init_trail(view)
        if snakes is None:
            snakes = EnemyTracker().update(view.shades, view.covered, 0.0)
        situation = dict(now=0.0, grow=0, arrow=0.0, arrow_wait=0.0, rainbow=0.0, boosting=False, budget=0.1) | situation
        return self.planner.plan(view, list(trail), snakes, **situation)[0]

    @staticmethod
    def walked(start: tuple[int, int], keys: str) -> list[tuple[int, int]]:
        """从 start 按键走一遍，返回从头到尾的蛇身。"""
        trail = [start]
        for key in keys:
            trail.append(advance(trail[-1], key))
        return trail[::-1]

    def test_reaches_food_along_walls(self) -> None:
        for name, key in (("wall_bean", "a"), ("wall_entry", "d"), ("wall_gem", "w"), ("wall_star", "w")):
            with self.subTest(name):
                self.assertEqual(self.plan(see(frame(name))), key)

    def test_refuses_bean_in_a_dead_end(self) -> None:
        # 在魔豆方向围出一个只有一格空间的死胡同。
        view = replace(see(frame("speedup")), obstacles={(26, 15), (27, 14), (27, 16)}, beans={(27, 15)})
        self.assertEqual(self.plan(view), "s")
        # 右边的豆在被自身和障碍封死的口袋里，左边开阔。
        trail = [
            (5, 5), (5, 6), (5, 7), (5, 8), (6, 8), (7, 8), (8, 8),
            (8, 7), (8, 6), (8, 5), (8, 4), (7, 4), (6, 4), (5, 4),
            (4, 4), (3, 4), (3, 5), (3, 6), (3, 7),
        ]
        view = View(Head(5.0, 5.0, "w"), set(trail), set(), {(6, 5)}, {}, {(7, 5), (7, 6), (7, 7), (6, 7)})
        self.assertEqual(self.plan(view, trail), "a")

    def test_refuses_bean_in_own_slot(self) -> None:
        trail = [(10, 10), (10, 9), (10, 8), (11, 8), (12, 8), (12, 9), (12, 10), (12, 11), (11, 11)]
        view = View(Head(10.0, 10.0, "s"), set(trail), set(), {(11, 10)}, {}, set())
        self.assertNotEqual(self.plan(view, trail), "d")

    def test_u_bend_interior_beats_larger_dead_pocket(self) -> None:
        # 左边是自己 U 形弯的内侧（12 格），3 步后就让位；右边是 14 格的死口袋，要 16 步才让位。
        trail = (
            [(5, y) for y in range(24, 17, -1)]
            + [(4, 18), (3, 18)]
            + [(2, y) for y in range(18, 24)]
            + [(1, 23), (0, 23)]
        )
        obstacles = {(2, 24)} | {(x, 22) for x in range(6, 13)} | {(13, 23), (13, 24)}
        view = View(Head(5.0, 24.0, "s"), set(trail), set(), set(), {}, obstacles)
        self.assertEqual(self.plan(view, trail), "a")

    def test_long_snake_circles_the_edge(self) -> None:
        # 九十几节的蛇顺着最外圈走，边上有障碍就从里面绕过去再回到边上，里面的豆不去吃。
        rim = [(x, 0) for x in range(29)] + [(28, y) for y in range(1, 25)] + [(x, 24) for x in range(27, -1, -1)] + [(0, y) for y in range(23, 0, -1)]
        for name, walls in (("空边", set()), ("上边有障碍", {(14, 0), (15, 0)}), ("角上有障碍", {(28, 0)})):
            with self.subTest(name):
                track = [c for c in (rim[40:] + rim[:32])[::-1] if c not in walls]
                for step in range(104):
                    x, y = track[0]
                    px, py = track[1]
                    key = {(1, 0): "d", (-1, 0): "a", (0, 1): "s", (0, -1): "w"}[x - px, y - py]
                    view = View(Head(float(x), float(y), key), set(track), set(), {(14, 12)}, {}, walls)
                    track = [advance(track[0], self.plan(view, track, [], now=step * 0.17, budget=0.03)), *track[:-1]]
                off = [c for c in track if min(c[0], c[1], 28 - c[0], 24 - c[1]) > 1]
                self.assertEqual(off, [])
                self.assertGreater(len(set(track) & set(rim)), 80)

    def test_crosses_in_front_of_an_enemy_by_its_front(self) -> None:
        # 去吃豆要从敌蛇面前横穿，它刚进格时来得及，马上要走出这格时来不及。
        trail = self.walked((10, 20), "wwwwwwww")
        walls = {(9, y) for y in range(9, 12)} | {(11, y) for y in range(9, 11)} | {(12, 11), (12, 12)}
        for depth, key in ((0.15, "w"), (0.8, "a")):
            enemy = Snake("紫", [(11, 11), (11, 12), (11, 13), (11, 14)], moved=(-0.2, -0.05), depth=depth)
            view = View(Head(10.0, 12.0, "w"), set(trail), set(enemy.cells), {(10, 8)}, {}, walls)
            with self.subTest(depth):
                self.assertEqual(self.plan(view, trail, [enemy]), key)

    def test_follows_a_departing_enemy_tail(self) -> None:
        # 实机：里面是死胡同，唯一的出口是右边紫蛇的蛇尾，它这就要走开；当时只在空格里挑，掉头钻进了死胡同。
        trail = self.walked((8, 5), "ddddddddddd" + "ssssss" + "asa" + "sss" + "dd" + "w")
        enemy = Snake("紫", [(21, 12), (21, 11), (20, 11), (20, 12), (20, 13), (20, 14)], moved=(-0.27, -0.25))
        view = View(Head(19.0, 14.0, "w"), set(trail), set(enemy.cells), set(), {}, {(18, 13), (18, 14), (19, 12)})
        self.assertEqual(self.plan(view, trail, [enemy]), "d")

    def test_ice_tail_never_leaves(self) -> None:
        # 前面是 22 格的死胡同，左边是 16 格的口袋，只在敌蛇尾那里有出口，24 节的蛇在里面转不开。
        # 紫蛇的尾巴会让开，该进口袋；冰蛇只长不让，进死胡同还能多撑一会儿。
        trail = self.walked((22, 23), "aaaaaaaaaaaa" + "wwwwwwwwwww")
        walls = (
            {(x, y) for x in (9, 11) for y in range(1, 11)} | {(9, 0), (11, 11), (11, 12), (21, 0)} | {(x, 1) for x in range(12, 21)}
            | {(x, 11) for x in range(2, 10)} | {(x, 14) for x in range(1, 10)} | {(1, 13)}
        )
        cells = [(6, 6), (5, 6), (4, 6), (3, 6), (2, 6), (1, 6), (1, 7), (1, 8), (1, 9), (1, 10), (1, 11), (1, 12)]
        for kind, key in (("紫", "a"), ("冰", "w")):
            enemy = Snake(kind, cells, grow=3 if kind == "冰" else 0, moved=(-0.1, -0.05))
            view = View(Head(10.0, 12.0, "w"), set(trail), set(enemy.cells), set(), {}, walls)
            with self.subTest(kind):
                self.assertEqual(self.plan(view, trail, [enemy]), key)

    def test_one_cell_dead_end_is_worse_than_passing_an_enemy_head(self) -> None:
        # 上方是一格死胡同，左方是障碍，下方贴着敌蛇头但通向空地。
        trail = [(x, 10) for x in range(10, 20)]
        enemy = Snake("粉", [(10, 12), (9, 12), (8, 12), (7, 12)])
        view = View(Head(10.0, 10.0, "a"), set(trail), set(enemy.cells), set(), {}, {(9, 10), (9, 9), (11, 9), (10, 8)})
        self.assertEqual(self.plan(view, trail, [enemy]), "s")

    def test_escapes_large_red_snake(self) -> None:
        # 单帧认不准红蛇和金蛇的朝向，按连续录帧里的真实朝向给出。
        view = see(frame("voronoi_escape"))
        snakes = EnemyTracker().update(view.shades, view.covered, 0.0)
        for snake in snakes:
            if snake.cells[-1] in {(18, 10), (23, 12), (2, 1)}:
                snake.cells.reverse()
        self.assertEqual(self.plan(view, [(19, 11)], snakes), "s")
        self.assertEqual(self.plan(see(frame("wall_escape"))), "s")

    def test_no_side_entry_right_in_front_of_yellow_head(self) -> None:
        # 金蛇在 (14, 11) 向上，与玩家并行。从侧面拐到它正前方等于撞上它的蛇头侧面。
        hsv = cv2.cvtColor(frame("yellow_side_entry"), cv2.COLOR_BGR2HSV)
        view = read_board(hsv, Head(15.0, 10.0, "w"))
        trail = self.walked((24, 10), "aaaaawassssssawwassssaawdwwwwww")
        view.body |= set(trail[1:])
        snakes = EnemyTracker().update(view.shades, view.covered, 0.0)
        yellow = next(s for s in snakes if s.kind == "金")
        yellow.cells = [(14, 11), (14, 12), (13, 12), (13, 13)]
        yellow.moved = (-0.12, -0.10)
        self.assertNotEqual(self.plan(view, trail, snakes), "a")

    def test_pocket_search_sees_the_path_cutting_the_pocket(self) -> None:
        # 59 节长蛇在自己围成的 26 格口袋里，边界最早约 24 步后让位。
        # 向左会把口袋切成上面 20 格和下面 5 格，哪块都撑不到让位；向上才走得出去。
        hsv = cv2.cvtColor(frame("coil_split"), cv2.COLOR_BGR2HSV)
        view = read_board(hsv, Head(18.0, 11.0, "a"))
        trail = self.walked((18, 1), "ddsddsdddsssssssssaaaaaasssaawawwwawwwwaawddddddddsssssaaa")
        view.body |= set(trail[1:])
        self.assertEqual(self.plan(view, trail), "w")

    def test_enemy_touching_own_tail_still_moves(self) -> None:
        # 实机：25 节红蛇有一格和我方蛇尾的轨迹重叠，整条被当成不动的墙，规划器放心地拐到它面前撞死。
        trail = [(26, 6), (26, 5), (27, 5), (27, 4), (27, 3), (26, 3), (25, 3), (25, 2), (25, 1)] + [(x, 1) for x in range(24, 15, -1)]
        for overlap in (False, True):
            tail = [(16, 2), (15, 2), (14, 2)] if not overlap else [(16, 2), (16, 1), (15, 1)]
            red = [(25, 5), (25, 4), (24, 4), (24, 3), (23, 3), (22, 3), (21, 3), (20, 3), (19, 3), (18, 3), (17, 3), (16, 3)] + tail
            snake = Snake("红", red, moved=(-0.27, -0.17), unseen=True)
            view = View(Head(26.0, 6.0, "s"), set(trail), set(red), set(), {}, set())
            self.assertNotEqual(self.plan(view, trail, [snake]), "a")

    def boxed_red(self, waited: float) -> tuple[View, list[tuple[int, int]], Snake]:
        """实机：红蛇头被我方蛇身和障碍围死，我方往里走的口袋只有它消散后才走得通。waited 是它停了多久。"""
        trail = [
            (3, 7), (2, 7), (1, 7), (1, 6), (0, 6), (0, 7), (0, 8), (0, 9), (0, 10), (0, 11), (1, 11), (1, 12), (1, 13), (2, 13),
            (2, 14), (3, 14), (3, 13), (4, 13), (5, 13), (6, 13), (6, 12), (6, 11), (5, 11), (5, 10), (6, 10), (6, 9), (5, 9),
            (5, 8), (6, 8), (7, 8), (8, 8), (8, 9), (8, 10), (8, 11), (7, 11), (7, 12), (8, 12), (9, 12), (9, 13), (8, 13),
        ]
        red = [
            (1, 10), (2, 10), (3, 10), (3, 11), (3, 12), (4, 12), (4, 11), (4, 10), (4, 9), (4, 8), (4, 7), (5, 7), (6, 7),
            (7, 7), (7, 6), (7, 5), (6, 5), (5, 5), (4, 5), (4, 4), (3, 4), (3, 5), (3, 6), (2, 6), (2, 5),
        ]
        walls = {(1, 8), (2, 8), (1, 9), (2, 9), (2, 11)}
        view = View(Head(2.1, 7.0, "d"), set(trail), set(red), set(), {}, walls)
        return view, trail, Snake("红", red, moved=(-waited - 0.08, -waited + 0.08), unseen=True)

    def test_boxed_in_enemy_is_already_dissolving(self) -> None:
        # 它停了 0.7 秒，已经消散了好几节，走进口袋时路是通的；刚停下时还得等，走进去就撞上。
        value = {}
        for waited in (0.1, 0.7):
            view, trail, red = self.boxed_red(waited)
            self.plan(view, trail, [red])
            value[waited] = self.planner.stats[0]
        self.assertGreater(value[0.7], value[0.1] + 1000)

    def test_stalled_piece_of_a_coiled_enemy_is_a_wall(self) -> None:
        # 实机：盘起来的长蛇被认成几段，其中一段的“蛇头”围在中间 2 秒没动。当成撞死的蛇就会往它身上撞。
        trail = self.walked((3, 14), "ddwddssaasdd")
        piece = Snake("冰", [(8, 18), (8, 17), (7, 17), (7, 18), (7, 19), (8, 19), (9, 19)], moved=(-2.2, -2.0))
        coil = {(x, 17) for x in range(4, 14)} | {(9, 18), (6, 18), (8, 20), (7, 20), (6, 17)}
        view = View(Head(6.1, 16.0, "d"), set(trail), set(piece.cells) | coil, set(), {}, {(8, 16)})
        self.plan(view, trail, [piece])
        self.assertEqual(self.planner.stats[1], 0, "四面都堵死，不该有可推演的走法")

    def test_explosion_fragments_do_not_block_for_long(self) -> None:
        # 同一局面，口袋里还有两片被认成敌蛇的爆炸碎片，等走到那里早就没了。
        view, trail, red = self.boxed_red(0.7)
        self.plan(view, trail, [red])
        clear = self.planner.stats[0]
        view.enemies |= {(3, 9), (0, 5)}
        self.plan(view, trail, [red])
        self.assertGreater(self.planner.stats[0], clear - 500)

    def test_hidden_enemy_is_assumed_to_have_moved(self) -> None:
        # 实机：粉蛇头被弹字盖住，停在画面上的老位置不动；它其实已经往前走了，正从侧前方逼过来。
        trail = [(9, 13), (9, 14), (9, 15), (9, 16)]
        walls = {(8, 13), (8, 12), (8, 11)} | {(11, y) for y in range(9, 17)}
        value = {}
        for unseen in (False, True):
            pink = Snake("粉", [(10, 13), (10, 14), (10, 15), (10, 16)], moved=(-0.30, -0.28), unseen=unseen)
            view = View(Head(9.0, 13.0, "w"), set(trail), set(pink.cells), {(10, 12)}, {}, walls)
            self.assertEqual(self.plan(view, trail, [pink]), "w")
            value[unseen] = self.planner.stats[0]
        self.assertLess(value[True], value[False] - 20)

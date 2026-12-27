"""Regression tests of Snake Duel on recorded frames of real runs."""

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
    """The enemy head and direction the tracker finds in this single frame."""
    return {(s.cells[0], s.key) for s in EnemyTracker().update(view.shades, view.covered, 0.0)}


def frame(name: str) -> np.ndarray:
    return cv2.imread(str(Path(__file__).parent / "testdata" / "snake" / "pilot" / f"{name}.jpg"))


class Clock:
    """Fake clock: each frame taken sets the time to that frame; exceptions are raised when taking
    it.
    """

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
    """Replaces the rollout library: records the head and situation of each plan and moves by the
    given rule, straight by default.
    """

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
        # A purple body is two cells straight ahead, so leave this row before hitting it.
        view.heads = [Head(16.0, 4.0, "s"), Head(22.0, 6.0, "s"), Head(24.0, 16.0, "a")]
        self.assertIn(choose(view, "加速"), {"w", "s"})

    def test_head_during_flash(self) -> None:
        view = self.view("shine")
        self.assertEqual(view.head.key, "w")
        self.assertEqual(view.head.next_cell, (21, 8))
        self.assertEqual(view.body, {(21, y) for y in range(8, 13)})

    def test_rainbow_head_behind_sparkles(self) -> None:
        # Real run: in rainbow state 40% of the steps were estimated, with sparkles and popup text
        # sticking to the eyes. Once they were not recognized for 2.5 s, and when the rainbow ended
        # it was up against its own body.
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
        # While eating a star, the player's rainbow body partly overlaps an oncoming pink snake.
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
        # When white pixels touch the rightmost or bottom pixel, round(959.5)==960 must not raise
        # IndexError.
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
        # When popup text hides a straight part, do not jump to the body already traveled in the row
        # above.
        self.assertEqual(pilot._bridge((26, 20), (24, 20), "a"), [(25, 20), (24, 20)])

    def test_popup_ignores_own_body_in_the_next_row(self) -> None:
        # Real run: turning back along the top wall while eating, popup text hid the head, and the
        # own body in the next row reached one cell farther than the head.
        # Taking the end of that row for the front edge turns one cell early, into itself.
        hsv = cv2.cvtColor(frame("popup_fold"), cv2.COLOR_BGR2HSV)
        self.assertIsNone(find_head(hsv))
        self.assertIsNone(popup_head(hsv, (24, 0), "a", {(x, 1) for x in range(23, 29)}))
        # Real run: popup text covered the body in the row above. The head was still at (9, 22)
        # moving down, but the edge of that row was already taken for a head at (10, 22).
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
        # Real run: popup text from eating hid two tail segments and they were cut from the trail,
        # so the planner took cells for almost empty that were still body.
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
        # A +13500 popup on an orange body must not take the place of the real head.
        popup = self.view("popup_fake_eyes")
        self.assertEqual(popup.head.key, "d")
        self.assertEqual(popup.head.next_cell, (19, 1))

    def test_rainbow_tracked_and_clash_timeout(self) -> None:
        # When tracked is given in rainbow state, a neighboring red or pink enemy is not swallowed
        # by the connected area and made invisible.
        hsv = cv2.cvtColor(frame("overlap"), cv2.COLOR_BGR2HSV)
        head = find_head(hsv)
        self.assertIsNotNone(head)
        tracked = {head.next_cell}
        view = read_board(hsv, head, tracked=tracked)
        self.assertEqual(view.body, tracked)
        self.assertTrue(len(view.enemies) > 0)

        # If the eyes return after 4 seconds of clashing, the run continues; losing the head is
        # reported only after 8 seconds.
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
        # A long dark blue snake of the second wave together with the clear ball: it counts as an
        # enemy, not an obstacle, and both its head and the ball are found.
        view = self.view("bomb_and_navy")
        self.assertEqual(view.items.get((25, 10)), "清场球")
        self.assertIn(((21, 22), "s"), heads(view))
        navy_sample = {(21, 19), (21, 20), (21, 21), (21, 22)}
        self.assertTrue(navy_sample <= view.enemies)
        self.assertFalse(navy_sample & view.obstacles)

    def test_head_tinted_by_ice_snake(self) -> None:
        # Next to an ice snake a red head turns pink; it must neither be missed nor taken for
        # rainbow invincibility.
        head = self.view("tinted_head").head
        self.assertEqual((head.next_cell, head.key, head.rainbow), ((13, 14), "s", False))

    def test_blocks_lit_by_ice_snake(self) -> None:
        # The glow of an ice snake makes gray blocks brighter and bluish; missing one means running
        # into it.
        blocks = {(11, 1), (13, 4), (14, 5), (14, 6)} | {(x, 0) for x in range(12, 17)}
        self.assertLessEqual(blocks, self.view("lit_blocks").obstacles)

    def test_ice_snake_lit_by_red_snake(self) -> None:
        # Two segments of an ice snake next to a red one look purplish; missing them suggests a free
        # way.
        self.assertLessEqual({(19, 13), (20, 13)}, self.view("red_lit_ice").enemies)

    def test_corner_pulsing_gem(self) -> None:
        # A cyan gem in the corner, pulsing down to 26×14 pixels, must still be found by _gems.
        gem_hsv = cv2.cvtColor(frame("wall_corner_gem"), cv2.COLOR_BGR2HSV)
        self.assertEqual(_gems(gem_hsv), {(0, 24)})
        gem = self.view("wall_gem")
        self.assertEqual(gem.items[(28, 7)], "宝石")
        self.assertEqual(gem.head.next_cell, (28, 9))

    def drive(
        self, steps, *, body: int = 5, items=None, beans=frozenset(), decide=lambda view, **_: "s",
        popup=None, shades=None, tinted=frozenset(),
    ):
        """Move the head down from (10, 10). Each item of steps is (time, head or None, beans seen
        in this frame); returns the planner.

        tinted are body cells whose color is not recognized after the start.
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
        # A single-frame rainbow flash is not invincibility; a real rainbow counts from its second
        # cell, and short dropouts do not restart the timer.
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
        # When popup text flips the head by 180°, drop the false head and decide as usual once the
        # speed says it has reached the next cell; do not decide again after seeing it clearly.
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
        # A gem keeps the tail in place for 5 steps and a bean for 1, starting with the cell after
        # eating and one less for each further cell.
        # Real run: the tail was thought to be done one cell after eating, and the next cell turned
        # into a tail that had not moved yet.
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
        # Real run: popup text suddenly moved the eyes one cell forward and back again 40
        # milliseconds later. Deciding on that frame turns one cell early, into itself.
        planner = self.drive([
            (1.00, Head(10.0, 10.2, "s"), ()),
            (1.04, Head(10.0, 11.4, "s"), ()),
            (1.08, Head(10.0, 10.66, "s"), ()),
            (1.20, Head(10.0, 11.35, "s"), ()),
            (1.24, None, ()),
        ])
        self.assertEqual([(round(s["now"], 2), v.head.next_cell) for v, s in planner.calls], [(1.0, (10, 11)), (1.2, (10, 12))])

    def test_head_cannot_face_a_way_never_pressed(self) -> None:
        # Real run: popup text covered half the head and a head facing down was read as facing up,
        # which caused an extra press of up and a turn into itself one cell later.
        steps = [(1.0, Head(10.0, 10.2, "s"), ()), (1.16, Head(10.12, 11.0, "d"), ())]
        steps += [(1.16 + 0.02 * i, None, ()) for i in range(1, 28)]
        steps += [(1.72, Head(13.0, 11.4, "w"), ()), (1.76, Head(13.0, 11.65, "s"), ()), (1.85, Head(13.12, 12.0, "d"), ()), (1.87, None, ())]
        planner = self.drive(steps, decide=lambda view, **_: "s" if view.head.next_cell == (13, 11) else "d")
        cells = [view.head.next_cell for view, _ in planner.calls]
        self.assertEqual(cells, [(10, 11), (11, 11), (12, 11), (13, 11), (13, 12), (14, 12)])

    def test_guessed_cells_are_kept_when_the_head_reappears_ahead(self) -> None:
        # Real run: popup text covered eight cells. After estimating four, with a turn in between,
        # it stopped, and the head appeared straight ahead of the estimate. Discarding the estimated
        # cells as wrong
        # left them missing from the body, and it later entered a dead end formed by itself.
        steps = [(1.0, Head(10.0, 10.2, "s"), ()), (1.16, Head(10.0, 11.12, "s"), ())]
        steps += [(1.16 + 0.02 * i, None, ()) for i in range(1, 50)]
        steps += [(2.22, Head(11.88, 11.0, "a"), ()), (2.24, None, ())]
        turns = {(10, 11): "s", (13, 12): "w", (13, 11): "a", (11, 11): "a"}
        planner = self.drive(steps, body=8, decide=lambda view, **_: turns.get(view.head.next_cell, "d"))
        cells = [view.head.next_cell for view, _ in planner.calls]
        self.assertEqual(cells, [(10, 11), (10, 12), (11, 12), (12, 12), (13, 12), (13, 11), (11, 11)])
        self.assertLessEqual({(12, 11), (13, 11), (13, 12), (12, 12), (11, 12), (10, 12)}, planner.calls[-1][0].body)

    def test_tinted_segments_do_not_shorten_the_trail(self) -> None:
        # Real run: the glow of an ice snake turned four neighboring red segments pink and
        # unrecognizable. Taking the visible cells as the length cuts off a tail that is still
        # there,
        # and following the tail runs right into it.
        steps = [(1.0 + 0.18 * i, Head(10.0, 10.1 + i, "s"), ()) for i in range(8)] + [(2.3, None, ())]
        planner = self.drive(steps, body=16, tinted={(10, y) for y in range(5, 9)})
        for trail in planner.trails:
            x, y = trail[0]
            self.assertEqual(trail[:16], [(x, y - i) for i in range(16)])

    def test_short_snake_hidden_by_a_popup(self) -> None:
        # After a clash only two or three segments may be left, so the estimate must not exceed the
        # trail.
        steps = [(1.0, Head(10.0, 10.2, "s"), ())] + [(1.0 + 0.02 * i, None, ()) for i in range(1, 50)]
        planner = self.drive(steps, body=2)
        self.assertEqual([view.head.next_cell for view, _ in planner.calls], [(10, 11), (10, 12)])

    def test_no_guessing_during_a_clash(self) -> None:
        # Real run: in a head-on clash with a gold snake both stand still for about 0.4 s with the
        # eyes hidden by the explosion. Estimating as usual keeps sending turns, and it turns into
        # itself as soon as the clash ends.
        gold = {(10, 12): ("金", 250.0), (10, 13): ("金", 245.0), (10, 14): ("金", 240.0)}
        steps = [(1.0, Head(10.0, 10.2, "s"), ()), (1.16, Head(10.0, 11.12, "s"), ())]
        steps += [(1.16 + 0.03 * i, None, ()) for i in range(1, 20)]
        planner = self.drive(steps, shades=gold, decide=lambda view, **_: "d" if view.head.next_cell[1] == 12 else "s")
        self.assertEqual([view.head.next_cell for view, _ in planner.calls], [(10, 11), (10, 12)])

    def test_rainbow_passes_through_enemies_while_hidden(self) -> None:
        # Real run: passing through a red snake in rainbow state, the kill popup hid the eyes.
        # Taking it for a clash and stopping the estimate went straight on into itself three cells
        # later.
        red = {(10, 12): ("红", 254.0), (10, 13): ("红", 254.0), (10, 14): ("红", 254.0)}
        steps = [(1.0, Head(10.0, 10.2, "s", rainbow=True), ()), (1.16, Head(10.0, 11.12, "s", rainbow=True), ())]
        steps += [(1.16 + 0.03 * i, None, ()) for i in range(1, 20)]
        planner = self.drive(steps, shades=red, decide=lambda view, **_: "d" if view.head.next_cell[1] == 13 else "s")
        self.assertEqual([view.head.next_cell for view, _ in planner.calls][:4], [(10, 11), (10, 12), (10, 13), (11, 13)])

    def test_own_body_is_never_an_enemy(self) -> None:
        # Real run: a red snake touched our body, a flash made that cell read as red, and the
        # tracker attached it as the red snake's head.
        red = [(11, 9), (12, 9), (13, 9), (14, 9)]
        shades = {c: ("红", 254.0) for c in [(10, 9), *red]}
        with patch.object(EnemyTracker, "update", return_value=[]) as update:
            self.drive([(1.0, Head(10.0, 10.2, "s"), ()), (1.1, None, ())], shades=shades, items={(20, 20): "绿箭头"})
        self.assertEqual(set(update.call_args.args[0]), set(red))

    def test_head_catching_up_after_a_stutter_is_trusted(self) -> None:
        # Real run: at boost a cell takes only 86 milliseconds, so catching up after a stutter puts
        # it over half a cell ahead. Trusting the estimate instead lags a cell behind and turns too
        # late.
        steps = [(1.0, Head(10.0, 10.2, "s"), ()), (1.02, Head(10.0, 10.4, "s"), ())]
        steps += [(1.20, Head(10.0, 13.05, "s"), ()), (1.22, None, ())]
        with patch.object(FakePlanner, "plan", autospec=True) as plan:
            plan.side_effect = lambda planner, view, trail, snakes, **s: planner.calls.append((view, s)) or ("s", True)
            planner = self.drive(steps)
        self.assertEqual([call[0].head.next_cell for call in planner.calls if call[1]["now"] == 1.20], [(10, 13)] * 2)

    def test_popup_edge_ahead_of_schedule_is_refused(self) -> None:
        # Real run: popup text covered the own body in the row above, whose bottom edge was taken
        # for the front edge of a head that had just turned, moving a cell in 36 milliseconds.
        # Moves from that wrong position hit the bottom wall. A real front edge moves at its speed
        # and is accepted as usual.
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
        # Real run: the first cell after entering an arrow cell still has normal speed. Estimating
        # with boost speed while popup text hides the head is about half a cell early and turns into
        # itself.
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
        # Real run: it was thought to last only 9 seconds, but the speed added 1.5 s in the last
        # second. After the arrow ended, eating hid the head, the estimate ran one cell ahead and it
        # turned into a spike mine early.
        times = [1.0, 1.157]
        times += [times[-1] + 0.118 * i for i in range(1, 11)]
        heads = [Head(10.0, 10.1 + i, "s") for i in range(12)]
        planner = self.drive([(t, h, ()) for t, h in zip(times, heads)] + [(2.4, None, ())], items={(10, 11): "绿箭头"})
        ends = {round(s["now"] + s["arrow"], 3) for _, s in planner.calls if s["arrow"]}
        self.assertEqual(ends, {11.157})

    def test_turning_is_not_an_arrow(self) -> None:
        # Real run: consecutive turns at normal speed take only about 0.14 s per cell, which looked
        # like the green arrow was still active.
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
        # Real run: popup text hid the head until it had almost finished a cell, and it crossed into
        # the next 32 milliseconds later. This looked like a green arrow, and it later turned early
        # into itself.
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
        # Real run: the cell in which boost is pressed takes 0.115 s instead of 0.086 s. Estimating
        # with the latter presses the turn before the previous cell and runs into spikes.
        # After release it stays fast for another 0.073 s: that cell takes about 0.099 s and only
        # the next one the normal 0.174 s.
        steps = [(1.0, Head(10.0, 10.1, "s"), ())] + [(1.0 + 0.005 * i, None, ()) for i in range(1, 100)]
        times = {}
        for released in (False, True):
            with patch.object(FakePlanner, "plan", autospec=True) as plan:
                # The first cell presses it, and the second cell, planned ahead, decides on
                # releasing it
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
        # When a green arrow is eaten under popup text its disappearance is not visible, but two
        # cells in a row faster than normal show that it is active; back at normal speed, cancel it
        # at once.
        times = [1.0 + 0.118 * i for i in range(6)]
        times += [times[-1] + 0.174 * i for i in range(1, 5)]
        planner = self.drive([(t, Head(10.0, 10.7 + i, "s"), ()) for i, t in enumerate(times)] + [(times[-1] + 0.05, None, ())])
        arrow = [s["arrow"] > 0 for _, s in planner.calls]
        self.assertFalse(arrow[0])
        self.assertTrue(arrow[4])
        self.assertFalse(arrow[-1])


class SnakeTrackerTests(unittest.TestCase):
    def shades(self, *snakes) -> dict[tuple[int, int], tuple[str, float]]:
        """Give (color family, cells from head to tail) for each snake; the shade gets lighter from
        head to tail.
        """
        return {c: (kind, 250.0 - 5 * i) for kind, cells in snakes for i, c in enumerate(cells)}

    def test_follows_head_of_a_single_colored_snake(self) -> None:
        # The front half of a red snake is one solid color, so a single frame does not show which
        # end is the head; newly grown cells do.
        tracker = EnemyTracker()
        cells = [(5, 5)]
        for i in range(8):
            snakes = tracker.update({c: ("红", 254.0) for c in cells}, set(), 0.15 * i)
            cells.insert(0, (6 + i, 5))
        self.assertEqual([s.cells for s in snakes], [cells[1:]])
        self.assertEqual(snakes[0].key, "d")
        self.assertEqual(snakes[0].moved, (0.15 * 6, 0.15 * 7))

    def test_popup_over_the_corner_does_not_cut_the_snake(self) -> None:
        # Real run: popup text covered the corner of a red snake, and if the parts do not connect
        # the real head is taken for a wall that does not move.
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
        # A dead snake dissolves from the head, with more and more segments missing; the number
        # hidden by popup text does not grow.
        body = [(10 + i, 5) for i in range(10)]
        for hidden, dying in (([2, 4], True), ([3, 3], False)):
            tracker = EnemyTracker()
            tracker.update(self.shades(("紫", body)), set(), 0.0)
            for i, n in enumerate(hidden, 1):
                snakes = tracker.update(self.shades(("紫", body[n:])), set(body[:n]) if not dying else set(), 0.1 * i)
            self.assertEqual(snakes[0].dying, dying)

    def test_tail_of_an_enemy_between_steps(self) -> None:
        # Real run: an enemy that had not moved between two updates was thought to be growing with
        # its tail staying for three steps. Having just turned to follow the tail, it judged that
        # fatal, turned back and entered a dead end.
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
        # Real run: a red snake still coming out of its hole moved two cells in one update, and from
        # then on its tail was expected to clear every step, ending in a turn into its tail.
        self.assertEqual(follow((0.0, 0, 2), (0.2, 0, 3), (0.4, 0, 5), (0.5, 0, 6)), (3, False))

    def test_enemy_under_the_clear_ball(self) -> None:
        # Real run: a purple snake was lost when it went under the clear ball, and came out on the
        # other side right in front.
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
        # It is not lost even with its whole body under the ball
        [snake] = tracker.update({}, ball | {(18, 2), (17, 2)}, 1.3)
        self.assertEqual(snake.cells, [(18, 2), (17, 2), (17, 3)])

    def test_front_of_an_enemy_head(self) -> None:
        # Real run: an ice snake had already turned right, but the new cell is recognized only when
        # more than half full. Until then it was thought to go straight, and we ran into it.
        view = see(frame("enemy_fronts"))
        snakes = {s.kind: s for s in EnemyTracker().update(view.shades, view.covered | view.items.keys(), 0.0)}
        for kind, seen, entered, depth in (("冰", (7, 6), (7, 7), 0.36), ("紫", (16, 6), (15, 6), 0.24)):
            with self.subTest(kind):
                self.assertEqual(snakes[kind].cells[0], seen)
                sharp = pinpoint(snakes[kind], view.ground)
                self.assertEqual(sharp.cells[:2], [entered, seen])
                self.assertAlmostEqual(sharp.depth, depth, delta=0.05)

    def test_fragments_where_an_enemy_dissolved(self) -> None:
        # Real run: after a red snake dissolved, debris at (11, 7) was taken for a red segment, so
        # the snake that was going out that way turned back into a dead end.
        body = [(10, 8), (11, 8), (11, 7), (11, 6), (11, 5), (12, 5), (13, 5), (13, 4), (14, 4), (15, 4)]
        tracker = EnemyTracker()
        found = []
        for t, hidden, extra in ((0.0, 0, []), (0.08, 2, []), (0.17, 4, []), (0.25, 5, [(11, 7), (20, 20)]), (0.33, 6, [(11, 7)])):
            snakes = tracker.update(self.shades(("红", body[hidden:]), ("红", extra)), set(), t)
            self.assertEqual([s.cells for s in snakes], [body[hidden:] if hidden > 2 else body])
            found.append(tracker.debris)
        # Farther away it is not debris; and if it is in the same cell for two frames, something is
        # really there.
        self.assertEqual(found, [set(), set(), set(), {(11, 7)}, set()])

    def test_explosion_fragments(self) -> None:
        # Real run: after killing a purple snake, debris was taken for a bean and covered spikes, so
        # a dead end two cells deep seemed open.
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
        # Outlines of popup text are not obstacles; obstacles that are really gone (clear ball) are
        # forgotten after a while.
        popup = view({(20, 3)}, {(12, 12)}, {(12, 12)})
        statics.settle(popup, 2.0)
        self.assertEqual(popup.obstacles, set())

    def test_moving_mines_block_the_cells_ahead(self) -> None:
        # Real run: a mine of the third wave moved up one cell per second and killed the snake as
        # its head passed in front of it. A mine that does not move covers only its four cells.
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
    """Situations that went wrong in real runs, decided with the native rollout library."""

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
        """Walk from start by the given keys and return the body from head to tail."""
        trail = [start]
        for key in keys:
            trail.append(advance(trail[-1], key))
        return trail[::-1]

    def test_reaches_food_along_walls(self) -> None:
        for name, key in (("wall_bean", "a"), ("wall_entry", "d"), ("wall_gem", "w"), ("wall_star", "w")):
            with self.subTest(name):
                self.assertEqual(self.plan(see(frame(name))), key)

    def test_refuses_bean_in_a_dead_end(self) -> None:
        # Build a dead end with only one cell of space in the direction of the magic bean.
        view = replace(see(frame("speedup")), obstacles={(26, 15), (27, 14), (27, 16)}, beans={(27, 15)})
        self.assertEqual(self.plan(view), "s")
        # The bean on the right is in a pocket closed off by the own body and obstacles, while the
        # left is open.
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
        # On the left is the inside of the own U-turn (12 cells), which opens after 3 steps; on the
        # right a dead pocket of 14 cells that opens after 16.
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
        # A snake of over ninety segments follows the outermost ring, going around obstacles on the
        # inside and back to the edge, and leaves the beans inside alone.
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
        # The bean is reached by crossing in front of an enemy: there is time when it has just
        # entered its cell, but not when it is about to leave it.
        trail = self.walked((10, 20), "wwwwwwww")
        walls = {(9, y) for y in range(9, 12)} | {(11, y) for y in range(9, 11)} | {(12, 11), (12, 12)}
        for depth, key in ((0.15, "w"), (0.8, "a")):
            enemy = Snake("紫", [(11, 11), (11, 12), (11, 13), (11, 14)], moved=(-0.2, -0.05), depth=depth)
            view = View(Head(10.0, 12.0, "w"), set(trail), set(enemy.cells), {(10, 8)}, {}, walls)
            with self.subTest(depth):
                self.assertEqual(self.plan(view, trail, [enemy]), key)

    def test_follows_a_departing_enemy_tail(self) -> None:
        # Real run: inside is a dead end whose only exit is the tail of the purple snake on the
        # right, which is about to move away. Only empty cells were considered then, so it turned
        # back into a dead end.
        trail = self.walked((8, 5), "ddddddddddd" + "ssssss" + "asa" + "sss" + "dd" + "w")
        enemy = Snake("紫", [(21, 12), (21, 11), (20, 11), (20, 12), (20, 13), (20, 14)], moved=(-0.27, -0.25))
        view = View(Head(19.0, 14.0, "w"), set(trail), set(enemy.cells), set(), {}, {(18, 13), (18, 14), (19, 12)})
        self.assertEqual(self.plan(view, trail, [enemy]), "d")

    def test_ice_tail_never_leaves(self) -> None:
        # Ahead is a dead end of 22 cells, on the left a pocket of 16 whose only exit is at an
        # enemy's tail, too small for a snake of 24 to turn in.
        # The purple snake's tail moves away, so enter the pocket; an ice snake only grows, so the
        # dead end lasts longer.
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
        # Above is a dead end of one cell, on the left an obstacle, and below it touches an enemy
        # head but leads to open space.
        trail = [(x, 10) for x in range(10, 20)]
        enemy = Snake("粉", [(10, 12), (9, 12), (8, 12), (7, 12)])
        view = View(Head(10.0, 10.0, "a"), set(trail), set(enemy.cells), set(), {}, {(9, 10), (9, 9), (11, 9), (10, 8)})
        self.assertEqual(self.plan(view, trail, [enemy]), "s")

    def test_escapes_large_red_snake(self) -> None:
        # A single frame does not show the directions of the red and gold snakes, so give the real
        # ones from the recording.
        view = see(frame("voronoi_escape"))
        snakes = EnemyTracker().update(view.shades, view.covered, 0.0)
        for snake in snakes:
            if snake.cells[-1] in {(18, 10), (23, 12), (2, 1)}:
                snake.cells.reverse()
        self.assertEqual(self.plan(view, [(19, 11)], snakes), "s")
        self.assertEqual(self.plan(see(frame("wall_escape"))), "s")

    def test_no_side_entry_right_in_front_of_yellow_head(self) -> None:
        # The gold snake at (14, 11) moves up alongside the player. Turning in front of it from the
        # side means hitting the side of its head.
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
        # A snake of 59 segments is in a pocket of 26 cells formed by itself, whose edge opens after
        # about 24 steps at the earliest.
        # Going left divides it into 20 cells above and 5 below, neither lasting long enough; only
        # going up gets out.
        hsv = cv2.cvtColor(frame("coil_split"), cv2.COLOR_BGR2HSV)
        view = read_board(hsv, Head(18.0, 11.0, "a"))
        trail = self.walked((18, 1), "ddsddsdddsssssssssaaaaaasssaawawwwawwwwaawddddddddsssssaaa")
        view.body |= set(trail[1:])
        self.assertEqual(self.plan(view, trail), "w")

    def test_enemy_touching_own_tail_still_moves(self) -> None:
        # Real run: one cell of a red snake of 25 overlapped the trail of our tail and the whole
        # snake was taken for a wall that does not move, so the planner turned in front of it
        # without worry and crashed.
        trail = [(26, 6), (26, 5), (27, 5), (27, 4), (27, 3), (26, 3), (25, 3), (25, 2), (25, 1)] + [(x, 1) for x in range(24, 15, -1)]
        for overlap in (False, True):
            tail = [(16, 2), (15, 2), (14, 2)] if not overlap else [(16, 2), (16, 1), (15, 1)]
            red = [(25, 5), (25, 4), (24, 4), (24, 3), (23, 3), (22, 3), (21, 3), (20, 3), (19, 3), (18, 3), (17, 3), (16, 3)] + tail
            snake = Snake("红", red, moved=(-0.27, -0.17), unseen=True)
            view = View(Head(26.0, 6.0, "s"), set(trail), set(red), set(), {}, set())
            self.assertNotEqual(self.plan(view, trail, [snake]), "a")

    def boxed_red(self, waited: float) -> tuple[View, list[tuple[int, int]], Snake]:
        """Real run: a red snake's head was enclosed by our body and obstacles, and the pocket we
        were entering opens only after it dissolves. waited is how long it has stood still.
        """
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
        # Standing for 0.7 s it has already lost several segments and the way is open on arrival; if
        # it has just stopped there is still a wait, and entering means crashing.
        value = {}
        for waited in (0.1, 0.7):
            view, trail, red = self.boxed_red(waited)
            self.plan(view, trail, [red])
            value[waited] = self.planner.stats[0]
        self.assertGreater(value[0.7], value[0.1] + 1000)

    def test_stalled_piece_of_a_coiled_enemy_is_a_wall(self) -> None:
        # Real run: a coiled long snake was read as several parts, and the "head" of one was
        # enclosed for 2 seconds without moving. Taking it for a crashed snake runs into its body.
        trail = self.walked((3, 14), "ddwddssaasdd")
        piece = Snake("冰", [(8, 18), (8, 17), (7, 17), (7, 18), (7, 19), (8, 19), (9, 19)], moved=(-2.2, -2.0))
        coil = {(x, 17) for x in range(4, 14)} | {(9, 18), (6, 18), (8, 20), (7, 20), (6, 17)}
        view = View(Head(6.1, 16.0, "d"), set(trail), set(piece.cells) | coil, set(), {}, {(8, 16)})
        self.plan(view, trail, [piece])
        self.assertEqual(self.planner.stats[1], 0, "四面都堵死，不该有可推演的走法")

    def test_explosion_fragments_do_not_block_for_long(self) -> None:
        # The same situation, with two pieces of debris in the pocket taken for enemies; they are
        # long gone on arrival.
        view, trail, red = self.boxed_red(0.7)
        self.plan(view, trail, [red])
        clear = self.planner.stats[0]
        view.enemies |= {(3, 9), (0, 5)}
        self.plan(view, trail, [red])
        self.assertGreater(self.planner.stats[0], clear - 500)

    def test_hidden_enemy_is_assumed_to_have_moved(self) -> None:
        # Real run: popup text covered the head of a pink snake, which seemed to stay where it was
        # last seen, but it had really moved on and was closing in from the front side.
        trail = [(9, 13), (9, 14), (9, 15), (9, 16)]
        walls = {(8, 13), (8, 12), (8, 11)} | {(11, y) for y in range(9, 17)}
        value = {}
        for unseen in (False, True):
            pink = Snake("粉", [(10, 13), (10, 14), (10, 15), (10, 16)], moved=(-0.30, -0.28), unseen=unseen)
            view = View(Head(9.0, 13.0, "w"), set(trail), set(pink.cells), {(10, 12)}, {}, walls)
            self.assertEqual(self.plan(view, trail, [pink]), "w")
            value[unseen] = self.planner.stats[0]
        self.assertLess(value[True], value[False] - 20)

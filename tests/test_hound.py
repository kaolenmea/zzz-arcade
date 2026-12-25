from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from zzz_arcade.core.runtime import RunContext, RunState
from zzz_arcade.games.hound import pilot, planner, runner
from zzz_arcade.games.hound.field import DOWN, HARD, HOME, LEFT, POME, RIGHT, ROWS, SOLID, UNKNOWN, UP, Scene, find_dog, read
from zzz_arcade.games.hound.goals import ALL
from zzz_arcade.games.hound.pilot import Memory, Outcome, Status, tuning
from zzz_arcade.games.hound.planner import ABOVE, Grid, plan

SHOTS_DIR = Path(__file__).parent / "testdata" / "hound"
# 空、红、紫、蓝、白、硬块、不可破坏块、石榴、道具、看不见
LETTERS = ".RPBWHXOI?"


def load_shot(name: str) -> np.ndarray:
    """只截了场地的半幅图。"""
    return cv2.imdecode(np.fromfile(SHOTS_DIR / f"{name}.jpg", np.uint8), cv2.IMREAD_COLOR)


def letters(scene: Scene) -> list[str]:
    return ["".join("*" if fade else LETTERS[kind] for kind, fade in zip(*row)) for row in zip(scene.kind[:ROWS], scene.fade[:ROWS])]


def board(*rows: str) -> Grid:
    """从狗所在的那一行往下写；没写到的行当成看不见。"""
    grid = Grid.blank()
    grid.kind[ABOVE + HOME + len(rows):] = UNKNOWN
    for i, row in enumerate(rows):
        for col, letter in enumerate(row):
            grid.kind[ABOVE + HOME + i, col] = LETTERS.index(letter)
            grid.hits[ABOVE + HOME + i, col] = 5 if letter == "H" else 0
    return grid


class HoundRecognitionTest(unittest.TestCase):
    def test_reads_blocks_and_items(self):
        # 泛粉、泛黄、泛青的是正在闪光、马上要消失的，第 4 行只有最左边是真的白方块
        self.assertEqual(letters(read(load_shot("普通方块"))), [
            "H.WPRHP", "P.HRRRP", "....RWR", "PH.PPWR", "W*HH**H", "**.****", "*******", "***O***", "RRRRRRR",
        ])

    def test_sees_which_sides_are_spiked(self):
        single = read(load_shot("单面刺块"))
        self.assertEqual(single.spikes[5, 1], DOWN)
        self.assertEqual((single.spikes > 0).sum(), 1)
        four = read(load_shot("四面刺块"))
        self.assertEqual(four.spikes[5, 2] & (LEFT | UP), LEFT | UP)

    def test_tells_a_pomegranate_from_a_red_block_between_two_spiked_ones(self):
        self.assertEqual(letters(read(load_shot("石榴夹在刺块中间")))[7], "BBXOXHR")
        self.assertEqual(letters(read(load_shot("红块夹在刺块中间")))[6], "XRXRXRX")

    def test_reads_a_field_with_nothing_but_solid_blocks(self):
        """600 米往后：只剩不可破坏块时对不上格子，火红的背景又被当成石榴和裂块，曾因此判定场地不见了而停下。"""
        self.assertEqual(letters(read(load_shot("只剩不可破坏块"))), [
            "..XXX..", "...X...", ".......", ".......", ".HX....", ".XXX...", "..X....", ".......", ".......",
        ])

    def test_sees_lasers_before_and_while_they_fire(self):
        self.assertEqual(list(read(load_shot("激光预告")).pillars), [0, 0, 0, 1, 1, 0, 0])
        firing = read(load_shot("激光照射"))
        self.assertEqual(list(firing.pillars), [2, 0, 2, 0, 0, 0, 0])
        self.assertFalse(firing.bars.any())

    def test_sees_the_crystals_at_every_hundred_metres(self):
        scene = read(load_shot("灰晶块"))
        self.assertTrue((scene.kind[HOME + 1:ROWS] == UNKNOWN).all())

    def test_counts_the_blows_left_on_a_cracked_block(self):
        scene = read(load_shot("裂开的硬块"))
        self.assertEqual(scene.kind[HOME + 1, 5], HARD)
        self.assertLess(scene.hits[HOME + 1, 5], 5)

    def test_nothing_to_read_outside_a_round(self):
        self.assertIsNone(read(np.zeros((819, 819, 3), np.uint8)))
        # 结算面板和不可破坏块一个颜色，认成场地就不知道这局已经完了
        self.assertIsNone(read(load_shot("结算画面")))

    def test_sees_horizontal_laser_warnings(self):
        """实机 928、941 米：横贯的红线压在红方块上就认不出来，狗在要照的那一行接着挖，被烧死。"""
        self.assertEqual(list(np.flatnonzero(read(load_shot("横向激光预告")).bars)), [3, 4])
        self.assertEqual(list(np.flatnonzero(read(load_shot("横向激光压着红方块")).bars)), [6])
        for name in ("只剩闪光的刺块", "石榴夹在刺块中间", "红块夹在刺块中间"):
            self.assertFalse(read(load_shot(name)).bars.any())

    def test_reads_on_while_the_only_block_is_flashing(self):
        """实机 609 米：全场只剩脚下的刺块，弹刺前闪光认不出来，当成没有场地松了手，站在上面被刺死。"""
        shot = load_shot("只剩闪光的刺块")
        scene = read(shot)
        self.assertAlmostEqual(scene.scroll, 0, delta=0.08)
        self.assertEqual(scene.kind[5, 4], SOLID)
        self.assertTrue(scene.thorny[5, 4])
        self.assertAlmostEqual(find_dog(scene, None)[0], 4, delta=0.3)

    def test_finds_the_dog(self):
        for name, col, tinted in (("普通方块", 2, False), ("气泡护盾", 5, False), ("低能量气泡", 3, False), ("彩虹色无敌", 1, True)):
            with self.subTest(name):
                x, rainbow = find_dog(read(load_shot(name)), None)
                self.assertAlmostEqual(x, col, delta=0.3)
                self.assertEqual(rainbow, tinted)


class HoundPlannerTest(unittest.TestCase):
    def test_digs_down(self):
        move = plan(board(".......", "RPRPRPR", "PRPRPRP", "RPRPRPR"), 3.0, tuning(0))
        self.assertEqual((move.col, move.kind), (3, planner.DOWN))
        self.assertFalse(move.doomed)

    def test_walks_around_solid_blocks(self):
        move = plan(board(".......", "XXXXXPR", "RPRPRPR", "PRPRPRP"), 3.0, tuning(0))
        self.assertEqual(move.path[:2], (planner.RIGHT, planner.RIGHT))

    def test_leaves_before_a_loose_block_lands(self):
        grid = board(".......", "XXHXXXX", "RPRPRPR")
        grid.kind[ABOVE + HOME - 3, 2] = 1
        grid.shake[ABOVE + HOME - 3, 2] = 25
        move = plan(grid, 2.0, tuning(0))
        self.assertIn(move.path[0], (planner.LEFT, planner.RIGHT))
        self.assertFalse(move.doomed)

    def test_leaves_a_column_about_to_be_lit(self):
        grid = board(".......", "XXXXXXX")
        grid.pillars[3] = 20, 40
        move = plan(grid, 3.0, tuning(0))
        self.assertFalse(move.doomed)
        self.assertTrue({planner.LEFT, planner.RIGHT} & set(move.path))

    def test_keeps_two_columns_away_from_a_beam(self):
        """实机 471 米：在光束隔壁那列往下挖，另一边是方块挪不开，站在正中也被擦到。"""
        grid = board("BR...RB", "BRPBRBP", "PBRPBRB", "RPBRPBR", "BRPBRBP")
        self.assertEqual(plan(grid, 4.0, tuning(0)).kind, planner.DOWN)
        grid.pillars[3] = 5, 30
        self.assertEqual(plan(grid, 4.0, tuning(0)).kind, planner.RIGHT)

    def test_runs_from_a_laser_that_may_already_be_due(self):
        """实机 475 米：红线亮了一秒多，按最早照射算已经来不及，就站着不动等死，其实还有半秒能走开。"""
        grid = board("XXXX..X", "XXXXPPX", "XXXXPPX")
        grid.pillars[4] = 0, 33
        self.assertTrue(plan(grid, 4.0, tuning(0)).doomed)
        move = pilot.decide(grid, 4.0, tuning(0))
        self.assertFalse(move.doomed)
        self.assertEqual(move.kind, planner.RIGHT)

    def test_does_not_walk_up_to_a_lit_beam(self):
        """实机 483 米：隔两列有光柱照着，往那边走了一格，收不住脚擦到了。"""
        grid = board("XXXXX..", "XXXXXPX", "XXXXXPX")
        self.assertEqual(plan(grid, 6.0, tuning(0)).kind, planner.LEFT)
        grid.pillars[4] = 0, 14
        self.assertNotEqual(plan(grid, 6.0, tuning(0)).kind, planner.LEFT)

    def test_heads_for_the_way_out_instead_of_digging_around_when_stuck(self):
        """实机 446 米：整排不可破坏块只有左下角一个口，看得见路却靠到处乱挖攒分，来回折腾 20 秒，饿死。"""
        grid = board("RPPH..R", "OXXXXXX", "RRRRR.R", "RPPWP.P", "WRWWRHW")
        path = plan(grid, 5.0, tuning(4, 60)).path
        self.assertNotIn(planner.CUT_RIGHT, path)
        self.assertIn(path[0], (planner.LEFT, planner.UP_LEFT))

    def test_hurries_when_hungry(self):
        """实机 540、565 米：石榴少的一段里能量从 60 掉到 0，时间却一直按同一个价算，走得不紧不慢，饿死。"""
        self.assertEqual(tuning(0, 100).second, 2)
        for energy in (40, 20, 5):
            knobs = tuning(0, energy)
            # 一颗石榴 25 点能量，每秒耗 4.3 点
            self.assertAlmostEqual(knobs.second / knobs.pome, 4.3 / 25, places=5)

    def test_does_not_wait_between_two_beams(self):
        """实机 431 米：两侧的列都要照激光，夹在中间等着，右边隔一列就是空地，稍微偏了一点就被擦到。"""
        grid = board(".....HH", "HBBXXX.", "BBPPOBB", "BHBPHH.", "BBBBXBB")
        grid.pillars[0] = grid.pillars[2] = 30, 48
        self.assertEqual(plan(grid, 0.13, tuning(0, 67)).path[:2], (planner.RIGHT, planner.RIGHT))

    def test_does_not_fear_lasers_while_invincible(self):
        grid = board("X.XXXXX", "XPXXXXX", "XPXXXXX")
        grid.pillars[1] = 2, 40
        self.assertTrue(plan(grid, 1.0, tuning(0)).doomed)
        self.assertFalse(plan(grid, 1.0, tuning(0, immune=5)).doomed)

    def test_ignores_pomegranates_when_diving_invincibly_for_its_achievement(self):
        grid = board(".......", "RPRPRPR", "PRPRPRO", "RPRPRPR", "PRPRPRP", "RPRPRPR")
        move = plan(grid, 4.0, tuning(0, energy=100, immune=9, goals={"一往直前"}))
        self.assertIn(move.kind, (planner.DOWN, planner.PLUNGE))
        self.assertNotIn(planner.RIGHT, move.path)

    def test_does_not_stay_on_spikes(self):
        grid = board("X......", "XXXXXXP", "RPRPRPR")
        grid.spikes[ABOVE + HOME + 1, 1] = UP
        move = plan(grid, 1.0, tuning(0))
        self.assertIn(planner.RIGHT, move.path[:3])
        self.assertFalse(move.doomed)

    def test_breaks_the_crystals(self):
        grid = board(".......", "???????", "???????")
        self.assertEqual(plan(grid, 3.0, tuning(0)).kind, planner.DOWN)

    def test_does_not_jump_up_beside_thrust_spikes(self):
        """实机 733 米：上一行旁边的长刺还差 0.17 秒才缩完就起跳，身子一升上去就被刺中。"""
        grid = board("XX.XXXX", "XXXXXXX", "XXXXXXX")
        grid.kind[ABOVE + HOME - 1] = (SOLID, POME, 0, SOLID, SOLID, SOLID, SOLID)
        jump = plan(grid, 2.0, tuning(0))
        self.assertEqual(jump.kind, planner.UP_LEFT)
        grid.spikes[ABOVE + HOME - 1, 3] = LEFT
        grid.armed[ABOVE + HOME - 1, 3] = 5
        move = plan(grid, 2.0, tuning(0))
        self.assertFalse(move.doomed)
        self.assertNotEqual(move.kind, planner.UP_LEFT)

    def test_breaks_the_hard_block_under_a_spike_in_two_visits(self):
        """实机 733 米的固定地形：唯一的出路是刺块正下方的硬块，要敲五下，刺弹出来前只够敲两下。以前一直等到饿死。"""
        grid = board("XXR..XX", "XXXHXXX", "WXRORXW", "WRWXWRW", "RRRWRRB", "BPRBPRB")
        grid.kind[ABOVE + HOME - 1] = [LETTERS.index(letter) for letter in "WRWX..."]
        grid.spikes[ABOVE + HOME - 1, 3] = LEFT | RIGHT | UP | DOWN
        grid.spikes[ABOVE + HOME + 3, 3] = UP
        path = plan(grid, 4.0, tuning(4)).path
        visit = (planner.LEFT, planner.DOWN, planner.DOWN)
        self.assertEqual(path[:4], (*visit, planner.RIGHT))
        self.assertIn(visit, [path[i:i + 3] for i in range(4, len(path))])

    def test_heads_for_pomegranates_beyond_the_horizon(self):
        """实机 588 到 594 米：能量只剩 20 多，左边墙根的石榴看得见，要绕几步才吃得到，推演没算进去，直着往下走，601 米饿死。"""
        grid = board("X.....X", "XHXXX.X", "XHXXX.X", "XHXXX.X", "XOXXX.X")
        self.assertEqual(plan(grid, 3.0, tuning(0, 25)).path[0], planner.LEFT)
        # 肚子饱的时候不值得敲三个硬块
        self.assertNotEqual(plan(grid, 3.0, tuning(0, 100)).path[0], planner.LEFT)
        # 困住了就别再惦记
        self.assertEqual(tuning(3, 25).scent, 0)

    def test_leaning_towards_thrust_spikes_steps_back(self):
        """实机 733 米：站在安全的一格，身子往刺那边偏了 0.13 格就被判必死，反倒走进刺里。"""
        grid = board("X..X..X", "XXX..XX", "XXX.XXX", "XXXXXXX")
        grid.spikes[ABOVE + HOME, 3] = LEFT | RIGHT | UP | DOWN
        grid.armed[ABOVE + HOME, 3] = 24
        for x in (4.87, 4.7):
            move = plan(grid, x, tuning(0))
            self.assertFalse(move.doomed)
            self.assertEqual(move.col, 5)

    def test_body_is_still_in_the_beam_while_falling_out_of_its_row(self):
        """实机 926 米：刚往下掉出横向激光那一行，身子还没全离开就照了。"""
        grid = board(".......", "RBRBRBR", "XXXXXXX")
        grid.bars[ABOVE + HOME] = 8, 28
        self.assertTrue(plan(grid, 3.0, tuning(0)).doomed)
        grid.bars[ABOVE + HOME] = 13, 33
        self.assertFalse(plan(grid, 3.0, tuning(0)).doomed)

    def test_leaves_a_laser_column_without_waiting_for_the_last_moment(self):
        """实机 435 到 442 米：红线早就压在身上，还一直往下挖，结果旁边被堵住，躲不开了。"""
        grid = board("XX..XXX", "BRBRBRB", "RBRBRBR", "BRBRBRB", "RBRBRBR")
        down = {planner.DOWN, planner.PLUNGE}
        self.assertLessEqual(set(plan(grid, 2.0, tuning(0)).path), down)
        # 一路往下挖要 40 拍，照射前刚好挖完，漏一刀就没命
        grid.pillars[2] = 45, 67
        self.assertFalse(set(plan(grid, 2.0, tuning(0)).path) <= down)

    def test_leaves_a_laser_row_without_waiting_for_the_last_moment(self):
        """攻略：横向激光预告后要往下走，不能踩着点吃完两个道具才走。"""
        grid = board("...II..", "BRBRBRB", "RBRBRBR", "BRBRBRB", "RBRBRBR")
        self.assertEqual(plan(grid, 2.0, tuning(0)).path[:2], (planner.RIGHT, planner.RIGHT))
        grid.bars[ABOVE + HOME] = 26, 48
        self.assertIn(plan(grid, 2.0, tuning(0)).path[1], (planner.DOWN, planner.PLUNGE))

    def test_does_not_stand_on_solid_ground_when_a_row_laser_is_coming(self):
        """实机 946 米：脚下是不可破坏块，横向激光的预告出来后没法往下躲。"""
        grid = board("O......", "XXXXBRB", "BRBRBRB", "RBRBRBR", "BRBRBRB")
        self.assertEqual(plan(grid, 3.0, tuning(0)).path[0], planner.LEFT)
        self.assertNotEqual(plan(grid, 3.0, tuning(0, sweep=0.7)).path[0], planner.LEFT)

    def test_keeps_away_from_dead_ends_before_a_laser_wave(self):
        """竖井里躲不开激光，快来的时候宁可先不下去。"""
        grid = board(".......", "XPXXXXX", "XPXXXXX", "XPXXXXX", "XPXXXXX", "XPXXXXX")
        calm = plan(grid, 1.0, tuning(0))
        wary = plan(grid, 1.0, tuning(0, wave=0.5))
        self.assertIn(calm.kind, (planner.DOWN, planner.PLUNGE))
        self.assertNotIn(wary.kind, (planner.DOWN, planner.PLUNGE))

    def test_bets_on_a_late_fall_rather_than_waiting_to_die(self):
        """实机 286 米：脚下是刺，右边那列的方块眼看要掉，按最早的时间算两头都是死，狗就一直站着等死。"""
        grid = Grid.blank()
        grid.kind[ABOVE - 1:] = [[int(kind) for kind in row] for row in (
            "0606162", "2005154", "1003223", "6060606", "5500545", "4000021", "2662661", "1554552", "1411132", "6336216", "9999999",
        )]
        grid.hits[grid.kind == HARD] = 5
        grid.shake[ABOVE:ABOVE + 2, 3] = 26
        grid.shake[ABOVE + 3, 4] = 10
        grid.spikes[(grid.kind == SOLID)] = UP
        grid.armed[ABOVE + HOME + 1, 2] = 57
        self.assertTrue(plan(grid, 2.18, tuning(0)).doomed)
        move = pilot.decide(grid, 2.18, tuning(0))
        self.assertFalse(move.doomed)
        self.assertNotEqual(move.kind, planner.WAIT)

    def test_chips_a_hard_block_in_two_visits_under_a_spike(self):
        """实机 733 米：唯一的出路是硬块，头顶的刺块 0.9 秒就弹刺，一口气敲不完；要敲几下、退开、等刺缩回去再敲。"""
        grid = board("XXR..XX", "XXXHXXX", "RXRPRXW", "WWWWWRW")
        grid.kind[ABOVE + HOME - 1, 3] = SOLID
        grid.spikes[ABOVE + HOME - 1, 3] = DOWN
        path = plan(grid, 4.0, tuning(4)).path
        self.assertEqual(path[0], planner.LEFT)
        self.assertEqual(path[1], planner.DOWN)
        self.assertIn(planner.RIGHT, path[2:5])

    def test_bets_on_late_spikes_rather_than_turning_back(self):
        """实机 287 米：右边已经挖开，走过去差一点点来得及，却判了必死掉头，在原地被刺死。"""
        grid = board("H..HHHH", "HX.HHHH", "HPRPBRB", "HRPBRBR")
        grid.spikes[ABOVE + HOME + 1, 1] = UP
        grid.armed[ABOVE + HOME + 1, 1] = pilot._THRUST + 4
        self.assertTrue(plan(grid, 1.0, tuning(0)).doomed)
        move = pilot.decide(grid, 1.0, tuning(0))
        self.assertFalse(move.doomed)
        self.assertEqual(move.kind, planner.RIGHT)

    def test_does_not_keep_walking_over_diggable_ground(self):
        """实机 300 米：整片红白地板随便哪里都能挖，却在上面来回跑，连着饿死三次。"""
        grid = board(".......", "RRWRRWW", "RRRRRRR", "WRRRWRR")
        for start in range(1, 6):
            for side in (-1, 1):
                x, going, steps = float(start), side, 0
                while (kind := plan(grid, x, tuning(0), going=going).kind) not in (planner.DOWN, planner.PLUNGE):
                    going = pilot._SIDE[kind]
                    x, steps = x + going, steps + 1
                    self.assertLessEqual(steps, 2)

    def test_finishes_what_it_started(self):
        grid = board("WPB.BPW", "PXXXXXP", "HPRPBRB", "HRPBRBR")
        self.assertEqual([pilot._SIDE[plan(grid, 3.0, tuning(0), going=side).kind] for side in (-1, 1)], [-1, 1])

    def test_does_not_jump_under_a_block_that_starts_to_fall_midway(self):
        """实机 15 米：左上那格的上面是快要掉的硬块，起跳时还空着，跳过去正好被砸死。"""
        grid = Grid.blank()
        grid.kind[3:] = [[int(kind) for kind in row] for row in (
            "0330500", "5530123", "1210122", "1120344", "3750344", "2200211", "2140523", "1344154", "3531121", "3432211", "4145222", "9999999",
        )]
        grid.hits[grid.kind == HARD] = 5
        grid.shake[ABOVE:ABOVE + HOME - 1, 2] = 29
        move = plan(grid, 3.03, tuning(0))
        self.assertNotEqual(move.kind, planner.UP_LEFT)

    def test_does_not_step_under_a_loose_stack_whose_bottom_is_vanishing(self):
        """悬了 1 秒多的一摞，最下面那块正在消失：没了以后上面的马上就掉，不会从头再晃。"""
        grid = board("XXX.WXX", "XXXX.XX", "XXXX.XX", "WPWPWPW")
        grid.fade[ABOVE + HOME, 4] = 3
        for row in (HOME - 2, HOME - 1):
            grid.kind[ABOVE + row, 4], grid.hits[ABOVE + row, 4], grid.shake[ABOVE + row, 4] = HARD, 5, 40
        self.assertTrue({planner.RIGHT, planner.PLUNGE_RIGHT}.isdisjoint(plan(grid, 3.0, tuning(0.0, 100)).path[:2]))

    def test_fetches_pomegranates_when_hungry(self):
        grid = board(".......", "RPRPRPR", "PRPRPRO", "RPRPRPR", "PRPRPRP", "RPRPRPR")
        move = plan(grid, 4.0, tuning(0, energy=10))
        self.assertIn(planner.RIGHT, move.path)

    def test_drifts_back_to_the_middle_columns(self):
        """石榴多在中间几列，一路贴着边往下挖会饿死。"""
        rows = ("RPBWRP.", "PRWBPRB", "RPBWRPW", "PRWBPRB", "RPBWRPW", "PRWBPRB")
        self.assertTrue({planner.LEFT, planner.PLUNGE_LEFT} & set(plan(board(*rows), 6.0, tuning(0)).path))

    def test_does_not_put_off_a_risky_way_out_forever(self):
        """实机 126 米：只能挖开左边的硬块，上面一摞会跟着掉。总觉得晚点挖更好，原地等了 37 秒饿死。"""
        grid = Grid.blank()
        grid.kind[ABOVE:] = [[int(kind) for kind in row] for row in (
            "5016452", "4014411", "4051142", "5015214", "5062444", "4666142", "2264142", "4622412", "2212425", "9999999",
        )]
        grid.hits[grid.kind == HARD] = 5
        self.assertEqual(plan(grid, 1.12, tuning(0)).kind, planner.WAIT)
        self.assertNotEqual(plan(grid, 1.12, tuning(6)).kind, planner.WAIT)

    def test_hits_a_falling_block_for_its_achievement(self):
        grid = board("..R....", "XXXXXPX", "RPRPRPR")
        grid.slide[ABOVE + HOME, 2] = 2
        self.assertNotEqual(plan(grid, 3.0, tuning(0)).kind, planner.CUT_LEFT)
        self.assertIn(plan(grid, 3.0, tuning(0, goals={"闪电神经"})).kind, (planner.CUT_LEFT, planner.LEFT))


def scene_of(*rows: str, scroll: float = 0.0) -> Scene:
    """凭空造一帧：从画面最上面一行写起，没写到的行是空的。"""
    kind = np.zeros((ROWS + 1, 7), np.uint8)
    kind[ROWS] = UNKNOWN
    for i, row in enumerate(rows):
        kind[i] = [LETTERS.index(letter) for letter in row]
    blank = np.zeros_like(kind)
    hits = np.where(kind == HARD, 5, 0).astype(np.uint8)
    sure = np.ones(kind.shape, bool)
    return Scene(kind, hits, blank.copy(), blank.copy(), blank.copy(), scroll, sure, 0, blank.copy(), np.zeros(7, int), np.zeros(ROWS, int), np.zeros((240, 182, 3), np.uint8), [[] for _ in range(7)])


class HoundMemoryTest(unittest.TestCase):
    ROWS = ("...R...", ".......", ".......", ".......", ".......", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX")

    def test_times_how_long_a_block_has_been_loose(self):
        memory = Memory()
        memory.update(scene_of(*self.ROWS), 1.0, 10.0)
        grid = memory.update(scene_of(*self.ROWS), 1.0, 10.5)
        self.assertAlmostEqual(grid.shake[ABOVE, 3], 16, delta=1)

    def test_one_misread_frame_does_not_restart_the_clock(self):
        memory = Memory()
        for now in (10.0, 10.1, 10.2, 10.3, 10.4):
            memory.update(scene_of(*self.ROWS), 1.0, now)
        memory.update(scene_of("...R...", "...H...", "...H...", "...H...", "...H...", *self.ROWS[5:]), 1.0, 10.45)
        grid = memory.update(scene_of(*self.ROWS), 1.0, 10.5)
        self.assertGreater(grid.shake[ABOVE, 3], 12)

    def test_keeps_blocks_scrolled_off_the_top(self):
        memory = Memory()
        rows = ("RP.....", "PR.....", "XX.....", ".......", ".......", "BWBWBWB", "WBWBWBW", "BWBWBWB", "XXXXXXX")
        memory.update(scene_of(*rows), 3.0, 10.0)
        # 两帧之间整整落了一行，光看滚动的零头看不出来
        grid = memory.update(scene_of(*rows[1:], "XXXXXXX"), 3.0, 10.2)
        self.assertEqual([LETTERS[k] for k in grid.kind[ABOVE - 1, :2]], ["R", "P"])

    def test_an_unsure_guess_does_not_replace_a_pomegranate_or_a_solid_block(self):
        memory = Memory()
        rows = [*self.ROWS]
        rows[5] = "XXXOXXX"
        memory.update(scene_of(*rows), 1.0, 10.0)
        rows[5] = "XXHHXXX"
        blurred = scene_of(*rows)
        blurred.sure[5, 2:4] = False
        grid = memory.update(blurred, 1.0, 10.1)
        self.assertEqual(list(grid.kind[ABOVE + 5, 2:4]), [SOLID, POME])

    def test_a_block_that_never_falls_must_be_resting_on_something(self):
        memory = Memory()
        rows = ("H......", ".......", *self.ROWS[2:])
        for i in range(40):
            grid = memory.update(scene_of(*rows), 3.0, 10 + i * 0.05)
        self.assertEqual(grid.kind[ABOVE + 1, 0], HARD)

    def test_counts_down_the_strikes_a_hard_block_still_takes(self):
        """实机 968、994 米：裂得最厉害的硬块还要敲三下、两下、一下看着都一样，以为还要敲两下，一敲就碎，掉进横向激光里。"""
        memory, now, counts = Memory(), 10.0, []
        # 最后一次闪光过后，被激光晃得认错成刚裂开
        for shown in (5, 4, 2, 2, 4):
            scene = scene_of(".......", ".......", ".......", ".......", ".......", "XXHXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX")
            scene.hits[HOME + 1, 2] = shown
            for _ in range(6):
                grid = memory.update(scene, 2.0, now)
                now += 0.033
            counts.append(int(grid.hits[ABOVE + HOME + 1, 2]))
            scene.kind[HOME + 1, 2], scene.hits[HOME + 1, 2] = LETTERS.index("W"), 0
            for _ in range(3):
                grid = memory.update(scene, 2.0, now)
                now += 0.033
            # 闪白的时候也还是硬块，敲完最后一下才没了
            self.assertEqual(grid.kind[ABOVE + HOME + 1, 2] == HARD, len(counts) < 5)
        self.assertEqual(counts, [5, 4, 3, 2, 1])

    def test_does_not_race_through_rows_about_to_be_lit(self):
        """实机 991 米：要从脚下两行快照的激光里穿过去，算着刚好差一拍，按键晚了一点就被照死。来得及才冲。"""
        grid = board("XX...XX", "XXRPBXX", "XX...XX", "XX...XX", "RPBRPBR", "PBRPBRP")
        down = {planner.DOWN, planner.PLUNGE}
        for start, races in ((16, False), (20, True)):
            grid.bars[[ABOVE + HOME + 1, ABOVE + HOME + 2]] = start, start + 21
            self.assertEqual(plan(grid, 3.0, tuning(0, 42)).path[0] in down, races)

    def test_does_not_break_the_floor_into_a_beam(self):
        """再敲一下就碎，下面那行正照着横向激光，要等它灭了。"""
        grid = board("X...XXX", "XXHXXXX", "XX.XXXX", "XXPXXXX", "XXXXXXX")
        grid.bars[ABOVE + HOME + 1] = 0, 14
        grid.hits[ABOVE + HOME + 1, 2] = 1
        self.assertNotIn(plan(grid, 2.0, tuning(0)).path[0], (planner.DOWN, planner.PLUNGE))

    def test_a_stack_that_lost_its_bottom_block_is_not_propped(self):
        """实机 92 秒：一摞悬着的方块最下面那块被挖掉，上面的又晃了 1 秒才掉；当成底下有东西托着，走进去被砸。"""
        memory = Memory()
        for i in range(56):
            bottom = "......H" if i < 28 else "......."
            grid = memory.update(scene_of(".......", ".......", "......B", "......H", bottom, "XXXXXX.", "XXXXXX."), 3.0, 10 + i / 30)
        self.assertEqual(grid.kind[ABOVE + 4, 6], 0)
        self.assertGreater(grid.shake[ABOVE + 3, 6], 28)

    def test_hitting_a_hanging_block_does_not_steady_the_ones_above(self):
        """实机 18 秒：悬着的一摞，最下面的硬块被敲得闪白，上面的计时清了零，以为还能晃 1 秒，走进去被砸。"""
        memory = Memory()
        rows = (".......", "......P", "......P", "......H", "......H", "XXXXXX.", "XXXXXX.")
        for i in range(36):
            scene = scene_of(*rows)
            if i >= 30:
                scene.kind[4, 6], scene.fade[4, 6] = 4, 6
            grid = memory.update(scene, 3.0, 10 + i / 30)
        self.assertGreater(grid.shake[ABOVE + 3, 6], 28)

    def test_a_vanishing_block_on_solid_ground_still_carries_the_ones_above(self):
        grid = board("...R...", "XXXXXXX")
        grid.kind[ABOVE + 3, 3] = 1
        grid.fade[ABOVE + 4, 3] = 6
        self.assertFalse(grid.loose()[ABOVE + 3, 3])

    def test_predicts_when_a_laser_fires_and_stops(self):
        memory = Memory()
        scene = scene_of(*self.ROWS)
        scene.pillars[2] = 1
        memory.update(scene, 5.0, 10.0)
        start, stop = memory.update(scene, 5.0, 10.5).pillars[2]
        # 红线出来后最早 1.05 秒、最晚 1.55 秒开始照，照 0.58 秒
        self.assertTrue(12 <= start <= 16)
        self.assertTrue(48 <= stop <= 53)
        # 红线闪断一下不重新计时
        scene.pillars[2] = 0
        self.assertLess(memory.update(scene, 5.0, 10.7).pillars[2, 0], start)
        scene.pillars[2] = 2
        memory.update(scene, 5.0, 11.2)
        start, stop = memory.update(scene, 5.0, 11.5).pillars[2]
        self.assertEqual(start, 0)
        self.assertTrue(7 <= stop <= 12)
        scene.pillars[2] = 0
        self.assertEqual(list(memory.update(scene, 5.0, 11.8).pillars[2]), [0, 0])

    def test_blocks_behind_thrust_spikes_stay_what_they_were(self):
        """实机 560 米：长刺盖住旁边的红方块，猜成了要敲五下的硬块，结果一刀挖穿，掉到还伸着的刺旁边。"""
        memory = Memory()
        scene = scene_of(*self.ROWS)
        scene.kind[5, 2:5], scene.sure[5, 2:5] = (1, SOLID, 1), True
        scene.thorny[5, 3] = 1
        memory.update(scene, 2.0, 10.0)
        scene.kind[5, [2, 4]], scene.hits[5, [2, 4]], scene.sure[5, [2, 4]] = HARD, 2, False
        scene.thorny[5, 3] = 2
        grid = memory.update(scene, 2.0, 10.1)
        self.assertEqual(list(grid.kind[ABOVE + 5, 2:5]), [1, SOLID, 1])
        self.assertEqual(list(grid.hits[ABOVE + 5, [2, 4]]), [0, 0])

    def test_coloured_blocks_turning_white_are_vanishing(self):
        """实机 226 米：挖掉一个紫的，上面相连的紫块跟着闪白，被当成白方块还撑着上面，走到底下被砸。"""
        memory = Memory()
        rows = [".......", "...P...", "...B...", "...P...", ".......", "XXXXXXX"]
        for i in range(8):
            memory.update(scene_of(*rows), 1.0, 10 + i / 30)
        rows[3] = "...W..."
        fades = [int(memory.update(scene_of(*rows), 1.0, 10.3 + i / 30).fade[ABOVE + 3, 3]) for i in range(5)]
        self.assertTrue(4 <= fades[0] <= 6, fades)
        self.assertEqual(sorted(fades, reverse=True), fades)
        self.assertGreater(fades[-1], 0)
        # 本来就是白的不算
        still = Memory()
        for i in range(8):
            grid = still.update(scene_of(*rows), 1.0, 10 + i / 30)
        self.assertFalse(grid.fade.any())

    def test_later_laser_waves_come_on_the_beat(self):
        """实机：竖向每 6.0 秒、横向每 5.0 秒照一波，误差不到 0.05 秒；见过一波，后面的就按节拍算准。"""
        memory = Memory()
        scene = scene_of(*self.ROWS)
        for now, state in ((10.0, 1), (10.6, 1), (11.2, 2), (11.7, 2), (11.9, 0)):
            scene.pillars[2] = state
            memory.update(scene, 5.0, now)
        # 换场不影响节拍；这一波的红线早早就出来了
        memory = Memory(memory)
        scene.pillars[2], scene.pillars[4] = 0, 1
        start, stop = memory.update(scene, 5.0, 16.2).pillars[4]
        self.assertTrue(27 <= start <= 30)
        self.assertTrue(47 <= stop <= 52)

    def test_spikes_come_out_a_while_after_being_touched_and_go_back(self):
        memory = Memory()
        scene = scene_of(".......", ".......", ".......", ".......", ".......", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX")
        scene.thorny[5, 3] = True
        scene.spikes[5, 3] = UP
        knobs = tuning(0)
        self.assertGreater(memory.update(scene, 3.0, 10.0).armed[ABOVE + 5, 3], knobs.thrust)
        self.assertTrue(0 < memory.update(scene, 1.0, 10.95).armed[ABOVE + 5, 3] <= knobs.thrust)
        self.assertEqual(memory.update(scene, 1.0, 12.5).armed[ABOVE + 5, 3], 0)


    def test_spikes_may_point_into_the_wall(self):
        """实机 595 米：最左一列的刺块刺朝着墙，画面上看不见，一直当四面有刺，站在旁边不敢下去，饿死三次。"""
        memory = Memory()
        for i in range(20):
            scene = scene_of(*self.ROWS)
            scene.kind[6, 0], scene.thorny[6, 0] = SOLID, True
            grid = memory.update(scene, 3.0, 10 + i / 30)
        self.assertEqual(grid.spikes[ABOVE + 6, 0], LEFT)

    def test_a_block_that_fell_and_hangs_again_is_not_propped(self):
        """实机 456 米：刚落稳的方块又被挖空，悬了 1.2 秒才掉；当成底下有东西托着，走过去被砸。"""
        memory = Memory()
        rows = [list(".......") for _ in range(4)] + [list("XXXXXXX")] * 5
        for i in range(50):
            now = 10 + i / 30
            grid_rows = [row[:] for row in rows]
            # 第 5 帧前在上一格往下掉，落稳 0.35 秒后底下被挖空
            grid_rows[1 if i < 5 else 2][4] = "B"
            if i < 16:
                grid_rows[3][4] = "W"
            scene = scene_of(*map("".join, grid_rows))
            if i < 5:
                scene.slide[1, 4] = 1 + i
                scene.kind[3, 4] = 1
            grid = memory.update(scene, 2.0, now)
        self.assertEqual(grid.kind[ABOVE + 3, 4], 0)
        self.assertGreater(grid.shake[ABOVE + 2, 4], 0)

    def test_touching_a_bare_side_before_the_spikes_are_seen_does_not_count(self):
        """实机 227 米：从刺块光着的顶上走过时还没看清刺在右边，记成了碰过，等真碰到右边的刺时以为早就弹完了。"""
        memory = Memory()
        scene = scene_of(".......", ".......", ".......", ".......", ".......", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX")
        scene.thorny[5, 3] = True
        for now in (10.0, 10.5, 10.9):
            memory.update(scene, 3.0, now)
        scene.spikes[5, 3] = RIGHT
        for now in (11.0, 11.05, 11.1):
            grid = memory.update(scene, 3.0, now)
        self.assertEqual(grid.spikes[ABOVE + 5, 3], RIGHT)
        self.assertEqual(grid.armed[ABOVE + 5, 3], 0)


class HoundPlayTest(unittest.TestCase):
    def play(self, scenes: list[Scene], xs: list[float] | None = None, depth: int = 0) -> list[str]:
        """按 20 帧每秒放完这些画面，返回按下过的键。xs 是狗每帧的横坐标，不给就一直在第 2 列。"""
        spots = iter(xs or [2.0] * len(scenes))
        clock = [0.0]
        left = iter(scenes)

        def frame():
            clock[0] += 0.05
            return np.zeros((1080, 1920, 3), np.uint8)

        g = Mock()
        g.frame.side_effect = frame
        with (
            patch.object(pilot, "perf_counter", side_effect=lambda: clock[0]),
            patch.object(pilot, "sleep"),
            patch.object(pilot, "read", side_effect=lambda img: next(left, None)),
            patch.object(pilot, "read_status", return_value=Status(depth=depth)),
            patch.object(pilot, "find_dog", side_effect=lambda scene, guess: (next(spots), False)),
            patch.object(pilot, "hide_dog"),
        ):
            pilot.play(g, Mock(), lambda img: True, set(), log=Mock())
        return [call.args[0] for call in g.driver.key_down.call_args_list]

    def test_glides_to_pomegranates_while_falling(self):
        """实机 600 到 700 米：贴着右墙直落一百米，九颗石榴从身边掠过，最后饿死。"""
        empty = ["......."] * 3
        self.assertEqual(pilot._glide(board(*empty, "O......", "......."), 1.0, 0.0, tuning(0)), 0)
        # 太远了，掉到那一行之前够不着
        self.assertNotEqual(pilot._glide(board(*empty, "O......", "......."), 6.0, 0.0, tuning(0)), 0)
        # 没有石榴就回中间，中间有刺就让开
        self.assertEqual(pilot._glide(board(*empty, "......."), 5.0, 0.0, tuning(0)), 3)
        spiked = board(*empty, "..XXX..")
        spiked.spikes[ABOVE + HOME + 3, 2:5] = UP
        self.assertIn(pilot._glide(spiked, 5.0, 0.0, tuning(0)), (5, 6))

    def test_does_not_glide_through_a_beam_for_a_pomegranate(self):
        """实机 435 米：往下掉时为了吃第 1 列的石榴，横穿亮着红线的第 2 列，被旁边落下的硬块堵在光束里。"""
        grid = board(*["......."] * 3, ".O.....", ".......")
        self.assertEqual(pilot._glide(grid, 3.0, 0.0, tuning(0)), 1)
        grid.pillars[2] = 20, 42
        self.assertGreater(pilot._glide(grid, 3.0, 0.0, tuning(0)), 2)

    def test_does_not_keep_walking_into_a_hard_block_about_to_fall(self):
        """实机 193 米：敲着左边的硬块，它底下是空的，忽然掉了，一直按着左就走进空位，被上面跟着掉的砸到。"""
        loose = ("XXXXXXX", "XX.XXXX", "XH.XXXX", "XB.XXXX", "XH.XXXX", "X.XXXXX", "X.XXXXX", "X.XXXXX", "X.XXXXX")
        fixed = (*loose[:5], *["XXXXXXX"] * 4)
        for rows, held in ((loose, False), (fixed, True)):
            with patch.object(pilot, "decide", return_value=planner.Move(2, planner.LEFT, 0.0, False, (planner.LEFT,))) as decide:
                self.assertIn("j", self.play([scene_of(*rows) for _ in range(12)]))
            self.assertEqual(-1 in [call.args[4] for call in decide.call_args_list], held)

    def test_a_dug_block_takes_its_whole_patch_with_it(self):
        """实机 543 米：挖中的那块先看不见了，同一片的地板还画着，被当成能站，等着掉了下去。"""
        rows = ("RP..RPB", "PR..PBP", "RP..PRB", "PB..BRB", "RPW...B", "RRWWRBP", "RPBPBWP", "PRWWRRP", "BPRPBPR")
        gone = (*rows[:4], "RP....B", *rows[5:])
        scenes = [scene_of(*rows) for _ in range(6)] + [scene_of(*gone) for _ in range(3)]
        with patch.object(pilot, "decide", return_value=planner.Move(3, planner.CUT_LEFT, 0.0, False, (planner.CUT_LEFT,))) as decide:
            self.play(scenes, [3.0] * 9)
        fade = decide.call_args.args[0].fade[ABOVE + HOME + 1]
        self.assertTrue(fade[2:4].all())
        self.assertFalse(fade[[0, 1, 4, 5, 6]].any())

    def test_does_not_center_itself_into_a_beam(self):
        """实机 428 米：已经偏在远离光束的一侧，为了站正再挖，一直按着往回走，擦到光束。"""
        rows = ("RP..RPB", "PR..PBP", "RP..PRB", "PB..BRB", "RP...RB", "RRPRRBP", "RWBPBWP", "PRWWRRP", "BPRPBPR")
        scenes = [scene_of(*rows) for _ in range(12)]
        for scene in scenes:
            scene.pillars[2] = 2
        with patch.object(pilot, "decide", return_value=planner.Move(3, planner.DOWN, 0.0, False, (planner.DOWN,))) as decide:
            self.assertIn("a", self.play(scenes, [3.39] * 12))
        # 只点一下就松开，下一拍决策时已经没按着左了
        self.assertNotIn(-1, [call.args[4] for call in decide.call_args_list])

    def test_waits_to_fall_once_the_floor_is_gone(self):
        """实机 285、441 米：脚下刚挖空、还没开始掉，被当成站在认不出来的硬块上，转头去挖旁边，掉进两边是刺的坑里。"""
        rows = ("RP.PRPB", "PR.RPBP", "RP.BPRB", "PB.PBRB", "RP.PRRB", "RRPRRBP", "RWBPBWP", "PRWWRRP", "BPRPBPR")
        gone = (*rows[:5], "RR.RRBP", *rows[6:])
        still = [scene_of(*rows) for _ in range(12)]
        self.assertEqual(self.play(still + [scene_of(*gone) for _ in range(5)]), self.play(still))

    def test_keeps_heading_for_the_step_while_jumping(self):
        """实机 142 米：往左跳上台阶，刚离地就想往中间飘，改按右又掉回来，来回 31 秒。"""
        rows = ("....XXX", "....XXX", "....XXX", "O...XXX", "XXX.XXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX")
        # 跳过半格以后，画面整个往下移了一行
        rising = ("....XXX", *rows[:8])
        scenes = [scene_of(*rows) for _ in range(8)] + [scene_of(*rising, scroll=-0.3) for _ in range(5)]
        pressed = self.play(scenes, [3.0] * 8 + [2.4] * 5)
        self.assertIn("k", pressed)
        self.assertNotIn("d", pressed)

    def test_does_not_plunge_into_a_bottomless_drop(self):
        """实机 600 到 700 米：急坠起来就不能左右挪，贴着墙直落 60 米，六颗石榴一颗没吃到，后面饿死。"""
        ledge = ("XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XX.....", "XXX....", "XXX....", "XXX....", "XXX....")
        falling = ("XX.....", "XXX....", *["XXX...."] * 7)
        floor = (*falling[:7], "XXXRRRR", "XXXRRRR")
        for below, plunges in ((falling, False), (floor, True)):
            with patch.object(pilot, "decide", return_value=planner.Move(3, planner.PLUNGE, 0.0, False, (planner.PLUNGE,))):
                pressed = self.play([scene_of(*ledge) for _ in range(3)] + [scene_of(*below, scroll=0.3) for _ in range(8)], [2.0] * 3 + [3.0] * 8)
            self.assertEqual("j" in pressed, plunges)

    def test_steers_to_a_pomegranate_instead_of_plunging(self):
        """急坠起来不能左右挪，推演里又只会直着掉：旁边一列有够得着的石榴时先挪过去吃。"""
        ledge = ("XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XX.....", "XXX....", "XXX....", "XXX....", "XXX....")
        rows = ["XXX....", "XXX....", "XXX....", "XXX....", "XXX....", "XXX....", "XXX....", "XXXRRRR", "XXXRRRR"]
        for snack in (False, True):
            rows[6] = "XXX.O.." if snack else "XXX...."
            scenes = [scene_of(*ledge) for _ in range(3)] + [scene_of(*rows, scroll=0.3) for _ in range(8)]
            with patch.object(pilot, "decide", return_value=planner.Move(3, planner.PLUNGE, 0.0, False, (planner.PLUNGE,))):
                pressed = self.play(scenes, [2.0] * 3 + [3.0] * 8)
            self.assertEqual("j" in pressed, not snack)
            self.assertEqual(pressed[-1] == "d", snack)

    def test_rush_does_not_steer_for_snacks(self):
        grid = Grid.blank()
        grid.kind[ABOVE + HOME + 2, 4] = POME
        self.assertTrue(pilot._detour(grid, 3.0, 0.0, tuning(0, 50, 0.0, goals=["一往直前"])))
        self.assertFalse(pilot._detour(grid, 3.0, 0.0, tuning(0, 50, 3.0, goals=["一往直前"])))

    def test_glides_out_of_a_laser_column_instead_of_plunging(self):
        """实机 435 到 442 米：红线压在身上还一路急坠，旁边三格空着不躲，落到底左右都堵死了。"""
        ledge = ("XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XX.....", "XXX....", "XXX....", "XXX....", "XXX....")
        below = ("XX.....", "XXX....", *["XXX...."] * 5, "XXXRRRR", "XXXRRRR")
        scenes = [scene_of(*ledge) for _ in range(3)] + [scene_of(*below, scroll=0.3) for _ in range(8)]
        for scene in scenes:
            scene.pillars[[3, 6]] = 1
        with patch.object(pilot, "decide", return_value=planner.Move(3, planner.PLUNGE, 0.0, False, (planner.PLUNGE,))):
            pressed = self.play(scenes, [2.0] * 3 + [3.0] * 8)
        self.assertNotIn("j", pressed)
        self.assertEqual(pressed[-1], "d")

    def test_expects_the_next_row_laser_five_seconds_later(self):
        rows = ("RP.PRPB", "PR.RPBP", "RP.BPRB", "PB.PBRB", "RP.PRRB", "RRPRRBP", "RWBPBWP", "PRWWRRP", "BPRPBPR")
        scenes = [scene_of(*rows) for _ in range(40)]
        for scene in scenes[20:30]:
            scene.bars[7] = 1
        with patch.object(pilot, "decide", return_value=planner.Move(2, planner.WAIT, 0.0, False)) as decide:
            self.play(scenes, depth=930)
        waits = [call.args[2].sweep for call in decide.call_args_list]
        self.assertLess(waits[0], 0)
        # 第 21 帧出的预告，到最后一帧过了 0.95 秒
        self.assertAlmostEqual(waits[-1] / 30, 5.0 - 0.95, delta=0.1)

    def test_digs_when_something_unseen_blocks_the_way(self):
        """实机 481 米：气泡挡住了旁边的硬块，以为那里是空的，顶着它走了 5 秒，饿死。"""
        rows = ("XXXXXXX", "XXXXXXX", "XXXXXXX", "XXX.XXX", "XO..XXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX")
        pressed = self.play([scene_of(*rows) for _ in range(20)], [3.0] * 20)
        self.assertEqual(pressed[0], "a")
        self.assertIn("j", pressed)

    def test_walks_up_to_a_pomegranate_before_pulling_it(self):
        """实机 513 米：能量只剩 1，石榴还隔着 1.6 格就去吸，吸不到还停下了脚，饿死在石榴边上。"""
        rows = ("XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XO...XX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX")
        with patch.object(pilot, "decide", return_value=planner.Move(2, planner.PULL_LEFT, 0.0, False, (planner.PULL_LEFT,))) as decide:
            pressed = self.play([scene_of(*rows) for _ in range(6)], [2.4] * 6)
            self.assertEqual(pressed, ["a"])
            # 一直按着左往前走
            self.assertEqual(decide.call_args.args[4], -1)
            self.assertIn("j", self.play([scene_of(*rows) for _ in range(6)], [2.0] * 6))

    def test_jumps_only_once_next_to_the_step(self):
        """实机 408 米：离台阶还差 0.4 格就起跳，跳空了，补跳晚了 0.1 秒，被激光照死。"""
        rows = ("XX.....", "XX.....", "XX.....", "XX.OPPP", "X..XXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX", "XXXXXXX")
        scenes = [scene_of(*rows) for _ in range(20)]
        self.assertNotIn("k", self.play(scenes, [1.6] * 20))
        self.assertIn("k", self.play(scenes, [2.0] * 20))

    def test_stops_digging_at_an_indestructible_block(self):
        """实机 953 米：落地那刻认错了脚下的不可破坏块，挖了一刀就假定它要没了，接着又挖，敲了 17 秒。"""
        rows = ("RP.PRPB", "PR.RPBP", "RP.BPRB", "PB.PBRB", "RP.PRRB", "RRXXXRB", "RWRPBWP", "PRWWRRP", "BPRPBPR")
        scenes = [scene_of(*rows) for _ in range(40)]
        for scene in scenes[:3]:
            scene.kind[5, 2], scene.sure[5, 2] = 1, False
        pressed, facing, strikes = self.play(scenes), "", 0
        for key in pressed:
            facing = key if key in "wasd" else facing
            strikes += key == "j" and facing == "s"
        self.assertLessEqual(strikes, 1)

    def test_clears_a_charging_spike_before_digging(self):
        """实机 209、285 米：从快弹刺的刺块上走开，刚过分界线就往下挖，半个身子还压在刺上，被刺死。"""
        rows = ("PPBRBRW", "PWPRPBP", "RPXHPBP", "RHXPBXB", "WB...WB", "BBXRBRW", "HPBWRPB", "BBBBRXR", "RPRPRPR")
        scenes = []
        for _ in range(16):
            scene = scene_of(*rows)
            scene.thorny[5, 2], scene.spikes[5, 2] = 1, UP
            scenes.append(scene)
        # 刺踩亮 0.6 秒，才走到第 3 列偏左的地方
        self.assertEqual(self.play(scenes, [2.0] * 12 + [2.7] * 4)[-1], "d")

    def test_does_not_dig_into_spikes_that_flash_white(self):
        """实机 248 米：刺块弹刺前闪白，那几帧认不出来，被当成脚下有个硬块，一直往下挖到被刺死。"""
        rows = ("PPBRBRW", "PWPRPBP", "RP.HPBP", "RH.PBXB", "WB.WWBP", "BBXRWRW", "HPBWRPB", "BBBBRXR", "RPRPRPR")
        seen, flashing = [], []
        for scenes in (seen, flashing):
            for _ in range(5 if scenes is seen else 14):
                scene = scene_of(*rows)
                scene.thorny[5, 2] = scenes is seen
                scene.spikes[5, 2] = UP if scenes is seen else 0
                if scenes is flashing:
                    scene.kind[5, 2] = 0
                    scene.sure[5, 2] = False
                scenes.append(scene)
        pressed = self.play(seen + flashing)
        self.assertIn("d", pressed)
        self.assertNotIn("s", pressed)


class HoundRunnerTest(unittest.TestCase):
    def test_achievement_table_is_complete(self):
        self.assertEqual(len(ALL), 30)

    def test_plays_until_nothing_is_pending(self):
        ctx = Mock(spec=RunContext)
        reports = iter([{"遥望冥府", "回归冥府"}, {"回归冥府"}, set()])
        with (
            patch.object(runner, "inspect_goals", side_effect=lambda *a, **k: next(reports)),
            patch.object(runner, "start"),
            patch.object(runner, "result_depth", return_value=1000),
            patch.object(pilot, "play", return_value=Outcome(Status(), 100.0)) as play,
        ):
            self.assertEqual(runner.play(Mock(), Mock(), 10, ctx), set())
        self.assertEqual([call.args[3] for call in play.call_args_list], [{"遥望冥府", "回归冥府"}, {"回归冥府"}])
        self.assertEqual(ctx.set_status.call_args.args[0], RunState.DONE)

    def test_stops_at_the_round_limit(self):
        with (
            patch.object(runner, "inspect_goals", return_value={"回归冥府"}),
            patch.object(runner, "start"),
            patch.object(runner, "result_depth", return_value=100),
            patch.object(pilot, "play", return_value=Outcome(Status(), 60.0)) as play,
        ):
            self.assertEqual(runner.play(Mock(), Mock(), 2, Mock(spec=RunContext)), {"回归冥府"})
        self.assertEqual(play.call_count, 2)


if __name__ == "__main__":
    unittest.main()

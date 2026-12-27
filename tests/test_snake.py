from __future__ import annotations

from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from zzz_arcade.core.arcade import achievement_rows
from zzz_arcade.core.ocr import Reader
from zzz_arcade.core.runtime import RunContext, RunState, Stop
from zzz_arcade.games.mach25 import goals as mach25_goals
from zzz_arcade.games.mach25 import runner as mach25_runner
from zzz_arcade.games.snake import runner
from zzz_arcade.games.snake.goals import ALL, BOOST, NORMAL, SHORT, Plan, counter, scan, schedule
from zzz_arcade.games.snake.pilot import Outcome

SHOTS_DIR = Path(__file__).parent / "testdata" / "snake"

EXPECTED_PENDING_21 = {
    "小甜点",
    "来者不拒",
    "大胃王",
    "杂食动物",
    "开胃菜",
    "吞象",
    "黑洞胃袋",
    "急速狂飙",
    "生死竞速",
    "极速漂移",
    "超越光速",
    "短小精悍",
    "战术大师",
    "围追堵截",
    "硕大无朋",
    "史前巨物",
    "进化顶点",
    "领主蛇",
    "霸主蛇",
    "君王蛇",
    "世界之蛇",
}


def load_shot(name: str):
    data = np.frombuffer((SHOTS_DIR / name).read_bytes(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert img is not None, name
    return img


class SnakeScheduleTest(unittest.TestCase):
    def test_achievement_table_coverage(self):
        self.assertEqual(len(ALL), 30)
        self.assertEqual(len(BOOST), 4)
        self.assertEqual(len(NORMAL), 25)
        self.assertNotIn(SHORT, BOOST)
        self.assertNotIn(SHORT, NORMAL)
        self.assertFalse(BOOST & NORMAL)
        self.assertTrue(EXPECTED_PENDING_21 <= ALL)

    def test_schedule_single_goal_and_empty(self):
        self.assertIsNone(schedule(set(), Counter()))
        for name in BOOST:
            self.assertEqual(schedule({name}, Counter()), Plan("加速"))
        self.assertEqual(schedule({SHORT}, Counter()), Plan("缩短"))
        for name in NORMAL:
            self.assertEqual(schedule({name}, Counter()), Plan("常规"))

    def test_schedule_priority_and_rotation(self):
        pending = {"超越光速", "短小精悍", "领主蛇"}
        attempts: Counter[str] = Counter()
        picked = []
        for _ in range(8):
            plan = schedule(pending, attempts)
            picked.append(plan.mode)
            attempts[plan.mode] += 1
        self.assertEqual(picked, ["加速", "加速", "缩短", "缩短", "常规", "常规", "加速", "加速"])

        # With only two kinds left, alternate between them
        two = {"急速狂飙", "小甜点"}
        attempts2: Counter[str] = Counter()
        picked2 = []
        for _ in range(6):
            plan = schedule(two, attempts2)
            picked2.append(plan.mode)
            attempts2[plan.mode] += 1
        self.assertEqual(picked2, ["加速", "加速", "常规", "常规", "加速", "加速"])

        # With only one kind of achievement left, keep choosing its mode however often it fails
        self.assertEqual(schedule({SHORT}, Counter({"缩短": 20})), Plan("缩短"))


class SnakeRealOcrTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader()

    def test_screen_recognition_on_real_shots(self):
        cases = [
            ("卡带页.jpg", "电玩店"),
            ("开始页.jpg", "开始"),
            ("成就页顶部.jpg", "成就"),
            ("成就页中段2.jpg", "成就"),
            ("成就页底部.jpg", "成就"),
            ("对局页.jpg", "对局"),
            ("退出确认.jpg", "退出"),
            ("结算页.jpg", "结算"),
            ("结算页零分.jpg", "结算"),
        ]
        for filename, expected in cases:
            with self.subTest(filename=filename):
                self.assertEqual(runner.screen(load_shot(filename), self.reader), expected)

    def test_mach25_does_not_misidentify_snake_screens(self):
        for filename in ("卡带页.jpg", "开始页.jpg", "成就页顶部.jpg", "结算页.jpg", "对局页.jpg"):
            with self.subTest(filename=filename):
                self.assertIsNone(mach25_runner.screen(load_shot(filename), self.reader))
        with self.assertRaises(Stop):
            mach25_goals.counter(load_shot("成就页顶部.jpg"), self.reader)

    def test_result_score_on_real_shots(self):
        self.assertEqual(runner.result_score(load_shot("结算页.jpg"), self.reader), "14100")
        self.assertEqual(runner.result_score(load_shot("结算页零分.jpg"), self.reader), "0")
        bad_reader = Mock()
        bad_reader.line.return_value = "未加载"
        with self.assertRaises(Stop):
            runner.result_score(None, bad_reader)

    def test_scan_reads_all_21_pending_across_real_pages(self):
        pages = [
            load_shot("成就页顶部.jpg"),
            load_shot("成就页中段1.jpg"),
            load_shot("成就页中段2.jpg"),
            load_shot("成就页中段3.jpg"),
            load_shot("成就页中段4.jpg"),
        ]
        game = Mock()
        game.frame.side_effect = pages
        logs: list[str] = []
        progress: list[tuple[int, list[str]]] = []

        pending = scan(
            game,
            self.reader,
            log=logs.append,
            on_progress=lambda count, earned: progress.append((count, earned)),
        )
        self.assertEqual(pending, EXPECTED_PENDING_21)
        self.assertEqual(game.scroll.call_count, 4)
        self.assertEqual(progress, [(9, [])])
        self.assertEqual(logs, ["已领取 9/30"])

    def test_bottom_achievement_page_rows(self):
        bottom = load_shot("成就页底部.jpg")
        self.assertEqual(counter(bottom, self.reader), 9)
        found = [(name, value) for _, name, value in achievement_rows(bottom, self.reader)]
        self.assertEqual(
            found,
            [
                ("黑洞胃袋", "57/1000"),
                ("零食", "已领取"),
                ("茁壮成长", "已领取"),
                ("禁止通行", "已领取"),
                ("冤家路窄", "已领取"),
                ("拉长变形", "已领取"),
            ],
        )


class SnakeGoalsMockTest(unittest.TestCase):
    def test_wrong_game_never_clicks(self):
        game = Mock()
        reader = Mock()
        reader.line.return_value = "25马赫"
        with self.assertRaises(Stop):
            scan(game, reader)
        game.click.assert_not_called()

    def test_counter_handles_ocr_slash_variants_and_bounds(self):
        reader = Mock()
        reader.line.side_effect = ["蛇对蛇", "27130"]
        self.assertEqual(counter(None, reader), 27)
        for bad in ("9/20", "31/30", ""):
            reader.line.side_effect = ["蛇对蛇", bad]
            with self.assertRaises(Stop):
                counter(None, reader)

    def test_claim_all_updates_pending_without_scrolling(self):
        game = Mock()
        game.frame.side_effect = ["page_before", "popup", "page_after"]
        reader = Mock()
        reader.line.side_effect = [
            "蛇对蛇", "27/30", "领取",
            "全部领取",
            "获得", "确认",
            "蛇对蛇", "29/30",
        ]
        logs: list[str] = []
        progress: list[tuple[int, list[str]]] = []
        previous = {"急速狂飙", "短小精悍", "领主蛇"}
        with patch(
            "zzz_arcade.core.arcade.achievement_rows",
            return_value=[(398, "急速狂飙", "领取"), (476, "短小精悍", "领取"), (555, "领主蛇", "0/1")],
        ):
            pending = scan(
                game,
                reader,
                previous=previous,
                log=logs.append,
                on_progress=lambda c, e: progress.append((c, e)),
            )
        self.assertEqual(pending, {"领主蛇"})
        self.assertEqual(game.click.call_args_list, [call(1700, 1029, 1.45), call(969, 730, 1.2)])
        game.scroll.assert_not_called()
        self.assertEqual(progress, [(29, ["急速狂飙", "短小精悍"])])
        self.assertIn("已领取 29/30", logs)
        self.assertIn("本轮领取 急速狂飙、短小精悍", logs)

    def test_scan_handles_ocr_slash_misread_in_progress_row(self):
        # In a real run OCR read '67/90' as '67190'; scanning must still recognize it as unfinished.
        game = Mock()
        game.frame.return_value = "page"
        reader = Mock()
        reader.line.side_effect = ["蛇对蛇", "25/30", "0/1"]
        rows = [
            (398, "君王蛇", "0/1"),
            (476, "世界之蛇", "0/1"),
            (555, "史前巨物", "67190"),
            (634, "进化顶点", "67/120"),
            (713, "杂食动物", "152/300"),
        ]
        with patch("zzz_arcade.core.arcade.achievement_rows", return_value=rows):
            pending = scan(game, reader, log=lambda _msg: None)
        self.assertEqual(pending, {"君王蛇", "世界之蛇", "史前巨物", "进化顶点", "杂食动物"})
        game.scroll.assert_not_called()


class SnakeRunnerFlowTest(unittest.TestCase):
    def test_inspect_goals_from_settlement(self):
        game = Mock()
        game.frame.side_effect = ["f_res", "f_start", "f_cart", "f_ach"]
        states = iter(["结算", "开始", "电玩店", "成就"])
        with (
            patch.object(runner, "screen", side_effect=lambda _img, _r: next(states)),
            patch.object(runner, "scan", return_value={"领主蛇"}) as mock_scan,
        ):
            pending = runner.inspect_goals(game, Mock())
        self.assertEqual(pending, {"领主蛇"})
        game.key.assert_called_once_with("esc")
        self.assertEqual(game.click.call_args_list, [call(110, 52, 0.95), call(1125, 1025, 1.15)])
        mock_scan.assert_called_once()

    def test_inspect_goals_from_in_game_via_exit_dialog(self):
        game = Mock()
        game.frame.side_effect = ["f_play", "f_exit", "f_start", "f_cart", "f_ach"]
        states = iter(["对局", "退出", "开始", "电玩店", "成就"])
        with (
            patch.object(runner, "screen", side_effect=lambda _img, _r: next(states)),
            patch.object(runner, "scan", return_value={"领主蛇"}),
        ):
            pending = runner.inspect_goals(game, Mock())
        self.assertEqual(pending, {"领主蛇"})
        game.key.assert_called_once_with("esc")
        self.assertEqual(
            game.click.call_args_list,
            [call(1264, 628, 1.8), call(110, 52, 0.95), call(1125, 1025, 1.15)],
        )

    def test_inspect_goals_from_exit_dialog(self):
        game = Mock()
        game.frame.side_effect = ["f_exit", "f_start", "f_cart", "f_ach"]
        states = iter(["退出", "开始", "电玩店", "成就"])
        with (
            patch.object(runner, "screen", side_effect=lambda _img, _r: next(states)),
            patch.object(runner, "scan", return_value=set()),
        ):
            self.assertEqual(runner.inspect_goals(game, Mock()), set())
        game.key.assert_not_called()
        self.assertEqual(
            game.click.call_args_list,
            [call(1264, 628, 1.8), call(110, 52, 0.95), call(1125, 1025, 1.15)],
        )

    def test_wait_result_polls_until_settlement_and_reads_score(self):
        game = Mock()
        game.frame.side_effect = ["f_fade", "f_settle"]
        states = iter([None, "结算"])
        with (
            patch.object(runner, "screen", side_effect=lambda _img, _r: next(states)),
            patch.object(runner, "result_score", return_value="14100") as mock_score,
        ):
            self.assertEqual(runner.wait_result(game, Mock()), "14100")
        game.wait.assert_called_once_with(0.18)
        mock_score.assert_called_once()

    def test_start_navigates_and_clicks_begin(self):
        game = Mock()
        game.frame.side_effect = ["f_ach", "f_cart", "f_start"]
        states = iter(["成就", "电玩店", "开始"])
        with patch.object(runner, "screen", side_effect=lambda _img, _r: next(states)):
            runner.start(game, Mock())
        self.assertEqual(
            game.click.call_args_list,
            [call(110, 50, 0.9), call(1710, 1029, 0.9), call(1710, 1029, 0.4)],
        )

    def test_play_loop_reports_progress_logs_score_and_finishes_early(self):
        events: list[tuple] = []
        logs: list[str] = []
        ctx = RunContext(
            on_log=logs.append,
            on_status=lambda state, text: events.append((state, text)),
            on_progress=lambda label, done, total: events.append((label, done, total)),
        )
        rounds = [{"超越光速", "短小精悍"}, {"短小精悍"}, set()]
        outcomes = [Outcome(18, 126.5, 22), Outcome(1, 0.0, 5)]
        scores = ["320000", "5000"]
        plans_seen: list[Plan] = []

        def fake_inspect(_g, _r, previous=None, *, log=None, on_progress=None):
            pending = rounds.pop(0)
            on_progress(30 - len(pending), [])
            return pending

        def fake_pilot(_g, _r, plan, *, log):
            plans_seen.append(plan)
            return outcomes.pop(0)

        with (
            patch.object(runner, "inspect_goals", side_effect=fake_inspect),
            patch.object(runner, "start") as mock_start,
            patch.object(runner, "wait_result", side_effect=scores),
            patch.object(runner.pilot, "play", side_effect=fake_pilot),
        ):
            remaining = runner.play(Mock(), Mock(), 5, ctx=ctx)

        self.assertEqual(remaining, set())
        self.assertEqual(plans_seen, [Plan("加速"), Plan("缩短")])
        self.assertEqual(mock_start.call_count, 2)
        self.assertEqual(
            [e for e in events if not isinstance(e[0], RunState)],
            [("成就", 28, 30), ("局数", 1, 5), ("成就", 29, 30), ("局数", 2, 5), ("成就", 30, 30)],
        )
        self.assertIn((RunState.RUNNING, "第 1 局 · 加速"), events)
        self.assertIn((RunState.RUNNING, "第 2 局 · 缩短"), events)
        self.assertEqual(events[-1], (RunState.DONE, "已复核 30/30 全部完成"))
        self.assertTrue(any("本次成绩=320000" in line and "最长加速=126.5s" in line for line in logs))
        self.assertTrue(any("本次成绩=5000" in line and "末长=1" in line for line in logs))

    def test_play_loop_stops_at_round_limit_and_rotates_modes(self):
        events: list[tuple] = []
        ctx = RunContext(
            on_log=lambda _msg: None,
            on_status=lambda state, text: events.append((state, text)),
            on_progress=lambda label, done, total: events.append((label, done, total)),
        )
        plans_seen: list[Plan] = []
        unchanged = {"超越光速", "短小精悍", "领主蛇"}

        def fake_inspect(_g, _r, previous=None, *, log=None, on_progress=None):
            on_progress(27, [])
            return set(unchanged)

        def fake_pilot(_g, _r, plan, *, log):
            plans_seen.append(plan)
            return Outcome(5, 10.0, 8)

        with (
            patch.object(runner, "inspect_goals", side_effect=fake_inspect),
            patch.object(runner, "start"),
            patch.object(runner, "wait_result", return_value="1000"),
            patch.object(runner.pilot, "play", side_effect=fake_pilot),
        ):
            remaining = runner.play(Mock(), Mock(), 5, ctx=ctx)

        self.assertEqual(remaining, unchanged)
        self.assertEqual([p.mode for p in plans_seen], ["加速", "加速", "缩短", "缩短", "常规"])
        self.assertEqual(events[-1], (RunState.DONE, "已跑满 5 局 · 成就 27/30"))


if __name__ == "__main__":
    unittest.main()

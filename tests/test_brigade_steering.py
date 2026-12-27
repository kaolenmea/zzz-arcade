from __future__ import annotations

import unittest
from itertools import chain, count, repeat
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from zzz_arcade.games.brigade import pilot
from zzz_arcade.games.brigade.field import Scene, companions
from zzz_arcade.games.brigade.pilot import Charges, Loot, Nerve, Orders, Shots, Skin
from zzz_arcade.games.brigade.stances import Stance, stance_for
from zzz_arcade.games.brigade.steering import BASE_SPEED, BODY, CENTER, KEYS, LAG, MAGNET, SCROLL, TOUCH, UNIT, Compass, choose


NOTHING = np.zeros((0, 4), np.float32)


def scene_of(threats=(), heavy=(), bullets=(), coins=(), hearts=(), chests=(), magnets=(), candies=(), swift=False) -> Scene:
    empty = np.zeros((0, 2), np.float32)
    points = lambda items: np.array(items, np.float32).reshape(-1, 2)
    return Scene(
        None, points(threats), np.array(heavy, bool), points(bullets), points(coins), points(hearts), empty, points(chests), points(magnets), points(candies),
        np.full(len(threats), swift),
    )


def boss_blob(cx: float, cy: float) -> list[tuple[float, float]]:
    return [(cx + dx, cy + dy) for dx in range(-96, 97, 24) for dy in range(-96, 97, 24)]


class StanceTableTest(unittest.TestCase):
    def test_maps_heroes_to_expected_stances(self):
        # Collecting money hurts enemies, so there is no need to ram them
        self.assertEqual(stance_for("铠壳"), Stance.KITE)
        self.assertEqual(stance_for("紫紫"), Stance.RAM)
        self.assertEqual(stance_for("袋袋"), Stance.HOLD)
        for hero in ("阿工", "玉菜", "橙橙", "安比", "老顽童", "大壶", "卡牌国王", "比利", "未知主角"):
            with self.subTest(hero=hero):
                self.assertEqual(stance_for(hero), Stance.KITE)

    def test_health_hysteresis_avoids_boundary_chatter(self):
        mode = Stance.RAM
        # Stay close above 60%, go back to avoiding at 60%, and close in again only at 80%, without
        # flickering at the limit
        for life, expected in ((0.9, Stance.RAM), (0.65, Stance.RAM), (0.6, Stance.KITE), (0.75, Stance.KITE), (0.8, Stance.RAM)):
            with self.subTest(life=life):
                mode = Stance.RAM.at_health(life, mode)
                self.assertEqual(mode, expected)

    def test_kite_and_hold_do_not_switch_on_health(self):
        for base in (Stance.KITE, Stance.HOLD):
            self.assertEqual(base.at_health(0.2, base), base)
            self.assertEqual(base.at_health(1.0, base), base)


class BrigadeStanceSteeringTest(unittest.TestCase):
    def go(
        self,
        stance: Stance,
        scene: Scene | None = None,
        bullets=(),
        *,
        speed: float = 360.0,
        spot=CENTER + SCROLL / 2,
        greed: float = 2.0,
        charges: np.ndarray | None = None,
        storm: float = 0.0,
    ) -> str:
        compass = Compass()
        compass.spot = np.array(spot, np.float32)
        shots = np.array(bullets, np.float32).reshape(-1, 4)
        way, _ = choose(
            scene or scene_of(), shots, speed, 0, compass.feet(), compass.spot,
            loot=NOTHING, greed=greed, stance=stance, charges=charges, drift=np.zeros(2, np.float32), storm=storm, haste=1.0,
        )
        return KEYS[way]

    def test_coins_behind_fast_monsters_are_left_alone(self):
        """In real runs enemies of 邦堡堡 are 1.3 times as fast, and nearly every hit was from a small
        enemy catching up. Slow ones can be circled and the coins behind them collected; fast
        ones cannot.
        """
        compass = Compass()
        x, y = compass.feet() - np.array([0, BODY], np.float32)
        mob = scene_of([(x + 300, y - 12), (x + 300, y + 12)], [False] * 2)

        def way(reach, haste):
            coin = np.array([[*(compass.spot + (reach, -25)), 5.0, MAGNET / 2]], np.float32)
            direction, _ = choose(
                mob, np.zeros((0, 4), np.float32), 305.0, 0, compass.feet(), compass.spot, loot=coin, greed=2.0, stance=Stance.KITE,
                charges=None, drift=np.zeros(2, np.float32), storm=0.0, haste=haste,
            )
            return KEYS[direction]

        for reach in (330, 360, 390, 420, 450):
            self.assertIn("d", way(reach, 1.0))
            self.assertNotIn("d", way(reach, 2.3))

    def test_keeps_going_the_same_way_unless_it_is_worth_turning(self):
        """In a real run it turned over five times a second, which is as good as not moving, and was
        surrounded. If the left is only slightly better do not turn; turn only when it is much
        better or bullets are ahead.
        """
        compass = Compass()
        x, y = compass.spot

        def way(left, last, bullets=()):
            loot = np.array([[x - 420, y - 25, left, MAGNET], [x + 420, y - 25, 40.0, MAGNET]], np.float32)
            shots = np.array(bullets, np.float32).reshape(-1, 4)
            direction, _ = choose(
                scene_of(), shots, 305.0, KEYS.index(last), compass.feet(), compass.spot, loot=loot, greed=2.0, stance=Stance.KITE,
                charges=None, drift=np.zeros(2, np.float32), storm=0.0, haste=1.0,
            )
            return KEYS[direction]

        self.assertIn("a", way(50.0, ""))
        self.assertEqual(way(50.0, "d"), "d")
        self.assertIn("a", way(400.0, "d"))
        # Any closer and it can no longer be avoided
        ahead = compass.feet() + (140, -BODY)
        self.assertNotEqual(way(50.0, "d", [(*ahead, -430, 0)]), "d")

    def test_ram_approaches_small_monsters(self):
        me = CENTER - np.array([0, BODY], np.float32)
        mob = [(me[0] + 320, me[1])]
        self.assertIn("d", self.go(Stance.RAM, scene_of(mob, [False])))

    def test_ram_approaches_boss_instead_of_fleeing_to_560px(self):
        me = CENTER - np.array([0, BODY], np.float32)
        boss = boss_blob(me[0] + 380, me[1])
        # Dodging either way is fine, as long as it does not run into it or stand waiting
        away = self.go(Stance.KITE, scene_of(boss, [True] * len(boss)))
        self.assertNotIn("d", away)
        self.assertNotEqual(away, "")
        self.assertIn("d", self.go(Stance.RAM, scene_of(boss, [True] * len(boss))))

    def test_ram_closes_in_until_bodies_touch(self):
        compass = Compass()
        mob = compass.spot - np.array([0, BODY], np.float32) + np.array([180.0, 0.0], np.float32)
        direction, best, dt = 0, 9999.0, 1 / 32
        for _ in range(30):
            feet = compass.feet()
            scene = scene_of([mob - (compass.spot - feet)], [False])
            direction, nearest = choose(
                scene, np.zeros((0, 4), np.float32), 360.0, direction, feet, compass.spot,
                loot=NOTHING, greed=2.0, stance=Stance.RAM, charges=None, drift=np.zeros(2, np.float32), storm=0.0, haste=1.0,
            )
            best = min(best, nearest)
            compass.advance(UNIT[direction] * 360.0 * dt)
            away = compass.spot - np.array([0, BODY], np.float32) - mob
            mob = mob + away / max(float(np.linalg.norm(away)), 1.0) * 135.0 * dt
        self.assertLess(best, TOUCH - 8.0)

    def test_ram_still_dodges_incoming_bullets(self):
        me = CENTER - np.array([0, BODY], np.float32)
        mob = [(me[0] + 240, me[1])]
        bullet = [(me[0] + 170, me[1], -430, 0)]
        keys = self.go(Stance.RAM, scene_of(mob, [False], bullets=[(me[0] + 170, me[1])]), bullets=bullet)
        self.assertTrue(set(keys) & set("ws"), keys)

    def test_ram_avoids_charging_boss(self):
        me = CENTER - np.array([0, BODY], np.float32)
        boss = boss_blob(me[0] + 260, me[1])
        charge = np.array([[me[0] + 260, me[1], -800.0, 0.0, 120.0]], np.float32)
        keys = self.go(Stance.RAM, scene_of(boss, [True] * len(boss)), charges=charge)
        self.assertNotIn("d", keys)
        self.assertTrue(set(keys) & set("aws"), keys)

    def test_ram_backs_off_on_boss_bullet_ring(self):
        me = CENTER - np.array([0, BODY], np.float32)
        boss = boss_blob(me[0] + 320, me[1])
        ring = [(me[0] + 170, me[1] + dy, -430, 0) for dy in (-80, 0, 80)]
        keys = self.go(Stance.RAM, scene_of(boss, [True] * len(boss), bullets=[b[:2] for b in ring]), bullets=ring, storm=15.0)
        self.assertIn("a", keys)

    def test_low_health_retreats_from_boss(self):
        me = CENTER - np.array([0, BODY], np.float32)
        boss = boss_blob(me[0] + 320, me[1])
        retreated = Stance.RAM.at_health(0.5, Stance.RAM)
        self.assertNotIn("d", self.go(retreated, scene_of(boss, [True] * len(boss))))
        # Retreating either way is fine: the boss follows at 130 pixels per second, and after one
        # second the distance must be larger than when standing still, without contact for three
        # seconds
        compass = Compass()
        at, body, direction, closest = compass.spot - (0, BODY) + (320, 0), np.array(boss_blob(0, 0)), 0, 9999.0
        for tick in range(96):
            points = at + body - np.clip(compass.spot - CENTER, 0, SCROLL)
            points = points[((points > 0) & (points < 1028)).all(axis=1)]
            direction, nearest = choose(
                scene_of(points, [True] * len(points)), np.zeros((0, 4), np.float32), 360.0, direction, compass.feet(), compass.spot,
                loot=NOTHING, greed=2.0, stance=retreated, charges=None, drift=np.zeros(2, np.float32), storm=0.0, haste=1.0,
            )
            closest = min(closest, nearest)
            compass.advance(UNIT[direction] * 360.0 / 32)
            away = compass.spot - (0, BODY) - at
            if tick == 31:
                self.assertGreater(np.linalg.norm(away), 320 - 130 + 100)
            at = at + away / np.linalg.norm(away) * 130 / 32
        self.assertGreater(closest, TOUCH)

    def test_hold_stands_still_without_immediate_danger(self):
        me = CENTER - np.array([0, BODY], np.float32)
        # On an empty field, with only small enemies, or with a distant boss and bullets that pass
        # by, standing characters stay in place
        self.assertEqual(self.go(Stance.HOLD), "")
        self.assertEqual(self.go(Stance.HOLD, scene_of([(me[0] + 120, me[1])], [False])), "")
        distant_boss = boss_blob(me[0] + 400, me[1])
        self.assertEqual(self.go(Stance.HOLD, scene_of(distant_boss, [True] * len(distant_boss))), "")
        miss_bullet = [(me[0] + 180, me[1] + 140, -430, 0)]
        self.assertEqual(self.go(Stance.HOLD, bullets=miss_bullet), "")

    def test_hold_steps_aside_for_incoming_bullet_or_heavy_boss(self):
        me = CENTER - np.array([0, BODY], np.float32)
        hit_bullet = [(me[0] + 170, me[1], -430, 0)]
        keys = self.go(Stance.HOLD, bullets=hit_bullet)
        self.assertTrue(set(keys) & set("ws"), keys)

        near_boss = boss_blob(me[0] + 160, me[1])
        boss_keys = self.go(Stance.HOLD, scene_of(near_boss, [True] * len(near_boss)))
        self.assertNotEqual(boss_keys, "")
        self.assertNotIn("d", boss_keys)

        charge = np.array([[me[0] + 240, me[1], -800.0, 0.0, 100.0]], np.float32)
        charge_keys = self.go(Stance.HOLD, charges=charge)
        self.assertNotEqual(charge_keys, "")
        self.assertNotIn("d", charge_keys)


class DodgeTest(unittest.TestCase):
    def survive(self, bullets: np.ndarray, speed: float, seconds: float, boss: np.ndarray = np.zeros((0, 2))) -> int:
        """Keys take effect LAG seconds late and bullet positions have two pixels of noise. Dodge
        from the middle of the map and return the number of hits.
        """
        rng = np.random.default_rng(0)
        compass, orders, shots = Compass(), Orders(), Shots()
        spot, last = compass.spot.astype(np.float64), compass.spot
        flying = bullets.astype(np.float64)
        direction, hits, frame = 0, 0, 1 / 32
        for now in np.arange(0.0, seconds, frame):
            view = np.clip(spot - CENTER, 0, SCROLL)
            seen = flying[:, :2] - view + rng.normal(0, 2, (len(flying), 2))
            scene = scene_of(boss - view, [True] * len(boss), bullets=seen[((seen > 0) & (seen < 1028)).all(axis=1)])
            compass.advance(orders.walked(now - frame, now) * speed)
            tracks = shots.update(scene, compass.feet(), now, compass.spot - last)
            last = compass.spot
            direction, _ = choose(
                scene, tracks, speed, direction, compass.feet(), compass.spot, loot=NOTHING, greed=2.0,
                stance=Stance.KITE, charges=None, drift=orders.walked(now, now + LAG) * speed, storm=float(len(tracks)), haste=1.0,
            )
            orders.add(direction, now)
            for part in range(4):
                spot = spot + orders.walked(now + part * frame / 4, now + (part + 1) * frame / 4) * speed
                flying[:, :2] += flying[:, 2:] * frame / 4
                struck = np.linalg.norm((flying[:, :2] - spot + (0, BODY)) / (50, 34), axis=1) < 1
                hits += int(struck.sum())
                flying = flying[~struck]
        return hits

    def test_slips_through_boss_bullet_rings(self):
        # The boss of wave 10 fires rings of 24 at 400 pixels per second every two seconds, starting
        # 480 pixels out, with gaps of about 125 pixels
        angles = np.arange(24) * np.pi / 12
        ways = np.column_stack([np.cos(angles), np.sin(angles)])
        me = CENTER + SCROLL / 2 - np.array([0, BODY])
        for speed in (BASE_SPEED * 0.7, BASE_SPEED * 1.2):
            for turn in np.arange(6) * np.pi / 72:
                side = np.array([np.cos(turn), np.sin(turn)])
                spin = np.array([[side[0], side[1]], [-side[1], side[0]]])
                rays = ways @ spin
                ring = np.column_stack([me + (480, 0) + rays * 150, rays * 400])
                with self.subTest(speed=speed, turn=turn):
                    self.assertEqual(self.survive(ring, speed, 2.0), 0)

    def test_does_not_take_a_hit_to_get_away_from_the_boss(self):
        # The boss is close on the right and a row of bullets drifts slowly on the left: do not run
        # into them just to get away from the boss
        me = CENTER + SCROLL / 2 - np.array([0, BODY])
        boss = np.array(boss_blob(me[0] + 330, me[1]))
        wall = np.array([(me[0] - 150, me[1] + dy, 40, 0) for dy in range(-240, 241, 40)])
        self.assertEqual(self.survive(wall, 320.0, 1.2, boss), 0)

    def test_threads_a_gap_barely_taller_than_the_hero(self):
        # A column of bullets flies in sideways, 88 pixels apart. The character's hit area is flat,
        # only 34 half-height, so it fits between them
        me = CENTER + SCROLL / 2 - np.array([0, BODY])
        for shift in (0, 22, 44, 66):
            column = np.array([(me[0] + 330, me[1] + shift + 88 * row, -300, 0) for row in range(-5, 6)])
            with self.subTest(shift=shift):
                self.assertEqual(self.survive(column, BASE_SPEED, 1.6), 0)

    def test_slow_hero_is_not_cornered_by_the_boss(self):
        # At speed -40 the character is chased by a boss and two bull enemies for 15 seconds. All
        # are slower, so circling early keeps them away, while only retreating ends in a corner
        pace, frame = BASE_SPEED * 0.6, 1 / 32
        body = np.array(boss_blob(0, 0))
        for start, *chasers in (
            [(750, 944), (406, 1105), (390, 727), (717, 526)],
            [(973, 892), (1027, 516), (1385, 972), (860, 488)],
            [(1173, 1360), (1477, 1588), (1418, 1019), (843, 1620)],
        ):
            with self.subTest(start=start):
                compass = Compass()
                compass.spot = np.array(start, np.float32)
                chasers = np.array(chasers, np.float64)
                direction, closest = 0, 9999.0
                for _ in range(480):
                    view = np.clip(compass.spot - CENTER, 0, SCROLL)
                    points = np.concatenate([chasers[0] + body, *(at + body[::2] * 0.6 for at in chasers[1:])]) - view
                    points = points[((points > 0) & (points < 1028)).all(axis=1)]
                    direction, nearest = choose(
                        scene_of(points, [True] * len(points)), np.zeros((0, 4), np.float32), pace, direction, compass.feet(),
                        compass.spot, loot=NOTHING, greed=2.0, stance=Stance.KITE, charges=None, drift=np.zeros(2, np.float32), storm=15.0, haste=1.0,
                    )
                    closest = min(closest, nearest)
                    compass.advance(UNIT[direction] * pace * frame)
                    away = compass.spot - (0, BODY) - chasers
                    chasers += away / np.linalg.norm(away, axis=1)[:, None] * 130 * frame
                self.assertGreater(closest, TOUCH)

    def test_is_not_cornered_by_a_growing_herd(self):
        # In the bottom right of the map, 24 unkillable small enemies close in from the left for 15
        # seconds without overlapping. They are slower, so moving to open space early avoids all
        # contact
        pace, frame = BASE_SPEED, 1 / 32
        body = np.array([(-12, -12), (12, -12), (-12, 12), (12, 12)])
        for seed in (4, 6, 13):
            with self.subTest(seed=seed):
                compass = Compass()
                compass.spot = np.array([1250, 1300], np.float32)
                herd = np.random.default_rng(seed).uniform((150, 500), (1000, 1700), (24, 2))
                direction, closest = 0, 9999.0
                for _ in range(480):
                    view = np.clip(compass.spot - CENTER, 0, SCROLL)
                    points = (herd[:, None] + body).reshape(-1, 2) - view
                    points = points[((points > 0) & (points < 1028)).all(axis=1)]
                    direction, nearest = choose(
                        scene_of(points, [False] * len(points)), np.zeros((0, 4), np.float32), pace, direction, compass.feet(),
                        compass.spot, loot=NOTHING, greed=2.0, stance=Stance.KITE, charges=None, drift=np.zeros(2, np.float32), storm=0.0, haste=1.0,
                    )
                    closest = min(closest, nearest)
                    compass.advance(UNIT[direction] * pace * frame)
                    away = compass.spot - (0, BODY) - herd
                    herd += away / np.linalg.norm(away, axis=1)[:, None] * 140 * frame
                    apart = herd[:, None] - herd
                    gap = np.linalg.norm(apart, axis=2) + 1e-6
                    herd += (apart * ((46 - gap).clip(0) / gap * 0.25)[..., None]).sum(axis=1)
                self.assertGreater(closest, TOUCH)

    def test_leaves_coins_by_the_boss_only_while_it_fires_rings(self):
        me = CENTER - np.array([0, BODY], np.float32)
        # The boss is 450 pixels to the right, with four coins close together in between
        boss = boss_blob(me[0] + 450, me[1])
        x, y = CENTER + SCROLL / 2
        coins = np.array([(x + 325, y - 25, 20.0, MAGNET)], np.float32)
        keys = {}
        for storm in (0.0, 15.0):
            way, _ = choose(
                scene_of(boss, [True] * len(boss)), np.zeros((0, 4), np.float32), BASE_SPEED, 0, CENTER, CENTER + SCROLL / 2,
                loot=coins, greed=2.0, stance=Stance.KITE, charges=None, drift=np.zeros(2, np.float32), storm=storm, haste=1.0,
            )
            keys[storm] = KEYS[way]
        self.assertIn("d", keys[0.0])
        self.assertNotIn("d", keys[15.0])

    def test_does_not_walk_up_to_coins_already_within_reach(self):
        # A pile of coins 200 pixels to the right with enemies just behind: at this distance they
        # are already pulled in, and only half the pull range requires walking over
        me = CENTER - np.array([0, BODY], np.float32)
        x, y = CENTER + SCROLL / 2
        mobs = [(me[0] + 280, me[1] + dy) for dy in (-60, 0, 60)]
        ways = {}
        for grab in (MAGNET, MAGNET / 2):
            way, _ = choose(
                scene_of(mobs, [False] * len(mobs)), np.zeros((0, 4), np.float32), BASE_SPEED, 0, CENTER, CENTER + SCROLL / 2,
                loot=np.array([(x + 200, y - 25, 40.0, grab)], np.float32), greed=2.0, stance=Stance.KITE, charges=None,
                drift=np.zeros(2, np.float32), storm=0.0, haste=1.0,
            )
            ways[grab] = KEYS[way]
        self.assertNotIn("d", ways[MAGNET])
        self.assertIn("d", ways[MAGNET / 2])

    def test_bobbing_marker_does_not_move_the_hero(self):
        # The triangle bobs every half second, between -16 and +16 pixels on a real machine. While
        # the camera follows, this does not mean the character moved
        compass = Compass()
        spot = compass.spot.copy()
        for tick in range(32):
            compass.correct(CENTER + np.array([-1.5, 16 * np.sin(tick * 0.39)], np.float32))
        np.testing.assert_allclose(compass.spot, spot)

    def test_notices_the_camera_has_just_stopped_following(self):
        # Only a dozen pixels from the camera center and with the triangle bobbing, the difference
        # must still show within half a second, or it dodges bullets from the wrong position
        for lean in ((-14.0, 0.0), (0.0, -14.0), (13.0, 14.0)):
            with self.subTest(lean=lean):
                compass = Compass()
                compass.spot = CENTER + SCROLL * (np.array(lean) > 0)
                for tick in range(17):
                    compass.correct(CENTER + np.array(lean, np.float32) + (-1.5, -2.5 + 13.5 * np.sin(tick * 0.39)))
                np.testing.assert_allclose(compass.feet(), CENTER + np.array(lean), atol=8)

    def test_keys_take_effect_after_the_lag(self):
        orders = Orders()
        orders.add(KEYS.index("d"), 1.0)
        np.testing.assert_allclose(orders.walked(1.0, 1.0 + LAG), (0, 0), atol=1e-6)
        np.testing.assert_allclose(orders.walked(1.0, 1.1), (0.1 - LAG, 0), atol=1e-6)
        # After a turn the old direction continues for a short while
        orders.add(KEYS.index("a"), 1.1)
        np.testing.assert_allclose(orders.walked(1.1, 1.1 + LAG), (LAG, 0), atol=1e-6)
        np.testing.assert_allclose(orders.walked(1.1, 1.2), (2 * LAG - 0.1, 0), atol=1e-6)

    def test_steps_taken_while_the_screen_flashes_are_not_forgotten(self):
        """When a glare hides the picture the keys are released, but the way covered before that
        must still count.
        """
        orders = Orders()
        orders.add(KEYS.index("s"), 0.5)
        orders.walked(1.0, 1.0 + LAG)
        orders.add(KEYS.index("d"), 1.0)
        for now in (1.1, 1.2):
            orders.add(0, now)
        np.testing.assert_allclose(orders.walked(1.0, 1.3), (0.1, LAG), atol=1e-6)

    def test_bullet_speed_stays_steady_while_the_hero_jitters(self):
        # The character turns every frame while bullets fly straight at constant speed: the
        # estimated speed must not follow the character
        rng = np.random.default_rng(1)
        compass, orders, shots = Compass(), Orders(), Shots()
        spot, last, frame = compass.spot.astype(np.float64), compass.spot, 1 / 32
        start, fly = spot + (300, 250), np.array([-205.0, -299.0])
        worst = 0.0
        for tick in range(32):
            now = tick * frame
            compass.advance(orders.walked(now - frame, now) * BASE_SPEED)
            spot = spot + orders.walked(now - frame, now) * BASE_SPEED
            view = np.clip(spot - CENTER, 0, SCROLL)
            scene = scene_of(bullets=[start + fly * now - view + rng.normal(0, 1.5, 2)])
            tracks = shots.update(scene, compass.feet(), now, compass.spot - last)
            last = compass.spot
            if tick >= 10:
                worst = max(worst, float(np.linalg.norm(tracks[0, 2:] - fly)))
            orders.add(KEYS.index("d" if tick % 2 else "w"), now)
        self.assertLess(worst, 30)


class SkinTest(unittest.TestCase):
    ME = np.array([500.0, 500.0], np.float32)
    BODY = np.array([(476.0, 488.0), (500.0, 500.0), (524.0, 512.0)], np.float32)
    AWAY = np.array([(800.0, 500.0)], np.float32)

    def skin(self, opening, later, swift: bool = False) -> tuple[bool, bool]:
        """Sees opening during the first second and later afterwards; returns whether the character
        is finally taken for black or cyan.
        """
        skin = Skin(1.0)
        for now in np.arange(0.0, 2.0, 0.03):
            skin.watch(scene_of(opening if now < Skin.LOOK else later, swift=swift), self.ME, now)
        return skin.black, skin.cyan

    def test_a_hero_is_black_when_dark_from_the_very_start(self):
        # Once recognized, its own body is no longer among the enemies
        self.assertEqual(self.skin(np.vstack([self.BODY, self.AWAY]), self.AWAY), (True, False))

    def test_a_hero_is_cyan_when_teal_from_the_very_start(self):
        self.assertEqual(self.skin(np.vstack([self.BODY, self.AWAY]), self.AWAY, swift=True), (False, True))

    def test_mobs_touching_other_heroes_do_not_colour_them(self):
        for swift in (False, True):
            self.assertEqual(self.skin(self.AWAY, self.BODY, swift), (False, False))


class NerveTest(unittest.TestCase):
    def nerve(self, hits=(), *, now: float, hurt: float = 0.1, full: int = 40) -> Nerve:
        """Reads the health bar every thirty milliseconds with a hit at each time in hits, until
        second now.
        """
        nerve = Nerve()
        nerve.read(full)
        nerve.read(full)
        for t in np.arange(0.0, now, 0.03):
            nerve.watch(1 - hurt * sum(hit <= t for hit in hits), t)
        return nerve

    def test_bolder_with_more_hits_to_spare(self):
        # At the same health, a higher maximum means each hit costs less, so it can be bolder
        self.assertGreater(self.nerve(now=6, full=80).greed(20.0, True), self.nerve(now=6, full=20).greed(20.0, True))
        self.assertGreater(self.nerve([4, 6], now=9).greed(20.0, True), self.nerve([4, 6], now=9, hurt=0.3).greed(20.0, True))

    def test_backs_off_while_plenty_of_life_is_left_if_hits_keep_coming(self):
        # With a maximum of 134, 7% per hit, a bit over 60% left and twenty seconds to go, one hit
        # every two seconds is too much to last
        often = self.nerve([12, 14, 16, 18, 19.5], now=20, hurt=0.07, full=134)
        self.assertLess(often.greed(20.0, True), Nerve.BOSS_MOST / 5)
        self.assertGreater(self.nerve(now=20, full=134).greed(20.0, True), Nerve.BOSS_MOST / 2)

    def test_recent_hits_weigh_more_than_old_ones(self):
        early, late = self.nerve([5, 6, 7, 8], now=30), self.nerve([24, 25, 26, 27], now=30)
        self.assertGreater(early.greed(15.0, True), late.greed(15.0, True))

    def test_bolder_near_the_end_of_the_wave_unless_one_more_hit_kills(self):
        hits = [8, 12, 16]
        self.assertGreater(self.nerve(hits, now=20, hurt=0.2).greed(2.0, True), 2 * self.nerve(hits, now=20, hurt=0.2).greed(25.0, True))
        self.assertLess(self.nerve([8, 12, 16, 18], now=20, hurt=0.2).greed(2.0, True), 1.0)

    def test_takes_bigger_risks_for_the_riches_of_a_boss_wave(self):
        nerve = self.nerve(now=20)
        self.assertGreater(nerve.greed(5.0, True), nerve.greed(5.0, False))

    def test_the_queen_spreads_her_lives_over_the_remaining_waves(self):
        """The health bar of 卡牌皇后 is always full; each hit lowers the maximum by 1 for good."""
        def greed(lives, rest):
            nerve = Nerve(rest)
            for t in np.arange(0.0, 10.0, 0.03):
                if t % 2 < 0.03:
                    nerve.read(lives[int(t // 2)])
                nerve.watch(1.0, t)
            return nerve.greed(20.0, False)

        # With the same 12 hits left, it must not be bold with several waves to come, nor in the
        # last wave after several hits in a row
        self.assertLess(greed([12] * 5, 300.0), greed([12] * 5, 0.0) / 2)
        self.assertLess(greed([15, 15, 14, 13, 13], 0.0), greed([13] * 5, 0.0) / 1.2)

    def test_the_queen_counts_every_hit_of_a_combo(self):
        """Read once every two seconds: during several hits every reading of the maximum differs,
        and the last one is confirmed only by the next.
        """
        nerve = Nerve(300.0)
        for full in (12, 12, 11, 10, 9, 8):
            nerve.read(full)
        self.assertEqual((nerve.full, nerve.hits), (9, 3))

    def test_one_misread_does_not_cost_the_queen_her_lives(self):
        nerve = Nerve(300.0)
        # The slash is read as 1, or only the last digit is recognized
        for full in (12, 12, 1112, 12, 2, 12, 11, 1, 11, 11):
            nerve.read(full)
        self.assertEqual((nerve.full, nerve.hits), (11, 1))

    def test_a_flicker_over_the_health_bar_is_not_a_hit(self):
        nerve = Nerve()
        for frame, life in enumerate((1.0, 1.0, 0.4, 1.0, 1.0, 1.0)):
            nerve.watch(life, frame * 0.03)
        self.assertEqual(nerve.hurts, [])


class LootTest(unittest.TestCase):
    MIDDLE = SCROLL / 2

    def see(self, loot: Loot, now: float, shift=MIDDLE, feet=CENTER, **items) -> None:
        loot.update(scene_of(**items), np.array(feet), np.array(shift), now)

    def value(self, loot: Loot, spot, *, life: float = 1.0, left: float = 30.0) -> float:
        """Total value of the things near this place on the map."""
        items = loot.worth(life, left, 1.0)
        return float(items[np.linalg.norm(items[:, :2] - spot, axis=1) < 60, 2].sum())

    def test_remembers_coins_that_scrolled_off_the_screen(self):
        loot = Loot(MAGNET, True, False, 0)
        self.see(loot, 0.0, coins=[(60, 800), (70, 810), (900, 800)])
        # The camera moved 200 pixels to the right and the two coins on the left are out of view,
        # while the one on the right should be visible but is gone
        for now in (1.0, 2.0):
            self.see(loot, now, shift=self.MIDDLE + (200, 0))
        self.assertGreater(self.value(loot, self.MIDDLE + (65, 805)), 0)
        self.assertEqual(self.value(loot, self.MIDDLE + (900, 800)), 0)

    def test_coins_within_reach_are_as_good_as_picked_up(self):
        # A coin 200 pixels away has just disappeared: normally it was pulled in, but with half the
        # pull range it is probably only hidden
        for grab, left in ((MAGNET, 0), (MAGNET / 2, 1)):
            with self.subTest(grab=grab):
                loot = Loot(grab, True, False, 0)
                self.see(loot, 0.0, coins=[CENTER + (200, -25)])
                self.see(loot, 0.1)
                self.assertEqual(len(loot.worth(1.0, 30.0, 1.0)), left)

    def test_hearts_are_keepsakes_for_the_old_boy(self):
        """Each heart permanently gives 老顽童 2 luck, so collect them even at full health. In a real
        run most of those made by the girl were left on the ground.
        """
        heart = self.MIDDLE + (300, 800)
        for collector in (False, True):
            with self.subTest(collector=collector):
                loot = Loot(MAGNET, True, collector, 0)
                self.see(loot, 0.0, hearts=[(300, 800)])
                self.assertEqual(self.value(loot, heart, life=1.0) > 2 * Loot.UNIT, collector)
                self.assertGreater(self.value(loot, heart, life=0.3), 0)

    def test_a_jackpot_raises_only_the_chests(self):
        """Characters who clear the field by opening chests should value them more."""
        chest, heart = CENTER + (200, -25), CENTER - (300, 0)
        plain, rich = (Loot(MAGNET, True, False, jackpot) for jackpot in (0, 40))
        for loot in (plain, rich):
            self.see(loot, 0.0, chests=[chest], hearts=[heart])
        gain = rich.worth(0.5, 30.0, 1.0)[:, 2] - plain.worth(0.5, 30.0, 1.0)[:, 2]
        self.assertEqual(sorted(gain.tolist()), [0, 40 * Loot.UNIT])

    def test_a_chest_has_to_be_walked_up_to(self):
        """Chests are not pulled in. In real recordings it turned away at about 200 pixels as if it
        had them, and opened only some twenty in over 8 runs.
        """
        loot, chest = Loot(MAGNET, True, False, 0), CENTER + (200, -25)
        self.see(loot, 0.0, chests=[chest])
        self.see(loot, 0.1)
        items = loot.worth(1.0, 30.0, 1.0)
        self.assertEqual(len(items), 1)
        self.assertGreater(items[0, 2], 10 * Loot.UNIT)
        way, _ = choose(
            scene_of(), np.zeros((0, 4), np.float32), BASE_SPEED, 0, CENTER, self.MIDDLE + CENTER, loot=items, greed=1.0, stance=Stance.KITE,
            charges=None, drift=np.zeros(2, np.float32), storm=0.0, haste=1.0,
        )
        self.assertIn("d", KEYS[way])
        # Once opened up close, it is gone from the picture
        self.see(loot, 0.6, shift=self.MIDDLE + (120, 0), feet=CENTER)
        self.assertEqual(len(loot.worth(1.0, 30.0, 1.0)), 0)

    def test_saves_the_magnet_for_the_end_of_the_wave(self):
        loot = Loot(MAGNET, True, False, 0)
        self.see(loot, 0.0, coins=[(100 + 60 * i, 800) for i in range(12)], magnets=[(800, 300)])
        spot = self.MIDDLE + (800, 300)
        self.assertEqual(self.value(loot, spot, left=30.0), 0)
        # One magnet is worth all the coins on the ground
        coins = loot.worth(1.0, 30.0, 1.0)[:, 2].sum()
        self.assertAlmostEqual(self.value(loot, spot, left=5.0), coins, delta=0.01)
        # After picking it up, all remembered coins have been pulled in
        self.see(loot, 1.0, feet=(800, 325))
        self.assertEqual(len(loot.worth(1.0, 5.0, 1.0)), 0)

    def test_only_hearts_count_when_money_is_useless(self):
        """In a real run the boss of wave 10 had long fallen, but 卡牌皇后, with 1 health left, still
        went into a field of coins with only 13 seconds to go.
        """
        loot = Loot(MAGNET, False, False, 0)
        heart = self.MIDDLE + (300, 800)
        self.see(loot, 0.0, coins=[(100 + 60 * i, 300) for i in range(12)], hearts=[(300, 800)], chests=[(700, 500)], magnets=[(800, 700)])
        self.assertEqual(len(loot.worth(1.0, 30.0, 1.0)), 0)
        self.assertGreater(self.value(loot, heart, life=0.3), 0)
        with patch.object(pilot, "boss_life", side_effect=[0.1, None, None]), \
                patch.object(pilot, "boss_spot", return_value=np.array([790.0, 310.0])):
            for now in (0.0, 0.3, 0.6):
                loot.watch_boss(None, self.MIDDLE, now)
                self.assertFalse((loot.worth(1.0, 30.0, 1.0)[:, 2] > 0).any())

    def test_the_candy_left_by_a_fallen_boss_is_worth_a_lot(self):
        loot = Loot(MAGNET, True, False, 0)
        spot = self.MIDDLE + (800, 300)
        with patch.object(pilot, "boss_life", side_effect=[0.5, None, None]), \
                patch.object(pilot, "boss_spot", return_value=np.array([790.0, 310.0])):
            alive = [loot.boss_alive]
            for now in (0.0, 0.3, 0.6):
                loot.watch_boss(None, self.MIDDLE, now)
                alive.append(loot.boss_alive)
        # A bar hidden for a short while does not mean it has fallen
        self.assertEqual(alive, [False, True, True, False])
        # Before the candy is visible, assume it is where the boss fell
        self.assertGreater(self.value(loot, spot), 100)
        self.see(loot, 2.0, candies=[(800, 300)])
        plain = Loot(MAGNET, True, False, 0)
        self.see(plain, 2.0, candies=[(800, 300)])
        self.assertGreater(self.value(loot, spot), 20 * self.value(plain, spot))
        # Candy dropped elsewhere by small enemies keeps its normal value
        self.see(loot, 2.1, candies=[(800, 300), (170, 710)])
        far = self.MIDDLE + (170, 710)
        self.see(plain, 2.1, candies=[(170, 710)])
        self.assertGreater(self.value(plain, far), 0)
        self.assertEqual(self.value(loot, far), self.value(plain, far))

    def test_forgets_the_fall_when_the_life_bar_comes_back(self):
        loot = Loot(MAGNET, True, False, 0)
        with patch.object(pilot, "boss_life", side_effect=[0.5, None, 0.5]), \
                patch.object(pilot, "boss_spot", return_value=np.array([790.0, 310.0])):
            for now in (0.0, 1.0, 1.1):
                loot.watch_boss(None, self.MIDDLE, now)
        self.assertTrue(loot.boss_alive)
        self.assertEqual(len(loot.worth(1.0, 30.0, 1.0)), 0)

    def test_does_not_guess_where_an_unseen_boss_is(self):
        # Only the health bar was seen, never the body clearly
        with patch.object(pilot, "boss_life", side_effect=[0.05, None]), patch.object(pilot, "boss_spot", return_value=None):
            loot = Loot(MAGNET, True, False, 0)
            for now, alive in ((0.0, True), (1.0, False)):
                loot.watch_boss(None, self.MIDDLE, now)
                self.assertEqual(loot.boss_alive, alive)
                self.assertEqual(len(loot.worth(1.0, 30.0, 1.0)), 0)

    def test_goes_to_the_boss_only_when_it_is_about_to_fall(self):
        # Standing close when it falls collects the big coin at once
        spot = self.MIDDLE + (790, 310)
        for left, wanted in ((0.6, False), (0.05, True)):
            with self.subTest(left), patch.object(pilot, "boss_life", return_value=left), \
                    patch.object(pilot, "boss_spot", return_value=np.array([790.0, 310.0])):
                loot = Loot(MAGNET, True, False, 0)
                loot.watch_boss(None, self.MIDDLE, 0.0)
                self.assertEqual(self.value(loot, spot) > 100, wanted)


class FightTest(unittest.TestCase):
    @staticmethod
    def fight(speed: int):
        """Plays a wave of only four frames and returns the key presses and what steering planned."""
        g, keys = Mock(), []
        g.frame.return_value = np.zeros((1028, 1030, 3), np.uint8)
        g.hold.side_effect = lambda key: keys.append(("按", key))
        g.release.side_effect = lambda key: keys.append(("松", key))
        frames = iter([True, False, False, False])
        clock = iter([9.0, 10.1, 10.2, 10.65, 10.9])

        def on(_):
            keys.append("帧")
            return next(frames)

        with (
            patch.object(pilot, "perf_counter", side_effect=lambda: next(clock)), patch.object(pilot, "fighting", side_effect=on),
            patch.object(pilot, "scan", return_value=scene_of([(600, 400)], [False])), patch.object(pilot, "boss_life", return_value=None),
            patch.object(pilot, "choose", return_value=(1, 60.0)) as plan,
        ):
            pilot.fight(g, Mock(number=Mock(return_value=None)), speed=speed, haste=1.0, body=1.0, reach=1.0, stance=Stance.KITE, rest=None, paying=True, collector=False, jackpot=0, bumps=False, bleeds=False, flee=False)
        return keys, plan

    def test_lets_go_of_the_kick_as_soon_as_the_wave_ends(self):
        """Release the kick key as soon as the picture is no longer a battle, instead of holding it
        into the results or shop.
        """
        keys, _ = self.fight(0)
        self.assertEqual(keys, ["帧", ("按", "d"), ("按", "j"), "帧", ("松", "d"), ("松", "j"), "帧", "帧", ("松", "j")])

    def test_a_hero_slowed_past_the_limit_still_moves(self):
        """Slowing items can add up below -100. In the rollout, standing still would divide by zero
        and a negative speed would dodge toward enemies.
        """
        for speed in (-100, -120):
            _, plan = self.fight(speed)
            self.assertGreater(plan.call_args.args[2], 0)

    def test_saves_the_kick_until_monsters_are_in_reach(self):
        """A missed kick has to recover too, so kick only when an enemy is in reach, pressing every
        other frame so that it goes out as soon as it is ready.
        """
        for gaps, kicks in (((140.0,) * 4, []), ((140.0, 90.0, 90.0, 90.0), [("按", "j"), ("松", "j"), ("按", "j")])):
            with self.subTest(gaps):
                g, keys = Mock(), []
                g.frame.return_value = np.zeros((1028, 1030, 3), np.uint8)
                g.hold.side_effect = lambda key: keys.append(("按", key))
                g.release.side_effect = lambda key: keys.append(("松", key))
                with (
                    patch.object(pilot, "perf_counter", side_effect=(n / 30 for n in count(300))),
                    patch.object(pilot, "fighting", side_effect=chain([True] * 4, repeat(False))),
                    patch.object(pilot, "scan", return_value=scene_of([(600, 400)], [False])), patch.object(pilot, "boss_life", return_value=None),
                    patch.object(pilot, "choose", side_effect=[(1, gap) for gap in gaps]),
                ):
                    pilot.fight(g, Mock(number=Mock(return_value=None)), speed=0, haste=1.0, body=1.0, reach=1.0, stance=Stance.KITE, rest=None, paying=True, collector=False, jackpot=0, bumps=False, bleeds=False, flee=False)
                # It releases twice more after a wave
                self.assertEqual([key for key in keys if key[1] == "j"][:len(kicks)], kicks)
                self.assertEqual(keys.count(("按", "j")), kicks.count(("按", "j")))


class BumpTest(unittest.TestCase):
    """盒壳 has to keep running into its companions."""

    def test_finds_the_three_companions(self):
        """Wave 5 of a real run: gambler, TV head and athlete are all there, and yellow critical
        text must not count.
        """
        picture = Path(__file__).parent / "testdata" / "brigade" / "盒壳和三名旅伴.jpg"
        found = companions(cv2.imdecode(np.fromfile(picture, np.uint8), cv2.IMREAD_COLOR))
        for spot in ((545, 398), (443, 285), (545, 455)):
            self.assertLess(np.linalg.norm(found - spot, axis=1).min(), 40, spot)
        self.assertTrue(all(spot[0] < 620 for spot in found), found)

    def bump(self, mate):
        g, keys = Mock(), []
        g.frame.return_value = np.zeros((1028, 1030, 3), np.uint8)
        g.hold.side_effect = keys.append
        with (
            patch.object(pilot, "perf_counter", side_effect=(n / 30 for n in count(300))),
            patch.object(pilot, "fighting", side_effect=chain([True] * 4, repeat(False))),
            patch.object(pilot, "scan", return_value=scene_of([], [])), patch.object(pilot, "boss_life", return_value=None),
            patch.object(pilot, "companions", return_value=np.float32([mate])), patch.object(pilot, "choose", return_value=(0, 9999.0)) as plan,
        ):
            pilot.fight(g, Mock(number=Mock(return_value=None)), speed=0, haste=1.0, body=1.0, reach=1.0, stance=Stance.KITE, rest=None, paying=True, collector=False, jackpot=0, bumps=True, bleeds=False, flee=False)
        return keys, plan.call_args

    def test_kicks_a_companion_beside_and_walks_to_one_afar(self):
        feet = self.bump((0, 0))[1].args[4]
        keys, call = self.bump(feet - (60, 45))
        self.assertIn("j", keys)
        self.assertEqual(len(call.kwargs["loot"]), 0)
        keys, call = self.bump(feet - (300, 45))
        self.assertNotIn("j", keys)
        np.testing.assert_allclose(call.kwargs["loot"][0, :2] - call.args[5], (-300, 0), atol=1)


class ChargesTrackerTest(unittest.TestCase):
    SHIFT = np.array([200.0, 200.0], np.float32)

    def watch(self, *bodies, me=(200.0, 400.0)):
        """Give one frame of a large body every 0.1 s and return the charge recognized in the last
        one.
        """
        tracker = Charges()
        for i, body in enumerate(bodies):
            found = tracker.update(scene_of(body, [True] * len(body)), np.array(me), self.SHIFT, i * 0.1)
        return found

    def test_distinguishes_boss_charge_from_normal_pursuit(self):
        # Normal chasing at about 200 pixels per second is not a charge
        self.assertIsNone(self.watch(boss_blob(600, 400), boss_blob(580, 400)))
        # Suddenly charging left at about 800 pixels per second: its speed and direction must be
        # detected
        detected = self.watch(boss_blob(600, 400), boss_blob(580, 400), boss_blob(500, 400))
        self.assertEqual(detected.shape, (1, 5))
        self.assertLess(detected[0, 2], -600.0)
        self.assertAlmostEqual(float(detected[0, 3]), 0.0, delta=100.0)

    def test_forgets_a_boss_that_left_the_screen(self):
        self.assertIsNone(self.watch(boss_blob(600, 400), [], boss_blob(520, 400)))

    def test_only_a_rush_at_the_hero_counts(self):
        rush = boss_blob(600, 400), boss_blob(520, 400)
        self.assertIsNotNone(self.watch(*rush, me=(200.0, 500.0)))
        # Charging past beside the character or away from it
        self.assertIsNone(self.watch(*rush, me=(200.0, 700.0)))
        self.assertIsNone(self.watch(*rush, me=(900.0, 400.0)))

    def test_monsters_merging_into_one_lump_is_not_a_rush(self):
        # Another one joins from the left, and the center suddenly moves far to the left
        self.assertIsNone(self.watch(boss_blob(600, 400), boss_blob(600, 400) + boss_blob(440, 400)))


if __name__ == "__main__":
    unittest.main()

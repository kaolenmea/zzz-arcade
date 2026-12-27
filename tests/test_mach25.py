import unittest
from collections import Counter
from pathlib import Path
from itertools import count
from unittest.mock import Mock,patch

import cv2
import numpy as np

from zzz_arcade.core.runtime import RunContext,RunState,Stop
from zzz_arcade.games.mach25 import runner
from zzz_arcade.games.mach25.course import SEGMENTS,Course,parse
from zzz_arcade.games.mach25.goals import ALL,BEAST,CARS,DUCK,TAXI,TASKS,UFO,Plan,counter,scan,schedule
from zzz_arcade.games.mach25.pilot import Ahead,MOVES,Object,Sight,drive,hud,read_score,steer,target


class ScheduleTest(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(len(ALL),30)
        self.assertEqual(set(CARS),set(TASKS))
        for car,goals in TASKS.items():
            for name in goals:
                self.assertEqual(schedule({name},Counter()).car,car)
        for name in ALL:
            self.assertIsNotNone(schedule({name},Counter()))
        self.assertIsNone(schedule(set(),Counter()))

    def test_unlock_order(self):
        self.assertEqual(schedule(ALL,Counter()).car,TAXI)
        self.assertTrue(schedule(ALL,Counter()).switch)
        self.assertEqual(schedule({"出师未捷","视若珍宝"},Counter()).mode,"首排锐刺")
        self.assertEqual(schedule({"视若珍宝"},Counter()).car,BEAST)
        self.assertEqual(schedule({"自力更生","毫无压力"},Counter()).mode,"零道具")
        self.assertEqual(schedule({"毫无压力"},Counter()).car,DUCK)
        self.assertEqual(schedule({"天外来客","自力更生"},Counter({(UFO,"竞速"):2})).mode,"零道具")

    def test_wrong_game_never_clicks(self):
        game=Mock()
        reader=Mock()
        reader.line.return_value="蛇对蛇"
        with self.assertRaises(Stop):
            scan(game,reader)
        game.click.assert_not_called()

    def test_only_confirmed_total_completes(self):
        r=Mock()
        r.line.side_effect=["25马赫","30/30","已领取"]
        self.assertEqual(scan(Mock(),r),set())
        # When OCR reads the slash as '1' (such as '27130' in a real run), the progress is still
        # read correctly; more than 30 or a wrong denominator is rejected
        r.line.side_effect=["25马赫","27130"]
        self.assertEqual(counter(None,r),27)
        for bad in ("8/3","31/30"):
            r.line.side_effect=["25马赫",bad]
            with self.assertRaises(Stop):
                counter(None,r)


class DrivingTest(unittest.TestCase):
    def test_mode_changes(self):
        O=Object
        self.assertEqual(target(0,[O("油",1,.4)],"竞速"),1)
        self.assertNotEqual(target(0,[O("油",0,.4)],"零道具"),0)
        self.assertNotEqual(target(0,[O("慢",0,.4)],"避减速"),0)
        self.assertEqual(target(0,[O("刺",-1,.4),O("刺",1,1.5)],"首排锐刺"),-1)
        self.assertNotEqual(target(0,[O("刺",0,.4),O("油",0,.4)],"竞速"),0)

    def test_route_timing(self):
        O=Object
        # Times count from deciding to press the key: the UFO sets off after .05 s and leaves the
        # old lane after .13 s, and an object can be hit .12 s before and after it arrives
        # Near rows come first, so do not cross a near row to avoid a far one
        far=[O("刺",x,.55) for x in (-2,-1,0)]
        for kind,mode in (("刺","竞速"),("慢","避减速")):
            self.assertEqual(target(0,[O(kind,1,.16),*far],mode),0)
        # Spikes are about to reach the left and the current lane, while there is still time to go
        # right
        for kind,mode in (("刺","竞速"),("慢","避减速"),("油","零道具")):
            near=[O(kind,-1,.27),O("刺",0,.27),O("刺",1,.61)]
            self.assertEqual(target(0,near,mode),1)
        # Go for a reward two lanes away if there is time. With spikes in the same row of the next
        # lane, it is only worth it when crossing before they arrive
        for kind in ("钟","油"):
            for eta in (.5,.6,.7,.88):
                self.assertEqual(target(0,[O(kind,2,eta)],"竞速"),1)
            for eta in (.5,.6,.88):
                self.assertEqual(target(0,[O(kind,2,eta),O("刺",1,eta)],"竞速"),1)
            for eta in (.2,.3):
                self.assertEqual(target(0,[O(kind,2,eta),O("刺",1,eta)],"竞速"),0)
        # When it is too late to press a key, do not change into spikes
        self.assertEqual(target(0,[O("钟",1,.08),O("刺",1,.24)],"竞速",UFO,.2),0)
        # A wall of spikes blocks the three left lanes, so move right several times early
        wall=[O("刺",x,1.1) for x in (-2,-1,0)]
        self.assertEqual([target(x,wall,"竞速") for x in (-2,-1,0,1)],[-1,0,1,1])
        # Spikes arriving before invincibility ends need not be avoided, those arriving after it do
        spike=[O("刺",0,.5)]
        self.assertEqual(target(0,spike,"竞速",UFO,0,.1,.7),0)
        self.assertNotEqual(target(0,spike,"竞速",UFO,0,.1,.4),0)

    def test_crossing_between_walls(self):
        # The first row leaves only the rightmost lane free, and 0.9 s later the second only the
        # leftmost. Cross with four key presses at the measured delay
        walls=[(x,.3) for x in (-2,-1,0,1)]+[(x,1.2) for x in (-1,0,1,2)]
        lane,ready,moves=2,0,[]
        for now in np.arange(0,1.7,.025):
            if now>=ready:
                items=[Object("刺",x,at-now) for x,at in walls if at-now>-.2]
                aim=target(lane,items,"竞速",touch=.1)
                if aim!=lane:
                    lane+=int(np.sign(aim-lane))
                    moves.append((now+.05,now+.13,lane))
                    ready=now+.1
        for x,at in walls:
            # It covers the new lane as soon as it sets off, and the old one until it arrives
            before=[2]+[to for _,done,to in moves if done<=at-.1]
            during=[to for begin,done,to in moves if begin<at+.1 and done>at-.1]
            self.assertNotIn(x,[before[-1],*during])

    def test_hold_across_lanes(self):
        # Other cars move farther the longer the key is held. Between two walls it has to cross four
        # lanes in one go
        first=[Object("刺",x,.1) for x in (-2,-1,0,1)]
        second=[Object("刺",x,1.15) for x in (-1,0,1,2)]
        self.assertEqual(target(2,first+second,"竞速",BEAST,touch=.1),2)
        second=[Object("刺",x,.85) for x in (-1,0,1,2)]
        self.assertEqual(target(2,second,"竞速",BEAST,touch=.1),-2)
        self.assertGreater(steer(-4,BEAST)[1],2*steer(-1,BEAST)[1])

    def test_wait_does_not_block_crossing(self):
        # Before a thick spike wall that soon has to be crossed the other way, do not make small
        # corrections while waiting; in an open, safe lane still return to the center
        O=Object
        near_wall=[O("刺",x,.2) for x in (-2,-1,0)]+[O("刺",x,.2+215/398) for x in (0,1,2)]
        aim=target(1.65,near_wall,"竞速",BEAST,0.0,44/398)
        self.assertIsNone(steer(aim-1.65,BEAST))
        self.assertEqual(target(1.65,[],"竞速",BEAST,0.0,44/398),2)

    def test_ban_direction_and_duck_sync(self):
        # With the blocked direction passed in during a same-way slide lock, the plan uses the
        # opposite way out at once
        O=Object
        items=[O("刺",1,.33),O("油",2,.33)]
        self.assertEqual(target(1.0,items,"竞速",BEAST,0.0,44/249,ban=(0,0.0)),2)
        self.assertEqual(target(1.0,items,"竞速",BEAST,0.0,44/249,ban=(1,.07)),0)
        # The number of steps in the duck's action table shrinks with its shorter times
        self.assertLess(MOVES[DUCK][1][2],MOVES[None][1][2])

    def test_occlusion(self):
        # 240 distance per second, the same as when cruising
        memory=Ahead()
        self.assertEqual(memory.update([("刺",1.1,120.0,60)],1,0,240),[])
        for i in range(1,6):
            items=memory.update([("刺",1.1,120.0-i*4.8,60)],1+i*.02,i*4.8,240,1)
        self.assertEqual([(o.kind,o.x) for o in items],[("刺",1)])
        # Kept by distance while hidden by the car, and forgotten once passed
        self.assertAlmostEqual(memory.update([],1.3,72,240,1)[0].eta,.2,places=2)
        self.assertEqual(memory.update([],1.85,200,240,1),[])
        # Not hidden but no longer seen: forgotten quickly
        memory=Ahead()
        for i in range(6):
            memory.update([("刺",1.1,216.0-i*4.8,60)],1+i*.02,i*4.8,240,-1)
        self.assertEqual(memory.update([],1.3,72,240,-1),[])

    def test_one_track_per_object(self):
        # The lane estimate drifts from 0 to 1 in the distance, but it is the same spike, so trust
        # the closer view
        memory=Ahead()
        for i,side in enumerate(np.linspace(.2,1.0,12)):
            items=memory.update([("刺",side,288.0-i*12.0,20+i*6)],1+i*.05,i*12,240)
        self.assertEqual([(o.kind,o.x) for o in items],[("刺",1)])

    def test_course(self):
        # Only objects within a distance of 216 (about 0.9 s) are visible, and by the third row of
        # 「斜排刺」 the whole segment is known
        row=parse(SEGMENTS["斜排刺"])[:5]
        whole=[(kind,lane,1000+at) for kind,lane,at in parse(SEGMENTS["斜排刺"])]
        memory=Ahead()
        for now in np.arange(0,1.25,.05):
            mile=800+240*now
            seen=[(kind,lane+.1,1000+at-mile,60) for kind,lane,at in row if 0<1000+at-mile<216]
            items=memory.update(seen,now,mile,240)
        left=[(kind,lane,at) for kind,lane,at in whole if at>mile-65]
        self.assertEqual([(o.kind,o.x) for o in items],[(kind,lane) for kind,lane,_ in left])
        for o,(_,_,at) in zip(items,left):
            self.assertAlmostEqual(mile+o.eta*240,at,delta=12)

    def test_course_ignores_strangers_and_self_similar_shift(self):
        # Do not force arrangements that are not in the segment table
        course=Course()
        self.assertEqual(course.locate([("刺",0,1000,1),("刺",2,1070,1),("慢",-2,1130,1),("钟",1,1200,1)],900,240),[])
        self.assertEqual(course.locate([("刺",0,1000,1),("刺",2,1070,1)],900,240),[])
        # A partial view of a self-similar segment must not confirm a shifted match
        for name,rels,car_m in (
            ("刺阵",(52,319),2069.0),
            ("中三刺墙",(326,488,649),2449.0),
            ("厚刺墙",(1065,1145),2965.0),
            ("双慢夹油",(0,183,808,988,1168),3040.0),
        ):
            pts=[(k,l,2000+m,1.0) for k,l,m in parse(SEGMENTS[name]) if int(m) in rels]
            self.assertEqual(Course().locate(pts,car_m,398),[],msg=name)
        # Old objects from an unrecognized previous segment must not cost later clear segments too
        # many points
        old_unmatched=[("钟",0,1200,1.0),("钟",-1,1380,1.0),("油",0,1700,1.0),("钟",1,2100,1.0)]
        nxt=[(k,l,2800+m,1.0) for k,l,m in parse(SEGMENTS["慢钟刺阵"])]
        found=Course().locate(old_unmatched+nxt,3300,250)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0][0],"慢钟刺阵")
        self.assertAlmostEqual(found[0][1],2800,delta=20)
        # The first and last 3 rows of 「交替三刺」 are self-similar: without the border of the previous
        # segment do not take it for a thick spike wall, and lock onto it as soon as the 4th row or
        # that border is seen
        alt=[(k,l,2000+m,1.0) for k,l,m in parse(SEGMENTS["交替三刺"])[:10]]
        self.assertEqual(Course().locate(alt,2450,398),[])
        c=Course(); c.passed=1800.0
        self.assertEqual([n for n,_ in c.locate(alt,2450,398)],["交替三刺"])
        alt4=[(k,l,2000+m,1.0) for k,l,m in parse(SEGMENTS["交替三刺"])[:13]]
        self.assertEqual([n for n,_ in Course().locate(alt4,2450,398)],["交替三刺"])
        san=Course().objects([("三连刺阵",1000.0)])
        self.assertEqual([l for k,l,m in san if k=="刺" and m==1800],[-2,-1,0])
        self.assertEqual([l for k,l,m in san if k=="刺" and m==1979],[0,1,2])

    def test_extra_same_row_spikes_preserved(self):
        # Several spikes in one row that are not in the table must not swallow each other within a
        # recognized segment
        ah=Ahead()
        base=[(k,l,2000+m) for k,l,m in parse(SEGMENTS["双慢夹油"])]
        extra=[("刺",-1,2970),("刺",0,2970),("刺",1,2970)]
        for step in range(25):
            now=step*.04
            mile=2500+now*249
            seen=[(k,float(l),m-mile,60.0) for k,l,m in base+extra if 15<m-mile<360]
            items=ah.update(seen,now,mile,249,0)
        kept=sorted(o.x for o in items if o.kind=="刺" and abs(o.eta-(2970-mile)/249)<.1)
        self.assertEqual(kept,[-1,0,1])

    def test_score_monotonic_and_overflow(self):
        # Bad readings in a row must not confirm each other and lower the score; noise before the
        # number and scores above 100,000 are supported
        score,pending,rt=0,None,0.0
        out=[]
        for t,raw in ((0.0,"41025"),(.05,"41025"),(.10,"叫1049"),(.15,"叫1061"),(.20,"141073")):
            val,pending=read_score(raw,score,t-rt,pending)
            if val is not None:
                score,rt=val,t
            out.append(val)
        self.assertEqual(out,[None,41025,None,None,41073])
        # A large jump from joined digits is rejected, while passing 100,000 normally is accepted
        score,pending,rt=99988,None,0.0
        val,_=read_score("100012",score,.05,pending)
        self.assertEqual(val,100012)
        val,pending=read_score("00701",100,.05,None)
        self.assertIsNone(val)
        val,_=read_score("00713",100,.10,pending)
        self.assertIsNone(val)

    def test_real_frames(self):
        # Expected lanes were judged by eye. The camera height changes with boost and is normally
        # tracked over frames, so a single picture needs the horizon of that moment
        def near(name,kmh,limit,horizon,car=UFO):
            data=np.frombuffer((Path(__file__).parent/"testdata"/f"{name}.jpg").read_bytes(),np.uint8)
            track=cv2.imdecode(data,cv2.IMREAD_COLOR)
            sight=Sight(car)
            sight.road[0]=horizon
            for _ in range(20):
                items=sight.see(track)
            return {(kind,round(side)) for kind,side,away,_ in items if away<limit*kmh},sight.lane
        self.assertEqual(near("普通速度",249,.6,365)[0],{("慢",-2),("油",0),("慢",2)})
        self.assertEqual(near("尖刺挨着减速牌",249,.4,365)[0],{("钟",-2),("慢",1),("刺",2)})
        items,lane=near("加速油桶排",563,.2,505)
        self.assertTrue({("油",x) for x in range(-1,2)}<=items)
        self.assertEqual(round(lane),1)
        items,lane=near("连片尖刺墙",255,.5,484)
        self.assertEqual(items,{("刺",x) for x in (-2,-1,0)})
        self.assertEqual(round(lane),-2)
        self.assertEqual(near("四连刺",394,.6,490)[0],{("刺",x) for x in (-1,0,1,2)})
        self.assertEqual(near("叠放减速牌",411,.4,480)[0],{("慢",x) for x in (-1,0,1)})
        self.assertEqual(near("紫色叠放闹钟",464,.4,512)[0],{("钟",x) for x in (-1,0,1)})
        self.assertEqual(near("紫色双刺",304,.5,524)[0],{("刺",0),("刺",1)})
        # Only the top of the alien's head shows, and the clock on the right stands out more
        self.assertEqual(round(near("异星兽旁的闹钟",249,.4,419,BEAST)[1]),0)

    def test_quit_with_clean_score(self):
        # Once a run without items has enough points, hit spikes on purpose to end it, and keep
        # avoiding them before that; special digits in the speed box do not crash it
        def play(score,kmh="249"):
            g,r=Mock(),Mock()
            g.frame.side_effect=count()
            r.line.side_effect=lambda track,box:{(45,92,185,155):kmh,(795,105,975,165):score}.get(box,"本轮得分")
            sight=Mock(violet=False,**{"see.return_value":[("刺",1.0,150.0,60)]})
            with patch("zzz_arcade.games.mach25.pilot.monotonic",side_effect=count(0,.005)),patch("zzz_arcade.games.mach25.pilot.Sight",return_value=sight), \
                    patch("zzz_arcade.games.mach25.pilot.hud",side_effect=lambda frame:frame<1100):
                drive(g,r,Plan(UFO,"零道具"))
            return [c.args[0] for c in g.key.call_args_list]
        self.assertEqual(play("00006050"),[])
        self.assertEqual(play("00006100"),["d"])
        self.assertEqual(play("00006050","24²"),[])

    def test_stop_and_direction(self):
        self.assertFalse(hud(np.zeros((1080,1020,3),np.uint8)))
        self.assertIsNone(steer(0,TAXI))
        self.assertEqual(steer(-1,TAXI)[0],"a")
        self.assertEqual(steer(1,UFO)[0],"d")
        self.assertLess(steer(1,DUCK)[1],steer(1,TAXI)[1])



class PlayProgressTest(unittest.TestCase):
    def test_reports_goal_and_round_progress(self):
        events=[]
        ctx=RunContext(on_log=lambda _msg:None,
                       on_status=lambda state,text:events.append((state,text)),
                       on_progress=lambda label,done,total:events.append((label,done,total)))
        rounds=[{"安全驾驶","风驰电掣"},{"风驰电掣"},set()]
        def inspect(g,r,previous=None,*,log=None,on_progress=None):
            pending=rounds.pop(0)
            on_progress(30-len(pending),[])
            return pending
        with patch.object(runner,"inspect_goals",side_effect=inspect),patch.object(runner,"start"),patch.object(runner,"drive"):
            self.assertEqual(runner.play(Mock(),Mock(),5,ctx=ctx),set())
        self.assertEqual([e for e in events if not isinstance(e[0],RunState)],
                         [("成就",28,30),("局数",1,5),("成就",29,30),("局数",2,5),("成就",30,30)])
        self.assertIn((RunState.RUNNING,"第 1 局 · 涡喷出租车 · 竞速"),events)
        self.assertEqual(events[-1],(RunState.DONE,"已复核 30/30 全部完成"))


if __name__=="__main__":
    unittest.main()

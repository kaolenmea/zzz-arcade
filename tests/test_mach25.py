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
        # 斜杠被 OCR 读成 '1'（如实机 '27130'）时仍能正确读出进度，超出 30 或分母不对则拒绝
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
        # 时刻都从决定按键算起，飞碟 .05 秒后起动、.13 秒后离开旧车道，物体到达前后各 .12 秒都会碰上
        # 近排先到、远排后到，不能为躲远排而穿过近排
        far=[O("刺",x,.55) for x in (-2,-1,0)]
        for kind,mode in (("刺","竞速"),("慢","避减速")):
            self.assertEqual(target(0,[O(kind,1,.16),*far],mode),0)
        # 左边和当前车道马上到刺，右边还来得及经过
        for kind,mode in (("刺","竞速"),("慢","避减速"),("油","零道具")):
            near=[O(kind,-1,.27),O("刺",0,.27),O("刺",1,.61)]
            self.assertEqual(target(0,near,mode),1)
        # 两道外的奖励来得及就去。隔壁同排有刺时，要在碰到刺之前穿过去才值得
        for kind in ("钟","油"):
            for eta in (.5,.6,.7,.88):
                self.assertEqual(target(0,[O(kind,2,eta)],"竞速"),1)
            for eta in (.5,.6,.88):
                self.assertEqual(target(0,[O(kind,2,eta),O("刺",1,eta)],"竞速"),1)
            for eta in (.2,.3):
                self.assertEqual(target(0,[O(kind,2,eta),O("刺",1,eta)],"竞速"),0)
        # 已经来不及按键时不再往刺里换道
        self.assertEqual(target(0,[O("钟",1,.08),O("刺",1,.24)],"竞速",UFO,.2),0)
        # 左边三道被尖刺墙封住，要提前连续右移
        wall=[O("刺",x,1.1) for x in (-2,-1,0)]
        self.assertEqual([target(x,wall,"竞速") for x in (-2,-1,0,1)],[-1,0,1,1])
        # 无敌结束前到达的尖刺不用躲，结束后才到的仍要躲
        spike=[O("刺",0,.5)]
        self.assertEqual(target(0,spike,"竞速",UFO,0,.1,.7),0)
        self.assertNotEqual(target(0,spike,"竞速",UFO,0,.1,.4),0)

    def test_crossing_between_walls(self):
        # 第一排只留最右道，0.9 秒后第二排只留最左道。按实测延迟连按四次穿过去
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
            # 起动时就压到新车道，到位前仍压着旧车道
            before=[2]+[to for _,done,to in moves if done<=at-.1]
            during=[to for begin,done,to in moves if begin<at+.1 and done>at-.1]
            self.assertNotIn(x,[before[-1],*during])

    def test_hold_across_lanes(self):
        # 其他车按住越久移得越远。两面墙之间要一口气横穿四道
        first=[Object("刺",x,.1) for x in (-2,-1,0,1)]
        second=[Object("刺",x,1.15) for x in (-1,0,1,2)]
        self.assertEqual(target(2,first+second,"竞速",BEAST,touch=.1),2)
        second=[Object("刺",x,.85) for x in (-1,0,1,2)]
        self.assertEqual(target(2,second,"竞速",BEAST,touch=.1),-2)
        self.assertGreater(steer(-4,BEAST)[1],2*steer(-1,BEAST)[1])

    def test_wait_does_not_block_crossing(self):
        # 厚刺墙前即将需要反向穿墙，等待时不发回中微调；安全空道上仍正常回中
        O=Object
        near_wall=[O("刺",x,.2) for x in (-2,-1,0)]+[O("刺",x,.2+215/398) for x in (0,1,2)]
        aim=target(1.65,near_wall,"竞速",BEAST,0.0,44/398)
        self.assertIsNone(steer(aim-1.65,BEAST))
        self.assertEqual(target(1.65,[],"竞速",BEAST,0.0,44/398),2)

    def test_ban_direction_and_duck_sync(self):
        # 同向滑停期间传入禁向时，规划立即选用可用反向避险
        O=Object
        items=[O("刺",1,.33),O("油",2,.33)]
        self.assertEqual(target(1.0,items,"竞速",BEAST,0.0,44/249,ban=(0,0.0)),2)
        self.assertEqual(target(1.0,items,"竞速",BEAST,0.0,44/249,ban=(1,.07)),0)
        # 速滑鸭规划动作表步数随执行缩时同步缩短
        self.assertLess(MOVES[DUCK][1][2],MOVES[None][1][2])

    def test_occlusion(self):
        # 路程每秒 240，与巡航时相同
        memory=Ahead()
        self.assertEqual(memory.update([("刺",1.1,120.0,60)],1,0,240),[])
        for i in range(1,6):
            items=memory.update([("刺",1.1,120.0-i*4.8,60)],1+i*.02,i*4.8,240,1)
        self.assertEqual([(o.kind,o.x) for o in items],[("刺",1)])
        # 被车身挡住后按路程保留，驶过即忘
        self.assertAlmostEqual(memory.update([],1.3,72,240,1)[0].eta,.2,places=2)
        self.assertEqual(memory.update([],1.85,200,240,1),[])
        # 没被挡住却不再看到，很快忘掉
        memory=Ahead()
        for i in range(6):
            memory.update([("刺",1.1,216.0-i*4.8,60)],1+i*.02,i*4.8,240,-1)
        self.assertEqual(memory.update([],1.3,72,240,-1),[])

    def test_one_track_per_object(self):
        # 远处车道估计从 0 漂到 1，仍是同一根刺，以近处的判断为准
        memory=Ahead()
        for i,side in enumerate(np.linspace(.2,1.0,12)):
            items=memory.update([("刺",side,288.0-i*12.0,20+i*6)],1+i*.05,i*12,240)
        self.assertEqual([(o.kind,o.x) for o in items],[("刺",1)])

    def test_course(self):
        # 只看得见 216 路程（约 0.9 秒）内的物体，驶到「斜排刺」第三排时已知道整段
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
        # 片段表里没有的排列不硬套
        course=Course()
        self.assertEqual(course.locate([("刺",0,1000,1),("刺",2,1070,1),("慢",-2,1130,1),("钟",1,1200,1)],900,240),[])
        self.assertEqual(course.locate([("刺",0,1000,1),("刺",2,1070,1)],900,240),[])
        # 自相似片段局部观测不能错位确认
        for name,rels,car_m in (
            ("刺阵",(52,319),2069.0),
            ("中三刺墙",(326,488,649),2449.0),
            ("厚刺墙",(1065,1145),2965.0),
            ("双慢夹油",(0,183,808,988,1168),3040.0),
        ):
            pts=[(k,l,2000+m,1.0) for k,l,m in parse(SEGMENTS[name]) if int(m) in rels]
            self.assertEqual(Course().locate(pts,car_m,398),[],msg=name)
        # 前一段未认出留下的旧物体，不能把后续清晰片段扣分扣死
        old_unmatched=[("钟",0,1200,1.0),("钟",-1,1380,1.0),("油",0,1700,1.0),("钟",1,2100,1.0)]
        nxt=[(k,l,2800+m,1.0) for k,l,m in parse(SEGMENTS["慢钟刺阵"])]
        found=Course().locate(old_unmatched+nxt,3300,250)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0][0],"慢钟刺阵")
        self.assertAlmostEqual(found[0][1],2800,delta=20)
        # 交替三刺前 3 排与后 3 排自相似：无前段边界时不误锁成厚刺墙，看到第 4 排或已有前段边界后立即锁定自身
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
        # 已认出片段内出现表外同排多根尖刺时，不能相互吞掉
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
        # 连续坏读数不能相互背书导致分数倒退，支持前缀噪点与十万分以上
        score,pending,rt=0,None,0.0
        out=[]
        for t,raw in ((0.0,"41025"),(.05,"41025"),(.10,"叫1049"),(.15,"叫1061"),(.20,"141073")):
            val,pending=read_score(raw,score,t-rt,pending)
            if val is not None:
                score,rt=val,t
            out.append(val)
        self.assertEqual(out,[None,41025,None,None,41073])
        # 合成大幅跳变被拒，跨十万分正常通过
        score,pending,rt=99988,None,0.0
        val,_=read_score("100012",score,.05,pending)
        self.assertEqual(val,100012)
        val,pending=read_score("00701",100,.05,None)
        self.assertIsNone(val)
        val,_=read_score("00713",100,.10,pending)
        self.assertIsNone(val)

    def test_real_frames(self):
        # 期望车道来自目测。镜头高度随加速变化，实际靠连续画面跟踪，单张图需给出当时的地平线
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
        # 异星兽只露出头顶，右侧闹钟更显眼
        self.assertEqual(round(near("异星兽旁的闹钟",249,.4,419,BEAST)[1]),0)

    def test_quit_with_clean_score(self):
        # 零道具分数够了就主动撞刺结束，分数不够时继续躲；速度框特殊数字不崩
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

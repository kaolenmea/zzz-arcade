"""成就页是唯一进度来源。按未完成目标和车辆解锁条件排局。"""
import re
from dataclasses import dataclass
import numpy as np
from zzz_arcade.core.runtime import Stop

TAXI, DUCK, UFO, BEAST, POT = CARS = ("涡喷出租车","速滑鸭","微缩飞碟","异星兽","魔壶")
TASKS = {
 TAXI: ("安全驾驶","风驰电掣","狂野司机","马路王者"),
 DUCK: ("赶鸭子上架","鸭雀无声","毫无压力","鸭不停蹼"),
 BEAST: ("八足并行","远古的呼唤","星潮涌动","真理的凝视"),
 POT: ("从天而降","壶中天地","燃烧的魔女","巫灵眷顾"),
 UFO: ("规范飞行","超尘逐电","天外来客","太空漫步"),
}
COMMON={"一骑绝尘","出师未捷","自力更生","遨游宇宙","遥遥领先","选择困难症","势如破竹","视若珍宝","超越自我","车马盈门"}
ALL = COMMON.union(*TASKS.values())

@dataclass(frozen=True)
class Plan:
    car: str
    mode: str="竞速"
    switch: bool=False


def schedule(pending,attempts):
    switch="选择困难症" in pending
    if not pending:
        return None
    candidates=[]
    if "出师未捷" in pending:
        candidates.append(Plan(TAXI,"首排锐刺",switch))
    if "遨游宇宙" not in pending and pending.intersection(TASKS[UFO]):
        candidates.append(Plan(UFO,"竞速",switch))
    if "自力更生" in pending:
        candidates.append(Plan(UFO if "遨游宇宙" not in pending else TAXI,"零道具",switch))
    if "视若珍宝" in pending and "出师未捷" not in pending:
        candidates.append(Plan(BEAST,"保环",switch))
    for car,lock in [(TAXI,None),(BEAST,"出师未捷"),(POT,"一骑绝尘"),(DUCK,"自力更生")]:
        if lock not in pending and pending.intersection(TASKS[car]):
            candidates.append(Plan(car,"竞速",switch))
    if "势如破竹" in pending:
        candidates.append(Plan(UFO if "遨游宇宙" not in pending else TAXI,"避减速",switch))
    if not candidates:
        return Plan(UFO if "遨游宇宙" not in pending else TAXI,"竞速",switch)
    return min(candidates,key=lambda p:attempts[p.car,p.mode]//2)


def rows(img, r):
    bright = (img[350:888, 245:440, 1] > 190).sum(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, bright > 4, False]))
    for lo, hi in edges.reshape(-1, 2):
        if 16 <= hi-lo <= 26:
            y = 350 + (lo+hi)//2
            if y < 363 or y > 876:
                continue
            yield y, r.line(img, (243,y-18,396,y+18)), r.line(img,(1608,y-18,1807,y+18))


def counter(img,r):
    if r.line(img,(250,220,385,270))!="25马赫":
        raise Stop("没有识别到 25 马赫成就页")
    text=r.line(img,(633,294,715,327))
    # 成就页分母固定为 30，斜杠偶尔会被 OCR 误读成 1/l/I/|（如 '27/30' 读成 '27130'）
    matched=re.fullmatch(r"(\d{1,2})[/1lI|]30",text)
    if not matched or int(matched.group(1))>30:
        raise Stop(f"成就进度无法读取 {text!r}")
    return int(matched.group(1))


def scan(g,r,previous=None,log=None,on_progress=None):
    img=g.frame()
    count=counter(img,r)
    earned=set()
    if r.line(img,(1668,378,1741,416))=="领取":
        earned={name for _,name,value in rows(img,r) if value=="领取"}
        if r.line(img,(1630,996,1770,1059))!="全部领取":
            raise Stop("成就领取按钮未识别")
        g.click(1700,1029,1.45)
        popup=g.frame()
        if r.line(popup,(912,390,1005,455))!="获得" or r.line(popup,(937,704,1024,756))!="确认":
            raise Stop("未识别到奖励确认框")
        g.click(969,730,1.2)
        img=g.frame()
        new_count=counter(img,r)
        if new_count<=count:
            raise Stop("领取后进度未增加")
        count=new_count
    emit=log if log is not None else (lambda msg: print(msg,flush=True))
    emit(f"已领取 {count}/30")
    if on_progress is not None:
        on_progress(count,sorted(earned))
    if previous is not None and earned<=previous and len(previous-earned)==30-count:
        if earned:
            emit("本轮领取 " + "、".join(sorted(earned)))
        return previous-earned
    pending={}
    for page in range(8):
        if len(pending)==30-count:
            return set(pending)
        for _,name,value in rows(img,r):
            if name in ALL and re.fullmatch(r"\d+/\d+",value):
                pending[name]=value
        if len(pending)>=30-count:
            break
        g.scroll()
        img=g.frame()
        counter(img,r)
    if len(pending)!=30-count:
        raise Stop(f"识别到 {len(pending)} 条待完成，游戏应有 {30-count} 条。请重新打开成就首页")
    return set(pending)

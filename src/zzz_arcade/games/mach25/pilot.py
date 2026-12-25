"""以 1020×1080 赛道为基准，还原道路透视，按到达时间择路。"""
from collections import deque
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import re
from time import monotonic
import cv2
import numpy as np

from zzz_arcade.core.runtime import Stop
from zzz_arcade.games.mach25.course import Course
from zzz_arcade.games.mach25.goals import DUCK, UFO
from zzz_arcade.i18n import tr

TOP,END,FLOOR=470,850,1040
CRUISE=249
# 车道间距 = SLOPE×(y-地平线)。加速时镜头拉远，地平线从约 365 降到约 520。
SLOPE=.334
HIGH,LOW=355,524
HALF_ROAD=2.75
# 不是路面颜色的扣分，依次为橙色和紫色画面
TINT=.05,.15
# 车道间距与各类物体宽度之比，以及物体高宽比
WIDTH={"刺":1.0,"慢":1.15,"钟":1.33,"油":1.53}
SHAPE={"刺":.78,"慢":.9,"钟":1.15,"油":1.3}
# 本车落地点比船底低
GROUND=56
# 前后相差不到这些路程就会碰上，与车速无关
CONTACT=44
# 实测按键间隔 0.094 秒时飞碟仍次次换道；其他车松键后同向滑停等待，反向避险不锁
GAP=.03
SETTLE=.14
# 变紫后无敌约 5.75 秒
INVINCIBLE=5.5


@dataclass(frozen=True)
class Object:
    kind: str
    x: int
    eta: float


def kernel(w,h):
    return np.ones((h,w),np.uint8)


def blobs(mask,close):
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel(close,close))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    return [tuple(map(int,b)) for b in stats[1:] if b[2]>=11 and b[3]>=10]


def surface(track,violet):
    """半分辨率的路面证据：台阶是水平边缘，墙面以斜线和竖线为主。再加上路面本身的颜色。"""
    strip=cv2.resize(track[TOP:FLOOR],(510,(FLOOR-TOP)//2),interpolation=cv2.INTER_AREA)
    gray=strip.min(2) if violet else strip[:,:,1]
    dy=np.abs(cv2.Sobel(gray,cv2.CV_16S,0,1))
    dx=np.abs(cv2.Sobel(gray,cv2.CV_16S,1,0))
    steps=cv2.morphologyEx(((dy>10)&(dx*3<dy)).astype(np.uint8),cv2.MORPH_OPEN,kernel(14,1))
    hsv=cv2.cvtColor(strip,cv2.COLOR_BGR2HSV)
    floor=cv2.inRange(hsv,(138,122,120),(153,255,255)) if violet else cv2.inRange(hsv,(7,225,130),(19,255,255))
    floor=cv2.morphologyEx(floor,cv2.MORPH_OPEN,kernel(5,2))
    if (floor[:,170:340]>0).mean()<.3:
        # 两种画面交替的瞬间路面是过渡色，只看台阶
        return steps.astype(float)
    return steps-TINT[violet]*(floor==0)


def cones(mask):
    """锥尖所在列的紫色竖条最长，据此把底座相连的尖刺逐根分开。返回 (左, 上, 宽, 高)"""
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    found=[]
    for i,(x,y,w,h,_) in enumerate(stats[1:].tolist(),1):
        if w<9 or h<8:
            continue
        part=labels[y:y+h,x:x+w]==i
        low=h-1-part[::-1].argmax(0)
        # 每列从最低处往上数，到第一个缺口为止
        hole=~part&(np.arange(h)[:,None]<=low)
        run=(low-np.where(hole.any(0),h-1-hole[::-1].argmax(0),-1)).astype(float)
        size=max(3,int(h*.12)|1)
        run=np.convolve(np.pad(run,size//2,mode="edge"),np.ones(size)/size,"valid")
        used=np.zeros(w,bool)
        peaks=[]
        for c in np.argsort(-run):
            if used[c] or run[c]<8:
                continue
            body=run>.62*run[c]
            left=c-body[:c][::-1].argmin() if not body[:c].all() else 0
            right=c+body[c:].argmin() if not body[c:].all() else w
            if not used[left:right].any() and right-left>.2*min(run[c],w):
                peaks.append(((left+right)/2,run[c]))
            used[left:right]=True
        peaks.sort()
        group=[]
        for n,(c,tall) in enumerate(peaks):
            # 单根用底座宽，相连的用相邻锥尖间距
            wide=min((abs(q-c) for q,_ in peaks[:n]+peaks[n+1:]),default=w)
            if tall/wide>.5:
                foot=low[max(0,round(c-wide*.4)):round(c+wide*.4)+1]
                group.append((c,tall,wide,int(np.percentile(foot,80))+1))
        if group:
            _,tall,wide,base=np.array(group).T
            if tall.max()>1.35*SHAPE["刺"]*wide.min() and np.ptp(base)<.2*wide.min():
                # 纵深多排时锥尖连线向远处收拢，改由最前排的底边均分
                front=np.flatnonzero(part[int(base.min()-.3*wide.min()):int(base.max())].any(0))
                wide=(front[-1]-front[0]+1)/len(group)
                group=[(front[0]+(n+.5)*wide,tall,wide,base) for n,(_,tall,_,base) in enumerate(group)]
        found+=[(x+c-wide/2,y+base-tall,wide,tall) for c,tall,wide,base in group]
    return found


def candidates(hsv,violet):
    """按物体固有颜色和外形找候选 (种类, 左, 上, 宽, 高)。前后叠放的连成高条，宽度取最前面那个。"""
    def inside(lo,hi):
        return cv2.inRange(hsv,lo,hi)
    def front(mask,kind,x,y,w,h):
        if h<1.35*SHAPE[kind]*w:
            return x,w
        foot=np.flatnonzero(mask[y+h-max(3,round(w*.6)):y+h,x:x+w].any(0))
        return x+int(foot[0]),int(foot[-1]-foot[0])+1
    items=[]
    ring=inside((84,42,90),(137,135,226)) if violet else inside((80,12,90),(130,120,215))
    body=ring if violet else inside((0,0,86),(132,81,238))
    for x,y,w,h,area in blobs(body,5):
        x,w=front(body,"钟",x,y,w,h)
        # 飞碟舱盖偏扁，下半部也没有青色外环
        low=ring[y+h-round(w*.6):y+h,x:x+w]
        if .92<h/w<4 and area>.3*w*h and (low>0).mean()>.1:
            items.append(("钟",x,y,w,h))
    can=inside((0,0,105),(180,60,180)) if violet else inside((24,105,90),(44,235,230))
    def bolt(x,y,w,h):
        # 油桶正面的闪电会在遮罩里留下空洞，飞碟船体是实心的。远处太小看不清，不作要求
        if w<18:
            return True
        face=can[max(0,y+h-round(w*.95)):y+h-round(w*.2),x+w//6:x+w-w//6]
        return (face==0).mean()>.12
    for x,y,w,h,area in blobs(can,5):
        if w<=h:
            x,w=front(can,"油",x,y,w,h)
            if (1.15 if violet else .85)<h/w<4 and area>.4*w*h and bolt(x,y,w,h):
                items.append(("油",x,y,w,h))
        elif area>.3*w*h:
            # 前后叠放的油桶会左右粘连，以最前排的桶底分开
            foot=((can[y+h-max(5,h//6):y+h,x:x+w]>0).mean(0)>.3).astype(np.uint8)[None]
            foot=cv2.morphologyEx(foot,cv2.MORPH_CLOSE,kernel(max(3,h//7),1))[0]
            ends=np.flatnonzero(np.diff(np.r_[0,foot,0]))
            items+=[("油",x+left,y,right-left,h) for left,right in ends.reshape(-1,2).tolist()
                    if 11<=right-left<h/.85 and bolt(x+left,y,right-left,h)]
    if violet:
        # 油桶与钟盘轮廓相近，同一处两样都像时看淡色部分的饱和度，钟约 90，油约 55
        for a in [a for a in items if a[0]=="钟"]:
            for b in [b for b in items if b[0]=="油"]:
                if abs(a[1]+a[3]/2-b[1]-b[3]/2)<.5*a[3] and abs(a[2]+a[4]-b[2]-b[4])<.4*a[4]:
                    part=hsv[b[2]:b[2]+b[4],b[1]:b[1]+b[3],1]
                    wrong=b if np.median(part[part<150])>78 else a
                    if wrong in items:
                        items.remove(wrong)
    red=inside((168,110,55),(180,255,206))|inside((0,120,65),(6,255,206))
    if violet:
        red|=inside((150,90,60),(180,255,170))
    else:
        cone=cv2.morphologyEx(inside((135,95,40),(165,255,185)),cv2.MORPH_OPEN,kernel(5,5))
        red&=~cv2.dilate(cone,kernel(5,5))
    for x,y,w,h,area in blobs(red,5):
        x,w=front(red,"慢",x,y,w,h)
        if .68<h/w<4:
            # 只有三角牌内部是亮橙色
            tall=min(h,round(w*SHAPE["慢"]))
            outline,_=cv2.findContours(red[y+h-tall:y+h,x:x+w],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            sign=cv2.drawContours(np.zeros((tall,w),np.uint8),outline,-1,255,-1)
            part=hsv[y+h-tall:y+h,x:x+w]
            glow=cv2.inRange(part,(0,130,200),(14,255,255))
            if violet:
                glow|=cv2.inRange(part,(160,90,200),(180,255,255))
            if np.count_nonzero(glow&sign)>.15*np.count_nonzero(sign):
                items.append(("慢",x,y,w,h))
    # 紫色画面的墙面与尖刺只差明暗和浓淡，变回橙色的途中尖刺偏红
    dark=inside((128,150,40),(146,255,152))|inside((132,193,125),(143,255,190))|inside((147,130,40),(168,255,180)) if violet else inside((128,95,40),(168,255,185))
    dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,kernel(5,3))
    return items+[("刺",*box) for box in cones(dark)]


def depth(y,horizon,bend):
    """画面高度换算成 d，车道间距 = SLOPE×d，距离与 1/d 成正比。上下坡使远处路面偏离平面 y-地平线 = d-bend/d。"""
    z=y-horizon
    return np.maximum((z+np.sqrt(np.maximum(z*z+4*bend,0)))/2,14.0)


class Sight:
    """逐帧跟踪镜头和道路。road 为地平线、坡度弯曲，以及远、中、近三处路中心的横向偏移。"""
    # 三处的 d，其间中心线按 x=510+a+b·d+c/d 连接
    SPAN=np.array([70,170,450.0])
    CURVE=np.linalg.inv(np.c_[np.ones(3),SPAN,1/SPAN])
    # 各项每帧的变化幅度，以及后四项的常见范围
    STEP=np.array([7,700,30,25,40])
    SPREAD=np.array([3500,120,120,150])

    def __init__(self,car):
        self.car=car
        self.road=np.array([365.0,0,0,0,0])
        self.me=880.0
        self.lane=None
        self.violet=False
        self.random=np.random.default_rng(0)

    @property
    def horizon(self):
        return self.road[0]

    def depth(self,y):
        return depth(y,*self.road[:2])

    def center(self,y):
        d=self.depth(y)
        a,b,c=self.CURVE@self.road[2:]
        return 510+a+b*d+c/d

    def pitch(self,y):
        return SLOPE*self.depth(y)

    def see(self,track,lane=None):
        """返回 [(种类, 车道小数, 还差多少里程, 车道间距)]。lane 为飞碟所在车道，正在换道时为 None。"""
        column=track[TOP:END,200:820:10,1].astype(int)
        if np.abs(2*column[1:-1]-column[:-2]-column[2:]).mean()>10:
            # 拾取道具时画面隔行明暗交错，先抹平
            track=cv2.blur(track,(1,6))
        hsv=cv2.cvtColor(track[TOP:END],cv2.COLOR_BGR2HSV)
        # 看两侧墙面，路中间可能被整排尖刺占满
        self.violet=bool(np.median(np.c_[hsv[130:,:200,0],hsv[130:,820:,0]])>100)
        ground=surface(track,self.violet)
        found=candidates(hsv,self.violet)
        # 被上沿截断的色块多半是连片尖刺，宽度不能当尺子。
        # 紫色画面里油桶和尖刺颜色接近背景，油桶只看中心不看宽度，尖刺只用近处看得清的
        boxes=np.array([(x+w/2,y+h+TOP,w*WIDTH[kind],not(self.violet and kind=="油")) for kind,x,y,w,h in found
                        if y>0 and w>=(60 if self.violet and kind=="刺" else 13)]).reshape(-1,4)
        hull=self.locate(track) if self.car==UFO else None
        self.follow(ground,boxes,hull,lane)
        if self.car!=UFO:
            self.me=self.usual()
            middle,pitch=self.center(self.me),self.pitch(self.me)
            # 两侧是墙，车出不了最外侧的车道
            self.lane=float(np.clip((vehicle(track,middle+(self.lane or 0)*pitch,pitch)-middle)/pitch,-2.2,2.2))
        elif hull:
            self.lane=float((hull[0]-self.center(hull[1]))/self.pitch(hull[1]))
        else:
            self.lane=None

        here=1/self.depth(self.me+GROUND)
        scale=self.scale()
        out=[]
        for kind,x,y,w,h in found:
            base=y+h+TOP
            pitch=self.pitch(base)
            side=(x+w/2-self.center(base))/pitch
            # 驶到下沿的物体还没看全，由上一刻的记录接着推算
            if base>END-2 or not .75<w*WIDTH[kind]/pitch<1.4 or abs(side)>2.7:
                continue
            away=(1/self.depth(base)-here)*scale
            if away>-12:
                out.append((kind,float(side),float(away),float(pitch)))
            if h>1.35*SHAPE[kind]*w:
                # 叠放的最后一个，由它露出的顶部反推底部
                share=SHAPE[kind]*SLOPE/WIDTH[kind]
                back=(y+TOP-share*self.horizon)/(1-share)
                out.append((kind,float(side),float((1/self.depth(back)-here)*scale),float(self.pitch(back))))
        return out

    def scale(self):
        """1/d 相差 1 对应的路程（车速×秒）。加速时视角变宽，由 17 局录像中物体的实际路程拟合。"""
        return float(np.interp(self.horizon,(355,370,383,400,420,440,460,480,500,520),(56400,56400,62500,68500,60000,54900,51300,47100,34400,25700)))

    def follow(self,ground,boxes,hull,lane):
        total=np.c_[np.zeros(len(ground)),ground.cumsum(1)]
        rows=np.arange(0,len(ground),2)
        ys=TOP+rows*2+.5
        known=hull is not None and lane is not None
        size=np.minimum(boxes[:,2],80)
        blur=1.5+.05*boxes[:,2]

        def score(roads):
            horizon,bend=roads.T[:2,:,None]
            a,b,c=(self.CURVE@roads.T[2:])[:,:,None]
            d=depth(ys,horizon,bend)
            half=HALF_ROAD*SLOPE*d
            margin=1.6*np.maximum(16,half*.22)
            x=510+a+b*d+c/d
            i,j,left,right=(np.clip(q/2,0,510).astype(int) for q in (x-half,x+half,x-half-margin,x+half+margin))
            inner=total[rows,j]-total[rows,i]
            wall=total[rows,i]-total[rows,left]+total[rows,right]-total[rows,j]
            # 画面外按不是路面计
            inner=inner-TINT[self.violet]*(half-(j-i))
            value=2*((inner-1.3*wall)*(d>25)).sum(1)
            if len(boxes):
                # 物体总在五条车道的正中，宽度等于车道间距
                d=depth(boxes[:,1],horizon,bend)
                side=(boxes[:,0]-510-a-b*d-c/d)/(SLOPE*d)
                off=np.minimum(np.abs(side-np.round(side)),.4)**2*3+np.clip(np.abs(side)-2.25,0,1)*4
                wide=np.minimum(np.abs(SLOPE*d-boxes[:,2])/blur,2.5)**2
                value=value-5*off@size-30*wide@boxes[:,3]
            if known:
                # 飞碟的车道由按键得知，道路近端以它为准
                d=depth(hull[1],horizon,bend)
                slip=(hull[0]-510-a-b*d-c/d)/(SLOPE*d)-lane
                value=value-1500*np.minimum(np.abs(slip[:,0]),1.5)**2
            return (value-30*(((roads-self.road)/self.STEP)**2).sum(1)
                    -25*((roads[:,1:]/self.SPREAD)**2).sum(1))

        def sample(centers,spread):
            roads=centers+self.random.normal(size=(len(centers),5))@spread
            roads[:,0]=np.clip(roads[:,0],HIGH,LOW)
            return roads

        roads=np.r_[self.road[None],sample(np.repeat(self.road[None],400,0),np.diag(self.STEP*.8))]
        value=score(roads)
        for _ in range(4):
            # 各项互相牵连，按较优者的协方差取样，才能一起走到更好的组合
            best=np.argsort(-value)[:24]
            roads,value=roads[best],value[best]
            spread=np.linalg.cholesky(np.cov(roads.T)+np.diag((self.STEP*.02)**2)).T
            fresh=sample(roads[self.random.integers(0,8,120)],spread)
            roads,value=np.r_[roads,fresh],np.r_[value,score(fresh)]
        self.road=roads[value.argmax()]

    def usual(self):
        return self.horizon+np.interp(self.horizon,(365,430,505),(165,161,91))/SLOPE

    def locate(self,track):
        """找飞碟船体，更新船底高度，返回 (中心, 对应路面高度)。"""
        usual=self.usual()
        # 飞碟船体是低饱和的米灰色宽椭圆，比任何道具都宽
        hsv=cv2.cvtColor(track[640:1060:2,::2],cv2.COLOR_BGR2HSV)
        hull=cv2.inRange(hsv,(0,0,95),(180,112 if self.violet else 76,236))
        hull=cv2.morphologyEx(cv2.morphologyEx(hull,cv2.MORPH_CLOSE,kernel(5,3)),cv2.MORPH_OPEN,kernel(31,5))
        _,_,stats,_=cv2.connectedComponentsWithStats(hull)
        found=[]
        for x,y,w,h,area in stats[1:]*[2,2,2,2,4]:
            bottom=y+h+640
            side=(x+w/2-self.center(bottom+10))/self.pitch(bottom+10)
            if 66<=w<=220 and abs(bottom-usual)<150 and abs(side)<2.6:
                found.append((area-40*abs(bottom-self.me),x+w/2,bottom))
        if not found:
            self.me+=.1*(usual-self.me)
            return None
        _,x,bottom=max(found)
        self.me+=.5*(bottom-self.me)
        # 船体悬空，越靠近镜头离地越高。实测各车速下的换道间距，折算成同样间距的路面高度
        return float(x),float(self.horizon+1.25*(bottom-self.horizon)-59)


def vehicle(track,last,pitch):
    """返回车身中心的横坐标。last 为上一帧的位置，pitch 为车道间距。"""
    # 台阶和墙壁以水平/竖直线为主，车身底部的短边角点密度较高
    gray=cv2.cvtColor(track[748:997],cv2.COLOR_BGR2GRAY)
    corners=cv2.cornerMinEigenVal(gray,4)
    density=np.convolve(np.minimum(corners,.004).sum(axis=0),np.ones(156),mode="same")
    # 身边的道具也有角点，取离上一帧近的
    near=1-.7*np.minimum(np.abs(np.arange(len(density))-last)/pitch/1.5,1)
    return int((np.maximum(density-np.median(density),0)*near).argmax())


class Ahead:
    """逐个跟踪物体，并由它们认出所在的关卡片段。位置用里程记，变速时不受影响。"""
    def __init__(self):
        self.seen=[]
        self.course=Course()

    def update(self,found,now,mile,pace,lane=0):
        """pace 为每秒里程。返回前方物体，车道取各帧加权平均，连续两帧看到才算数。"""
        pairs=[]
        for i,(kind,side,away,_) in enumerate(found):
            for j,m in enumerate(self.seen):
                late=abs(m["mile"]-mile-away)/(25+.2*max(away,0))
                apart=abs(m["sum"]/m["weight"]-side)/.7
                if m["kind"]==kind and late<1 and apart<1:
                    pairs.append((late+apart,i,j))
        old,new=set(),set()
        for _,i,j in sorted(pairs):
            if i in new or j in old:
                continue
            new.add(i)
            old.add(j)
            m=self.seen[j]
            _,side,away,pitch=found[i]
            m["mile"]+=.4*(mile+away-m["mile"])
            # 越近看得越准，旧的判断很快淡出
            fade=np.exp((m["last"]-now)/.15)
            m["sum"]=m["sum"]*fade+side*pitch*pitch
            m["weight"]=m["weight"]*fade+pitch*pitch
            m["count"]+=1
            m["last"]=now
        for i,(kind,side,away,pitch) in enumerate(found):
            if i not in new:
                self.seen.append(dict(kind=kind,mile=mile+away,sum=side*pitch*pitch,weight=pitch*pitch,count=1,last=now))

        kept,clear,proof=[],[],[]
        for m in self.seen:
            left=m["mile"]-mile
            side=m["sum"]/m["weight"]
            unseen=now-m["last"]
            # 同道的近处物体会被车身挡住，开到画面下沿的也不再更新
            hidden=left<36 or left<150 and abs(side-lane)<.8
            if left<-65:
                # 驶过的留作辨认片段的依据
                if m["count"]<4 or m["mile"]<self.course.passed or left<-2200:
                    continue
                trust=1.0
            elif unseen>.8:
                continue
            else:
                trust=min(1.0,(m["count"]-1)/5)*(1 if hidden and m["count"]>3 else np.exp(-unseen/.3))
                if m["count"]>1 and unseen<(.8 if hidden and m["count"]>3 else .15):
                    clear.append((m["kind"],int(np.clip(round(side),-2,2)),m["mile"],m["count"]))
            kept.append(m)
            if trust>.15:
                proof.append((m["kind"],side,m["mile"],trust))
        self.seen=kept

        known=self.course.locate(proof,mile,pace)
        fixed=self.course.objects(known)
        extents=self.course.extent(known)
        extra=[]
        for kind,side,at,count in clear:
            # 认出的片段以片段表为准，只留下原表邻近车道没有又看得很清楚的
            near=[abs(m-at) for k,l,m in fixed if k==kind and abs(l-side)<=1]
            inside=any(start-60<at<end+60 for start,end in extents)
            if not inside or min(near,default=999)>90 and count>3:
                extra.append((kind,side,at))
        fixed+=extra
        return [Object(kind,side,(m-mile)/pace) for kind,side,m in fixed if m-mile>-65]


TICK=.05
# 看 5 秒，巡航时也能看全一段
HORIZON=100
WEIGHTS={
    "竞速":{"刺":450,"慢":180,"钟":-19,"油":-27},
    "避减速":{"刺":450,"慢":300,"钟":-19,"油":-27},
    "零道具":{"刺":450,"慢":300,"钟":300,"油":300},
    "保环":{"刺":450,"慢":180,"钟":18,"油":7},
    # 零道具分数够了就主动撞刺结束，免得后面被整排道具堵住
    "撞刺":{"刺":-60,"慢":300,"钟":300,"油":300},
}
QUIT_SCORE=6100
# 其他车按住 HOLD 秒横移一道，按得越久移得越快（75 次干净实测拟合）；速滑鸭经 26 组实测拟合为 .69
HOLD,POWER=.242,.56
DUCK_SCALE=.69
# 按键后多久车身开始进入旁边车道，依次为其他车、飞碟，均为实测
DELAY=.15,.05


def hold_time(distance,car):
    return HOLD*distance**POWER*(DUCK_SCALE if car==DUCK else 1.0)


def slide(count,scale=1.0):
    """其他车一次横移 count 道：(道数, 起动后每格压着哪几道, 隔几格才能再按)。"""
    unit=HOLD*scale
    press=unit*count**POWER
    step=int(np.ceil((press+.095)/TICK))
    x=np.minimum(((DELAY[0]+(np.arange(step)+.5)*TICK-.08)/unit)**(1/POWER),count)
    return count,[[n for n in range(count+1) if abs(n-at)<.8] for at in x],step


# 飞碟按一下换一道，途中同时压着两道；速滑鸭按缩时比例共用同源轨迹
MOVES={
    UFO:[(1,[(0,1),(0,1)],2)],
    DUCK:[slide(n,DUCK_SCALE) for n in (1,2,3,4)],
    None:[slide(n,1.0) for n in (1,2,3,4)],
}


def target(position,items,mode,car=UFO,wait=0.0,touch=.12,shield=0.0,ban=(0,0.0)):
    """按时间推演等待和左右换道，返回现在该去的车道。

    wait 为最早能按键的时刻，touch 为物体到达前后会碰上的时长，shield 为无敌剩余时长。
    ban 为 (受同向滑停限制的方向 -1/0/+1, 还需等待的时长)。
    """
    if mode=="首排锐刺":
        spikes=[o for o in items if o.kind=="刺"]
        if not spikes:
            return position
        front=min(o.eta for o in spikes)
        return min((o.x for o in spikes if o.eta<=front+.1),key=lambda x:abs(x-position))

    danger=np.zeros((HORIZON,5))
    reward=np.zeros((HORIZON,5))
    for o in items:
        price=WEIGHTS[mode][o.kind]/(1+max(o.eta,0))**1.6
        if price<0:
            if 0<=o.eta<HORIZON*TICK:
                reward[int(o.eta/TICK),o.x+2]+=price
        elif o.kind!="刺" or o.eta+touch>shield:
            # 按键和估算都有误差，碰撞时段前后留余量，越远越宽
            for margin,share in ((0,1),(.05,.4),(.1+.1*max(o.eta,0),.02)):
                first=max(0,int((o.eta-touch-margin)/TICK))
                last=int(np.ceil((o.eta+touch+margin)/TICK))
                danger[first:max(0,last),o.x+2]+=price*share

    # 换道代价随时间略增，同样可行时趁早换，给识别误差留余量
    stay=danger+reward
    lanes=np.arange(5)
    ends,steps,costs,sides=[],[],[],[]
    # 途中只算危险，到位后才吃得到道具
    passing,settled=np.zeros((2,HORIZON+20,15))
    passing[:HORIZON,5:10]=danger
    settled[:HORIZON,5:10]=stay
    for count,held,step in MOVES.get(car,MOVES[None]):
        for side in (-1,1):
            to=lanes+side*count
            fine=(to>=0)&(to<=4)
            cost=np.where(fine,1.8+np.arange(HORIZON)[:,None]*.023,np.inf)
            for tick,under in enumerate(held):
                part=settled if under==[count] else passing
                for n in under:
                    cost=cost+part[tick:tick+HORIZON,5+lanes+side*n]
            ends.append(np.clip(to,0,4))
            steps.append(step)
            costs.append(cost)
            sides.append(side)
    ends,steps,costs,sides=np.array(ends),np.array(steps)[:,None],np.array(costs),np.array(sides)
    value=np.zeros((HORIZON+20,5))
    for t in range(HORIZON-1,-1,-1):
        value[t]=np.minimum(value[t+1]+stay[t],(costs[:,t]+value[t+steps,ends]).min(0))+abs(lanes-2)*.004

    lane=int(np.clip(round(position),-2,2))+2
    first=min(HORIZON-1,round((wait+DELAY[car==UFO])/TICK))
    ban_side,ban_wait=ban
    ban_first=min(HORIZON-1,round((max(wait,ban_wait)+DELAY[car==UFO])/TICK))
    starts=np.where((sides==ban_side)&(ban_first>first),ban_first,first)
    # 若某方向处于同向滑停等待，需先计入等待期间停留在当前道的代价
    wait_cost=np.array([stay[first:s,lane].sum() if s>first else 0.0 for s in starts])
    # 偏在一侧时往那边换更近
    moves=wait_cost+costs[np.arange(len(sides)),starts,lane]+value[starts+steps[:,0],ends[:,lane]]-(position+2-lane)*np.sign(ends[:,lane]-lane)
    best=moves.argmin()
    stay_cost=stay[first,lane]+value[first+1,lane]
    if stay_cost<=moves[best]:
        if car!=UFO and abs(lane-2-position)>=.31:
            # 回中微调会占用按键冷却；若会耽误接下来的紧迫变道则保持等待不按键
            c_step=int(np.ceil((hold_time(abs(lane-2-position),car)+.095)/TICK))
            end_c=min(HORIZON,first+c_step)
            if stay[first:end_c,lane].sum()+value[end_c,lane]>stay_cost+5:
                return float(position)
        return lane-2
    # 选中的是当前仍被滑停禁止的方向时先等待
    if starts[best]>first:
        return float(position)
    return int(ends[best,lane])-2


def steer(error,car):
    if abs(error)<.31:
        return None
    duration=.065 if car==UFO else hold_time(abs(error),car)
    return ("a" if error<0 else "d",float(duration))


def hud(track):
    # HUD 左上速度单位与右上「分数」两处亮字同时可见。
    return ((track[65:112,875:983,1]>190).sum()>600 and
            (track[73:153,43:176,1]>190).sum()>1350)


def speed(trail,shown):
    """每秒真实路程（与车速一致）。仪表车速滞后半秒以上，变紫和恢复时以最近路程增速为准。"""
    if len(trail)>3 and trail[-1][0]-trail[0][0]>.18:
        at,dist=np.array(trail).T
        real=np.polyfit(at-at[0],dist,1)[0]
        if abs(real/shown-1)>.15:
            # 撞刺后分数停住，不能当成车速为零
            return max(float(real),140.0)
    return shown


def unround(kmh):
    """分数每 0.05 秒加 floor(车速/20)，按车速还原取整损失。"""
    q=max(kmh,140)/20
    return q/np.floor(q+.06)


def read_score(raw,score,dt,pending):
    """解析单调递增的局内分数。拒绝坏读数不覆写基准，支持前缀噪点与十万分以上。"""
    matched=re.search(r"[0-9]+$",raw)
    if not matched:
        return None,pending
    digits=matched.group(0)
    # 同时尝试完整数字串（支持跨十万）和末五位（滤掉左侧误拼前缀），优先选增量合理的
    cands=[int(digits[-5:])]
    if len(digits)>5:
        cands.insert(0,int(digits))
    cap=max(400,950*max(dt,.05))
    if score==0 and pending is not None:
        for val in cands:
            if 0<=val-pending<400:
                return val,None
    for val in cands:
        if 0<=val-score<=cap:
            return val,None
    # 尚未建立正基准时才记录候选（比如从高分中途接入），已有基准后坏读数绝不覆写
    if score==0:
        return None,cands[-1]
    return None,pending


def drive(g,r,plan,trace=None,log=None):
    start=monotonic()
    frames=0
    last_seen=start
    ready=start
    next_ocr=start
    next_read=start
    kmh=CRUISE
    score,dist,read_at=0,0.0,start
    pending=None
    trail=deque()
    pace=float(CRUISE)
    mode=plan.mode
    job=None
    lane=0
    last_key=None
    settle_until=start
    violet_from=None
    shield=start
    sight=Sight(plan.car)
    ahead=Ahead()
    def press_key(key,duration):
        g.key(key,duration)
        return monotonic()
    with ThreadPoolExecutor(max_workers=1) as worker:
        while monotonic()-start<360:
            track=g.frame((450, 0, 1470, 1080))
            now=monotonic()
            if not hud(track):
                if now>next_ocr:
                    next_ocr=now+.25
                    if r.line(track,(176,588,338,652))=="本轮得分":
                        score=r.line(track,(334,592,506,650))
                        emit=log if log is not None else (lambda msg: print(msg,flush=True))
                        emit(tr("结算 {score} 分，平均 {fps:.1f} 帧/秒",score=score,fps=frames/(now-start)))
                        if job:
                            job.result()
                        return score
                if now-last_seen>7:
                    raise Stop(tr("赛道和结算均未识别，停止输入"))
                continue
            last_seen=now
            frames+=1
            val,pending=read_score(r.line(track,(795,105,975,165)),score,now-read_at,pending)
            if val is not None:
                if val!=score:
                    dist+=(val-score)*unround(kmh)
                    score,read_at=val,now
                trail.append((now,dist))
            while trail and trail[0][0]<now-.35:
                trail.popleft()
            if now>next_read:
                next_read=now+.2
                text=r.line(track,(45,92,185,155))
                # 数字滚动时偶尔读错，车速只会在这个范围内
                if text.isdecimal() and 100<int(text)<800:
                    kmh=int(text)
            pace=speed(trail,float(kmh))
            if mode=="零道具" and score>=QUIT_SCORE:
                mode="撞刺"
            # 换道动画期间船体位置不能当车道基准
            found=sight.see(track,lane if now>ready else None)
            if not sight.violet:
                violet_from=None
            elif violet_from is None:
                violet_from=now
            elif kmh>405:
                shield=violet_from+INVINCIBLE
            pos=lane if plan.car==UFO else sight.lane
            items=ahead.update(found,now,dist+(now-read_at)*pace,pace,pos)
            if job and job.done():
                done_at=job.result()
                job=None
                if plan.car!=UFO:
                    # 非飞碟车靠视觉车位闭环，按真实松键时刻起算同向滑停期
                    settle_until=done_at+SETTLE
            cur=monotonic()
            press=max(cur,ready)
            ban=(0,0.0)
            if plan.car!=UFO and last_key and settle_until>cur:
                ban=(1 if last_key=="d" else -1,settle_until-now)
            aim=target(pos,items,mode,plan.car,press-now,CONTACT/pace,shield-now,ban)
            action=None
            if not job and cur>=ready and now-start>5:
                cand=steer(aim-pos,plan.car)
                if cand and (plan.car==UFO or cand[0]!=last_key or cur>=settle_until):
                    action=cand
                    ready=cur+action[1]+(GAP if plan.car==UFO else .095)
                    job=worker.submit(press_key,*action)
                    last_key=action[0]
                    if plan.car==UFO:
                        lane+=1 if action[0]=="d" else -1
            if trace:
                trace(track,now-start,pos,aim,items,action)
    raise Stop(tr("单局超过 6 分钟"))

"""The course is built from fixed segments. Once a segment is recognized, the lane and position of
everything in it are known. Positions are real distances in units of speed × seconds.
"""
import numpy as np

# Derived by matching objects across 31 recorded runs and aligning them by real distance (with score
# rounding undone). Each line is a relative distance and the five lanes, left to right
SEGMENTS={
    "斜排刺": """0 刺....  69 ..钟..  180 .刺...  250 ..钟..  360 ..刺..  428 ...钟.  536 ...刺.  607 ....钟
        712 ....刺  781 ...钟.  895 ...刺刺  939 油....  1069 .刺刺..  1137 ....油""",
    "双慢夹油": """0 ..钟..  183 .钟...  362 ...钟.  535 慢.油.慢  716 慢.油.慢  808 ..钟..  988 .钟...  1168 ...钟.""",
    "刺慢换边": """0 刺慢..钟  264 钟..慢刺  416 .油...  538 刺慢..钟  688 ...油.  792 ...钟.  892 刺慢..钟""",
    "刺阵": """0 刺...钟  52 .刺..油  245 钟...刺  282 .刺...  319 ..刺..  374 钟....  443 ..刺..  516 ...刺.  532 钟....
        607 .刺...  643 ..刺..  769 ...刺.  783 .钟...  926 .刺...  950 ....油  1138 ..刺刺.""",
    "双刺换边": """0 刺刺..钟  268 钟..刺刺  462 .油...  749 ..油..  800 刺.钟.刺  903 ..钟..""",
    "慢后刺阵": """0 .慢.慢.  77 ..钟..  181 油...油  284 慢...慢  328 ...刺.  384 ..刺..  398 钟....  497 ....刺
        600 刺....  614 ..钟..  726 .刺...  870 ....刺  918 ..刺..  998 刺....  1019 ...钟.  1140 .油.油.""",
    "慢牌蛇形": """0 慢....  108 ..钟..  194 ..慢..  339 ....钟  425 ....慢  524 钟....  599 慢....  736 ....油
        884 油..慢慢  1053 .刺刺刺.  1193 钟...钟""",
    "刺夹油": """0 ..刺油刺  207 ..钟..  345 ...钟.  466 ....钟  633 刺油刺..  820 ..钟..  992 ...钟.  1093 .慢.慢.
        1129 ..慢..""",
    "三连刺阵": """0 .油油油.  153 .慢慢慢.  367 .钟钟钟.  627 .刺刺刺.  800 刺刺刺..  979 ..刺刺刺""",
    "交错刺": """0 .刺...  85 ...刺.  185 .刺...  205 ....油  343 ...刺.  362 油....  521 刺.油.刺
        697 ..钟..  802 .钟...  900 钟....  1047 ...钟.  1186 ..钟..""",
    "油墙": """0 油油油油油  22 油油油油油  44 油油油油油  206 ..钟..  369 钟....  517 .钟...  658 ...钟.  813 ....钟
        1007 .钟钟钟.  1233 .钟钟钟.""",
    "两面墙": """0 刺刺刺刺.  349 .刺刺刺刺  700 刺刺慢.油  875 慢油.刺刺  1075 ..钟..""",
    "密刺": """0 .油.慢.  114 ....刺  169 刺....  205 ..刺..  365 ....刺  392 ..刺..  432 刺....  610 ....钟  646 .刺刺刺.
        990 .刺...  1008 ..刺..  1026 ...刺.  1044 ....刺  1275 ...刺.  1292 ..刺..  1310 .刺...  1328 刺...钟""",
    "刺慢交错": """0 .刺...  27 ...慢慢  176 .慢慢..  327 .刺.刺.  342 ..钟..  552 钟...钟  639 ..钟..  895 ...油.  1080 .油...""",
    "斜刺夹油": """0 刺.钟..  220 ..刺..  343 ....钟  415 ...刺.  520 钟....  545 ....刺  715 .刺.刺.  785 钟....
        902 ..油..  1036 钟....  1156 ..刺油刺""",
    "慢钟刺阵": """0 刺....  200 ....刺  330 慢钟慢..  478 ..油..  635 ..慢钟慢  740 ..油..  981 刺..刺刺  1172 .刺..刺""",
    "乱刺阵": """0 ...刺.  56 .刺...  162 ...刺.  281 ....油  314 .刺...  422 .钟.刺.  503 刺....  538 ....刺
        791 ....钟  835 .刺...  905 .刺..刺  1094 ...刺.  1178 刺....  1236 ....刺  1334 .刺...""",
    "厚刺墙": """0 刺刺刺..  75 刺刺刺..  150 刺刺刺..  485 ..刺刺刺  560 ..刺刺刺  635 ..刺刺刺
        810 .刺刺刺.  880 .刺刺刺.  950 .刺刺刺.  1065 ..刺刺刺  1145 ..刺刺刺  1225 ..刺刺刺""",
    "双刺慢墙": """0 ..刺油刺  418 刺...刺  642 ..钟..  841 .刺刺刺.  1036 慢....  1184 ....慢  1309 刺慢.慢刺""",
    "三刺慢油": """0 刺刺刺..  403 ..刺刺刺  762 刺.钟.刺  789 ..钟..  1068 钟.刺.钟  1248 .慢油慢.""",
    "刺油四慢": """0 刺油刺..  385 ..刺油刺  590 ..钟..  700 钟....  805 ..钟..  910 ...钟.  1210 慢慢钟慢慢""",
    "中三刺墙": """0 .刺刺刺.  160 ..钟..  326 .刺刺刺.  488 ..钟..  649 .刺刺刺.  790 ..慢..  911 .刺刺刺.  1112 ..钟..  1237 .刺刺刺.""",
    "交替三刺": """0 刺刺刺..  196 ..刺刺刺  392 刺刺刺钟.  588 ..刺刺刺  775 刺刺刺..  960 ..刺刺刺  1158 刺刺刺钟.""",
}


def parse(text):
    words=text.split()
    return [(kind,lane-2,float(mile)) for mile,row in zip(words[::2],words[1::2])
            for lane,kind in enumerate(row) if kind!="."]


class Course:
    """Compare the objects seen so far with the segments and confirm them one by one."""
    def __init__(self,segments=SEGMENTS):
        self.parts=[]
        for name,text in segments.items():
            kinds,lanes,miles=zip(*parse(text))
            self.parts.append((name,np.array(kinds),np.array(lanes),np.array(miles)))
        # Where the last segment already passed ends, and the segment confirmed a moment ago
        self.passed=0.0
        self.known=[]

    def locate(self,seen,mile,pace):
        """seen: [(kind, fractional lane, distance, confidence)]. Return the confirmed segments in
        order as [(segment name, start)].
        """
        known=[]
        floor=self.passed
        while True:
            rest=[o for o in seen if o[2]>floor+60]
            if len(rest)<3:
                break
            found=self.match(rest,mile,pace,floor)
            if not found:
                break
            known.append(found[:2])
            floor=found[1]+found[2]
            if floor<mile-60:
                self.passed=floor
        self.known=known
        return known

    def match(self,seen,mile,pace,floor):
        kinds,lanes,miles,trust=(np.array(v) for v in zip(*seen))
        # The farther away, the less accurate the distance
        loose=38+.12*np.maximum(miles-mile,0)
        ranks=[]
        for name,k,l,m in self.parts:
            same=(kinds[:,None]==k)&(np.abs(lanes[:,None]-l)<.8)
            i,j=np.nonzero(same)
            starts=miles[i]-m[j]
            starts=starts[(starts>floor+100)&(starts+m[-1]>mile-100)]
            if not len(starts):
                continue
            near=same&(np.abs(miles[:,None]-starts[:,None,None]-m)<loose[:,None])
            got=(near*trust[:,None]).max(1)
            match=near.any(2)
            alien=~match&(miles>starts[:,None]-120)&(miles<starts[:,None]+m[-1]+150)
            # Close enough that it should be visible by now
            due=(starts[:,None]+m<mile+.6*pace)&(starts[:,None]+m>miles.min()-40)
            # Stacked rows can match the same object, so count both sides and use the smaller
            score=np.minimum(got.sum(1),match@trust)-alien@trust-.4*(due*(1-got)).sum(1)
            # A confirmed segment is not overturned by one or two misread frames
            for title,start in self.known:
                if title==name:
                    score+=1.5*(np.abs(starts-start)<80)
            best=score.argmax()
            hit=near[best]
            a,b=np.nonzero(hit)
            weight=trust[a]/(40+np.abs(miles[a]-mile))
            shift=((miles[a]-starts[best]-m[b])*weight).sum()/weight.sum()
            at=starts[best]+shift
            ranks.append((score[best],name,at,m[-1]))
            # Start clusters of the same self-similar segment must compete too, to avoid confirming
            # a shifted match
            other=np.abs(starts-at)>80
            if other.any():
                ranks.append((score[other].max(),name,starts[other][score[other].argmax()],m[-1]))
        ranks.sort(reverse=True)
        if ranks and ranks[0][0]>2.5 and (len(ranks)<2 or ranks[0][0]-ranks[1][0]>1.2):
            return ranks[0][1:]

    def extent(self,known):
        return [(start,start+m[-1]) for name,start in known for title,_,_,m in self.parts if title==name]

    def objects(self,known):
        """All objects in the confirmed segments: [(kind, lane, distance)]."""
        return [(kind,int(lane),start+mile) for name,start in known
                for title,k,l,m in self.parts if title==name for kind,lane,mile in zip(k,l,m)]

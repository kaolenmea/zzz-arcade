"""以将要到达的格心为起点，选择下一步的方向。"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import replace

import cv2
import numpy as np

from .board import COLS, DIRECTIONS, ROWS, Cell, View, advance

_NEIGHBORS = {
    (x, y): {
        key: (x + dx, y + dy)
        for key, (dx, dy) in DIRECTIONS.items()
        if 0 <= x + dx < COLS and 0 <= y + dy < ROWS
    }
    for x in range(COLS)
    for y in range(ROWS)
}


def _distance(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _targets(view: View, mode: str) -> dict[Cell, int]:
    if mode == "缩短":
        return {advance(enemy.next_cell, enemy.key, n): n for enemy in view.heads for n in range(1, 5)}
    if mode == "常规":
        targets = dict.fromkeys(view.beans, 0)
        for cell, item in view.items.items():
            targets[cell] = -8 if item in {"宝石", "星星"} else -3
        return targets
    return {}


def _cost(start: Cell, blocked: set[Cell], targets: dict[Cell, int]) -> int:
    """广度优先搜索到最近目标的步数，道具可以适当绕路。"""
    if not targets:
        return 0
    queue = deque([(start, 0)])
    seen = blocked | {start}
    best = COLS * ROWS
    while queue:
        cell, steps = queue.popleft()
        if steps >= best + 8:
            break
        if cell in targets:
            best = min(best, steps + targets[cell])
        for nxt in _NEIGHBORS[cell].values():
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, steps + 1))
    return best


def _flood(origin: Cell, blocked: set[Cell], tail: Cell | None) -> tuple[int, bool]:
    """从 origin 洪水填充，返回 (可达空地格数, 是否能连通到蛇尾邻格)。"""
    if origin in blocked:
        return 0, False
    tail_adj = set(_NEIGHBORS[tail].values()) if tail is not None and tail in _NEIGHBORS else set()
    queue = deque([origin])
    seen = {origin}
    reaches_tail = origin in tail_adj or (tail is not None and origin == tail)
    while queue:
        cell = queue.popleft()
        for nxt in _NEIGHBORS[cell].values():
            if nxt in seen or nxt in blocked:
                continue
            seen.add(nxt)
            if not reaches_tail and nxt in tail_adj:
                reaches_tail = True
            queue.append(nxt)
    return len(seen), reaches_tail


def _bfs_distance(origin: Cell, blocked: set[Cell], goals: set[Cell]) -> int | None:
    """求从 origin 到 goals 任一格的最短步数，不可达返回 None。"""
    if origin in blocked or not goals:
        return None
    if origin in goals:
        return 0
    queue = deque([(origin, 0)])
    seen = {origin}
    while queue:
        cell, steps = queue.popleft()
        for nxt in _NEIGHBORS[cell].values():
            if nxt in seen or nxt in blocked:
                continue
            if nxt in goals:
                return steps + 1
            seen.add(nxt)
            queue.append((nxt, steps + 1))
    return None


def _runway(cell: Cell, key: str, blocked: set[Cell], limit: int = 4) -> int:
    """计算从 cell 沿 key 方向连续可直行的安全格数。"""
    steps = 0
    for n in range(1, limit + 1):
        ahead = advance(cell, key, n)
        if ahead not in _NEIGHBORS or ahead in blocked:
            break
        steps += 1
    return steps


def _eat_chain_risk(
    cell: Cell,
    key: str,
    avoid: set[Cell],
    edibles: set[Cell],
    fast: bool,
    *,
    allow_wall_at_2: bool = False,
    need: int | None = None,
    edist: dict[Cell, int] | None = None,
) -> tuple[int, float]:
    """评估吃豆/道具后沿 key 方向直行盲区是否会撞上静态障碍或迎面拐入的敌蛇（最多前瞻 5 格）。"""
    base_need = 3 if fast else 2
    remaining = base_need if need is None else need
    chained = False
    for n in range(1, 6):
        ahead = advance(cell, key, n)
        out_of_bounds = ahead not in _NEIGHBORS
        enemy_intercept = edist is not None and edist.get(ahead, 999) <= n + 2
        if out_of_bounds or ahead in avoid or enemy_intercept:
            if n == 1:
                return 9, 0.0
            if allow_wall_at_2 and out_of_bounds and not fast and not chained and n >= 2:
                return 0, 1.5
            if fast or chained or n == 2 or enemy_intercept:
                return 6, 0.0
            return 4, 0.0
        if ahead in edibles:
            chained = True
            remaining = base_need
        else:
            remaining -= 1
            if remaining <= 0:
                tight = advance(cell, key, n + 1) not in _NEIGHBORS or advance(cell, key, n + 1) in avoid
                return 0, (1.2 if tight else 0.0)
    return 0, 0.0


def _enemy_dist_map(view: View, blocked: set[Cell]) -> dict[Cell, int]:
    """多源 BFS 计算所有敌蛇头到达场上各格的最短步数，用于先手领地与盲区截杀预判。"""
    if not view.heads:
        return {}
    edist: dict[Cell, int] = {}
    queue: deque[Cell] = deque()
    for enemy in view.heads:
        ec = enemy.next_cell
        if ec in _NEIGHBORS and ec not in edist:
            edist[ec] = 0
            queue.append(ec)
    while queue:
        cell = queue.popleft()
        d = edist[cell]
        for nxt in _NEIGHBORS[cell].values():
            if nxt not in edist and nxt not in blocked:
                edist[nxt] = d + 1
                queue.append(nxt)
    return edist


def _voronoi_area(origin: Cell, blocked: set[Cell], edist: dict[Cell, int]) -> int:
    """计算从 origin 出发能够比任意敌蛇头更早到达的先手可控领地格数。"""
    if origin in blocked:
        return 0
    if edist and edist.get(origin, 999) <= 2:
        return 0
    queue = deque([(origin, 1)])
    seen = {origin}
    while queue:
        cell, d = queue.popleft()
        for nxt in _NEIGHBORS[cell].values():
            if nxt in seen or nxt in blocked:
                continue
            if d + 1 < edist.get(nxt, 999):
                seen.add(nxt)
                queue.append((nxt, d + 1))
    return len(seen)


def _nearby_space(cell: Cell, blocked: set[Cell], edist: dict[Cell, int]) -> int:
    """看未来五步能先于敌蛇走到的空格，防止远端大片空地掩盖眼前的狭道。"""
    seen = {cell}
    front = [cell]
    for step in range(2, 7):
        layer = []
        for cur in front:
            for nxt in _NEIGHBORS[cur].values():
                if nxt not in seen and nxt not in blocked and step < edist.get(nxt, 999):
                    layer.append(nxt)
                    seen.add(nxt)
        front = layer
    return len(seen)


def _room_distance(blocked: set[Cell]) -> dict[Cell, int]:
    """从能容下五乘五空地的格心反向搜索，到开阔区的距离包含绕过蛇身的路程。"""
    mask = np.ones((ROWS, COLS), np.uint8)
    for x, y in blocked:
        if 0 <= x < COLS and 0 <= y < ROWS:
            mask[y, x] = 0
    clear = cv2.erode(mask, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    ys, xs = np.nonzero(clear)
    dist = dict.fromkeys(zip(xs.tolist(), ys.tolist()), 0)
    queue = deque(dist)
    while queue:
        cell = queue.popleft()
        for nxt in _NEIGHBORS[cell].values():
            if nxt not in blocked and nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    return dist


def _enemy_danger(view: View) -> tuple[set[Cell], set[Cell]]:
    """分层计算敌蛇头威胁格：danger1 为下 0–2 步直行及即时侧转，danger2 为前 2–4 步及外围侧转。"""
    danger1: set[Cell] = set()
    danger2: set[Cell] = set()
    for enemy in view.heads:
        e0 = enemy.next_cell
        behind = advance(e0, enemy.key, -1)
        if e0 in _NEIGHBORS:
            danger1.add(e0)
            for nb in _NEIGHBORS[e0].values():
                if nb != behind:
                    danger1.add(nb)
        e1 = advance(e0, enemy.key, 1)
        if e1 in _NEIGHBORS:
            danger1.add(e1)
            for nb in _NEIGHBORS[e1].values():
                if nb != e0:
                    danger2.add(nb)
        e2 = advance(e0, enemy.key, 2)
        if e2 in _NEIGHBORS:
            danger1.add(e2)
            for nb in _NEIGHBORS[e2].values():
                if nb != e1:
                    danger2.add(nb)
        for n in (3, 4):
            en = advance(e0, enemy.key, n)
            if en in _NEIGHBORS:
                danger2.add(en)
    return danger1, danger2


def _normal_targets(view: View, body_len: int) -> dict[Cell, int]:
    """常规模式优先宝石、星星和密集魔豆，在有安全直道时才考虑绿箭头。"""
    targets: dict[Cell, int] = {}
    beans = view.beans
    for cell in beans:
        nearby = sum(1 for other in beans if other != cell and _distance(cell, other) <= 3)
        targets[cell] = -3 * min(5, nearby)
    for cell, item in view.items.items():
        if item == "清场球":
            targets[cell] = -42
        elif item == "宝石":
            targets[cell] = -30
        elif item == "星星":
            targets[cell] = -24
        elif item == "绿箭头" and body_len < 20:
            targets[cell] = 10
    return targets


def _path(parent: dict[Cell, Cell], start: Cell, goal: Cell) -> list[Cell]:
    path = []
    while goal != start:
        path.append(goal)
        goal = parent[goal]
    return path[::-1]


def _stage_path(start: Cell, blocked: set[Cell], entries: set[Cell]) -> list[Cell] | None:
    """绕开食物，先到达能沿安全方向进食的前置格。"""
    parent: dict[Cell, Cell] = {}
    queue = deque([start])
    seen = blocked | {start}
    while queue:
        cell = queue.popleft()
        for nxt in _NEIGHBORS[cell].values():
            if nxt in seen:
                continue
            seen.add(nxt)
            parent[nxt] = cell
            if nxt in entries:
                return _path(parent, start, nxt)
            queue.append(nxt)
    return None


def _corner_exit(target: Cell, pre: Cell) -> str:
    """角落只有两条边，一条进，另一条出。"""
    return next(k for k, c in _NEIGHBORS[target].items() if c != pre)


def _pick_safe_target(
    view: View,
    start: Cell,
    hard_blocked: set[Cell],
    danger1: set[Cell],
    danger2: set[Cell],
    targets: dict[Cell, int],
    trail: Sequence[Cell],
    body_len: int,
    fast: bool,
) -> tuple[Cell | None, Cell | None]:
    """寻找具备安全进场方向、吃完后不会自困且远离敌蛇围堵的最优目标，必要时先绕到侧向进场前置格。"""
    if not targets:
        return None, None
    avoid = hard_blocked | danger1
    eat_avoid = avoid | danger2
    parent: dict[Cell, Cell] = {}
    dist: dict[Cell, int] = {start: 0}
    queue = deque([start])
    found: list[tuple[int, int, Cell]] = []
    while queue:
        cell = queue.popleft()
        d = dist[cell]
        for nxt in _NEIGHBORS[cell].values():
            if nxt in dist or nxt in avoid:
                continue
            dist[nxt] = d + 1
            parent[nxt] = cell
            if nxt in targets:
                found.append((d + 1 + targets[nxt], d + 1, nxt))
            queue.append(nxt)
    if not found:
        return None, None
    found.sort()
    has_trail = len(trail) >= 3 and trail[-1] != start
    edibles = view.beans | view.items.keys()
    for _, t_dist, target in found[:12]:
        # 只避开敌蛇头近在咫尺或正对准冲过来的目标，不因远处敌蛇放弃食物
        if target in danger2 and t_dist <= 4:
            continue
        if view.heads:
            e_dist = min(_distance(target, e.next_cell) for e in view.heads)
            if e_dist <= 1 or (e_dist <= 2 and t_dist <= 6):
                continue
        # 道具/豆子若已被多节敌蛇团团围住，不冒险钻敌蛇堆以免对撞暴跌长度
        if sum(1 for e in view.enemies if _distance(target, e) <= 1) >= 2:
            continue
        # 必须存在至少一个进场方向吃完 target 后前方盲区安全，否则放弃死角豆避免墙边绕圈
        is_gem = view.items.get(target) == "宝石"
        is_star = view.items.get(target) == "星星"
        # 2×2 星星触碰任一格即整颗消失，不按多格连豆叠加盲区；且其前置格允许贴墙自由度 >= 2
        check_edibles = (
            edibles - {c for c, k in view.items.items() if k == "星星"}
            if is_star
            else edibles
        )
        arrow = view.items.get(target) == "绿箭头"
        corner = len(_NEIGHBORS[target]) == 2
        safe_entries: set[Cell] = set()
        for k in DIRECTIONS:
            pre = advance(target, k, -1)
            if pre not in _NEIGHBORS or (pre != start and pre in eat_avoid):
                continue
            # 上一格是合法入口，不能因为玩家走近而否决刚选好的前置格。
            # 进食前还需保留一条退路，避免在尖刺旁被迫拐进目标。
            if pre != start and sum(
                nb == start or nb not in avoid for nb in _NEIGHBORS[pre].values()
            ) < min(3, len(_NEIGHBORS[pre])):
                continue
            if corner:
                # 到角落的转向要在吃到之前排队，不能刚吃完另一颗或仍在高速接近。
                if pre in edibles or (fast and t_dist <= 2):
                    continue
                out = _corner_exit(target, pre)
                if (
                    advance(target, out) in check_edibles
                    or _runway(target, out, eat_avoid) < 3
                    or _eat_chain_risk(target, out, eat_avoid, check_edibles, False)[0]
                ):
                    continue
            elif arrow:
                if (
                    _runway(target, k, eat_avoid) < 3
                    or _eat_chain_risk(target, k, eat_avoid, edibles, True)[0]
                ):
                    continue
            elif _eat_chain_risk(target, k, avoid, check_edibles, False, allow_wall_at_2=is_gem)[0]:
                continue
            safe_entries.add(pre)
        if not safe_entries:
            continue
        goal = target
        if parent[target] in safe_entries:
            path = _path(parent, start, target)
        else:
            stage = _stage_path(start, avoid | {target}, safe_entries)
            if stage is None:
                continue
            goal = stage[-1]
            path = stage + [target]
        # 用真正要走的路线模拟增尾。不能先把出口堵死，再从另一面进食。
        pre = path[-2] if len(path) > 1 else start
        out = _corner_exit(target, pre) if corner else next(
            k for k in DIRECTIONS if advance(pre, k) == target
        )
        if advance(target, out) in path:
            continue
        if has_trail:
            # 计入路径上全部豆子/宝石增长并多留 2 格安全余量：
            # 1) 静态上（仅自身+静态障碍）严格要求可追尾，绝不自己打死结；
            # 2) 动态上若仅因移动敌蛇暂时阻断尾巴，仅在当前侧有大片开阔空地（>= max(4*len, 180)）时才允许继续吃豆。
            grow = sum(5 if view.items.get(c) == "宝石" else 1 for c in path if c in edibles) + 2
            virt = list(reversed(path)) + list(trail)
            virt = virt[: len(trail) + grow]
            static_blocked = set(virt[1:-1]) | view.obstacles
            s_area, s_tail = _flood(target, static_blocked, virt[-1])
            if not s_tail or s_area < len(virt) + 10:
                continue
            v_area, v_tail = _flood(target, static_blocked | view.enemies, virt[-1])
            if (not v_tail and v_area < max(len(virt) * 4, 180)) or v_area < len(virt) + 10:
                continue
        else:
            v_area, _ = _flood(target, hard_blocked | set(path[:-1]), None)
            if v_area < body_len + 10:
                continue
        return goal, path[0]
    return None, None


def _choose_normal(
    view: View, trail: Sequence[Cell], fast: bool, just_ate: bool, hunt: bool,
) -> str:
    start, forward = view.head.next_cell, view.head.key
    prey = view.enemies if hunt else set()
    if hunt:
        view = replace(view, enemies=set(), heads=[])
    body_len = max(len(view.body), len(trail), 1)
    hard_blocked = view.body | view.enemies | view.obstacles | {start, advance(start, forward, -1)}
    options = {key: cell for key, cell in _NEIGHBORS[start].items() if cell not in hard_blocked}
    if not options:
        return forward
    if len(options) == 1:
        return next(iter(options))

    tail = trail[-1] if len(trail) >= 3 and trail[-1] != start else None
    tail_goals = set(_NEIGHBORS[tail].values()) - hard_blocked if tail is not None and tail in _NEIGHBORS else set()
    danger1, danger2 = _enemy_danger(view)
    edist = _enemy_dist_map(view, hard_blocked)
    edibles = view.beans | view.items.keys()
    targets = _normal_targets(view, body_len)
    # 彩虹前段主动穿越敌蛇，优先击杀敌蛇触发连杀与满地魔豆。
    if hunt:
        targets.update(dict.fromkeys(prey, -18))
    safe_target, safe_step = _pick_safe_target(
        view, start, hard_blocked, danger1, danger2, targets, trail, body_len, fast
    )
    avoid = hard_blocked | danger1
    eat_avoid = avoid | danger2
    # 用 avoid（仅硬阻挡+danger1）算开阔区距离，避免仅落入 danger2 的宽敞退路被误判为死胡同。
    room = _room_distance(avoid) if body_len >= 15 and edist else {}
    target_margin = (
        min(safe_target[0], safe_target[1], COLS - 1 - safe_target[0], ROWS - 1 - safe_target[1])
        if safe_target is not None
        else 99
    )

    def score(key: str) -> tuple[int, int, int, float]:
        cell = options[key]
        area, tail_ok = _flood(cell, hard_blocked, tail)
        safe_area, safe_tail_ok = _flood(cell, avoid, tail) if cell not in danger1 else (0, False)
        vor_area = _voronoi_area(cell, hard_blocked, edist) if edist else safe_area
        # 仅在面对真正大片开阔空地（>= 280 格且 >= 8 倍蛇身）时才豁免敌蛇临时隔断蛇尾，防止自困盘砖
        open_room = max(body_len * 8, 280)
        has_room = area >= body_len + 6
        reach_ok = (tail_ok or area >= open_room) if tail is not None else has_room
        safe_reach_ok = (
            (safe_tail_ok or safe_area >= open_room)
            if tail is not None
            else (safe_area >= body_len + 6)
        )
        vor_ok = (not edist) or vor_area >= min(body_len + 4, 24)
        if safe_reach_ok and safe_area >= body_len + 4 and vor_ok:
            survive = 3
        elif reach_ok and has_room:
            survive = 2
        elif reach_ok or has_room:
            survive = 1
        else:
            survive = 0
        # 已陷入狭小口袋时优先选面积最大的出口拖延时间
        escape_area = min(area, body_len + 12) if survive == 0 else 0

        risk = 0
        if cell in danger1:
            risk += 14
        elif cell in danger2:
            risk += 5
        if edist:
            # 敌蛇即将封死出口、导致我方先手可控领地严重萎缩时提前避让
            if vor_area < 12:
                risk += 12
            elif vor_area < min(body_len + 8, 36):
                risk += 7
        head_gap = COLS
        if view.heads:
            head_gap = min(_distance(cell, e.next_cell) for e in view.heads)
            if head_gap <= 2:
                risk += (3 - head_gap) * 3
        body_gap = COLS
        if view.enemies:
            body_gap = min(_distance(cell, e) for e in view.enemies)
            if body_gap <= 1:
                risk += 1
        enemy_adj = sum(1 for nb in _NEIGHBORS[cell].values() if nb in view.enemies)
        if enemy_adj >= 2:
            # 两侧都被敌蛇夹住的单格隧道极易被封死
            risk += 4
        # 周围 5×5 内敌蛇扎堆时产生斥力，避免主动钻入多蛇包夹混战区
        near_ene = sum(1 for e in view.enemies if abs(e[0] - cell[0]) <= 2 and abs(e[1] - cell[1]) <= 2)
        if near_ene >= 6 and cell != safe_target:
            risk += 2
        self_adj = sum(1 for nb in _NEIGHBORS[cell].values() if nb != start and nb in view.body)
        if self_adj >= 3:
            # 三面被自身蛇身包夹的死槽绝不可钻入
            risk += 8

        # 吃豆/吃道具（含连续多豆与刚吃完的弹字余波）会遮挡双眼，同时检查敌蛇是否会迎面拐入盲区
        eff_fast = fast or view.items.get(start) == "绿箭头" or view.items.get(cell) == "绿箭头"
        runway = _runway(cell, key, avoid, limit=4)
        eat_runway_penalty = 0.0
        # 2×2 星星触碰任一格即整颗消失，执行阶段与规划阶段一致，不把同颗星星其余格算成连豆叠加
        star_touch = view.items.get(start) == "星星" or view.items.get(cell) == "星星"
        check_edibles = (
            edibles - {c for c, k in view.items.items() if k == "星星"}
            if star_touch
            else edibles
        )
        if cell == safe_target and len(_NEIGHBORS[cell]) == 2 and not just_ate:
            # 已在规划时核实另一条边有足够直道；下一次格心决策会提交唯一的出角转向。
            runway = _runway(cell, _corner_exit(cell, start), eat_avoid)
        elif start in edibles or cell in edibles:
            chain_risk, eat_runway_penalty = _eat_chain_risk(
                cell,
                key,
                eat_avoid,
                check_edibles,
                eff_fast,
                allow_wall_at_2=(view.items.get(cell) == "宝石"),
                edist=edist,
            )
            risk += chain_risk
        elif just_ate:
            chain_risk, eat_runway_penalty = _eat_chain_risk(
                cell,
                key,
                eat_avoid,
                check_edibles,
                eff_fast,
                need=2 if eff_fast else 1,
                edist=edist,
            )
            risk += chain_risk
        if view.items.get(cell) == "绿箭头" and cell != safe_target:
            # 没有规划出安全直道时避免意外加速。
            risk += 3

        if safe_target is not None:
            d_goal = _bfs_distance(cell, avoid, {safe_target})
            if d_goal is None:
                d_goal = _bfs_distance(cell, hard_blocked, {safe_target})
                value = -float(d_goal if d_goal is not None else COLS * ROWS) - 20.0
            else:
                value = -float(d_goal) + (1.6 if cell == safe_step else 0.0)
        elif tail_goals:
            # 没有安全食物目标时保持能连通蛇尾的前提下大圈舒展巡航，不把蛇盘成紧球
            d_tail = _bfs_distance(cell, avoid, tail_goals)
            if d_tail is None:
                d_tail = _bfs_distance(cell, hard_blocked, tail_goals)
            x, y = cell
            margin = min(x, y, COLS - 1 - x, ROWS - 1 - y)
            value = (
                -0.08 * float(d_tail if d_tail is not None else COLS * ROWS)
                + 0.08 * min(safe_area, 300)
                + 1.5 * min(margin, 3)
                + 1.2 * (key == forward)
            )
        else:
            value = 0.1 * min(safe_area, 250)

        value -= eat_runway_penalty
        # 在敌头能封住通道之前就拉开距离，尤其不能贴墙抢一条需要迎着敌蛇走的路。
        if head_gap <= 5:
            value -= 1.8 * (6 - head_gap)

        # 顺直、留边距、避开单口窄道、避免把自身盘成实心块
        value += 0.35 * (key == forward)
        x, y = cell
        margin = min(x, y, COLS - 1 - x, ROWS - 1 - y)
        # 角落同时受两面墙约束，只有一个方向可以离开。
        corner = min(x, COLS - 1 - x) + min(y, ROWS - 1 - y)
        wall_entry = (
            cell == safe_step
            and safe_target is not None
            and target_margin <= 1
            and _distance(cell, safe_target) <= 3
            and head_gap > 4
            and body_gap > 2
        )
        if cell != safe_target and not wall_entry:
            value -= max(0, 5 - corner)
        if margin < 3 and head_gap <= 5:
            value -= (3 - margin) * (6 - head_gap)
        deg = sum(1 for nb in _NEIGHBORS[cell].values() if nb not in hard_blocked)
        if margin == 0 and cell != safe_target and not wall_entry:
            wall_pen = 4.5 if body_len >= 30 else 3.5
            open_pen = 2.4 if body_len >= 30 else 1.4
            value -= wall_pen if body_gap <= 6 else open_pen
            # 敌蛇在附近时切忌主动钻入贴墙死槽或贴边逃跑，否则极易被敌蛇顺墙封杀
            if head_gap <= 8 or body_gap <= 5:
                risk += 6 if deg <= 1 else 2
        elif margin == 1 and body_gap <= 4 and cell != safe_target:
            value -= 1.5
        elif margin >= 2:
            value += 0.3
        if runway == 0 and cell != safe_target and not wall_entry:
            value -= 2.0 if fast else 0.8
        if deg <= 1 and cell != safe_target and not wall_entry:
            value -= 1.5
        if self_adj >= 2 and cell != safe_target:
            value -= 3.5 * (self_adj - 1)
        wall_or_obs = sum(
            1
            for dx, dy in DIRECTIONS.values()
            if (x + dx, y + dy) not in _NEIGHBORS or (x + dx, y + dy) in view.obstacles
        )
        if enemy_adj >= 1 and wall_or_obs >= 1 and cell != safe_target:
            value -= 3.0
        value += 0.015 * min(safe_area, 200) + 0.03 * min(vor_area, 200)
        nearby = _nearby_space(cell, avoid, edist)
        value += (0.23 if safe_target is None else 0.12) * min(nearby, 40)
        min_nearby = 6 if wall_entry else (12 if body_len >= 15 else 10)
        if nearby < min_nearby and body_len >= 10:
            risk += min_nearby - nearby
        if room and not wall_entry and cell != safe_target:
            steps_out = room.get(cell, 12)
            value -= 1.5 * min(steps_out, 10)
            if head_gap <= 6 and steps_out > 4:
                risk += min(steps_out - 4, 6)
        # 已经被堵时宁可短暂退进小片空地，也不能迎面钻进下一格就会被占的出口。
        if cell in danger1 and head_gap <= 1:
            survive = -1
        return survive, escape_area, -risk, value

    return max(options, key=score)


def should_boost(view: View, key: str, *, trail: Sequence[Cell] = (), just_ate: bool = False) -> bool:
    """常规模式：仅在朝向远距食物、前方笔直畅通且远离敌蛇头时按住 J 赶路。"""
    start, forward = view.head.next_cell, view.head.key
    if key != forward or just_ate:
        return False
    body_len = max(len(view.body), len(trail), 1)
    targets = _normal_targets(view, body_len)
    if not targets:
        return False
    if any(_distance(start, e.next_cell) <= 4 for e in view.heads):
        return False
    edibles = view.beans | view.items.keys()
    # 提前 3 格松键回常速，保证抵达贴墙前置格及进食、转弯前均已彻底降速
    if start in edibles or any(advance(start, key, n) in edibles for n in (1, 2, 3)):
        return False
    hard_blocked = view.body | view.enemies | view.obstacles | {start, advance(start, forward, -1)}
    danger1, danger2 = _enemy_danger(view)
    if _runway(start, key, hard_blocked | danger1, limit=4) < 4:
        return False
    if _runway(start, key, hard_blocked | danger1 | danger2, limit=3) < 3:
        return False
    dx, dy = DIRECTIONS[key]
    best_t = min(targets, key=lambda t: _distance(start, t) + targets[t])
    if _distance(start, best_t) < 5:
        return False
    if (best_t[0] - start[0]) * dx + (best_t[1] - start[1]) * dy < 1:
        return False
    cur_step = advance(start, key, 1)
    tail = trail[-1] if len(trail) >= 3 and trail[-1] != start else None
    area, tail_ok = _flood(cur_step, hard_blocked | danger1, tail)
    return (tail_ok if tail is not None else area >= body_len + 12) and area >= body_len + 12


def choose(
    view: View,
    mode: str,
    *,
    trail: Sequence[Cell] = (),
    fast: bool = False,
    just_ate: bool = False,
    hunt: bool = False,
) -> str:
    if mode == "常规":
        return _choose_normal(view, trail, fast, just_ate, hunt)

    start, forward = view.head.next_cell, view.head.key
    blocked = view.body | view.enemies | view.obstacles | {start, advance(start, forward, -1)}
    options = {key: cell for key, cell in _NEIGHBORS[start].items() if cell not in blocked}
    if not options:
        return forward
    targets = _targets(view, mode)
    mask = np.zeros((ROWS, COLS), np.uint8)
    for x, y in blocked:
        if 0 <= x < COLS and 0 <= y < ROWS:
            mask[y, x] = 1
    danger = set()
    for enemy in view.heads:
        danger.update(advance(enemy.next_cell, enemy.key, n) for n in range(3))

    # 加速时提前避开敌蛇可能封闭的通道。洪水填充时给敌方预留一圈转向空间。
    safe = np.zeros_like(mask)
    if mode == "加速":
        for x, y in danger | view.enemies:
            if 0 <= x < COLS and 0 <= y < ROWS:
                safe[y, x] = 1
        safe = cv2.dilate(safe, np.ones((3, 3), np.uint8)) | mask

    def score(key: str) -> tuple[int, int, float]:
        cell = options[key]
        area = cv2.floodFill(mask.copy(), None, cell, 1)[0]
        available = min(area, 2 * len(view.body) + 12)
        risk = 0
        if mode != "缩短":
            gap = min((_distance(cell, e) for e in view.enemies), default=COLS)
            risk = 4 * (cell in danger) + max(0, 3 - gap)
        value = 0.25 * (key == forward) - _cost(cell, blocked, targets)
        if mode == "加速":
            if not safe[cell[1], cell[0]]:
                free = cv2.floodFill(safe.copy(), None, cell, 1)[0]
                value -= 0.5 * max(0, 45 - free)
            gap = min((_distance(cell, e) for e in danger), default=COLS)
            value -= 3 * max(0, 6 - gap)
        if mode == "加速" or not targets:
            # 加速局沿离墙两格的长直道巡航，保持短蛇，给转向留出余量。
            value += 4 * (key == forward)
            x, y = cell
            margin = min(x, y, COLS - x - 1, ROWS - y - 1)
            value += 1.5 * (margin in {1, 2})
            # 远处的敌蛇也会把靠墙的狭道封死。转入前检查前方局部的空地。
            x, y = advance(cell, key, 3)
            space = mask[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
            empty = space.size - cv2.countNonZero(space)
            value -= 0.4 * max(0, 45 - empty)
            value -= 8 * (cell in view.items or cell in view.beans)
        # 进食之后的弹字会短暂遮挡双眼，优先选择前方无需立即转向的路线。
        if mode != "缩短":
            for n in range(1, 3):
                ahead = advance(cell, key, n)
                if ahead not in _NEIGHBORS or ahead in blocked:
                    if mode == "加速" or not targets or start in targets:
                        value -= 9 - n
                    else:
                        value -= 0.3 * (3 - n)
                    break
        if mode == "缩短":
            value -= 25 * (cell in view.items or cell in view.beans)
        return available, -risk, value

    return max(options, key=score)

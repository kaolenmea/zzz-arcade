// 沿场地外圈的环。蛇刚好占满它时首尾只差一格，敌蛇、豆和道具都插不进来，只等场内的敌蛇自己撞死得分。
#pragma once
#include "world.h"
#include <vector>

struct Loop {
    std::vector<int> cells;      // 顺着走的方向排，空的表示没有环
    int16_t next[CELLS] = {};    // 每格的下一格，不在环上为 0

    void link() {
        std::memset(next, 0, sizeof next);
        for (size_t i = 0; i < cells.size(); ++i) next[cells[i]] = (int16_t)cells[(i + 1) % cells.size()];
    }
    void reverse() { std::reverse(cells.begin(), cells.end()); link(); }
    // 蛇身有几节是顺着环走过来的
    int along(const Snake& p) const {
        int n = 0;
        for (int i = 0; i + 1 < p.len; ++i) n += next[p.at(i + 1)] == p.at(i);
        return n;
    }
    // 场地最外一圈，遇到障碍往里绕
    void trace(const World& w) {
        std::vector<int> rim;
        for (int x = 0; x < COLS; ++x) rim.push_back(cell_of(x, 0));
        for (int y = 1; y < ROWS; ++y) rim.push_back(cell_of(COLS - 1, y));
        for (int x = COLS - 2; x >= 0; --x) rim.push_back(cell_of(x, ROWS - 1));
        for (int y = ROWS - 2; y > 0; --y) rim.push_back(cell_of(0, y));
        const int n = (int)rim.size();
        std::vector<char> bad(n);
        for (int i = 0; i < n; ++i) bad[i] = w.occ[rim[i]] == WALL;
        while (!detour(w, rim, bad)) {}
    }
    // 绕过断口。绕不过去时把断口扩大一些，返回 false 再试
    bool detour(const World& w, const std::vector<int>& rim, std::vector<char>& bad) {
        const int n = (int)rim.size();
        cells.clear();
        bool used[CELLS] = {};
        for (int c : rim) used[c] = true;
        // 断口两边的格子要从里侧进出，里侧走不通的也算断口
        for (bool more = true; more;) {
            more = false;
            for (int i = 0; i < n; ++i) if (!bad[i]) {
                bool a = bad[(i + n - 1) % n], b = bad[(i + 1) % n], inner = false;
                for (int d : DIRS) inner |= !used[rim[i] + d] && w.occ[rim[i] + d] != WALL;
                if ((a && b) || ((a || b) && !inner)) bad[i] = more = true;
            }
        }
        int first = -1;
        for (int i = 0; i < n && first < 0; ++i) if (!bad[i] && !bad[(i + 1) % n]) first = i;
        if (first < 0) return true;
        std::vector<int> out;
        for (int k = 0; k < n; ++k) {
            int i = (first + k) % n;
            if (bad[i]) continue;
            out.push_back(rim[i]);
            if (!bad[(i + 1) % n]) continue;
            int j = (i + 1) % n;
            while (bad[j]) j = (j + 1) % n;
            // 从断口这头找最短的路到那头
            int from[CELLS] = {}, q[CELLS], a = 0, b = 0, goal = rim[j];
            q[b++] = rim[i]; from[rim[i]] = -1;
            while (a < b && !from[goal]) {
                int c = q[a++];
                for (int d : DIRS) {
                    int e = c + d;
                    if (from[e] || w.occ[e] == WALL || (used[e] && e != goal)) continue;
                    from[e] = c; q[b++] = e;
                }
            }
            if (!from[goal]) { bad[i] = bad[j] = true; return false; }
            std::vector<int> path;
            for (int c = from[goal]; c != rim[i]; c = from[c]) path.push_back(c), used[c] = true;
            out.insert(out.end(), path.rbegin(), path.rend());
        }
        cells = out;
        return true;
    }
    // 在蛇头前方拐个小弯，把环加长到 need
    void stretch(const World& w, int need) {
        const Snake& p = w.p;
        size_t at = 0;
        for (size_t i = 0; i < cells.size(); ++i) if (cells[i] == p.head()) at = i;
        std::rotate(cells.begin(), cells.begin() + at, cells.end());
        bool on[CELLS] = {};
        for (int c : cells) on[c] = true;
        auto clear = [&](int c) { return !on[c] && w.occ[c] != WALL && w.occ[c] != SELF; };
        for (size_t i = 0; i + 1 < cells.size() && (int)cells.size() < need; ++i) {
            int a = cells[i], step = cells[i + 1] - a, side = std::abs(step) == 1 ? STRIDE : 1;
            for (int d : {side, -side}) if (clear(a + d) && clear(a + step + d)) {
                on[a + d] = on[a + step + d] = true;
                cells.insert(cells.begin() + i + 1, {a + d, a + step + d});
                i += 2;
                break;
            }
        }
        if ((int)cells.size() < need) cells.clear();
    }
    void update(const World& w) {
        const Snake& p = w.p;
        const int need = p.len + p.grow;
        bool broken = cells.empty() || along(p) < 10;
        for (int c : cells) broken |= w.occ[c] == WALL;
        if (broken) {
            trace(w);
            link();
            // 朝着已经顺着的那边走；都不顺时挑蛇头前方空格多的一边
            int here = along(p);
            reverse();
            int there = along(p);
            if (std::max(here, there) < 3 && !cells.empty()) {
                size_t at = 0;
                for (size_t i = 0; i < cells.size(); ++i) if (gap(cells[i], p.head()) < gap(cells[at], p.head())) at = i;
                for (int k = 1; k <= 40; ++k) {
                    there += w.occ[cells[(at + k) % cells.size()]] == FREE;
                    here += w.occ[cells[(at + cells.size() - k) % cells.size()]] == FREE;
                }
            }
            if (here > there) reverse();
        }
        if (!cells.empty() && (int)cells.size() < need) { stretch(w, need); link(); }
    }
};

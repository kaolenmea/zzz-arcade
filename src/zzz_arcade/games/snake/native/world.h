// 蛇对蛇的规则与敌蛇模型，规划器用它往前推演。
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>

constexpr int COLS = 29, ROWS = 25, STRIDE = COLS + 2, CELLS = STRIDE * (ROWS + 2);
constexpr int DIRS[4] = {-STRIDE, 1, STRIDE, -1};  // w d s a
constexpr int CAP = 512, MAXE = 14;
inline int cell_of(int x, int y) { return (y + 1) * STRIDE + x + 1; }
struct Tables {
    int8_t x[CELLS], y[CELLS], edge[CELLS];  // 列、行、离最近边线几格
    constexpr Tables() : x(), y(), edge() {
        for (int c = 0; c < CELLS; ++c) {
            int u = c % STRIDE - 1, v = c / STRIDE - 1;
            x[c] = (int8_t)u;
            y[c] = (int8_t)v;
            edge[c] = (int8_t)std::min(std::min(u, v), std::min(COLS - 1 - u, ROWS - 1 - v));
        }
    }
};
inline constexpr Tables AT;
inline int cx(int c) { return AT.x[c]; }
inline int cy(int c) { return AT.y[c]; }
inline int opp(int d) { return d ^ 2; }

enum Kind : uint8_t { PURPLE, PINK, RED, GOLD, NAVY, ICE, KINDS };
enum Food : uint8_t { NONE, BEAN, GEM, STAR, ARROW, BOMB };
enum Occ : uint8_t { FREE = 0, WALL = 1, SELF = 2, ENEMY = 3 };  // ENEMY + 下标

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567) { next(); next(); }
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float uni() { return (next() >> 40) * (1.0f / (1 << 24)); }
    int below(int n) { return (int)(((next() >> 32) * (uint64_t)n) >> 32); }
};

struct Model {
    float dt[KINDS] = {0.282f, 0.215f, 0.144f, 0.150f, 0.140f, 0.400f};
    float normal_pts[KINDS] = {5, 20, 50, 200, 100, 50};
    float clash_pts[KINDS] = {20, 100, 100, 1000, 200, 50};
};

// 敌蛇撞死后隔多久开始消散、每节消散要多久
constexpr float FADE_WAIT = 0.2f, FADE = 0.065f;

// 按下加速键多久后见效：推演完才按的要多算推演用时，提前算好的到格就按。松开后有四分之三的时候还要快这么久
constexpr float PRESS = 0.058f, PRESS_READY = 0.033f, RELEASE = 0.073f;

struct Snake {
    uint8_t kind = 0, dir = 0;
    bool alive = false;
    bool dying = false;  // 已死，正从头开始逐节消散，剩下的身体照样挡路
    int16_t len = 0, grow = 0;
    int16_t hp = 0;
    float next = 0, dt = 0.2f;
    float lo = 0, hi = 0.2f;  // 离上次前进过了多久，只知道在这个范围里
    int16_t buf[CAP];
    int at(int i) const { return buf[(hp - i) & (CAP - 1)]; }
    bool live() const { return alive && !dying; }
    int head() const { return buf[hp]; }
    int tail() const { return at(len - 1); }
    void push(int c) { hp = (hp + 1) & (CAP - 1); buf[hp] = (int16_t)c; ++len; }
    // cells 从头到尾
    void set(const int* cells, int n) {
        hp = n - 1; len = (int16_t)n;
        for (int i = 0; i < n; ++i) buf[n - 1 - i] = (int16_t)cells[i];
    }
};

// 每行一个 32 位字的位图棋盘，搜索时整盘一起往外扩。首尾各留空行，方便取上下相邻行。
typedef uint32_t Row8 __attribute__((vector_size(32)));
typedef uint32_t Row8u __attribute__((vector_size(32), aligned(4)));
struct Grid {
    alignas(32) uint32_t r[40];
    static int row(int c) { return AT.y[c] + 2; }
    static uint32_t bit(int c) { return 2u << AT.x[c]; }
    void clear() { std::memset(r, 0, sizeof r); }
    void add(int c) { r[row(c)] |= bit(c); }
    void del(int c) { r[row(c)] &= ~bit(c); }
    bool has(int c) const { return r[row(c)] & bit(c); }
    int count() const { int n = 0; for (int i = 1; i < 29; ++i) n += __builtin_popcount(r[i]); return n; }
    // 往四周扩一格，只进 open 里的格子；返回有没有变化
    bool grow(const Grid& open) {
        Grid o;
        Row8 any = {};
        for (int i = 1; i < 33; i += 8) {
            Row8 c = *(const Row8u*)(r + i), up = *(const Row8u*)(r + i - 1), dn = *(const Row8u*)(r + i + 1);
            Row8 v = c | ((c << 1 | c >> 1 | up | dn) & *(const Row8u*)(open.r + i));
            any |= v ^ c;
            *(Row8u*)(o.r + i) = v;
        }
        std::memcpy(r + 1, o.r + 1, 32 * sizeof(uint32_t));
        return (any[0] | any[1] | any[2] | any[3] | any[4] | any[5] | any[6] | any[7]) != 0;
    }
};

struct World {
    uint8_t occ[CELLS];
    uint8_t food[CELLS];
    Grid open, bait;  // 空格子；除绿箭头外的食物
    void set(int c, uint8_t v) { occ[c] = v; if (v == FREE) open.add(c); else open.del(c); }
    Snake p;
    Snake e[MAXE];
    int ne = 0;
    float t = 0;
    float rainbow = -1, arrow = -1;  // 截止时刻
    float arrow_on = -1;             // 绿箭头从这一刻起生效
    bool boost = false;
    float step[2][2] = {{0.174f, 0.118f}, {0.086f, 0.070f}};  // 每格用时 [按住加速][绿箭头]
    bool dead = false;
    double units = 0;  // 得分，以“当前一颗豆的分值”为单位
    int stars = 0, kills = 0, lost = 0, grown = 0;
    // 食物所在格的清单，可能含已被吃掉的格子，用时以 food 为准
    int16_t fl[256];
    int nf = 0;
    void put(int c, uint8_t k) {
        if (food[c] == NONE && nf < 256) fl[nf++] = (int16_t)c;
        food[c] = k;
        if (k != ARROW) bait.add(c);
    }
    void take(int c) { food[c] = NONE; bait.del(c); }

    void clear() {
        std::memset(food, 0, sizeof food);
        open.clear();
        bait.clear();
        for (int c = 0; c < CELLS; ++c) {
            int x = c % STRIDE, y = c / STRIDE;
            set(c, (x == 0 || x == STRIDE - 1 || y == 0 || y == ROWS + 1) ? WALL : FREE);
        }
    }
    float pdt() const { return step[boost][arrow_on <= t && t < arrow]; }
    // 换到 to 的速度，返回换速这一格要走多久。按键后旧速度还会持续 lag 秒
    float stride(bool to, float lag) {
        float old = pdt();
        if (to == boost) return old;
        boost = to;
        return lag >= old ? old : lag + (1 - lag / old) * pdt();
    }
};

inline void kill_enemy(World& w, int i, bool clash, const Model& m) {
    Snake& s = w.e[i];
    if (s.dying) return;
    w.units += clash ? m.clash_pts[s.kind] : m.normal_pts[s.kind];
    ++w.kills;
    if (clash) {  // 拼头时双方逐节抵掉，不掉豆
        s.alive = false;
        for (int k = 0; k < s.len; ++k) if (w.occ[s.at(k)] == ENEMY + i) w.set(s.at(k), FREE);
        return;
    }
    s.dying = true;
    s.next = w.t + FADE_WAIT;
    s.dt = FADE;
}

// 死蛇消散一节，实测约四节留一颗豆
inline void fade(World& w, int i) {
    Snake& s = w.e[i];
    int c = s.head();
    if (w.occ[c] == ENEMY + i) {
        w.set(c, FREE);
        if (((uint32_t)(c * 31 + s.len * 17 + w.kills * 101) * 2654435761u >> 16) % 100 < 25 && w.food[c] == NONE) w.put(c, BEAN);
    }
    s.hp = (s.hp - 1) & (CAP - 1);
    if (--s.len == 0) s.alive = false;
}

// 迎头对撞：双方一节一节抵掉，短的一方消失
inline void clash(World& w, int i, const Model& m) {
    Snake& s = w.e[i];
    if (w.p.len <= s.len) { w.dead = true; return; }
    int n = s.len;
    for (int k = 0; k < n; ++k) {
        w.set(w.p.tail(), FREE);
        --w.p.len;
    }
    w.lost += n;
    kill_enemy(w, i, true, m);
}

inline void eat(World& w, int c, const Model& m) {
    uint8_t f = w.food[c];
    if (!f) return;
    w.take(c);
    if (f == BEAN) { w.units += 1; ++w.p.grow; ++w.grown; return; }
    w.units += 10;
    if (f == GEM) { w.p.grow += 5; w.grown += 5; }
    else if (f == STAR) {
        ++w.stars;
        w.rainbow = w.t + 9.0f;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
            if (w.food[c + dy * STRIDE + dx] == STAR) w.take(c + dy * STRIDE + dx);
    } else if (f == ARROW) {  // 走到格心才吃到，进格后的这一步还是原来的步速
        if (w.t >= w.arrow) w.arrow_on = w.t + 0.05f;
        w.arrow = w.t + 10.1f;
    }
    else if (f == BOMB) {  // 清掉场上所有敌蛇、障碍和食物
        for (int i = 0; i < w.ne; ++i) if (w.e[i].alive) kill_enemy(w, i, false, m);
        for (int q = 0; q < CELLS; ++q) {
            int x = q % STRIDE, y = q / STRIDE;
            if (w.occ[q] == WALL && x > 0 && x < STRIDE - 1 && y > 0 && y < ROWS + 1) w.set(q, FREE);
            w.take(q);
        }
        w.nf = 0;
    }
}

inline void player_move(World& w, int dir, const Model& m) {
    Snake& p = w.p;
    p.dir = (uint8_t)dir;
    int c = p.head() + DIRS[dir];
    bool moves = p.grow == 0;
    int tail = p.tail();
    uint8_t o = w.occ[c];
    if (o == WALL) { w.dead = true; return; }
    if (o == SELF && !(moves && c == tail)) { w.dead = true; return; }
    if (o >= ENEMY) {
        int i = o - ENEMY;
        if (w.t < w.rainbow) kill_enemy(w, i, false, m);
        // 只有面对面才算拼头；从侧面撞进对方蛇头所在的格子和撞蛇身一样
        else if (c == w.e[i].head() && dir == opp(w.e[i].dir) && !w.e[i].dying) { clash(w, i, m); if (w.dead) return; }
        else { w.dead = true; return; }
        moves = p.grow == 0;
        tail = p.tail();
    }
    if (moves) { w.set(tail, FREE); --p.len; }
    else --p.grow;
    p.push(c);
    w.set(c, SELF);
    eat(w, c, m);
}

inline int gap(int a, int b) { return std::abs(cx(a) - cx(b)) + std::abs(cy(a) - cy(b)); }

// 敌蛇的走法习惯，用 2.5 万步实机记录按多项逻辑回归拟合。每种蛇分离玩家的头 7 格以内和以外两组，各项依次是：
// 靠近玩家的头、靠近头前方 4 格、靠近头前方 8 格、靠近 7 格内最近的豆、直行、下一格周围有几个空格（最多算 2）、下一格贴墙。
constexpr float HABIT[KINDS][2][7] = {
    {{0.22f, -0.01f, 0.14f, 0.28f, 1.34f, 0.22f, -0.01f}, {0.17f, 0.06f, 0.10f, 0.62f, 1.70f, 0.22f, -0.21f}},
    {{0.41f, 0.14f, 0.07f, 0.34f, 0.96f, 0.33f, -0.05f}, {0.33f, 0.04f, 0.10f, 0.60f, 1.42f, 0.03f, -0.25f}},
    {{0.67f, 0.25f, -0.09f, 0.11f, 0.87f, 0.19f, -0.34f}, {0.48f, 0.05f, 0.05f, 0.12f, 1.38f, 0.21f, -0.17f}},
    {{-0.05f, 0.15f, 0.11f, 0.62f, 0.36f, 0.46f, -0.13f}, {0.45f, -0.02f, 0.49f, 0.68f, 1.14f, 1.00f, 0.23f}},
    {{0.02f, -0.09f, 0.49f, 0.03f, 0.97f, 0.75f, -0.67f}, {0.20f, 0.12f, 0.28f, 0.22f, 1.13f, 0.79f, -0.10f}},
    {{0.32f, 0.18f, -0.11f, 0.53f, 1.34f, 0.26f, -0.50f}, {0.32f, 0.18f, -0.11f, 0.53f, 1.34f, 0.26f, -0.50f}},
};
// 敌蛇选方向，无路可走时返回 -1。
inline int enemy_dir(const World& w, const Snake& s, Rng& r) {
    int h = s.head();
    int opt[4], n = 0;
    for (int d = 0; d < 4; ++d) if (d != opp(s.dir) && w.occ[h + DIRS[d]] == FREE) opt[n++] = d;
    if (n == 0) return -1;
    if (n == 1) return opt[0];
    int me = w.p.head(), hx = cx(h), hy = cy(h), mx = cx(me), my = cy(me);
    int ax = (w.p.dir == 1) - (w.p.dir == 3), ay = (w.p.dir == 2) - (w.p.dir == 0);
    int far = std::abs(hx - mx) + std::abs(hy - my) > 7;
    int bean = -1, bg = 8;
    for (int k = 0; k < w.nf; ++k) if (w.food[w.fl[k]] == BEAN) { int g = gap(h, w.fl[k]); if (g < bg) { bg = g; bean = w.fl[k]; } }
    const float* q = HABIT[s.kind][far];
    float p[4], sum = 0;
    for (int i = 0; i < n; ++i) {
        int c = h + DIRS[opt[i]], x = cx(c), y = cy(c);
        auto closer = [&](int u, int v) { return (float)(std::abs(hx - u) + std::abs(hy - v) - std::abs(x - u) - std::abs(y - v)); };
        int fr = 0;
        for (int k : DIRS) fr += w.occ[c + k] == FREE;
        float z = q[0] * closer(mx, my) + q[1] * closer(mx + 4 * ax, my + 4 * ay) + q[2] * closer(mx + 8 * ax, my + 8 * ay)
                + (bean >= 0 ? q[3] * closer(cx(bean), cy(bean)) : 0) + q[4] * (opt[i] == s.dir) + q[5] * std::min(fr, 2) + q[6] * (AT.edge[c] == 0);
        sum += p[i] = std::exp(z);
    }
    float u = r.uni() * sum;
    for (int i = 0; i < n - 1; ++i) if ((u -= p[i]) < 0) return opt[i];
    return opt[n - 1];
}

inline void enemy_move(World& w, int i, const Model& m, Rng& r) {
    Snake& s = w.e[i];
    int h = s.head();
    if (s.dying) { fade(w, i); return; }
    // 玩家正朝它开过来时会迎头撞上去
    if (h + DIRS[opp(w.p.dir)] == w.p.head() && opp(w.p.dir) != opp(s.dir) && w.t >= w.rainbow && r.uni() < 0.7f) {
        s.dir = (uint8_t)opp(w.p.dir);
        clash(w, i, m);
        return;
    }
    int d = enemy_dir(w, s, r);
    if (d < 0) { kill_enemy(w, i, false, m); return; }
    s.dir = (uint8_t)d;
    int c = h + DIRS[d];
    if (s.grow > 0) --s.grow;
    else { int t = s.tail(); if (w.occ[t] == ENEMY + i) w.set(t, FREE); --s.len; }
    s.push(c);
    w.set(c, (uint8_t)(ENEMY + i));
    if (w.food[c]) { if (w.food[c] == BEAN && s.len < 120) ++s.grow; w.take(c); }
}

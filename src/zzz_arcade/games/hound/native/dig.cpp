// 噬魂犬3 的前向推演：按攻略和录像量出来的规则推着方块和狗往前走，用按时间分桶的束搜索挑下一步。
// 一拍 1/30 秒。行号向下增大，最靠上几行是滚出画面后记住的，最后一行没看见，当成实心地面。
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

constexpr int W = 7, H = 15, STEPS = 32;
constexpr int HELPERS = 5;   // 除主线程外再开几个线程

enum Kind : uint8_t { EMPTY, RED, PURPLE, BLUE, WHITE, HARD, SOLID, POME, COIN, UNKNOWN };

struct Tuning {
    int shake;       // 失去支撑后多少拍开始往下掉
    int drop;        // 落块每掉一格用几拍
    int fade;        // 同色的一片从被挖到消失用几拍
    int fall;        // 狗每掉一格用几拍
    int prick;       // 狗贴上刺面后几拍长刺弹出来
    int thrust;      // 长刺伸出来多少拍才缩回去
    int immune;      // 还有几拍无敌，这期间砸、刺、激光都不怕
    int wave;        // 还有几拍来下一波竖向激光，负数是不知道
    int sweep;       // 还有几拍来下一波横向激光，负数是不知道
    float pome;      // 一个石榴值多少
    float coin;      // 一个道具值多少
    float dig;       // 每挖掉一块值多少，硬块按下数算
    float swat;      // 挖中正在下落的方块额外值多少，一次推演只算一回
    float second;    // 每多花一秒扣多少
    float risk;      // 头顶正上方有晃动或正在掉的方块时，每拍扣多少
    float close;     // 正在掉的方块离头顶不到一格时，每拍扣多少
    float lean;      // 顺着正在走的方向多给多少，免得左右一样好时来回犹豫
    float middle;    // 停在两边的列上，离中间三列每远一列扣多少
    float brink;     // 刺再有 0.2 秒就要弹出来时还挨着，每拍扣多少
    float idle;      // 原地等一秒扣多少，越往后的等待扣得越少，免得总想先拖一下
    float scent;     // 朝着石榴走、还没吃到时，先按它的几成记分，免得绕过去的走法半路就被淘汰
    float linger;    // 激光再有半秒就要照，还待在那一列、那一行里，每拍扣多少
    int horizon;     // 往前推多少拍
    int width;       // 每拍留几个局面
};

bool colored(uint8_t k) { return k >= RED && k <= HARD; }

struct World {
    uint8_t kind[H][W];
    uint8_t hits[H][W];    // 硬块还要挖几下
    uint8_t fade[H][W];    // 正在消失，还剩几拍
    uint8_t shake[H][W];   // 失去支撑几拍了，0 是有支撑
    uint8_t slide[H][W];   // 正在往下掉：1 + 往下一格走了几拍，0 是没在掉
    uint8_t spikes[H][W];  // 刺从哪几面伸出来：左 1 右 2 上 4 下 8。带刺的块不会掉也挖不动
    uint8_t armed[H][W];   // 刺块被碰过，离长刺缩回去还有几拍；不超过 thrust 就是正伸着，0 是没碰过
    int16_t pillar[W][2], bar[H][2];   // 每列、每行的激光从第几拍照到第几拍，不含末拍
    bool dirty;

    // 站在 (r,c) 时贴着哪几个刺块的刺面，逐个交给 f
    template <class F>
    void prickers(int r, int c, F f) const {
        if (c > 0 && spikes[r][c - 1] & 2) f(r, c - 1);
        if (c + 1 < W && spikes[r][c + 1] & 1) f(r, c + 1);
        if (r > 0 && spikes[r - 1][c] & 8) f(r - 1, c);
        if (r + 1 < H && spikes[r + 1][c] & 4) f(r + 1, c);
    }

    // 站在这一格会不会碰到正伸着、或 0.3 秒内就要弹出来的刺
    bool charged(int r, int c, int thrust) const {
        bool any = false;
        prickers(r, c, [&](int y, int x) { any |= armed[y][x] && armed[y][x] <= thrust + 9; });
        return any;
    }

    bool open(int r, int c) const { return kind[r][c] == EMPTY || kind[r][c] == POME || kind[r][c] == COIN; }
};

struct Dog {
    int r, c;
    int from;      // 横移时原来那一列，站定时等于 c
    int height;    // 已经连续掉了几格
    bool rising;   // 正往上跳，身子还跨着下面那一行
    bool falling;  // 正往下掉一格，身子还没全离开上面那一行
};

struct Node {
    World w;
    Dog dog;
    int t;
    float gain;
    int8_t home;          // 开头先走到哪一列
    int8_t steps;
    int8_t path[STEPS];   // 依次做了哪些动作
    bool dead, done;
    bool swatted;         // 挖中过正在下落的方块
    float chipped;        // 脚下的硬块敲了一半，已经记了多少分
};

// 把 (r,c) 起同色相连、没在掉也没在消失的一片放进 out
int flood(const World& w, int r, int c, int8_t (&mark)[H][W], int8_t id, int (&out)[H * W]) {
    int n = 0, head = 0;
    const uint8_t k = w.kind[r][c];
    // 正在消失的都闪着白光，看不出原来是什么颜色，挨着的算一片
    const bool fading = w.fade[r][c];
    mark[r][c] = id;
    out[n++] = r * W + c;
    while (head < n && colored(k)) {
        const int y = out[head] / W, x = out[head] % W;
        ++head;
        constexpr int dy[] = {1, -1, 0, 0}, dx[] = {0, 0, 1, -1};
        for (int d = 0; d < 4; ++d) {
            const int a = y + dy[d], b = x + dx[d];
            if (a < 0 || a >= H || b < 0 || b >= W || mark[a][b] >= 0) continue;
            if (fading ? !w.fade[a][b] : w.kind[a][b] != k || w.fade[a][b] || w.slide[a][b]) continue;
            mark[a][b] = id;
            out[n++] = a * W + b;
        }
    }
    return n;
}

void vanish(World& w, int r, int c, int fade) {
    int8_t mark[H][W];
    int cells[H * W];
    std::memset(mark, -1, sizeof mark);
    const int n = flood(w, r, c, mark, 0, cells);
    for (int i = 0; i < n; ++i) w.fade[cells[i] / W][cells[i] % W] = fade;
    w.dirty = true;
}

// 重新算哪些片有支撑。没支撑的开始计时，重新有支撑的清零。正在消失的自己有支撑才托得住上面的。
void settle(World& w) {
    int8_t mark[H][W];
    std::memset(mark, -1, sizeof mark);
    int cells[H * W];
    bool held[H * W] = {};
    int groups = 0;
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
            const uint8_t k = w.kind[r][c];
            if (mark[r][c] >= 0 || k == EMPTY || k == SOLID || k == UNKNOWN || (w.slide[r][c] && !w.fade[r][c])) continue;
            flood(w, r, c, mark, groups, cells);
            ++groups;
        }
    for (bool changed = true; changed;) {
        changed = false;
        for (int r = H - 1; r >= 0; --r)
            for (int c = 0; c < W; ++c) {
                const int g = mark[r][c];
                if (g < 0 || held[g]) continue;
                bool ok = r + 1 >= H;
                if (!ok) {
                    const uint8_t k = w.kind[r + 1][c];
                    const int below = mark[r + 1][c];
                    ok = k == SOLID || k == UNKNOWN || (below >= 0 && below != g && held[below]);
                }
                if (ok) held[g] = changed = true;
            }
    }
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
            const int g = mark[r][c];
            if (g < 0 || w.fade[r][c]) continue;
            if (held[g]) w.shake[r][c] = 0;
            else if (!w.shake[r][c]) w.shake[r][c] = 1;
        }
    w.dirty = false;
}

// 方块走一拍。狗所在的格子被压到就返回 true。
bool step(World& w, const Dog& dog, const Tuning& k) {
    // 摊平成一维写，编译器能一次算一整排
    uint8_t *kind = w.kind[0], *fade = w.fade[0], *shake = w.shake[0], *slide = w.slide[0], *armed = w.armed[0];
    uint8_t gone = 0, fading = 0;
    for (int i = 0; i < H * W; ++i) {
        armed[i] -= armed[i] != 0;
        const uint8_t end = fade[i] == 1;
        fade[i] -= fade[i] != 0;
        kind[i] = end ? uint8_t(EMPTY) : kind[i];
        shake[i] = end ? 0 : shake[i];
        gone |= end;
        fading |= fade[i];
    }
    if (gone || w.dirty) settle(w);
    uint8_t started = 0, moving = 0;
    const uint8_t limit = k.shake;
    if (fading)
        // 底下的还没消失完，晃够了也要等它没了才掉
        for (int r = 1; r < H; ++r)
            for (int c = 0; c < W; ++c)
                for (int a = w.fade[r][c] ? r - 1 : -1; a >= 0 && w.shake[a][c]; --a) w.shake[a][c] = std::min(w.shake[a][c], uint8_t(limit - 1));
    for (int i = 0; i < H * W; ++i) {
        const uint8_t waiting = shake[i] && !slide[i];
        shake[i] += waiting;
        const uint8_t go = waiting && shake[i] > limit;
        slide[i] = go ? 1 : slide[i];
        shake[i] = go ? 0 : shake[i];
        started |= go;
        moving |= slide[i];
    }
    if (started) w.dirty = true;
    if (!moving) return false;
    bool crushed = false;
    bool landed[H][W] = {};
    bool any = false;
    for (int r = H - 1; r >= 0; --r)
        for (int c = 0; c < W; ++c) {
            if (!w.slide[r][c]) continue;
            const bool mine = r + 1 == dog.r && (c == dog.c || c == dog.from);
            const bool food = w.kind[r][c] == POME || w.kind[r][c] == COIN;
            if (w.slide[r][c] == 1 && (r + 1 >= H || (w.kind[r + 1][c] != EMPTY && !w.slide[r + 1][c]))) {
                w.slide[r][c] = 0;   // 正下方有东西，停在这一格
                landed[r][c] = any = w.dirty = true;
                continue;
            }
            if (mine && !food && w.slide[r][c] >= 2) crushed = true;
            // 按键和识别都有延迟，再掉几拍就压到的也算
            if (r + 2 == dog.r && (c == dog.c || c == dog.from) && !food && w.slide[r][c] > k.drop - 2 && w.open(r + 1, c)) crushed = true;
            if (++w.slide[r][c] <= k.drop) continue;
            if (w.kind[r + 1][c] == EMPTY) {
                w.kind[r + 1][c] = w.kind[r][c];
                w.hits[r + 1][c] = w.hits[r][c];
                w.slide[r + 1][c] = 1;
                w.kind[r][c] = EMPTY;
                w.slide[r][c] = 0;
                w.dirty = true;
            } else {
                w.slide[r][c] = 1;
            }
        }
    // 走到整格的落块，挨着停住的同色块就粘住
    for (bool again = true; again;) {
        again = false;
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < W; ++c) {
                if (w.slide[r][c] != 1 || !colored(w.kind[r][c])) continue;
                constexpr int dy[] = {1, -1, 0, 0}, dx[] = {0, 0, 1, -1};
                for (int d = 0; d < 4; ++d) {
                    const int a = r + dy[d], b = c + dx[d];
                    if (a < 0 || a >= H || b < 0 || b >= W) continue;
                    if (w.kind[a][b] != w.kind[r][c] || w.slide[a][b] || w.fade[a][b] || w.shake[a][b]) continue;
                    w.slide[r][c] = 0;
                    landed[r][c] = any = again = w.dirty = true;
                    break;
                }
            }
    }
    if (any)
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < W; ++c) {
                if (!landed[r][c] || w.fade[r][c] || !colored(w.kind[r][c])) continue;
                int8_t mark[H][W];
                int cells[H * W];
                std::memset(mark, -1, sizeof mark);
                if (flood(w, r, c, mark, 0, cells) >= 4) vanish(w, r, c, k.fade + 3);
            }
    return crushed;
}

// 每格到画面底部大约还要几秒：不可破坏块要绕，贴着刺的格子尽量不走
struct Route {
    float left[H][W];

    static float enter(const World& w, int r, int c, bool down) {
        const uint8_t k = w.kind[r][c];
        float cost = down ? 0.17f : 0.2f;
        if (k == HARD) cost += 0.2f * w.hits[r][c];
        else if (colored(k)) cost += 0.18f;
        w.prickers(r, c, [&](int y, int x) { cost += w.armed[y][x] ? 1.5f : 0.3f; });
        return cost;
    }

    // 不给 (toR, toC) 是到画面底部，给了是到那一格
    explicit Route(const World& w, int toR = -1, int toC = -1) {
        for (auto& row : left)
            for (float& v : row) v = 30;
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < W; ++c)
                if (toR < 0 ? w.kind[r][c] == UNKNOWN : r == toR && c == toC) left[r][c] = 0;
        for (bool changed = true; changed;) {
            changed = false;
            for (int r = H - 2; r >= 0; --r)
                for (int c = 0; c < W; ++c) {
                    if (w.kind[r][c] == SOLID || w.kind[r][c] == UNKNOWN) continue;
                    float best = left[r][c];
                    if (w.kind[r + 1][c] != SOLID) best = std::min(best, enter(w, r + 1, c, true) + left[r + 1][c]);
                    for (int x = c - 1; x <= c + 1; x += 2) {
                        if (x < 0 || x >= W) continue;
                        if (w.kind[r][x] != SOLID) best = std::min(best, enter(w, r, x, false) + left[r][x]);
                        else if (r > 0 && w.kind[r - 1][c] != SOLID && w.kind[r - 1][x] != SOLID)
                            best = std::min(best, 0.3f + enter(w, r - 1, c, false) + enter(w, r - 1, x, false) + left[r - 1][x]);
                    }
                    if (best < left[r][c] - 1e-4f) {
                        left[r][c] = best;
                        changed = true;
                    }
                }
        }
    }
};

struct Planner {
    Tuning k;

    void eat(Node& n) const {
        uint8_t& cell = n.w.kind[n.dog.r][n.dog.c];
        if (cell != POME && cell != COIN) return;
        // 越早吃到越好，差一点点就够分出先后
        n.gain += (cell == POME ? k.pome : k.coin) * (1 - 0.0015f * n.t);
        cell = EMPTY;
        n.w.shake[n.dog.r][n.dog.c] = n.w.slide[n.dog.r][n.dog.c] = 0;
        n.w.dirty = true;
    }

    // 激光每波随机照两列，预告一出来就得横着躲开。能去的列越少越危险：只有脚下这一列时，七分之二会被照死
    static float trapped(const Node& n) {
        int free = 1;
        for (int side = -1; side <= 1; side += 2)
            for (int c = n.dog.c + side; c >= 0 && c < W && free < 3; c += side) {
                const uint8_t kind = n.w.kind[n.dog.r][c];
                if (kind == SOLID || kind == UNKNOWN || kind == HARD) break;
                ++free;
            }
        return free == 1 ? 10.f : free == 2 ? 2.f : 0.f;
    }

    // 横向激光每波照一两行，预告出来后要往下躲。两列以内没有能往下挖的地方，照到这一行就躲不开
    static float stranded(const Node& n) {
        for (int side = -1; side <= 1; side += 2)
            for (int c = n.dog.c, far = 0; c >= 0 && c < W && far <= 2 && n.w.open(n.dog.r, c); c += side, ++far) {
                if (n.dog.r + 1 >= H) return 0;
                const uint8_t below = n.w.kind[n.dog.r + 1][c];
                if (below != SOLID && !(below == HARD && n.w.hits[n.dog.r + 1][c] > 2)) return 0;
            }
        return 6;
    }

    bool pass(Node& n, int ticks) const {
        while (ticks-- > 0) {
            ++n.t;
            const bool safe = n.t <= k.immune;
            if (n.t == k.wave && !safe) n.gain -= trapped(n);
            if (n.t == k.sweep && !safe) n.gain -= stranded(n);
            if (step(n.w, n.dog, k) && !safe) {
                n.dead = true;
                return false;
            }
            eat(n);
            for (int r = n.dog.r - 1; r >= 0; --r) {
                const uint8_t kind = n.w.kind[r][n.dog.c];
                if (kind == EMPTY) continue;
                // 已经掉到只隔一格了，实际操作慢一点就会被砸到
                if (safe) break;
                if (colored(kind) && n.w.slide[r][n.dog.c] && r + 2 >= n.dog.r) n.gain -= k.close;
                else if (colored(kind) && (n.w.shake[r][n.dog.c] || n.w.slide[r][n.dog.c])) n.gain -= k.risk;
                break;
            }
            const auto lit = [&](const int16_t (&span)[2]) { return n.t >= span[0] && n.t < span[1]; };
            if (safe) continue;
            if (lit(n.w.pillar[n.dog.c]) || lit(n.w.pillar[n.dog.from]) || lit(n.w.bar[n.dog.r]) || (n.dog.rising && lit(n.w.bar[n.dog.r + 1])) || (n.dog.falling && lit(n.w.bar[n.dog.r - 1]))) {
                n.dead = true;
                return false;
            }
            // 留到最后一刻才走，漏一刀或者旁边掉下来一块就走不掉了
            const auto due = [&](const int16_t (&span)[2]) { return n.t < span[0] && n.t + 15 >= span[0]; };
            if (due(n.w.pillar[n.dog.c]) || due(n.w.bar[n.dog.r])) n.gain -= k.linger;
            // 眼看要照了还往里闯，按键晚一两拍、方块消失得慢一点就没命；本来就在里面要逃的，总比等死强
            const auto rash = [&](const int16_t (&span)[2]) { return n.t < span[0] && n.t + 6 >= span[0]; };
            if ((n.dog.falling && rash(n.w.bar[n.dog.r])) || (n.dog.from != n.dog.c && rash(n.w.pillar[n.dog.c]))) n.gain -= 6;
            // 光束差不多有一格宽：旁边那列照着时，另一侧被堵住挪不开的、正往那边走收不住脚的，五次里有一次会擦到。
            // 两侧都照着就是夹在中间，稍微偏一点就没命
            for (int side = -1; side <= 1; side += 2) {
                const int c = n.dog.c + side, away = n.dog.c - side;
                if (c < 0 || c >= W || !lit(n.w.pillar[c])) continue;
                const bool inside = away >= 0 && away < W;
                n.gain -= n.dog.from == away ? 3 : inside && lit(n.w.pillar[away]) ? 1 : inside && n.w.open(n.dog.r, away) ? 0.05f : 0.3f;
            }
            bool stabbed = false;
            const auto touch = [&](int r, int c) {
                uint8_t& armed = n.w.armed[r][c];
                stabbed |= armed && armed <= k.thrust;
                // 快弹出来了还在旁边，漏一刀就走不掉
                if (armed && armed <= k.thrust + 6) n.gain -= k.brink;
                if (!armed) armed = k.prick + k.thrust;
            };
            n.w.prickers(n.dog.r, n.dog.c, touch);
            // 横走时身子还没离开原来那一列
            if (n.dog.from != n.dog.c) n.w.prickers(n.dog.r, n.dog.from, touch);
            if (n.dog.rising) n.w.prickers(n.dog.r + 1, n.dog.c, touch);
            if (stabbed) {
                n.dead = true;
                return false;
            }
        }
        return true;
    }

    // 脚下是空的就一直掉到底。plunge 是掉的时候按急坠。
    bool sink(Node& n, bool plunge) const {
        int fallen = 0;
        while (n.dog.r + 1 < H && n.w.open(n.dog.r + 1, n.dog.c)) {
            ++n.dog.r;
            ++fallen;
            eat(n);
            n.dog.falling = true;
            if (!pass(n, plunge && fallen > 1 ? 2 : k.fall)) return false;
            n.dog.falling = false;
        }
        n.dog.height += fallen;
        if (plunge && n.dog.height >= 3) {
            for (int i = 1; i <= 3 && n.dog.r + i < H; ++i) {
                const uint8_t kind = n.w.kind[n.dog.r + i][n.dog.c];
                if (kind == SOLID || kind == UNKNOWN) break;
                if (!colored(kind)) continue;
                if (kind != HARD) vanish(n.w, n.dog.r + i, n.dog.c, k.fade);
                n.w.kind[n.dog.r + i][n.dog.c] = EMPTY;
                n.w.fade[n.dog.r + i][n.dog.c] = 0;
                n.w.dirty = true;
            }
            n.dog.height = 0;
            if (!pass(n, 7)) return false;
            return sink(n, false);
        }
        n.dog.height = 0;
        return true;
    }

    // 挖 (r,c)，然后 lock 拍内不能动。硬块一次只敲一下，敲到一半可以先躲开；返回有没有挖通
    bool dig(Node& n, int r, int c, int lock) const {
        n.gain += k.dig;
        if (n.w.slide[r][c] && !n.swatted) {
            n.swatted = true;
            n.gain += k.swat;
        }
        if (n.w.kind[r][c] == HARD) {
            if (n.w.hits[r][c] > 1) {
                --n.w.hits[r][c];
                // 脚下敲掉的这一下以后就省了；挖通了路程自然变短，再收回来
                const float saved = r > n.dog.r ? 0.18f * k.second : 0;
                n.chipped += saved;
                n.gain += saved;
                pass(n, 7);
                return false;
            }
            if (r > n.dog.r) {
                n.gain -= n.chipped;
                n.chipped = 0;
            }
        } else if (!n.w.fade[r][c]) {
            vanish(n.w, r, c, k.fade);
        }
        n.w.kind[r][c] = EMPTY;
        n.w.fade[r][c] = n.w.shake[r][c] = n.w.slide[r][c] = 0;
        n.w.dirty = true;
        return pass(n, lock);
    }

    // 从 from 列横着走到 to 列，还差 left 格中心才过界
    bool walk(Node& n, int from, int to, float left) const {
        int ticks = int(left * 6.25f + 0.5f);
        // 从格子中间起步，走出 0.4 格身子才探进那一列
        if (from != to && left > 0.5f) {
            if (!pass(n, 2)) return false;
            ticks -= 2;
        }
        n.dog.from = from;
        n.dog.c = to;
        if (!pass(n, ticks)) return false;
        // 从半路起步的，刚过界时半个身子还在激光、快弹的刺那一列，要走到中间才安全；脚下是空的会直接掉下去站正
        if (from != to && left < 1 && (n.w.pillar[from][1] > n.t || n.w.charged(n.dog.r, from, k.thrust)) && !(n.dog.r + 1 < H && n.w.open(n.dog.r + 1, to)) && !pass(n, 3)) return false;
        n.dog.from = to;
        eat(n);
        return true;
    }

    // 吃掉 (r,c) 的石榴或道具，狗不动
    void pull(Node& n, int r, int c) const {
        n.gain += (n.w.kind[r][c] == POME ? k.pome : k.coin) * (1 - 0.0015f * n.t);
        n.w.kind[r][c] = EMPTY;
        n.w.shake[r][c] = n.w.slide[r][c] = 0;
        n.w.dirty = true;
        pass(n, 7);
    }

    // 动作：0 等，1 往下，2 往左，3 往右，4 左上，5 右上，6 往下并急坠，7 往左并急坠，8 往右并急坠，
    // 9 向左吸，10 向右吸，11 向上吸，12 只挖左边，13 只挖右边，14 向上挖
    bool act(Node& n, int a) const {
        const int r = n.dog.r, c = n.dog.c;
        if (a >= 9 && a <= 11) {
            const int dy = a == 11 ? -1 : 0, dx = a == 9 ? -1 : a == 10 ? 1 : 0;
            int y = r + dy, x = c + dx;
            if (y < 0 || x < 0 || x >= W || (n.w.kind[y][x] != POME && n.w.kind[y][x] != COIN)) return false;
            pull(n, y, x);
            return true;
        }
        if (a == 14) {
            if (r == 0 || !colored(n.w.kind[r - 1][c]) || n.w.slide[r - 1][c]) return false;
            dig(n, r - 1, c, 6);
            return true;
        }
        if (a >= 12) {
            const int x = a == 12 ? c - 1 : c + 1;
            if (x < 0 || x >= W || !colored(n.w.kind[r][x])) return false;
            dig(n, r, x, 6);
            return true;
        }
        if (a == 0) {
            n.gain -= k.idle * 4 / 30 * 2 * (1 - float(n.t) / k.horizon);
            return pass(n, 4) && sink(n, false);
        }
        if (a == 1 || a == 6) {
            if (r + 1 >= H) return false;
            const uint8_t below = n.w.kind[r + 1][c];
            if (below == SOLID) return false;
            if (below == UNKNOWN) {
                // 每一百米的晶块挖一下就全碎，再往下是什么还看不到
                pass(n, 5);
                n.done = true;
                return true;
            }
            if (!n.w.open(r + 1, c) && !dig(n, r + 1, c, 5)) return true;
            sink(n, a == 6);
            return true;
        }
        const int side = a == 2 || a == 4 || a == 7 ? c - 1 : c + 1;
        if (side < 0 || side >= W) return false;
        if (a == 4 || a == 5) {
            if (r == 0 || !n.w.open(r - 1, c) || !n.w.open(r - 1, side) || n.w.open(r, side)) return false;
            // 按下跳 0.05 秒身子就升上去了，上一行旁边的刺、激光马上碰得到，下面这行的也还没躲开
            if (!pass(n, 1)) return true;
            n.dog.r = r - 1;
            n.dog.rising = true;
            if (!pass(n, 5)) return true;
            n.dog.rising = false;
            if (!n.w.open(r - 1, side)) {   // 起跳这会儿那一格已经有方块落进来了
                n.dead = true;
                return true;
            }
            // 跳上去连同落稳实测约 0.47 秒
            if (walk(n, c, side, 0.8f) && pass(n, 3)) sink(n, false);
            return true;
        }
        const uint8_t next = n.w.kind[r][side];
        if (next == SOLID || next == UNKNOWN) return false;
        if (!n.w.open(r, side) && !dig(n, r, side, 6)) return true;
        if (!n.w.open(r, side)) return false;   // 上面又掉下来一块
        if (walk(n, c, side, n.w.open(std::min(r + 1, H - 1), side) ? 0.6f : 1)) sink(n, a >= 7);
        return true;
    }
};

// 几个线程一起做 n 件事。每一拍都要分一次工，间隔只有零点几毫秒，所以空转着等，不睡。
class Crew {
    std::vector<std::thread> threads;
    std::function<void(int)> job;
    std::atomic<int> next{0}, idle{0}, round{0};
    int count = 0;
    bool over = false;

    void drain() {
        for (int i; (i = next.fetch_add(1)) < count;) job(i);
    }

public:
    Crew(int helpers, std::function<void(int)> work) : job(std::move(work)) {
        for (int i = 0; i < helpers; ++i)
            threads.emplace_back([this] {
                for (int seen = 0;;) {
                    while (round.load(std::memory_order_acquire) == seen) _mm_pause();
                    ++seen;
                    if (over) return;
                    drain();
                    idle.fetch_add(1, std::memory_order_release);
                }
            });
    }

    void run(int n) {
        count = n;
        next = 0;
        idle = 0;
        round.fetch_add(1, std::memory_order_release);
        drain();
        while (idle.load(std::memory_order_acquire) < (int)threads.size()) _mm_pause();
    }

    ~Crew() {
        over = true;
        round.fetch_add(1, std::memory_order_release);
        for (auto& t : threads) t.join();
    }
};

uint64_t digest(const Node& n) {
    uint64_t h = 1469598103934665603ull;
    const auto mix = [&](const void* data, size_t size) {
        const char* p = static_cast<const char*>(data);
        for (; size; ) {
            uint64_t word = 0;
            const size_t part = std::min<size_t>(size, 8);
            std::memcpy(&word, p, part);
            h = (h ^ word) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 32;
            p += part;
            size -= part;
        }
    };
    mix(n.w.kind, sizeof n.w.kind);
    mix(n.w.hits, sizeof n.w.hits);
    mix(n.w.slide, sizeof n.w.slide);
    mix(n.w.fade, sizeof n.w.fade);
    mix(n.w.armed, sizeof n.w.armed);
    mix(&n.dog, sizeof n.dog);
    return h;
}

// 每个动作按的是哪个方向：-1 左，1 右，2 下，0 都不是
int toward(int a) {
    constexpr int way[] = {0, 2, -1, 1, -1, 1, 2, -1, 1, -1, 1, 0, -1, 1, 0};
    return way[a];
}

}  // namespace

extern "C" {

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

// kind/hits/shake/slide 各 H*W，pillar/bar 是每列、每行激光的起止拍；狗在第 row 行，横坐标 x 可以在两列之间，刚挖完还有 lock 拍不能动，going 是正按着哪个方向（-1 左，1 右，2 下，9 没按）。out 收 (预计得分*100, 会不会死, 先走到哪一列, 几个动作, 动作…)，留 4+32 格
API void dig_plan(const uint8_t* kind, const uint8_t* hits, const uint8_t* fade, const uint8_t* shake, const uint8_t* slide, const uint8_t* spikes, const uint8_t* armed,
                  const int16_t* pillar, const int16_t* bar,
                  int row, float x, int lock, int going, const Tuning* tuning, int* out) {
    Planner p{*tuning};
    const Tuning& k = *tuning;
    Node root{};
    std::memcpy(root.w.kind, kind, H * W);
    std::memcpy(root.w.hits, hits, H * W);
    std::memcpy(root.w.fade, fade, H * W);
    std::memcpy(root.w.shake, shake, H * W);
    std::memcpy(root.w.slide, slide, H * W);
    root.w.dirty = true;
    std::memcpy(root.w.spikes, spikes, H * W);
    std::memcpy(root.w.armed, armed, H * W);
    std::memcpy(root.w.pillar, pillar, sizeof root.w.pillar);
    std::memcpy(root.w.bar, bar, sizeof root.w.bar);
    std::vector<std::vector<Node>> bucket(k.horizon + 1);
    std::vector<Node> ends;
    const Route route(root.w);
    // 看得见路就别靠乱挖攒分，只管往出口走
    if (route.left[row][std::clamp(int(x + 0.5f), 0, W - 1)] < 30) p.k.dig = 0;
    struct Food {
        int r, c;
        Route route;
    };
    std::vector<Food> foods;
    if (k.scent > 0)
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < W; ++c)
                if (root.w.kind[r][c] == POME) foods.push_back({r, c, Route(root.w, r, c)});
    // 去吃最划算的那个石榴再往下，比直接往下多出来的分；绕太远就是 0
    const auto scent = [&](const Node& n) {
        float best = 0;
        for (const Food& f : foods) {
            if (n.w.kind[f.r][f.c] != POME) continue;
            const float detour = f.route.left[n.dog.r][n.dog.c] + route.left[f.r][f.c] - route.left[n.dog.r][n.dog.c];
            best = std::max(best, k.scent * k.pome - k.second * std::max(0.f, detour));
        }
        return best;
    };
    const auto value = [&](const Node& n) {
        const float aside = std::max(0, std::abs(n.dog.c - W / 2) - 1) * k.middle;
        return n.gain + scent(n) - k.second * (n.t / 30.f + route.left[n.dog.r][n.dog.c]) - aside - (n.dead ? 200 - 0.5f * n.t : 0);
    };
    // 空走一格接着走的加分，比走这一格花的时间少一点；多了就会一直走下去不挖
    const float keep = 0.8f * k.second * 6.25f / 30;
    // 身体中心在哪一列就算站在哪一列，掉落时会自动靠到那一列中间
    const int here = std::clamp(int(std::floor(x + 0.5f)), 0, W - 1);
    for (int to = here - 1; to <= here + 1; ++to) {
        const float left = to == here ? 0 : 0.5f - (x - here) * (to - here);
        // 离另一列还远的话，和站在原地再走过去是一回事
        if (to < 0 || to >= W || left > 0.4f || !root.w.open(row, to)) continue;
        Node n = root;
        n.home = to;
        n.dog = {row, here, here, 0};
        if (to - here == going && going) n.gain += keep * left;
        // 站偏了，身子探进了有激光、快弹刺的那一列，得先站正。人已经在那了，这几拍不判死，不然哪条路都是死，反倒会往刺里走
        const float lean = to == here ? x - here : 0;
        const int over = here + (lean > 0 ? 1 : -1);
        if (std::fabs(lean) > 0.1f && over >= 0 && over < W && (root.w.pillar[over][1] || root.w.charged(row, over, k.thrust))) {
            if (!p.pass(n, int(std::ceil(std::fabs(lean) * 6.25f)))) {
                ends.push_back(n);
                continue;
            }
        }
        if (!p.pass(n, lock) || !p.walk(n, here, to, left) || !p.sink(n, false)) {
            ends.push_back(n);
        } else if (n.t <= k.horizon) {
            bucket[n.t].push_back(n);
        }
    }
    std::unordered_set<uint64_t> known;
    std::vector<std::pair<float, int>> rank;
    std::vector<const Node*> picked;
    // 每个局面走一步后的结果，按局面分开放，合并的次序就和线程快慢无关
    std::vector<std::vector<Node>> grown(k.width);
    Crew crew(HELPERS, [&](int i) {
        const Node& n = *picked[i];
        for (int a = 0; a <= 14; ++a) {
            Node& m = grown[i].emplace_back(n);
            if (!p.act(m, a) || m.t == n.t) {
                grown[i].pop_back();
                continue;
            }
            if (!m.steps && n.home == here && toward(a) == going) {
                const bool stroll = std::abs(going) == 1 && n.w.open(n.dog.r, std::clamp(n.dog.c + going, 0, W - 1));
                m.gain += stroll ? keep : k.lean;
            }
            if (m.steps < STEPS) m.path[m.steps++] = a;
            m.done |= m.dog.r + 2 >= H;
        }
    });
    for (int t = 0; t <= k.horizon; ++t) {
        const auto now = std::move(bucket[t]);
        // 挖的先后不同常常走到同一个局面，只留得分最高的
        rank.clear();
        for (size_t i = 0; i < now.size(); ++i) rank.emplace_back(-value(now[i]), i);
        std::sort(rank.begin(), rank.end());
        known.clear();
        picked.clear();
        for (const auto& [_, i] : rank) {
            if ((int)picked.size() >= k.width) break;
            if (known.insert(digest(now[i])).second) picked.push_back(&now[i]);
        }
        if (picked.empty()) continue;
        crew.run(picked.size());
        for (size_t i = 0; i < picked.size(); ++i) {
            for (const Node& m : grown[i]) (m.dead || m.done || m.t > k.horizon ? ends : bucket[m.t]).push_back(m);
            grown[i].clear();
        }
    }
    const Node* best = nullptr;
    for (const Node& n : ends)
        if (!best || value(n) > value(*best)) best = &n;
    out[0] = best ? int(value(*best) * 100) : 0;
    out[1] = best ? best->dead : 1;
    out[2] = best ? best->home : int(x + 0.5f);
    out[3] = best ? best->steps : 0;
    for (int i = 0; best && i < best->steps; ++i) out[4 + i] = best->path[i];
}

// 标出没有支撑、马上要掉的格子
API void dig_loose(const uint8_t* kind, const uint8_t* fade, const uint8_t* slide, uint8_t* out) {
    World w{};
    std::memcpy(w.kind, kind, H * W);
    std::memcpy(w.fade, fade, H * W);
    std::memcpy(w.slide, slide, H * W);
    settle(w);
    std::memcpy(out, w.shake, H * W);
}

}

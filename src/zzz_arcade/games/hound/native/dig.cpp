// Forward rollouts for Soul Hounds III: moves the blocks and the hound forward by rules taken from
// guides and measured in recordings, and picks the next step with a beam search bucketed by time.
// One tick is 1/30 s. Row numbers grow downward. The top rows are remembered from after they
// scrolled out; the last row has not been seen and is treated as solid ground.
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
constexpr int HELPERS = 5;   // threads in addition to the main thread

enum Kind : uint8_t { EMPTY, RED, PURPLE, BLUE, WHITE, HARD, SOLID, POME, COIN, UNKNOWN };

struct Tuning {
    int shake;       // ticks without support before a block starts to fall
    int drop;        // ticks a falling block takes per cell
    int fade;        // ticks from digging a group of one color until it disappears
    int fall;        // ticks the hound takes to fall one cell
    int prick;       // ticks after touching a spiked side until the long spikes come out
    int thrust;      // ticks until the long spikes go back in
    // ticks of invincibility left, during which falling blocks, spikes and lasers do no harm
    int immune;
    int wave;        // ticks until the next wave of vertical lasers; negative if unknown
    int sweep;       // ticks until the next wave of horizontal lasers; negative if unknown
    float pome;      // value of a pomegranate
    float coin;      // value of an item
    float dig;       // value of each block dug; hard blocks count per hit
    float swat;      // extra value of digging a falling block, counted once per rollout
    float second;    // cost per extra second
    float risk;      // cost per tick with a shaking or falling block straight above
    float close;     // cost per tick with a falling block less than one cell above
    // bonus for continuing in the current direction, so equal sides do not cause dithering
    float lean;
    float middle;    // cost of standing in an outer column, per column away from the middle three
    float brink;     // cost per tick of being next to spikes that come out within 0.2 s
    // cost of waiting one second; later waits cost less, so that waiting first is not always
    // tempting
    float idle;
    // on the way to a pomegranate not eaten yet, count this share of its value, so detours are not
    // dropped halfway
    float scent;
    // cost per tick of staying in a column or row whose laser fires within half a second
    float linger;
    int horizon;     // ticks to look ahead
    int width;       // states kept per tick
};

bool colored(uint8_t k) { return k >= RED && k <= HARD; }

struct World {
    uint8_t kind[H][W];
    uint8_t hits[H][W];    // hits a hard block still needs
    uint8_t fade[H][W];    // disappearing, with this many ticks left
    uint8_t shake[H][W];   // ticks without support, 0 if supported
    uint8_t slide[H][W];   // falling: 1 + ticks spent on the way to the next cell, 0 if not falling
    // sides with spikes: left 1, right 2, up 4, down 8. Blocks with spikes neither fall nor can be
    // dug
    uint8_t spikes[H][W];
    // a touched spike block: ticks until the long spikes go back in; at most thrust means they are
    // out now, 0 means not touched
    uint8_t armed[H][W];
    // the ticks from and until which each column's and row's laser fires, excluding the last
    int16_t pillar[W][2], bar[H][2];
    bool dirty;

    // The spiked sides touched when standing at (r,c), passed to f one by one
    template <class F>
    void prickers(int r, int c, F f) const {
        if (c > 0 && spikes[r][c - 1] & 2) f(r, c - 1);
        if (c + 1 < W && spikes[r][c + 1] & 1) f(r, c + 1);
        if (r > 0 && spikes[r - 1][c] & 8) f(r - 1, c);
        if (r + 1 < H && spikes[r + 1][c] & 4) f(r + 1, c);
    }

    // Whether standing in this cell touches spikes that are out or come out within 0.3 s
    bool charged(int r, int c, int thrust) const {
        bool any = false;
        prickers(r, c, [&](int y, int x) { any |= armed[y][x] && armed[y][x] <= thrust + 9; });
        return any;
    }

    bool open(int r, int c) const { return kind[r][c] == EMPTY || kind[r][c] == POME || kind[r][c] == COIN; }
};

struct Dog {
    int r, c;
    int from;      // the column a sideways move started from, equal to c when standing
    int height;    // cells fallen in a row
    bool rising;   // jumping up, with the body still across the row below
    bool falling;  // falling one cell, with the body not fully out of the row above
};

struct Node {
    World w;
    Dog dog;
    int t;
    float gain;
    int8_t home;          // the column to go to first
    int8_t steps;
    int8_t path[STEPS];   // the actions taken, in order
    bool dead, done;
    bool swatted;         // has dug a falling block
    float chipped;        // points already counted for the half-broken hard block below
};

// Put the connected group of the same color from (r,c) into out, without falling or disappearing
// blocks
int flood(const World& w, int r, int c, int8_t (&mark)[H][W], int8_t id, int (&out)[H * W]) {
    int n = 0, head = 0;
    const uint8_t k = w.kind[r][c];
    // Disappearing blocks all flash white and their color is unknown, so neighbors count as one
    // group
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

// Recompute which groups are supported. Unsupported ones start counting, newly supported ones
// reset. A disappearing block holds up what is above it only if it is supported itself.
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

// Advance the blocks by one tick. Returns true if the hound's cell gets crushed.
bool step(World& w, const Dog& dog, const Tuning& k) {
    // Written as a flat array so the compiler can process a whole row at once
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
        // A block that has shaken long enough still waits until the one below has fully disappeared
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
                w.slide[r][c] = 0;   // something is right below, so stop in this cell
                landed[r][c] = any = w.dirty = true;
                continue;
            }
            if (mine && !food && w.slide[r][c] >= 2) crushed = true;
            // Key presses and recognition are delayed, so being crushed within the next few ticks
            // counts too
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
    // A falling block that reaches a whole cell sticks to a resting neighbor of the same color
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

// Rough number of seconds from each cell to the bottom of the picture: go around unbreakable blocks
// and avoid cells next to spikes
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

    // without (toR, toC) this is to the bottom of the picture, otherwise to that cell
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
        // Earlier is better, and a tiny difference is enough to rank them
        n.gain += (cell == POME ? k.pome : k.coin) * (1 - 0.0015f * n.t);
        cell = EMPTY;
        n.w.shake[n.dog.r][n.dog.c] = n.w.slide[n.dog.r][n.dog.c] = 0;
        n.w.dirty = true;
    }

    // Each laser wave fires in two random columns, and the warning leaves just enough time to move
    // aside. The fewer columns are reachable, the worse: with only the current one, two times in
    // seven are fatal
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

    // Each horizontal wave fires in one or two rows, and the warning means moving down. Without a
    // place to dig down within two columns, this row's laser cannot be avoided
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
                // Only one cell away now, so any delay in the real controls means getting crushed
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
            // Leaving at the last moment fails if one hit misses or a block drops in beside it
            const auto due = [&](const int16_t (&span)[2]) { return n.t < span[0] && n.t + 15 >= span[0]; };
            if (due(n.w.pillar[n.dog.c]) || due(n.w.bar[n.dog.r])) n.gain -= k.linger;
            // Entering just before a laser fires is fatal if a key is one or two ticks late or a
            // block disappears slowly; if already inside and trying to escape, moving still beats
            // waiting to die
            const auto rash = [&](const int16_t (&span)[2]) { return n.t < span[0] && n.t + 6 >= span[0]; };
            if ((n.dog.falling && rash(n.w.bar[n.dog.r])) || (n.dog.from != n.dog.c && rash(n.w.pillar[n.dog.c]))) n.gain -= 6;
            // The beam is almost a cell wide: with the neighboring column firing, being unable to
            // move away on the other side, or moving toward it without stopping in time, gets hit
            // one time in five.
            // With both sides firing it is stuck in between, and the slightest offset is fatal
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
                // Still next to spikes that are about to come out, so one missed hit means no
                // escape
                if (armed && armed <= k.thrust + 6) n.gain -= k.brink;
                if (!armed) armed = k.prick + k.thrust;
            };
            n.w.prickers(n.dog.r, n.dog.c, touch);
            // While moving sideways the body has not yet left the old column
            if (n.dog.from != n.dog.c) n.w.prickers(n.dog.r, n.dog.from, touch);
            if (n.dog.rising) n.w.prickers(n.dog.r + 1, n.dog.c, touch);
            if (stabbed) {
                n.dead = true;
                return false;
            }
        }
        return true;
    }

    // With nothing below, fall all the way. plunge means diving while falling.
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

    // Dig (r,c), then stay locked for lock ticks. A hard block takes one hit at a time and can be
    // left half-broken; returns whether it was dug through
    bool dig(Node& n, int r, int c, int lock) const {
        n.gain += k.dig;
        if (n.w.slide[r][c] && !n.swatted) {
            n.swatted = true;
            n.gain += k.swat;
        }
        if (n.w.kind[r][c] == HARD) {
            if (n.w.hits[r][c] > 1) {
                --n.w.hits[r][c];
                // The hit on the block below is saved later; digging through shortens the way
                // anyway, so take it back then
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

    // Move sideways from column from to column to, with left cells to go until the center crosses
    // the border
    bool walk(Node& n, int from, int to, float left) const {
        int ticks = int(left * 6.25f + 0.5f);
        // Starting from the middle of a cell, the body reaches into the next column after 0.4 cells
        if (from != to && left > 0.5f) {
            if (!pass(n, 2)) return false;
            ticks -= 2;
        }
        n.dog.from = from;
        n.dog.c = to;
        if (!pass(n, ticks)) return false;
        // Starting halfway, half of the body is still in the column with the laser or spikes right
        // after crossing, and only the middle is safe; with nothing below it falls straight and
        // ends up centered
        if (from != to && left < 1 && (n.w.pillar[from][1] > n.t || n.w.charged(n.dog.r, from, k.thrust)) && !(n.dog.r + 1 < H && n.w.open(n.dog.r + 1, to)) && !pass(n, 3)) return false;
        n.dog.from = to;
        eat(n);
        return true;
    }

    // Eat the pomegranate or item at (r,c) without moving the hound
    void pull(Node& n, int r, int c) const {
        n.gain += (n.w.kind[r][c] == POME ? k.pome : k.coin) * (1 - 0.0015f * n.t);
        n.w.kind[r][c] = EMPTY;
        n.w.shake[r][c] = n.w.slide[r][c] = 0;
        n.w.dirty = true;
        pass(n, 7);
    }

    // Actions: 0 wait, 1 down, 2 left, 3 right, 4 up left, 5 up right, 6 down and dive, 7 left and
    // dive, 8 right and dive, 9 pull from the left, 10 pull from the right, 11 pull from above, 12
    // only dig left, 13 only dig right, 14 dig up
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
                // The crystals every hundred meters all shatter with one hit, and what lies below
                // is not visible yet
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
            // 0.05 s after the jump key the body is already up: it can touch spikes and lasers
            // beside the row above, but has not escaped those of this row
            if (!pass(n, 1)) return true;
            n.dog.r = r - 1;
            n.dog.rising = true;
            if (!pass(n, 5)) return true;
            n.dog.rising = false;
            if (!n.w.open(r - 1, side)) {   // a block has dropped into that cell during the jump
                n.dead = true;
                return true;
            }
            // Jumping up and landing takes about 0.47 s, measured
            if (walk(n, c, side, 0.8f) && pass(n, 3)) sink(n, false);
            return true;
        }
        const uint8_t next = n.w.kind[r][side];
        if (next == SOLID || next == UNKNOWN) return false;
        if (!n.w.open(r, side) && !dig(n, r, side, 6)) return true;
        if (!n.w.open(r, side)) return false;   // another block has dropped in from above
        if (walk(n, c, side, n.w.open(std::min(r + 1, H - 1), side) ? 0.6f : 1)) sink(n, a >= 7);
        return true;
    }
};

// Several threads share n jobs. Work is handed out every tick only fractions of a millisecond
// apart, so they spin instead of sleeping.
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

// Which direction each action holds: -1 left, 1 right, 2 down, 0 none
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

// kind/hits/shake/slide are H*W each, and pillar/bar are the first and last laser tick of each
// column and row. The hound is in row row, its x may lie between two columns, it is locked for lock
// more ticks after digging, and going is the direction being held (-1 left, 1 right, 2 down, 9
// none). out receives (expected score*100, whether it dies, column to go to first, number of
// actions, actions...); reserve 4+32 entries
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
    // With a visible way down, do not collect points by digging around; head for the exit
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
    // Extra score of eating the best pomegranate first and then going down, compared with going
    // straight down; 0 if the detour is too long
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
    // Bonus for continuing after walking one empty cell, slightly less than the time that cell
    // costs; any more and it would walk forever without digging
    const float keep = 0.8f * k.second * 6.25f / 30;
    // The hound stands in the column its center is in, and falling moves it to the middle of that
    // column
    const int here = std::clamp(int(std::floor(x + 0.5f)), 0, W - 1);
    for (int to = here - 1; to <= here + 1; ++to) {
        const float left = to == here ? 0 : 0.5f - (x - here) * (to - here);
        // Still far from the other column, this is the same as standing in place and then walking
        // there
        if (to < 0 || to >= W || left > 0.4f || !root.w.open(row, to)) continue;
        Node n = root;
        n.home = to;
        n.dog = {row, here, here, 0};
        if (to - here == going && going) n.gain += keep * left;
        // Standing off center, the body reaches into a column with a laser or spikes and must
        // center itself first. It is there already, so these ticks are not counted as fatal;
        // otherwise every path would be fatal and it might walk into the spikes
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
    // Results of one step from each state, stored per state so that the order of merging does not
    // depend on thread timing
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
        // Digging in a different order often leads to the same state, so keep only the best score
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

// Mark cells without support that are about to fall
API void dig_loose(const uint8_t* kind, const uint8_t* fade, const uint8_t* slide, uint8_t* out) {
    World w{};
    std::memcpy(w.kind, kind, H * W);
    std::memcpy(w.fade, fade, H * W);
    std::memcpy(w.slide, slide, H * W);
    settle(w);
    std::memcpy(out, w.shake, H * W);
}

}

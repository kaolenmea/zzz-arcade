// Forward rollout planner: simulates the next few seconds many times for each option (direction ×
// boost × follow-up policy) and picks the one with the best expected value.
#pragma once
#include "loop.h"
#include <atomic>
#include <vector>

struct Tune {
    float horizon = 3.2f;      // rollout length (seconds)
    int min_steps = 16, max_steps = 70;
    float death = 4000;        // cost of dying (in beans)
    float grow = 40, lose = 40;  // value of each segment gained or lost
    // Probability of missing a turn, three times the measured value: rollouts never miss a key by
    // themselves, and looking at only these few cells underestimates the danger of hugging an edge
    float miss = 0.003f, miss_boost = 0.009f, miss_eat = 0.015f, miss_boost_eat = 0.03f;
    float boost_cost = 0.5f;
    // penalty per cell to the nearest food; the cap must stay far below one bean, or the snake
    // guards beans without eating them
    float food_pull = 0.2f;
    float ucb = 1.0f;
    float decay = 0.6f;
    float lcb = 1.0f;
    // value of eating a star: 8.5 s of invincibility, of which rollouts only see the beginning
    float star = 100;
    float loop = 6;            // value of each body segment that lies along the outer loop
    // penalty at 30 cells (of travel) from the own tail, decreasing in proportion when closer
    float tail_pull = 60;
};

// eat beans, chase the tail, flee enemies, coil along edges, ram gold snakes, circle the outer loop
enum Policy { P_FOOD, P_TAIL, P_FLEE, P_COIL, P_HUNT, P_LOOP, POLICIES };

struct Arm { int dir; bool boost; int policy; };

// While waiting for an exit to open, using up to this share of the open space counts as safe. With
// turns and obstacles, not every cell can really be used
inline float SLACK = 1.0f;

// How many cells can be reached from from, stopping early at limit. trap is the danger of dying in
// this space, 0 to 1:
// the steps until the first own segment on its edge moves away, as a share of the space
inline int flood(const World& w, int from, int limit, float& trap) {
    trap = 0;
    if (from == w.p.tail()) return limit;  // right behind the tail the way ahead always opens up
    Grid g; g.clear(); g.add(from);
    int n = 1;
    for (int i = 0; g.grow(w.open); ++i) if ((i & 3) == 3 && (n = g.count()) >= limit) return n;
    n = g.count();
    // The k-th segment from the tail moves away after k+1 steps; food already eaten, and food in
    // this space, makes it stay longer
    int wait = w.p.grow;
    for (int i = 1; i < 29; ++i) wait += __builtin_popcount(g.r[i] & w.bait.r[i]);
    for (int k = 0; k < w.p.len - 1 && k + 1 + wait <= n; ++k) {
        int c = w.p.at(w.p.len - 1 - k);
        for (int q : DIRS) if (g.has(c + q)) {
            trap = std::max(0.0f, ((float)(k + 1 + wait) / n - SLACK) / (1.001f - SLACK));
            return n;
        }
    }
    trap = 1;
    return n;
}

// Steps from from to a cell next to to; returns cap if unreachable or farther than cap
inline int walk(const World& w, int from, int to, int cap) {
    Grid g; g.clear(); g.add(to);
    for (int i = 0; i < cap; ++i) {
        for (int q : DIRS) if (g.has(from + q)) return i;
        if (!g.grow(w.open)) return cap;
    }
    return cap;
}

struct Pilot {  // simplified policy the player follows in rollouts
    // Expand backwards from the targets and return the option that is reached first
    int nearest(const World& w, const Grid& goal, int h, const int* opt, int n, Rng& r) {
        Grid g = goal;
        do {
            int hit[4], k = 0;
            for (int i = 0; i < n; ++i) if (g.has(h + DIRS[opt[i]])) hit[k++] = opt[i];
            if (k) return hit[r.below(k)];
        } while (g.grow(w.open));
        return -1;
    }
    int choose(World& w, int policy, const Loop* loop, Rng& r) {
        Snake& p = w.p;
        int h = p.head();
        bool rb = w.t < w.rainbow;
        int opt[4], n = 0;
        for (int d = 0; d < 4; ++d) {
            if (d == opp(p.dir)) continue;
            uint8_t o = w.occ[h + DIRS[d]];
            bool tail = h + DIRS[d] == p.tail() && p.grow == 0;
            // circling head to tail leaves no room for enemies
            if (tail && policy == P_TAIL) return d;
            if (o == FREE || tail || (rb && o >= ENEMY)) opt[n++] = d;
        }
        if (n == 0) return p.dir;
        if (n == 1) return opt[0];
        float risk[4] = {0, 0, 0, 0};
        bool hunt = false;
        for (int i = 0; i < n; ++i) {
            int c = h + DIRS[opt[i]], fr = 0;
            for (int q : DIRS) fr += w.occ[c + q] == FREE;
            if (fr == 0) risk[i] += 300;
            if (rb) continue;
            for (int j = 0; j < w.ne; ++j) if (w.e[j].live()) {
                int eh = w.e[j].head();
                if (gap(eh, c) == 1 && eh + DIRS[opp(w.e[j].dir)] != c) {
                    if (w.e[j].kind == GOLD && p.len > w.e[j].len + 3 && opt[i] == opp(w.e[j].dir)) { risk[i] -= 20; hunt = true; }
                    else risk[i] += w.e[j].len < p.len ? 40 : 150;
                }
            }
        }
        // If the options are not connected within the ring around the head, compare the space each
        // can reach
        static const int RING[8] = {-STRIDE, -STRIDE + 1, 1, STRIDE + 1, STRIDE, STRIDE - 1, -1, -STRIDE - 1};
        int groups = 0; bool in = w.occ[h + RING[7]] == FREE;
        for (int i = 0; i < 8; ++i) { bool fr = w.occ[h + RING[i]] == FREE; groups += fr && !in; in = fr; }
        if (groups > 1) {
            int need = p.len + p.grow + 4;
            for (int i = 0; i < n; ++i) {
                float trap; int a = flood(w, h + DIRS[opt[i]], need, trap);
                if (a < need) risk[i] += (4 + 116 * trap) * (1 - (float)a / need) + 20 * trap;
            }
        }
        float lo = 1e9f; for (int i = 0; i < n; ++i) lo = std::min(lo, risk[i]);
        int keep[4], k = 0;
        for (int i = 0; i < n; ++i) if (risk[i] <= lo + 2) keep[k++] = opt[i];
        if (k == 1 || hunt) return keep[0];
        int pick = -1;
        if (policy == P_LOOP) {
            for (int i = 0; i < k; ++i) if (h + DIRS[keep[i]] == loop->next[h]) return keep[i];
            Grid g; g.clear();
            for (int c : loop->cells) g.add(c);
            pick = nearest(w, g, h, keep, k, r);
        }
        if (policy == P_HUNT) {
            Grid g; g.clear();
            for (int i = 0; i < w.ne; ++i) if (w.e[i].live() && w.e[i].kind == GOLD && w.e[i].len < p.len) g.add(w.e[i].head());
            pick = nearest(w, g, h, keep, k, r);
            if (pick < 0) policy = P_FOOD;
        }
        if (policy == P_FOOD) pick = nearest(w, w.bait, h, keep, k, r);
        // fill cells with fewer exits first, because filling the pocket lasts longest
        if (policy == P_COIL) {
            int bv = 100;
            for (int i = 0; i < k; ++i) {
                int c = h + DIRS[keep[i]], fr = 0;
                for (int q : DIRS) fr += w.occ[c + q] == FREE;
                int v = fr * 4 + r.below(3);
                if (v < bv) { bv = v; pick = keep[i]; }
            }
            return pick;
        }
        if (policy == P_FLEE) {
            float bv = -1e9f;
            for (int i = 0; i < k; ++i) {
                int c = h + DIRS[keep[i]];
                int near = 15;
                for (int j = 0; j < w.ne; ++j) if (w.e[j].live()) near = std::min(near, gap(w.e[j].head(), c));
                float v = near + 0.7f * std::min<int>(AT.edge[c], 3) + 0.6f * r.uni() + 0.3f * (keep[i] == p.dir);
                if (v > bv) { bv = v; pick = keep[i]; }
            }
            return pick;
        }
        if (pick < 0) { Grid g; g.clear(); g.add(p.tail()); pick = nearest(w, g, h, keep, k, r); }
        return pick >= 0 ? pick : keep[r.below(k)];
    }
};

// If lead is not negative the next step is already fixed (its key has been sent): root.p.next is
// when it finishes, and arm applies from the step after it
inline double rollout(const World& root, const Arm& arm, const Model& m, const Tune& tn, const Loop* loop, uint64_t seed, int lead) {
    static thread_local World w; static thread_local Pilot pilot;
    w = root;
    Rng r(seed);
    w.units = 0; w.grown = 0; w.lost = 0; w.stars = 0;
    // Only a range is known for how far an enemy is into its cell, so draw it at random in each
    // rollout. A hidden one may already have moved on, so let it catch up first
    for (int i = 0; i < w.ne; ++i) {
        Snake& s = w.e[i];
        s.next = w.t - (s.lo + r.uni() * (s.hi - s.lo)) + s.dt;
        // Measured: 3% of the time a tail expected to move stays, because it has just eaten and
        // that is not visible yet
        if (s.live() && s.grow == 0 && r.uni() < 0.03f) s.grow = 1;
    }
    if (lead < 0) w.p.next = w.t + w.stride(arm.boost, arm.boost ? PRESS : RELEASE);
    int dir = lead < 0 ? arm.dir : lead, steps = 0;
    float end = w.t + tn.horizon;
    // Earlier is worth more, or eating beans would be put off forever
    double v = 0, units = 0; int grown = 0, lost = 0, stars = 0;
    // When circling, grow only until the loop is just filled; more would need extra bends
    const int room = loop ? std::max(0, (int)loop->cells.size() - root.p.len - root.p.grow) : 1 << 20;
    auto worth = [&](int n) { return tn.grow * (n <= room ? n : 2 * room - n); };
    auto settle = [&] {
        if (w.units == units && w.grown == grown && w.lost == lost) return;
        double g = w.units - units + worth(w.grown) - worth(grown) - tn.lose * (w.lost - lost) + tn.star * (w.stars - stars);
        v += g * (1 - tn.decay * (w.t - root.t) / tn.horizon);
        units = w.units; grown = w.grown; lost = w.lost; stars = w.stars;
    };
    // Where the way ahead is blocked and a turn is required, add the cost of dying weighted by the
    // probability of missing the turn
    float ate = -9;
    auto turn = [&](int d) {
        Snake& p = w.p;
        if (d == p.dir) return;
        int c = p.head() + DIRS[p.dir];
        uint8_t o = w.occ[c];
        if (o == FREE || (w.t < w.rainbow && o >= ENEMY) || (c == p.tail() && p.grow == 0)) return;
        bool fast = w.boost || w.t < w.arrow, eat = w.t - ate < 0.2f;
        float q = eat ? (fast ? tn.miss_boost_eat : tn.miss_eat) : fast ? tn.miss_boost : tn.miss;
        v -= q * tn.death * (1 - 0.35f * std::min(1.0f, (w.t - root.t) / tn.horizon));
    };
    while (!w.dead) {
        int who = -1; float tm = w.p.next;
        for (int i = 0; i < w.ne; ++i) if (w.e[i].alive && w.e[i].next < tm) { tm = w.e[i].next; who = i; }
        if ((tm > end && steps >= tn.min_steps) || steps >= tn.max_steps) break;
        w.t = std::max(w.t, tm);
        if (who >= 0) { enemy_move(w, who, m, r); w.e[who].next += w.e[who].dt; settle(); continue; }
        int before = w.grown;
        player_move(w, dir, m);
        settle();
        if (w.dead) break;
        if (w.grown != before) ate = w.t;
        bool first = ++steps == 1 && lead >= 0;
        dir = first ? arm.dir : pilot.choose(w, arm.policy, loop, r);
        turn(dir);
        w.p.next = w.t + (first ? w.stride(arm.boost, arm.boost ? PRESS_READY : RELEASE) : w.pdt());
    }
    if (arm.boost) v -= tn.boost_cost;
    if (w.dead) {
        float frac = std::min(1.0f, (w.t - root.t) / tn.horizon);
        v -= tn.death * (1 - 0.35f * frac);
    } else {
        float trap; int need = w.p.len + w.p.grow + 4;
        int a = flood(w, w.p.head(), need, trap);
        if (a < need) v -= tn.death * 0.6 * trap * (1 - (double)a / need);
        v -= tn.tail_pull * walk(w, w.p.head(), w.p.tail(), 30) / 30;
        if (loop) v += tn.loop * loop->along(w.p);
        int h = w.p.head(), best = 99;
        for (int k = 0; k < w.nf; ++k) if (int c = w.fl[k]; w.food[c] && w.food[c] != ARROW) best = std::min(best, gap(c, h));
        if (best < 99) v -= tn.food_pull * std::min(best, 30);
    }
    return v;
}

struct Stat { std::atomic<int> n{0}, claimed{0}; std::atomic<double> sum{0}, sq{0}; };

struct Search {
    std::vector<Arm> arms;
    std::vector<Stat> st;
    const World& root;
    World at;  // state when the option takes effect
    int lead;
    const Loop* loop;  // null when not circling
    Search(const World& from, const Model& m, int lead_, const Loop* loop_) : root(from), at(from), lead(lead_), loop(loop_) {
        if (lead >= 0) player_move(at, lead, m);
        const World& w = at;
        if (w.dead) return;
        bool gold = false;
        for (int i = 0; i < w.ne; ++i) gold |= w.e[i].live() && w.e[i].kind == GOLD && w.e[i].len + 3 < w.p.len;
        float trap; int need = w.p.len + w.p.grow + 4;
        bool pocket = flood(w, w.p.head(), need, trap) < need;
        for (int d = 0; d < 4; ++d) {
            if (d == opp(w.p.dir)) continue;
            int c = w.p.head() + DIRS[d];
            uint8_t o = w.occ[c];
            bool enter = o == FREE || (c == w.p.tail() && w.p.grow == 0);
            if (o >= ENEMY) {
                // Heads that can be rammed, tails that will probably be gone on arrival, and
                // dissolving bodies
                const Snake& e = w.e[o - ENEMY];
                enter = w.t < w.rainbow || e.dying || (c == e.head() ? e.len < w.p.len && d == opp(e.dir) : c == e.tail() && e.grow == 0);
            }
            if (!enter) continue;
            // A green arrow plus boost is too fast to turn in time
            for (int b = 0; b <= (w.t >= w.arrow); ++b)
                for (int p = 0; p < POLICIES; ++p) if ((p != P_HUNT || gold) && (p != P_COIL || pocket) && (p != P_LOOP || loop)) arms.push_back({d, b != 0, p});
        }
        st = std::vector<Stat>(arms.size());
    }
    // Take one rollout job: 4 for each arm first, then focus on promising options by UCB
    int pick(const Tune& tn) {
        int best = 0; double bv = -1e18, total = 0;
        double lo = 1e18, hi = -1e18;
        for (size_t i = 0; i < arms.size(); ++i) {
            int c = st[i].claimed.load(std::memory_order_relaxed);
            if (c < 4) return (int)i;
            int n = st[i].n.load(std::memory_order_relaxed);
            total += c;
            if (n) { double mu = st[i].sum.load(std::memory_order_relaxed) / n; lo = std::min(lo, mu); hi = std::max(hi, mu); }
        }
        double lg = std::log(total + 1);
        for (size_t i = 0; i < arms.size(); ++i) {
            int c = st[i].claimed.load(std::memory_order_relaxed), n = st[i].n.load(std::memory_order_relaxed);
            double mu = lo, sd = 200;
            if (n) {
                mu = st[i].sum.load(std::memory_order_relaxed) / n;
                sd = std::sqrt(std::max(0.0, st[i].sq.load(std::memory_order_relaxed) / n - mu * mu) + 1600);
            }
            double u = mu + tn.ucb * sd * std::sqrt(lg / c);
            if (u > bv) { bv = u; best = (int)i; }
        }
        return best;
    }
    void once(const Model& m, const Tune& tn, uint64_t seed) {
        int a = pick(tn);
        int k = st[a].claimed.fetch_add(1, std::memory_order_relaxed);
        double v = rollout(root, arms[a], m, tn, loop, seed + (uint64_t)k * 7919, lead);
        st[a].sum.fetch_add(v, std::memory_order_relaxed);
        st[a].sq.fetch_add(v * v, std::memory_order_relaxed);
        st[a].n.fetch_add(1, std::memory_order_relaxed);
    }
    int best(const Tune& tn) const {
        int b = -1; double bv = -1e18;
        for (size_t i = 0; i < arms.size(); ++i) {
            int n = st[i].n.load(); if (!n) continue;
            // Options with few rollouts may just have been lucky, so compare the lower confidence
            // bounds
            double mu = st[i].sum.load() / n, var = std::max(0.0, st[i].sq.load() / n - mu * mu) + 3600;
            double v = mu - tn.lcb * std::sqrt(var / n);
            if (v > bv) { bv = v; b = (int)i; }
        }
        return b;
    }
};

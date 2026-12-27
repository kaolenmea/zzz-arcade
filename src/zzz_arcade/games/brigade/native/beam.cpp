// Steering for dodging: looks over four seconds ahead, going in one of eight directions or standing
// still in each section, with enemies chasing the simulated character all the way.
// Adds up the expected hits and what is collected, keeps the best few continuations of each first
// step, and returns the cost of each of the nine first steps.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

// Matches _Weights in steering.py item by item
struct Weights {
    float hit;                       // one hit
    float keep, turn;                // changing direction now, and changing it during the rollout
    float idle;                      // standing still for a second with enemies around
    // how close an enemy must be to hit, how blurred that limit is, and how many more pixels it
    // blurs per second ahead
    float touch, sigma, blur;
    float slow;                      // share of the enemies' chase left after two seconds
    float nova;                      // extra bullet hits per second next to a boss
    // discounts per second for gains and losses, and for enemy positions
    float decay, fade;
    float crowd, crowd_reach;        // enemies around at the end of the rollout
    float wall, wall_reach, corner;  // closeness to walls and corners at the end of the rollout
    float pull, pull_reach;          // things not collected by the end of the rollout
    float engage, engage_reach;      // too far from enemies to hit them at the end of the rollout
};

namespace {

constexpr int MOBS = 96, LOOT = 64, LEGS = 16, STEPS = 8;
constexpr float DIAGONAL = .70710678f;
// Directions in the same order as KEYS in steering.py, 0 is standing still
constexpr float UX[9] = {0, 1, DIAGONAL, 0, -DIAGONAL, -1, -DIAGONAL, 0, DIAGONAL};
constexpr float UY[9] = {0, 0, DIAGONAL, 1, DIAGONAL, 0, -DIAGONAL, -1, -DIAGONAL};
// How far the body center and the collecting point are above the feet
constexpr float BODY = 45, GRAB = 25;
// Bullets have a flat hit area, 50 half-width and 34 half-height
constexpr float FLAT = 1.47f;

struct Node {
    float x, y, cost, score;
    uint64_t got;
    int8_t dir, first;
    float mob_x[MOBS], mob_y[MOBS];
    Node() {}
};

struct World {
    int mobs, bullets, charges, loots;
    const float *bullet, *charge, *loot, *box;
    float count[MOBS], speed[MOBS], big[MOBS];
    float pace;
    bool boss;
};

// Copy only the enemy positions that are used
void copy(Node& to, const Node& from, int mobs) {
    std::memcpy(static_cast<void*>(&to), &from, offsetof(Node, mob_x));
    std::memcpy(to.mob_x, from.mob_x, sizeof(float) * mobs);
    std::memcpy(to.mob_y, from.mob_y, sizeof(float) * mobs);
}

float smooth(float u) {
    u = std::clamp(u, 0.f, 1.f);
    return u * u * (3 - 2 * u);
}

// Two things each move in a straight line and their relative position changes from (ax, ay) by (vx,
// vy); the distance when they are closest
float closest(float ax, float ay, float vx, float vy) {
    float when = std::clamp(-(ax * vx + ay * vy) / std::max(vx * vx + vy * vy, 1e-3f), 0.f, 1.f);
    return std::hypot(ax + vx * when, ay + vy * when);
}

// Expected hits of this small step, going in direction dir for dt seconds from time t
float advance(Node& s, const World& w, const Weights& p, int dir, float t, float dt, float trust) {
    const float x = s.x, y = s.y;
    s.x = std::clamp(s.x + UX[dir] * w.pace * dt, w.box[0], w.box[2]);
    s.y = std::clamp(s.y + UY[dir] * w.pace * dt, w.box[1], w.box[3]);
    const float cx = s.x, cy = s.y - BODY, dx = s.x - x, dy = s.y - y;
    const float soft = p.sigma + p.blur * (t + dt), rim = p.touch + 2 * soft, scale = 1 / (4 * soft);
    const float chase = dt * (1 - p.slow * std::min((t + dt * .5f) * .5f, 1.f));
    float touching = 0, boss = 1e9f;
    for (int i = 0; i < w.mobs; i++) {
        float mx = cx - s.mob_x[i], my = cy - s.mob_y[i], gap = std::sqrt(mx * mx + my * my) + 1e-3f;
        float go = std::min(w.speed[i] * chase, std::max(gap - 20, 0.f)) / gap;
        s.mob_x[i] += mx * go;
        s.mob_y[i] += my * go;
        gap *= 1 - go;
        boss = std::min(boss, gap + 1e4f * (1 - w.big[i]));
        float u = std::min(std::max((rim - gap) * scale, 0.f), 1.f);
        touching += u * u * (3 - 2 * u);
    }
    // Touching one enemy or a whole group hits equally often, about once per second
    float hits = (1 - std::exp(-touching * trust)) * dt;
    if (w.boss) hits += p.nova * dt * smooth((450 - boss) / 150);
    const float share = std::min(1.f, dt / .1f);
    // _peril in steering.py calculates bullets within the next second more precisely; counting them
    // here again would conflict with it and miss gaps between bullets
    for (int k = 0; k < w.bullets && t > .95f; k++) {
        const float* b = w.bullet + 4 * k;
        float gap = closest(b[0] + b[2] * t - x, (b[1] + b[3] * t - (y - BODY)) * FLAT, b[2] * dt - dx, (b[3] * dt - dy) * FLAT);
        hits += smooth((56 + p.blur * .5f * t - gap) / 16) * share * .6f;
    }
    // Large ones stop charging after half a second
    const float from = std::min(t, .5f), to = std::min(t + dt, .5f);
    for (int k = 0; k < w.charges; k++) {
        const float* c = w.charge + 5 * k;
        float gap = closest(c[0] + c[2] * from - x, c[1] + c[3] * from - (y - BODY), c[2] * (to - from) - dx, c[3] * (to - from) - dy);
        hits += smooth((c[4] + p.touch - gap) / 20 + .5f) * share * .4f;
    }
    return hits;
}

void grab(Node& s, const World& w, float worth) {
    for (int k = 0; k < w.loots; k++) {
        const float* l = w.loot + 4 * k;
        float dx = l[0] - s.x, dy = l[1] - (s.y - GRAB);
        if (!(s.got >> k & 1) && dx * dx + dy * dy < l[3] * l[3]) {
            s.got |= 1ull << k;
            s.cost -= l[2] * worth;
        }
    }
}

// What happens after stopping here
float outlook(const Node& s, const World& w, const Weights& p, float t) {
    const float cx = s.x, cy = s.y - BODY;
    float crowd = 0, nearest = 1e9f;
    for (int i = 0; i < w.mobs; i++) {
        float dx = cx - s.mob_x[i], dy = cy - s.mob_y[i], gap = std::sqrt(dx * dx + dy * dy);
        nearest = std::min(nearest, gap);
        float u = std::max(1 - gap / p.crowd_reach, 0.f);
        crowd += w.count[i] * u * u;
    }
    const float ex = std::max(1 - std::min(s.x - w.box[0], w.box[2] - s.x) / p.wall_reach, 0.f);
    const float ey = std::max(1 - std::min(s.y - w.box[1], w.box[3] - s.y) / p.wall_reach, 0.f);
    float cost = p.crowd * std::exp(-p.fade * t) * crowd + p.wall * (ex * ex + ey * ey) + p.corner * ex * ey;
    // Without visible enemies, go toward the middle of the map
    if (w.mobs) cost += p.engage * std::clamp((nearest - p.engage_reach) / 300, 0.f, 1.f);
    else cost += p.engage * std::hypot(s.x - (w.box[0] + w.box[2]) / 2, s.y - (w.box[1] + w.box[3]) / 2) / 800;
    float left = 0;
    for (int k = 0; k < w.loots; k++) {
        const float* l = w.loot + 4 * k;
        if (s.got >> k & 1) continue;
        float far = std::max(std::hypot(l[0] - s.x, l[1] - (s.y - GRAB)) - l[3], 0.f);
        // What is not collected yet must not be worth more than what is, or it would stand in front
        // of a pile of coins without taking them
        left += l[2] * std::min(p.pull * p.pull_reach / (far + p.pull_reach), 1.f);
    }
    return cost - left * std::exp(-p.decay * t);
}

}  // namespace

// All positions are map coordinates. mob rows are x y count speed large, bullet rows x y vx vy,
// charge rows x y vx vy radius, loot rows x y coins reach; box is where the feet can go, and
// section i takes steps[i] small steps of dts[i] seconds
API void beam(
    float x, float y, float pace, int last, const float* mob, int mobs, const float* bullet, int bullets, const float* charge, int charges,
    const float* loot, int loots, const float* box, const Weights* weights, const int* steps, const float* dts, int legs, int width, float* out
) {
    const Weights& p = *weights;
    World w{mobs, bullets, charges, loots, bullet, charge, loot, box, {}, {}, {}, pace, false};
    Node root;
    root.x = x;
    root.y = y;
    root.cost = 0;
    root.got = 0;
    root.dir = last;
    root.first = 0;
    for (int i = 0; i < mobs; i++) {
        root.mob_x[i] = mob[5 * i];
        root.mob_y[i] = mob[5 * i + 1];
        w.count[i] = mob[5 * i + 2];
        w.speed[i] = mob[5 * i + 3];
        w.big[i] = mob[5 * i + 4];
        w.boss |= w.big[i] > 0;
    }
    float trust[LEGS][STEPS], price[LEGS][STEPS], clock = 0;
    for (int leg = 0; leg < legs; leg++)
        for (int k = 0; k < steps[leg]; k++) {
            price[leg][k] = p.hit * std::exp(-p.decay * clock);
            clock += dts[leg];
            trust[leg][k] = std::exp(-p.fade * clock);
        }
    static thread_local std::vector<Node> now, next;
    static thread_local std::vector<int> order, seen[9];
    now.assign(1, root);
    float t = 0;
    for (int leg = 0; leg < legs; leg++) {
        const float worth = std::exp(-p.decay * t), end = t + steps[leg] * dts[leg];
        next.clear();
        for (const Node& from : now)
            for (int dir = 0; dir < 9; dir++) {
                Node& s = next.emplace_back();
                copy(s, from, mobs);
                s.dir = dir;
                if (leg == 0) s.first = dir;
                if (from.dir && dir != from.dir) {
                    float along = UX[dir] * UX[from.dir] + UY[dir] * UY[from.dir];
                    // Going back and forth gets it surrounded, so turning and stopping cost
                    // something. Without enemies stopping is free, otherwise not even a coin would
                    // be worth walking for on an empty field
                    if (dir) s.cost += (leg ? p.turn : p.keep) * worth * ((1 - along) * .5f + .3f);
                    else if (mobs || !leg) s.cost += (leg ? p.turn : p.keep) * worth * .6f;
                }
                // It has to move sooner or later, and without a small cost it would put that off
                // until enemies are right there
                if (!dir && mobs) s.cost += p.idle * (end - t) * worth;
                float at = t;
                for (int k = 0; k < steps[leg]; k++, at += dts[leg]) s.cost += price[leg][k] * advance(s, w, p, dir, at, dts[leg], trust[leg][k]);
                grab(s, w, std::exp(-p.decay * end));
                s.score = s.cost + outlook(s, w, p, end);
            }
        t = end;
        if (leg == legs - 1) break;
        // Keep width continuations per first step, and only the best of those reaching the same
        // cell
        order.resize(next.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = i;
        std::sort(order.begin(), order.end(), [](int a, int b) { return next[a].score < next[b].score; });
        for (auto& cells : seen) cells.clear();
        now.clear();
        for (int i : order) {
            const Node& s = next[i];
            auto& cells = seen[s.first];
            int cell = int(s.x / 40) * 1000 + int(s.y / 40);
            if (int(cells.size()) >= width || std::find(cells.begin(), cells.end(), cell) != cells.end()) continue;
            cells.push_back(cell);
            now.push_back(s);
        }
    }
    std::fill(out, out + 9, 1e9f);
    for (const Node& s : next) out[s.first] = std::min(out[s.first], s.score);
}

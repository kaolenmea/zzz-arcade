// C interface of the planner, called from Python through ctypes
#include "planner.h"
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <memory>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using Clock = std::chrono::steady_clock;

struct Pool {
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable wake, idle;
    uint64_t job = 0;
    int busy = 0;
    bool stop = false;
    Search* search = nullptr;
    Model model;
    Tune tune;
    Loop ring;
    uint64_t seed = 0;
    Clock::time_point deadline;

    explicit Pool(int n) {
        for (int i = 0; i < n; ++i) threads.emplace_back([this] { loop(); });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> l(mu); stop = true; }
        wake.notify_all();
        for (auto& t : threads) t.join();
    }
    void loop() {
        uint64_t done = 0;
        std::unique_lock<std::mutex> l(mu);
        while (true) {
            wake.wait(l, [&] { return stop || job != done; });
            if (stop) return;
            done = job;
            l.unlock();
            while (Clock::now() < deadline) search->once(model, tune, seed);
            l.lock();
            if (--busy == 0) idle.notify_one();
        }
    }
    void run(Search& s, uint64_t sd, Clock::time_point until) {
        std::unique_lock<std::mutex> l(mu);
        search = &s; seed = sd; deadline = until;
        busy = (int)threads.size();
        ++job;
        wake.notify_all();
        idle.wait(l, [&] { return busy == 0; });
    }
};

// At this many segments the snake starts circling the outer ring (one lap is 104 cells)
constexpr int LOOP_FROM = 90;

int from_grid(int v) { return cell_of(v % COLS, v / COLS); }
}  // namespace

API void* snake_open(int threads) { return new Pool(threads); }
API void snake_close(void* pool) { delete static_cast<Pool*>(pool); }

// Cells are numbered row×29+column. trail runs from the cell about to be reached to the tail.
// enemies lists for each snake: color family, number of segments, segments still to grow, least and
// most milliseconds since the last move, whether the cell ahead of the head is hidden, how many
// segments at the head are hidden, whether the tail cell is being vacated, how many thousandths of
// the head cell the front has entered (negative if it cannot be measured), and the cells from head
// to tail. For a dissolving snake (segments still to grow is negative) the times are the least and
// most milliseconds until the next segment dissolves.
// If lead is not negative, the direction of the next step is already fixed and takes lead_left more
// seconds; the move after it is planned.
// Returns the direction 0-3 (up, right, down, left), or -1 if there is no way to go; boost receives
// whether to hold boost, and stats {expected value, number of rollouts}.
API int snake_plan(void* pool, const int* trail, int n_trail, int grow, int dir, const int* walls, int n_walls,
                   const int* enemies, int n_enemies, const int* food, int n_food, float arrow, float arrow_wait, float rainbow, int boosting,
                   int lead, float lead_left, float budget_ms, uint64_t seed,
                   int* boost, double* stats) {
    auto until = Clock::now() + std::chrono::microseconds((int64_t)(budget_ms * 1000));
    Pool& p = *static_cast<Pool*>(pool);
    static World w;
    w = World{};
    w.clear();
    for (int i = 0; i < n_walls; ++i) w.set(from_grid(walls[i]), WALL);
    for (int i = 0; i < n_food; ++i) w.put(from_grid(food[2 * i]), (uint8_t)food[2 * i + 1]);
    int cells[CAP];
    const float pace = w.step[boosting != 0][arrow_wait <= 0 && arrow > 0];
    float since[MAXE];
    int hidden[MAXE];
    for (int k = 0; k < n_enemies && w.ne < MAXE; ++k) {
        Snake& s = w.e[w.ne];
        int len = enemies[1];
        s.kind = (uint8_t)enemies[0]; s.grow = (int16_t)enemies[2]; s.alive = true; s.dt = p.model.dt[s.kind];
        // A negative number of segments still to grow means the snake is dissolving
        if (s.grow < 0) { s.dying = true; s.grow = 0; s.dt = FADE; }
        // Ice snakes grow one segment per step, so their tail never moves while they live
        else if (s.kind == ICE) s.grow = CAP;
        // An enemy counts as having changed cells once its front is about 0.40 cells in (about 0.55
        // for dark blue and ice), the player at 0.10; make up for the time in between
        static const float LAG[KINDS] = {0.30f, 0.30f, 0.30f, 0.30f, 0.45f, 0.45f};
        since[w.ne] = (enemies[3] + enemies[4]) / 2000.0f; hidden[w.ne] = enemies[6];
        // While visible, not having changed cells means it has not finished a full cell
        float lag = LAG[s.kind] * s.dt, most = lag + (enemies[5] ? 4 * s.dt : s.dt);
        s.lo = enemies[3] / 1000.0f + lag; s.hi = enemies[4] / 1000.0f + lag;
        if (enemies[5] && s.lo > most) s.lo = 0;
        s.lo = std::min(s.lo, most); s.hi = std::min({s.hi, most, s.lo + s.dt});
        if (s.dying) s.lo = s.dt - enemies[4] / 1000.0f, s.hi = s.dt - enemies[3] / 1000.0f;
        // A measured front needs no estimate. Once the head cell is full, the front can only be
        // measured again a tenth into the next cell
        float depth = enemies[8] / 1000.0f;
        if (depth >= 0) {
            s.lo = (std::min(depth, 0.85f) - 0.1f) * s.dt;
            s.hi = depth < 0.85f ? s.lo : s.dt;
            if (depth < 0.85f) since[w.ne] = 0;
        }
        for (int i = 0; i < len; ++i) cells[i] = from_grid(enemies[9 + i]);
        // The tail cell clears when the front is three quarters into the head cell, in time for the
        // player to use it
        float cleared = depth >= 0 ? 0.75f - depth : 0.6f - enemies[3] / 1000.0f / s.dt;
        bool leaving = enemies[7] && cleared * s.dt < lead_left + pace;
        s.set(cells, len - leaving);
        for (int i = 0; i < s.len; ++i) w.set(cells[i], (uint8_t)(ENEMY + w.ne));
        s.dir = 0;
        if (len > 1) for (int d = 0; d < 4; ++d) if (cells[1] + DIRS[d] == cells[0]) s.dir = (uint8_t)d;
        ++w.ne;
        enemies += 9 + len;
    }
    for (int i = 0; i < n_trail; ++i) { cells[i] = from_grid(trail[i]); w.set(cells[i], SELF); }
    // If an enemy has finished a full cell, has not moved and is blocked on all sides, it has
    // crashed. For head segments hidden by explosions and popup text, estimate from time how far it
    // has dissolved
    for (int i = 0; i < w.ne; ++i) {
        Snake& s = w.e[i];
        bool boxed = true;
        for (int d : DIRS) boxed &= w.occ[s.head() + d] != FREE;
        if (s.dying || !boxed || since[i] <= s.dt) continue;
        float gone = since[i] - s.dt - FADE_WAIT;  // time since it started to dissolve
        s.dying = true; s.grow = 0; s.dt = FADE;
        for (int k = 0; gone >= 0 && k < hidden[i] && s.len > 1; ++k, gone -= FADE) fade(w, i);
        s.lo = s.hi = std::min(gone, 0.0f) + FADE;
    }
    w.p.set(cells, n_trail);
    w.p.alive = true; w.p.dir = (uint8_t)dir; w.p.grow = (int16_t)grow;
    w.boost = boosting != 0; w.p.next = lead_left;
    w.arrow = arrow; w.arrow_on = arrow_wait; w.rainbow = rainbow;
    if (w.p.len + w.p.grow >= LOOP_FROM) p.ring.update(w);
    else p.ring.cells.clear();
    Search s(w, p.model, lead, p.ring.cells.empty() ? nullptr : &p.ring);
    if (s.arms.empty()) return -1;
    p.run(s, seed, until);
    int b = s.best(p.tune), n = 0;
    for (auto& x : s.st) n += x.n.load();
    *boost = s.arms[b].boost;
    stats[0] = s.st[b].sum.load() / s.st[b].n.load();
    stats[1] = n;
    return s.arms[b].dir;
}

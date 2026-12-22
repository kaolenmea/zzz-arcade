// 规划器的 C 接口，由 Python 通过 ctypes 调用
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

constexpr int LOOP_FROM = 90;  // 蛇长到这么多节就去绕外圈（一圈 104 格）

int from_grid(int v) { return cell_of(v % COLS, v / COLS); }
}  // namespace

API void* snake_open(int threads) { return new Pool(threads); }
API void snake_close(void* pool) { delete static_cast<Pool*>(pool); }

// 格子编号为 行×29+列。trail 从将要到达的格子排到蛇尾；enemies 依次是 色系、节数、待增长节数、
// 离上次前进最少和最多几毫秒、蛇头前方是否被挡住、头部有几节看不见、尾格是否正在让开、
// 前沿伸进头格千分之几（量不出来为负）、从头到尾各格；正在消散的（待增长节数为负）改填离消散下一节最少和最多还有几毫秒。
// lead 不为负时表示下一步的方向已经定了，还要 lead_left 秒走完，规划的是再下一格的走法。
// 返回方向 0~3（上右下左），没有可走的方向时返回 -1；boost 输出是否按住加速，stats 输出 {期望值, 推演次数}。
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
        if (s.grow < 0) { s.dying = true; s.grow = 0; s.dt = FADE; }  // 待增长节数为负表示正在消散
        else if (s.kind == ICE) s.grow = CAP;  // 冰蛇走一步长一节，活着时蛇尾从不让开
        // 敌蛇前沿伸进新格约 0.40 格（深蓝、冰约 0.55 格）才会被认作换格，玩家是 0.10 格，差的这段时间要补上
        static const float LAG[KINDS] = {0.30f, 0.30f, 0.30f, 0.30f, 0.45f, 0.45f};
        since[w.ne] = (enemies[3] + enemies[4]) / 2000.0f; hidden[w.ne] = enemies[6];
        float lag = LAG[s.kind] * s.dt, most = lag + (enemies[5] ? 4 * s.dt : s.dt);  // 看得见时，没换格就是还没走满一格
        s.lo = enemies[3] / 1000.0f + lag; s.hi = enemies[4] / 1000.0f + lag;
        if (enemies[5] && s.lo > most) s.lo = 0;
        s.lo = std::min(s.lo, most); s.hi = std::min({s.hi, most, s.lo + s.dt});
        if (s.dying) s.lo = s.dt - enemies[4] / 1000.0f, s.hi = s.dt - enemies[3] / 1000.0f;
        // 量出了前沿就不用估计。头格填满以后，要伸进下一格一成才量得出来
        float depth = enemies[8] / 1000.0f;
        if (depth >= 0) {
            s.lo = (std::min(depth, 0.85f) - 0.1f) * s.dt;
            s.hi = depth < 0.85f ? s.lo : s.dt;
            if (depth < 0.85f) since[w.ne] = 0;
        }
        for (int i = 0; i < len; ++i) cells[i] = from_grid(enemies[9 + i]);
        // 前沿伸进头格四分之三时尾格就清空了，我方来得及等它让开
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
    // 敌蛇走满一格还没动，四周又全被堵住：已经撞死了。被爆炸和弹字挡住的头部几节按时间推算消散到哪了
    for (int i = 0; i < w.ne; ++i) {
        Snake& s = w.e[i];
        bool boxed = true;
        for (int d : DIRS) boxed &= w.occ[s.head() + d] != FREE;
        if (s.dying || !boxed || since[i] <= s.dt) continue;
        float gone = since[i] - s.dt - FADE_WAIT;  // 从开始消散算起过了多久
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

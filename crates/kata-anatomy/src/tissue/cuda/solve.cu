#include "stop.cuh"
#include <cmath>
#include <deque>
#include <limits>

struct State {
    Buffer<V> x, g;
    explicit State(Index n) : x(n), g(n) {}
};
struct Pair {
    Buffer<V> step, change;
    double curvature{}, alpha{};
    explicit Pair(Index n) : step(n), change(n) {}
};
struct Settings {
    Index iterations, history;
    double tolerance, armijo;
};

double peak(Index n, V *x) {
    auto first = thrust::counting_iterator<Index>(0);
    return std::sqrt(thrust::transform_reduce(
        first, first + n, [=] __device__(Index i) -> double { return x[i].square(); }, 0., thrust::maximum<double>()));
}
double dot(Index n, V *a, V *b) {
    return sum(n, [=] __device__(Index i) -> double { return a[i].dot(b[i]); });
}
void add(Index n, V *out, V *x, V *d, double scale) {
    each(n, [=] __device__(Index i) { out[i] = x[i] + d[i] * scale; });
}
void direction(std::deque<Pair> &history, Index n, V *g, V *d, double *inv) {
    each(n, [=] __device__(Index i) { d[i] = g[i]; });
    for (auto h = history.rbegin(); h != history.rend(); ++h) {
        h->alpha = dot(n, ptr(h->step), d) / h->curvature;
        add(n, d, d, ptr(h->change), -h->alpha);
    }
    double gamma = 1;
    if (!history.empty()) {
        auto &h = history.back();
        auto y = ptr(h.change);
        gamma = h.curvature / sum(n, [=] __device__(Index i) -> double { return y[i].square() * inv[i]; });
    }
    each(n, [=] __device__(Index i) { d[i] = d[i] * (gamma * inv[i]); });
    for (auto &h : history) {
        double beta = dot(n, ptr(h.change), d) / h.curvature;
        add(n, d, d, ptr(h.step), h.alpha - beta);
    }
}

void solve() {
    auto settings = read_one<Settings>();
    ShapeWindow shape{read_one<Index>(), read_one<double>()};
    Potential energy;
    auto n = energy.n;
    State current(n), trial(n);
    current.x = read_array<V>(n);
    Buffer<V> descent(n);
    auto start = std::chrono::steady_clock::now();
    double value = energy(ptr(current.x), ptr(current.g), nullptr);
    if (!std::isfinite(value))
        throw std::runtime_error("Invalid initial energy");
    double residual = peak(n, ptr(current.g)), increment = 0, decrease = 0;
    std::deque<Pair> history;
    Pair pair(n);
    Index count = 0;
    bool stable = shape.update(energy, 0);
    while (count < settings.iterations && residual > settings.tolerance && !stable) {
        V *x = ptr(current.x), *g = ptr(current.g), *d = ptr(descent);
        direction(history, n, g, d, ptr(energy.scale));
        double slope = dot(n, g, d);
        double length = 1, next;
        for (;; length *= 0.5) {
            if (length < std::numeric_limits<double>::epsilon())
                throw std::runtime_error("CUDA line search stalled");
            add(n, ptr(trial.x), x, d, -length);
            next = energy(ptr(trial.x), ptr(trial.g), x);
            if (next <= value - settings.armijo * length * slope)
                break;
        }
        auto step = ptr(pair.step);
        each(n, [=] __device__(Index i) { step[i] = d[i] * (-length); });
        add(n, ptr(pair.change), ptr(trial.g), g, -1);
        increment = peak(n, step);
        pair.curvature = dot(n, step, ptr(pair.change));
        if (pair.curvature > 0) {
            history.push_back(std::move(pair));
            if (history.size() > settings.history) {
                pair = std::move(history.front());
                history.pop_front();
            } else
                pair = Pair(n);
        }
        std::swap(current, trial);
        decrease = value - next;
        value = next;
        residual = peak(n, ptr(current.g));
        stable = shape.update(energy, ++count);
    }
    energy(ptr(current.x), ptr(current.g), nullptr, true);
    thrust::host_vector<V> answer = current.x, reactions = current.g;
    auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    cudaDeviceProp device{};
    if (cudaGetDeviceProperties(&device, 0) != cudaSuccess)
        throw std::runtime_error("CUDA device query failed");
    printf("%s\n%llu %.17g %.17g %.17g %.17g %.17g %d %.17g\n", device.name, static_cast<unsigned long long>(count),
           residual, increment, value, decrease, elapsed, int(stable), shape.peak);
    fwrite(answer.data(), sizeof(V), n, stdout);
    fwrite(reactions.data(), sizeof(V), n, stdout);
}
int main() {
    try {
        solve();
        return 0;
    } catch (const std::exception &error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

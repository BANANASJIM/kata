#include "sweep.h"

#include <tight_inclusion/ccd.hpp>
#include "utils/mesh_utils.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace kata {
namespace {
// Tight-Inclusion's suggested precision and iteration cap; its error filters are computed per query.
constexpr double PRECISION = 1e-6;
constexpr long ITERATIONS = 10000000;
constexpr int32_t LEAF_BOXES = 20000;

Eigen::Vector3d at(const std::vector<double>& x, int i) {
    return Eigen::Vector3d(x[3 * i], x[3 * i + 1], x[3 * i + 2]);
}
} // namespace

void Sweep::add_surface(const std::vector<int>& points, const std::vector<std::array<int, 3>>& triangles) {
    Surface s;
    s.points = points;
    for (const auto& t : triangles) {
        s.triangles.insert(s.triangles.end(), t.begin(), t.end());
    }
    for (const auto& e : stark::find_edges_from_simplices(triangles, (int)points.size())) {
        s.edges.insert(s.edges.end(), e.begin(), e.end());
    }
    s.x0.resize(3 * points.size());
    s.x1.resize(3 * points.size());
    this->surfaces.push_back(std::move(s));
}

void Sweep::finish(const std::vector<std::array<int, 2>>& declared, int threads, double max_move,
                   bool triangle_point_enabled, bool edge_edge_enabled) {
    this->max_move = max_move;
    for (auto& s : this->surfaces) {
        this->broad.add_mesh(s.x0.data(), s.x1.data(), (int32_t)s.points.size(), s.triangles.data(),
                             (int32_t)s.triangles.size() / 3, s.edges.data(), (int32_t)s.edges.size() / 2);
    }
    this->broad.set_n_threads(threads);
    this->broad.activate_point_triangle(triangle_point_enabled);
    this->broad.activate_edge_edge(edge_edge_enabled);
    // Folded skin packs many enlarged boxes into one place; TMCD ends the process when an octree node still holds
    // more than this many boxes after its depth limit, so leaves are allowed to stay large.
    this->broad.set_recursion_cap(LEAF_BOXES);
    const int n = (int)this->surfaces.size();
    for (int a = 0; a < n; a++) {
        for (int b = a; b < n; b++) {
            if (std::find(declared.begin(), declared.end(), std::array<int, 2>{a, b}) != declared.end()) {
                continue;
            }
            const auto& sa = this->surfaces[a];
            const auto& sb = this->surfaces[b];
            const int pa = (int)sa.points.size(), pb = (int)sb.points.size();
            const int ta = (int)sa.triangles.size() / 3, tb = (int)sb.triangles.size() / 3;
            this->broad.add_blacklist_range_point_triangle(a, {0, pa}, b, {0, tb});
            if (a != b) {
                this->broad.add_blacklist_range_point_triangle(b, {0, pb}, a, {0, ta});
            }
            this->broad.add_blacklist_range_edge_edge(a, {0, (int)sa.edges.size() / 2}, b,
                                                      {0, (int)sb.edges.size() / 2});
        }
    }
}

bool Sweep::clear(const std::vector<Eigen::Vector3d>& from, const std::vector<Eigen::Vector3d>& to) {
    double farthest = 0.0;
    for (auto& s : this->surfaces) {
        for (std::size_t i = 0; i < s.points.size(); i++) {
            const Eigen::Vector3d& a = from[s.points[i]];
            const Eigen::Vector3d& b = to[s.points[i]];
            if (!a.allFinite() || !b.allFinite()) {
                return false;
            }
            for (int k = 0; k < 3; k++) {
                s.x0[3 * i + k] = a[k];
                s.x1[3 * i + k] = b[k];
            }
            const double d = (b - a).norm();
            if (!std::isfinite(d)) {
                return false;
            }
            farthest = std::max(farthest, d);
        }
    }
    if (farthest == 0.0) {
        return true;
    }
    if (farthest > this->max_move) {
        return false;
    }
    const auto& candidates = this->broad.run();
    const ticcd::Array3 err = ticcd::Array3::Constant(-1.0);
    double toi = 0.0, reached = 0.0;
    for (const auto& [p, t] : candidates.point_triangle) {
        const auto& sp = this->surfaces[p.set];
        const auto& st = this->surfaces[t.set];
        const int* f = &st.triangles[3 * t.idx];
        if (ticcd::vertexFaceCCD(at(sp.x0, p.idx), at(st.x0, f[0]), at(st.x0, f[1]), at(st.x0, f[2]), at(sp.x1, p.idx),
                                 at(st.x1, f[0]), at(st.x1, f[1]), at(st.x1, f[2]), err, 0.0, toi, PRECISION, 1.0,
                                 ITERATIONS, reached)) {
            return false;
        }
    }
    for (const auto& [ea, eb] : candidates.edge_edge) {
        const auto& sa = this->surfaces[ea.set];
        const auto& sb = this->surfaces[eb.set];
        const int* a = &sa.edges[2 * ea.idx];
        const int* b = &sb.edges[2 * eb.idx];
        if (ticcd::edgeEdgeCCD(at(sa.x0, a[0]), at(sa.x0, a[1]), at(sb.x0, b[0]), at(sb.x0, b[1]), at(sa.x1, a[0]),
                               at(sa.x1, a[1]), at(sb.x1, b[0]), at(sb.x1, b[1]), err, 0.0, toi, PRECISION, 1.0,
                               ITERATIONS, reached)) {
            return false;
        }
    }
    return true;
}
} // namespace kata

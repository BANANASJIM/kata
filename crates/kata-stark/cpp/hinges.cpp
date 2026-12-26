#include "energies.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

namespace kata {
namespace {
struct Fold {
    double length, height_sum, sine, cosine;
};

std::optional<Fold> measure(const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c,
                            const Eigen::Vector3d& d) {
    const double length = (b - a).norm();
    if (!(length > EPS)) {
        return std::nullopt;
    }
    const Eigen::Vector3d axis = (b - a) / length;
    const Eigen::Vector3d left = axis.cross(c - a);
    const Eigen::Vector3d right = (d - a).cross(axis);
    const double h0 = left.norm();
    const double h1 = right.norm();
    if (!(h0 > EPS && h1 > EPS)) {
        return std::nullopt;
    }
    const double sine = axis.dot(left.cross(right)) / (h0 * h1);
    const double cosine = left.dot(right) / (h0 * h1);
    // At a fully doubled-back fold the two signs of pi describe the same configuration.
    if (!(cosine >= 0. || std::abs(sine) > EPS)) {
        return std::nullopt;
    }
    return Fold{length, h0 + h1, sine, cosine};
}

std::array<double, 3> panel_lengths(const TriRest& panel, int body_index, std::size_t face) {
    const Eigen::Map<const Eigen::Matrix<double, 2, 2, Eigen::RowMajor>> inverse(panel.dm_inv.data());
    Eigen::Matrix2d edges;
    bool invertible;
    inverse.computeInverseWithCheck(edges, invertible, 0.);
    if (invertible) {
        const std::array lengths{edges.col(0).norm(), (edges.col(1) - edges.col(0)).norm(), edges.col(1).norm()};
        if (std::all_of(lengths.begin(), lengths.end(),
                        [](double length) { return length > 0. && std::isfinite(length); })) {
            return lengths;
        }
    }
    throw std::invalid_argument("body " + std::to_string(body_index) + ": panel " + std::to_string(face) +
                                " requires an invertible dm_inv with finite, positive material edge lengths");
}

struct HalfEdge {
    int a, b, opposite;
    double length, area;

    auto key() const { return std::minmax(a, b); }
};

std::vector<HalfEdge> half_edges(const Body& body, int body_index) {
    std::vector<HalfEdge> edges;
    edges.reserve(3 * body.triangles.size());
    for (std::size_t i = 0; i < body.triangles.size(); ++i) {
        const auto& tri = body.triangles[i];
        if (tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0]) {
            continue;
        }
        const auto lengths =
            body.tri_rest.empty() ? std::array<double, 3>{} : panel_lengths(body.tri_rest[i], body_index, i);
        const double area = body.tri_rest.empty() ? 0. : body.tri_rest[i].area;
        for (int j = 0; j < 3; ++j) {
            edges.push_back({tri[j], tri[(j + 1) % 3], tri[(j + 2) % 3], lengths[j], area});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const HalfEdge& l, const HalfEdge& r) { return l.key() < r.key(); });
    return edges;
}
} // namespace

void Energies::add_hinges(const stark::PointSetHandler& set, const Body& body) {
    auto edge = [&](int a, int b) {
        return "body " + std::to_string(set.get_idx()) + " at local point indices " + std::to_string(a) + " and " +
               std::to_string(b);
    };
    auto add = [&](const Hinge& h) {
        const double coefficient = h.stiffness * h.edge_over_height;
        if (!std::isfinite(coefficient) || (h.stiffness > 0. && coefficient == 0.)) {
            throw std::invalid_argument("Unrepresentable effective bending coefficient for " +
                                        edge(h.verts[0], h.verts[1]) +
                                        ". Rescale bending_nm or the hinge stiffness and edge_over_height.");
        }
        hinges.numbered_push_back(set.get_global_indices(h.verts));
        angle.push_back(h.rest_angle);
        bend.push_back(coefficient);
    };
    for (const auto& h : body.hinges) {
        add(h);
    }
    if (!body.hinges.empty() || body.bending == 0.) {
        return;
    }

    // Stark's common-neighbour search cannot identify the two incident faces and their material metrics.
    const auto edges = half_edges(body, set.get_idx());
    for (auto it = edges.begin(); it != edges.end();) {
        const auto first = it++;
        while (it != edges.end() && it->key() == first->key()) {
            ++it;
        }
        if (it - first != 2) {
            continue;
        }
        const auto& l = first[0];
        const auto& r = first[1];
        const auto& scale = body.bending_scale;
        const double factor = scale.empty() ? 1. : 0.5 * scale[l.a] + 0.5 * scale[l.b];
        if (factor == 0.) {
            continue;
        }
        const double stiffness = body.bending * factor;
        if (!std::isfinite(stiffness) || stiffness == 0.) {
            throw std::invalid_argument("Unrepresentable scaled bending_nm for " + edge(l.a, l.b));
        }
        if (l.a != r.b) {
            throw std::invalid_argument(
                "bending_nm: inconsistent face winding for " + edge(l.a, l.b) +
                ". Reverse one face so the two faces traverse the shared edge in opposite directions.");
        }
        if (l.opposite == r.opposite) {
            continue;
        }
        const auto& x = body.rest;
        const auto fold = measure(x[l.a], x[l.b], x[l.opposite], x[r.opposite]);
        if (!fold) {
            continue;
        }
        // Discrete shells use the sum of the two altitudes divided by six as the effective height.
        double weight = 6. * fold->length / fold->height_sum;
        if (!body.tri_rest.empty()) {
            const double length = 0.5 * (l.length + r.length);
            weight = 3. * length * length / (l.area + r.area);
        }
        add({{l.a, l.b, l.opposite, r.opposite}, std::atan2(fold->sine, fold->cosine), weight, stiffness});
    }
}

bool Energies::hinges_valid(double dt) const {
    for (const auto& h : hinges.data) {
        if (!measure(dyn->get_x1(h[1], dt), dyn->get_x1(h[2], dt), dyn->get_x1(h[3], dt), dyn->get_x1(h[4], dt))) {
            return false;
        }
    }
    return true;
}
} // namespace kata

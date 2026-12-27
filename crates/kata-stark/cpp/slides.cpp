#include "slides.h"
#include "models/time_integration.h"
#include <limits>
#include <map>
#include <stdexcept>

namespace kata {
namespace {
// Join the full width with zero slope at twice its value, staying inside the competing side.
template <typename Scalar> Scalar taper(const Scalar& side, const Scalar& width) {
    return side * (1. - side / (4. * width));
}
} // namespace

void Slides::add(stark::Simulation& sim, const Request& r, const std::vector<stark::PointSetHandler>& sets) {
    dyn = sim.deformables->point_sets;
    surfaces.resize(sets.size());
    std::vector<std::map<std::array<int, 2>, int>> edges(sets.size());
    for (const auto& att : r.attachments) {
        if (att.kind != AttachmentKind::Slide)
            continue;
        auto& s = surfaces[att.body_b];
        auto& index = edges[att.body_b];
        const auto& body = r.bodies[att.body_b];
        if (s.faces.empty()) {
            for (const auto& t : body.triangles) {
                for (int j = 0; j < 3; ++j) {
                    if (!index.emplace(std::array{t[j], t[(j + 1) % 3]}, (int)s.faces.size()).second)
                        throw std::invalid_argument("slide support needs consistently wound manifold edges");
                }
                s.faces.push_back(sets[att.body_b].get_global_indices(t));
            }
            for (const auto& t : body.triangles) {
                Triangle next;
                for (int j = 0; j < 3; ++j) {
                    auto it = index.find({t[(j + 1) % 3], t[j]});
                    next[j] = it == index.end() ? -1 : it->second;
                }
                s.neighbours.push_back(next);
            }
        }
        for (size_t i = 0; i < att.points_a.size(); ++i) {
            int f = index.at({att.targets_b[3 * i], att.targets_b[3 * i + 1]});
            accepted.push_back(f);
            support.push_back(att.body_b);
            gap.push_back(att.gaps_m[i]);
            stiffness.push_back(att.stiffness);
            tolerance.push_back(att.tolerance);
            width.push_back(att.tolerance > 0 ? std::min(att.transition_m, att.tolerance) : att.transition_m);
            points.push_back(sets[att.body_a].get_global_index(att.points_a[i]));
        }
    }
    trial = accepted;
    oriented_gap = gap;
    auto& stark = sim.stark;
    auto potential = [this, &stark](int neighbours) {
        return [this, &stark, neighbours](symx::MappedWorkspace<double>& mws, symx::Element& conn) {
            auto ids = conn.slice(1, 5 + neighbours);
            auto x = stark::time_integration(mws.make_vectors(dyn->x0.data, ids), mws.make_vectors(dyn->v1.data, ids),
                                             mws.make_scalar(stark.dt));
            auto along = x[2] - x[1];
            auto delta = x[0] - x[1];
            auto normal = along.cross3(x[3] - x[1]).normalized();
            auto distance = delta.dot(normal);
            if (neighbours != 0) {
                // Match the mean slope on the bisector and the facet slope at the strip boundary.
                // Both support triangles participate in the gradient, including the moving bisector.
                auto other = (x[4] - x[1]).cross3(along).normalized();
                auto inward = (normal + other).cross3(along).normalized();
                auto band = mws.make_scalar(width, conn["idx"]);
                if (neighbours == 2) {
                    auto across = x[3] - x[1];
                    auto second = across.cross3(x[5] - x[1]).normalized();
                    auto side = delta.dot(across.cross3(normal + second).normalized());
                    band = taper(side, band);
                }
                auto t = delta.dot(inward) / band;
                distance = distance - 0.5 * delta.dot(normal - other) * (1. - t).powN(2);
            }
            auto error = distance - mws.make_scalar(oriented_gap, conn["idx"]);
            return 0.5 * mws.make_scalar(stiffness, conn["idx"]) * error.powN(2);
        };
    };
    stark.global_potential->add_potential("KataSlide", rows, potential(0));
    stark.global_potential->add_potential("KataSlideEdge", edge_rows, potential(1));
    stark.global_potential->add_potential("KataSlideCorner", corner_rows, potential(2));
    stark.callbacks->newton->add_before_energy_evaluation([this, &stark]() {
        rows.clear();
        edge_rows.clear();
        corner_rows.clear();
        for (int i = 0; i < (int)points.size(); ++i)
            walk(i, stark.dt);
    });
    stark.callbacks->newton->add_is_converged_state_valid([this, &stark]() { return within_tolerance(stark.dt); });
}

// A line-search trial always starts on the last accepted sheet. At a shared edge the two
// signed plane distances agree on its bisector, so changing the active face preserves energy.
void Slides::walk(int row, double dt) {
    const auto& s = surfaces[support[row]];
    auto x = [&](int v) { return dyn->get_x1(v, dt); };
    auto normal = [&](int f) {
        auto [a, b, c] = s.faces[f];
        return (x(b) - x(a)).cross(x(c) - x(a)).normalized();
    };
    const auto point = x(points[row]);
    int f = accepted[row];
    std::array<double, 3> sides;
    std::array<int, 3> edges{0, 1, 2};
    for (size_t step = 0; step < s.faces.size(); ++step) {
        const auto n = normal(f);
        sides.fill(std::numeric_limits<double>::infinity());
        for (int j = 0; j < 3; ++j) {
            const int other = s.neighbours[f][j];
            if (other < 0)
                continue;
            const auto a = x(s.faces[f][j]), b = x(s.faces[f][(j + 1) % 3]);
            const auto inward = (n + normal(other)).cross(b - a).normalized();
            if (inward.squaredNorm() > 0.) {
                // At a vertex both incident sides must be exactly zero, whichever way the edge is wound.
                const auto& origin = (point - a).squaredNorm() < (point - b).squaredNorm() ? a : b;
                sides[j] = (point - origin).dot(inward);
            }
        }
        std::sort(edges.begin(), edges.end(), [&](int a, int b) { return sides[a] < sides[b]; });
        if (sides[edges[0]] >= 0. || step + 1 == s.faces.size())
            break;
        f = s.neighbours[f][edges[0]];
    }
    trial[row] = f;
    oriented_gap[row] = gap[row];
    const auto& face = s.faces[f];
    const int edge = edges[0], second = edges[1];
    const double side = sides[second], w = width[row];
    const bool corner = side < 2. * w;
    const double band = corner ? taper(side, w) : w;
    // A vanishing corner strip cannot be resolved in the squared energy's Hessian.
    const bool at_vertex = corner && band * band <= std::numeric_limits<double>::epsilon() *
                                                        (x(face[edge]) - x(face[(edge + 1) % 3])).squaredNorm();
    if (at_vertex || sides[edge] < 0. || sides[edge] >= band) {
        rows.push_back({row, points[row], face[0], face[1], face[2]});
        return;
    }
    auto opposite = [&](int j) {
        const auto& adjacent = s.faces[s.neighbours[f][j]];
        return *std::find_if(adjacent.begin(), adjacent.end(),
                             [&](int v) { return v != face[j] && v != face[(j + 1) % 3]; });
    };
    int a = face[edge], b = face[(edge + 1) % 3], c = face[(edge + 2) % 3];
    if (corner) {
        // Both edges start at a in the energy. Swapping a and b reverses the plane sign.
        if (second == (edge + 1) % 3) {
            std::swap(a, b);
            oriented_gap[row] = -gap[row];
        }
        corner_rows.push_back({row, points[row], a, b, c, opposite(edge), opposite(second)});
    } else {
        edge_rows.push_back({row, points[row], a, b, c, opposite(edge)});
    }
}

void Slides::accept() { accepted = trial; }

bool Slides::within_tolerance(double dt) {
    bool valid = true;
    auto x = [&](int v) { return dyn->get_x1(v, dt); };
    for (size_t i = 0; i < points.size(); ++i) {
        const auto [a, b, c] = surfaces[support[i]].faces[trial[i]];
        if (tolerance[i] == 0)
            continue;
        const auto n = (x(b) - x(a)).cross(x(c) - x(a)).normalized();
        if (std::abs((x(points[i]) - x(a)).dot(n) - gap[i]) > tolerance[i]) {
            stiffness[i] *= 2;
            valid = false;
        }
    }
    return valid;
}
} // namespace kata

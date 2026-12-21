#include "energies.h"

#include "models/deformables/deformable_tools.h"
#include "models/time_integration.h"

#include <algorithm>

using namespace symx;

namespace kata {
namespace {
// Zero with zero slope at j = 1, curvature kappa there, convex, and unbounded as j goes to zero, for any
// positive kappa; with the isochoric shear term the energy is never negative.
Scalar volumetric(const Scalar& j, const Scalar& kappa) { return 0.5 * kappa * (0.5 * (j.powN(2) - 1.0) - log(j)); }
} // namespace

Energies::Energies(stark::Stark& stark, stark::spPointDynamics dyn) : dyn(dyn) {
    stark.global_potential->add_potential(
        "KataSolidCells", this->solids, [&](MappedWorkspace<double>& mws, Element& conn) {
            std::vector<Index> tet = conn.slice(1, 5);
            std::vector<Vector> v1 = mws.make_vectors(this->dyn->v1.data, tet);
            std::vector<Vector> x0 = mws.make_vectors(this->dyn->x0.data, tet);
            std::vector<Vector> x1 = stark::time_integration(x0, v1, mws.make_scalar(stark.dt));
            Matrix shape = mws.make_matrix(this->shape, {3, 3}, conn["idx"]);
            Scalar volume = mws.make_scalar(this->volume, conn["idx"]);
            Scalar mu = mws.make_scalar(this->solid_mu, conn["idx"]);
            Scalar kappa = mws.make_scalar(this->solid_kappa, conn["idx"]);

            Matrix F = stark::tet_jacobian(x1) * shape;
            Scalar j = F.det();
            Scalar isochoric = exp(log(j) * (-2.0 / 3.0)); // j^(-2/3); SymX differentiates exp and log, not powF
            return volume * (0.5 * mu * (isochoric * F.frobenius_norm_sq() - 3.0) + volumetric(j, kappa));
        });

    auto membrane = [this, &stark](bool panel) {
        return [this, &stark, panel](MappedWorkspace<double>& mws, Element& conn) {
            auto tri = conn.slice(2, 5);
            auto x1 = stark::time_integration(mws.make_vectors(this->dyn->x0.data, tri),
                                              mws.make_vectors(this->dyn->v1.data, tri), mws.make_scalar(stark.dt));
            std::vector<Vector> X;
            if (!panel) {
                X = mws.make_vectors(this->dyn->X.data, tri);
            }
            Scalar mu = mws.make_scalar(this->membrane_mu, conn["group"]);
            Scalar kappa = mws.make_scalar(this->membrane_kappa, conn["group"]);
            Scalar rest_area =
                panel ? mws.make_scalar(this->area, conn["idx"]) : 0.5 * (X[0] - X[2]).cross3(X[1] - X[2]).norm();
            Matrix inverse =
                panel ? mws.make_matrix(this->dm_inv, {2, 2}, conn["idx"]) : stark::triangle_jacobian(X).inv();
            Matrix edges = Matrix(collect_scalars({x1[1] - x1[0], x1[2] - x1[0]}), {2, 3}).transpose();
            Matrix F = edges * inverse;
            Scalar j = 0.5 * (x1[0] - x1[2]).cross3(x1[1] - x1[2]).norm() / rest_area;
            return rest_area * (0.5 * mu * ((F.transpose() * F).trace() / j - 2.0) + volumetric(j, kappa));
        };
    };
    stark.global_potential->add_potential("KataMembrane", this->membranes, membrane(false));
    stark.global_potential->add_potential("KataMembrane2D", this->panels, membrane(true));
    stark.global_potential->add_potential(
        "KataSegment", this->segments, [&](MappedWorkspace<double>& mws, Element& conn) {
            auto ids = conn.slice(1, 3);
            auto x = stark::time_integration(mws.make_vectors(this->dyn->x0.data, ids),
                                             mws.make_vectors(this->dyn->v1.data, ids), mws.make_scalar(stark.dt));
            auto rest = mws.make_scalar(this->length, conn["idx"]);
            auto k = mws.make_scalar(this->spring, conn["idx"]);
            auto tension = mws.make_scalar(this->unilateral, conn["idx"]);
            auto l = (x[1] - x[0]).norm();
            auto energy = 0.5 * k * (l - rest).powN(2) / rest;
            return branch(tension > 0.5, branch(l > rest, energy, 0.), energy);
        });
    stark.global_potential->add_potential("KataHinge", this->hinges, [&](MappedWorkspace<double>& mws, Element& conn) {
        auto ids = conn.slice(1, 5);
        auto x = stark::time_integration(mws.make_vectors(this->dyn->x0.data, ids),
                                         mws.make_vectors(this->dyn->v1.data, ids), mws.make_scalar(stark.dt));
        auto axis = (x[1] - x[0]).normalized();
        auto left = axis.cross3(x[2] - x[0]).normalized();
        auto right = (x[3] - x[0]).cross3(axis).normalized();
        // Signed half-angle keeps the derivative finite across a flat fold.
        auto theta = 2. * atan(axis.dot(left.cross3(right)) / (1. + left.dot(right)));
        return mws.make_scalar(this->bend, conn["idx"]) * (theta - mws.make_scalar(this->angle, conn["idx"])).powN(2);
    });

    // Rejecting a step that flips a cell keeps every line search inside the energy's domain.
    auto valid = [this, &stark]() { return this->all_cells_positive(stark.dt); };
    stark.callbacks->newton->add_is_initial_state_valid(valid);
    stark.callbacks->newton->add_is_intermediate_state_valid(valid);
    stark.callbacks->newton->add_is_converged_state_valid(valid);
}

void Energies::add_solid(const stark::PointSetHandler& set, const Body& body) {
    const std::array<double, 2> uniform{body.solid_mu, body.solid_kappa};
    for (std::size_t c = 0; c < body.tets.size(); c++) {
        std::array<double, 9> m;
        std::copy_n(body.shape.begin() + 9 * c, 9, m.begin());
        this->shape.push_back(m);
        const auto& [mu, kappa] = body.cell_moduli.empty() ? uniform : body.cell_moduli[c];
        this->solid_mu.push_back(mu);
        this->solid_kappa.push_back(kappa);
    }
    this->volume.insert(this->volume.end(), body.volume.begin(), body.volume.end());
    for (const auto& tet : body.tets) {
        const auto g = set.get_global_indices(tet);
        this->solids.numbered_push_back({g[0], g[1], g[2], g[3]});
    }
}

void Energies::add_membrane(const stark::PointSetHandler& set, const Body& body, double mu, double kappa) {
    int group = (int)membrane_mu.size();
    membrane_mu.push_back(mu);
    membrane_kappa.push_back(kappa);
    for (const auto& t : body.tri_rest) {
        dm_inv.push_back(t.dm_inv);
        area.push_back(t.area);
    }
    for (const auto& tri : body.triangles) {
        auto g = set.get_global_indices(tri);
        (body.tri_rest.empty() ? membranes : panels).numbered_push_back({group, g[0], g[1], g[2]});
    }
}

void Energies::add_auxiliaries(const stark::PointSetHandler& set, const Body& body) {
    for (const auto& s : body.segments) {
        segments.numbered_push_back({set.get_global_index(s.a), set.get_global_index(s.b)});
        length.push_back(s.rest_m);
        // Match add_cross_link: spring = k * rest so KataSegment evaluates 0.5 * k * (l - rest)^2.
        spring.push_back(s.stiffness_n_m * s.rest_m);
        unilateral.push_back(s.tension_only);
    }
    for (const auto& h : body.hinges) {
        auto g = set.get_global_indices(h.verts);
        hinges.numbered_push_back({g[0], g[1], g[2], g[3]});
        angle.push_back(h.rest_angle);
        bend.push_back(h.stiffness * h.edge_over_height);
    }
}

void Energies::add_cross_link(const stark::PointSetHandler& set_a, int node_a, const stark::PointSetHandler& set_b,
                              int node_b, double rest_m, double stiffness_n_m, uint8_t tension_only) {
    segments.numbered_push_back({set_a.get_global_index(node_a), set_b.get_global_index(node_b)});
    length.push_back(rest_m);
    // KataSegment evaluates 0.5 * spring * (l - rest)^2 / rest, so spring = k * rest yields 0.5 * k * (l - rest)^2.
    spring.push_back(stiffness_n_m * rest_m);
    unilateral.push_back(tension_only);
}

bool Energies::all_cells_positive(double dt) const {
    constexpr double EPS = 1e-12;
    for (const auto& cell : this->solids.data) {
        const Eigen::Vector3d a = this->dyn->get_x1(cell[1], dt);
        const Eigen::Matrix3d edges = (Eigen::Matrix3d() << this->dyn->get_x1(cell[2], dt) - a,
                                       this->dyn->get_x1(cell[3], dt) - a, this->dyn->get_x1(cell[4], dt) - a)
                                          .finished();
        if (!(edges.determinant() > 0.0)) {
            return false;
        }
    }
    for (const auto& tri : this->membranes.data) {
        const Eigen::Vector3d a = this->dyn->get_x1(tri[2], dt);
        const Eigen::Vector3d b = this->dyn->get_x1(tri[3], dt);
        const Eigen::Vector3d c = this->dyn->get_x1(tri[4], dt);
        const double rest_area2 =
            (this->dyn->X[tri[2]] - this->dyn->X[tri[4]]).cross(this->dyn->X[tri[3]] - this->dyn->X[tri[4]]).norm();
        const double cur_area2 = (a - c).cross(b - c).norm();
        if (!(rest_area2 > 0.0) || !(cur_area2 > EPS * rest_area2)) {
            return false;
        }
    }
    for (const auto& tri : this->panels.data) {
        const Eigen::Vector3d a = this->dyn->get_x1(tri[2], dt);
        const Eigen::Vector3d b = this->dyn->get_x1(tri[3], dt);
        const Eigen::Vector3d c = this->dyn->get_x1(tri[4], dt);
        const double rest_area = this->area[tri[0]];
        const double cur_area = 0.5 * (a - c).cross(b - c).norm();
        if (!(rest_area > 0.0) || !(cur_area > EPS * rest_area)) {
            return false;
        }
    }
    for (const auto& seg : this->segments.data) {
        const double l = (this->dyn->get_x1(seg[2], dt) - this->dyn->get_x1(seg[1], dt)).norm();
        if (!(l > EPS)) {
            return false;
        }
    }
    for (const auto& h : this->hinges.data) {
        const Eigen::Vector3d x0 = this->dyn->get_x1(h[1], dt);
        const Eigen::Vector3d edge = this->dyn->get_x1(h[2], dt) - x0;
        const double edge_len = edge.norm();
        if (!(edge_len > EPS)) {
            return false;
        }
        const Eigen::Vector3d axis = edge / edge_len;
        const Eigen::Vector3d left_raw = axis.cross(this->dyn->get_x1(h[3], dt) - x0);
        const Eigen::Vector3d right_raw = (this->dyn->get_x1(h[4], dt) - x0).cross(axis);
        const double left_len = left_raw.norm();
        const double right_len = right_raw.norm();
        if (!(left_len > EPS) || !(right_len > EPS)) {
            return false;
        }
        const Eigen::Vector3d left = left_raw / left_len;
        const Eigen::Vector3d right = right_raw / right_len;
        if (!(1.0 + left.dot(right) > EPS)) {
            return false;
        }
    }
    return true;
}
} // namespace kata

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
    stark.global_potential->add_potential("KataSolid", this->solids, [&](MappedWorkspace<double>& mws, Element& conn) {
        std::vector<Index> tet = conn.slice(2, 6);
        std::vector<Vector> v1 = mws.make_vectors(this->dyn->v1.data, tet);
        std::vector<Vector> x0 = mws.make_vectors(this->dyn->x0.data, tet);
        std::vector<Vector> x1 = stark::time_integration(x0, v1, mws.make_scalar(stark.dt));
        Matrix shape = mws.make_matrix(this->shape, {3, 3}, conn["idx"]);
        Scalar volume = mws.make_scalar(this->volume, conn["idx"]);
        Scalar mu = mws.make_scalar(this->solid_mu, conn["group"]);
        Scalar kappa = mws.make_scalar(this->solid_kappa, conn["group"]);

        Matrix F = stark::tet_jacobian(x1) * shape;
        Scalar j = F.det();
        Scalar isochoric = exp(log(j) * (-2.0 / 3.0)); // j^(-2/3); SymX differentiates exp and log, not powF
        return volume * (0.5 * mu * (isochoric * F.frobenius_norm_sq() - 3.0) + volumetric(j, kappa));
    });

    stark.global_potential->add_potential(
        "KataMembrane", this->membranes, [&](MappedWorkspace<double>& mws, Element& conn) {
            std::vector<Index> tri = conn.slice(2, 5);
            std::vector<Vector> v1 = mws.make_vectors(this->dyn->v1.data, tri);
            std::vector<Vector> x0 = mws.make_vectors(this->dyn->x0.data, tri);
            std::vector<Vector> X = mws.make_vectors(this->dyn->X.data, tri);
            std::vector<Vector> x1 = stark::time_integration(x0, v1, mws.make_scalar(stark.dt));
            Scalar mu = mws.make_scalar(this->membrane_mu, conn["group"]);
            Scalar kappa = mws.make_scalar(this->membrane_kappa, conn["group"]);

            Scalar rest_area = 0.5 * (X[0] - X[2]).cross3(X[1] - X[2]).norm();
            Matrix edges = Matrix(collect_scalars({x1[1] - x1[0], x1[2] - x1[0]}), {2, 3}).transpose();
            Matrix F = edges * stark::triangle_jacobian(X).inv();
            Scalar j = 0.5 * (x1[0] - x1[2]).cross3(x1[1] - x1[2]).norm() / rest_area;
            return rest_area * (0.5 * mu * ((F.transpose() * F).trace() / j - 2.0) + volumetric(j, kappa));
        });

    // Rejecting a step that flips a cell keeps every line search inside the energy's domain.
    auto valid = [this, &stark]() { return this->all_cells_positive(stark.dt); };
    stark.callbacks->newton->add_is_initial_state_valid(valid);
    stark.callbacks->newton->add_is_intermediate_state_valid(valid);
    stark.callbacks->newton->add_is_converged_state_valid(valid);
}

void Energies::add_solid(const stark::PointSetHandler& set, const std::vector<std::array<int, 4>>& tets,
                         const std::vector<double>& shape, const std::vector<double>& volume, double mu, double kappa) {
    const int group = (int)this->solid_mu.size();
    this->solid_mu.push_back(mu);
    this->solid_kappa.push_back(kappa);
    for (std::size_t c = 0; c < tets.size(); c++) {
        std::array<double, 9> m;
        std::copy_n(shape.begin() + 9 * c, 9, m.begin());
        this->shape.push_back(m);
    }
    this->volume.insert(this->volume.end(), volume.begin(), volume.end());
    for (const auto& tet : tets) {
        const auto g = set.get_global_indices(tet);
        this->solids.numbered_push_back({group, g[0], g[1], g[2], g[3]});
    }
}

void Energies::add_membrane(const stark::PointSetHandler& set, const std::vector<std::array<int, 3>>& triangles,
                            double mu, double kappa) {
    const int group = (int)this->membrane_mu.size();
    this->membrane_mu.push_back(mu);
    this->membrane_kappa.push_back(kappa);
    for (const auto& tri : triangles) {
        const auto g = set.get_global_indices(tri);
        this->membranes.numbered_push_back({group, g[0], g[1], g[2]});
    }
}

bool Energies::all_cells_positive(double dt) const {
    for (const auto& cell : this->solids.data) {
        const Eigen::Vector3d a = this->dyn->get_x1(cell[2], dt);
        const Eigen::Matrix3d edges = (Eigen::Matrix3d() << this->dyn->get_x1(cell[3], dt) - a,
                                       this->dyn->get_x1(cell[4], dt) - a, this->dyn->get_x1(cell[5], dt) - a)
                                          .finished();
        if (edges.determinant() <= 0.0) {
            return false;
        }
    }
    return true;
}
} // namespace kata

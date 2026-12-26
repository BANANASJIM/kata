#pragma once
// Kata's elastic models on Stark's symbolic energies. Stark's own tet energy lets cells invert and its
// membrane takes Young's modulus and a positive Poisson ratio, so neither expresses Kata's materials.
#include <array>
#include <vector>

#include <stark>
#include "protocol.h"
#include "models/deformables/PointDynamics.h"

namespace kata {
constexpr double EPS = 1e-12;

class Energies {
  public:
    Energies(stark::Stark& stark, stark::spPointDynamics dyn);

    // Isochoric neo-Hookean shear plus a volumetric term that grows without bound as a cell flattens; the active
    // fibre stretch is folded into `shape`. Supports uniform or per-cell moduli.
    void add_solid(const stark::PointSetHandler& set, const Body& body);
    // The same in the plane: area-preserving shear plus the volumetric term on the area ratio.
    void add_membrane(const stark::PointSetHandler& set, const Body& body, double mu, double kappa);
    // Optional 1D segments (including tension-only cables) and 4-vertex dihedral hinges.
    void add_auxiliaries(const stark::PointSetHandler& set, const Body& body);
    // Cross-body elastic or unilateral spring with rest_m > 0 and Hookean stiffness_n_m (N/m).
    void add_cross_link(const stark::PointSetHandler& set_a, int node_a, const stark::PointSetHandler& set_b,
                        int node_b, double rest_m, double stiffness_n_m, uint8_t tension_only);

  private:
    void add_hinges(const stark::PointSetHandler& set, const Body& body);
    bool hinges_valid(double dt) const;
    bool all_cells_positive(double dt) const;

    stark::spPointDynamics dyn;
    symx::LabelledConnectivity<5> solids{{"idx", "i", "j", "k", "l"}};
    symx::LabelledConnectivity<5> membranes{{"idx", "group", "i", "j", "k"}};
    std::vector<std::array<double, 9>> shape;
    symx::LabelledConnectivity<5> panels{{"idx", "group", "i", "j", "k"}};
    symx::LabelledConnectivity<3> segments{{"idx", "a", "b"}};
    symx::LabelledConnectivity<5> hinges{{"idx", "a", "b", "c", "d"}};
    std::vector<std::array<double, 4>> dm_inv;
    std::vector<double> area, length, spring, unilateral, angle, bend;
    std::vector<double> volume;
    std::vector<double> solid_mu, solid_kappa, membrane_mu, membrane_kappa;
};
} // namespace kata

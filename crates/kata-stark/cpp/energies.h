#pragma once
// Kata's two elastic models on Stark's symbolic energies. Stark's own tet energy lets cells invert and its
// membrane takes Young's modulus and a positive Poisson ratio, so neither expresses Kata's materials.
#include <array>
#include <vector>

#include <stark>
#include "models/deformables/PointDynamics.h"

namespace kata {
class Energies {
  public:
    Energies(stark::Stark& stark, stark::spPointDynamics dyn);

    // Isochoric neo-Hookean shear plus a volumetric term that grows without bound as a cell flattens; the active
    // fibre stretch is folded into `shape`.
    void add_solid(const stark::PointSetHandler& set, const std::vector<std::array<int, 4>>& tets,
                   const std::vector<double>& shape, const std::vector<double>& volume, double mu, double kappa);
    // The same in the plane: area-preserving shear plus the volumetric term on the area ratio.
    void add_membrane(const stark::PointSetHandler& set, const std::vector<std::array<int, 3>>& triangles, double mu,
                      double kappa);

  private:
    bool all_cells_positive(double dt) const;

    stark::spPointDynamics dyn;
    symx::LabelledConnectivity<6> solids{{"idx", "group", "i", "j", "k", "l"}};
    symx::LabelledConnectivity<5> membranes{{"idx", "group", "i", "j", "k"}};
    std::vector<std::array<double, 9>> shape;
    std::vector<double> volume;
    std::vector<double> solid_mu, solid_kappa, membrane_mu, membrane_kappa;
};
} // namespace kata

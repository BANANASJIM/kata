#pragma once
#include "protocol.h"
#include <stark>
#include "models/deformables/PointDynamics.h"

namespace kata {
class Slides {
  public:
    void add(stark::Simulation& sim, const Request& r, const std::vector<stark::PointSetHandler>& sets);
    void accept();
    std::vector<int> accepted;

  private:
    using Triangle = std::array<int, 3>;
    struct Surface {
        std::vector<Triangle> faces, neighbours;
    };
    std::vector<Surface> surfaces;
    std::vector<int> support, points, trial;
    std::vector<double> gap, oriented_gap, stiffness, tolerance, width;
    symx::LabelledConnectivity<5> rows{{"idx", "point", "a", "b", "c"}};
    symx::LabelledConnectivity<6> edge_rows{{"idx", "point", "a", "b", "c", "d"}};
    symx::LabelledConnectivity<7> corner_rows{{"idx", "point", "a", "b", "c", "d", "e"}};
    stark::spPointDynamics dyn;

    void walk(int row, double dt);
    bool within_tolerance(double dt);
};
} // namespace kata

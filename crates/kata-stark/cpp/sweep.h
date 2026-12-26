#pragma once
// Continuous collision check for a Newton step: Stark only tests the end of a step for crossings, so one step
// could carry a surface clean through another. Candidates come from Stark's TMCD broad phase, the check from
// Tight-Inclusion; a trial is rejected when any declared pair could meet on the way.
#include <array>
#include <set>
#include <vector>

#include <Eigen/Dense>
#include <TriangleMeshCollisionDetection>

namespace kata {
class SweptBroadPhase : public tmcd::BroadPhasePTEECCD {
  public:
    // Upstream TMCD's BroadPhasePTEECCD::run passes is_ccd=false (dereferencing null xm); invoke the protected
    // _run with is_ccd=true so AABBs sweep [x0, x1] with a small margin for double->float AABB rounding.
    const tmcd::BroadPhasePTEEResults& run(double enlargement = 1e-5) { return this->_run(true, enlargement); }
};

class Sweep {
  public:
    // A body's surface in global point indices.
    void add_surface(const std::vector<int>& points, const std::vector<std::array<int, 3>>& triangles);
    // Turn off the pairs (including a body with itself) that were not declared.
    void finish(const std::set<std::array<int, 2>>& declared, int threads, double max_move, bool triangle_point_enabled,
                bool edge_edge_enabled);
    // Whether straight-line motion from `from` to `to` (global positions) keeps every declared pair apart. A trial
    // moving any point farther than `max_move` is refused too, which keeps the broad phase's boxes small.
    bool clear(const std::vector<Eigen::Vector3d>& from, const std::vector<Eigen::Vector3d>& to);
    bool empty() const { return this->surfaces.empty(); }

  private:
    struct Surface {
        std::vector<int> points; // local -> global
        std::vector<int32_t> triangles;
        std::vector<int32_t> edges;
        std::vector<double> x0, x1;
    };
    std::vector<Surface> surfaces;
    SweptBroadPhase broad;
    double max_move = 0.0;
};
} // namespace kata

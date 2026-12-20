#pragma once
// The request and reply that cross the process boundary. The layout mirrors crates/kata-stark/src/wire.rs.
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace kata {
enum class Kind : uint8_t { Pinned = 0, Solid = 1, Membrane = 2 };

struct TriRest {
    std::array<double, 4> dm_inv;
    double area;
};
struct Segment {
    int a, b;
    double rest_m, stiffness_n_m;
    uint8_t tension_only;
};
struct Hinge {
    std::array<int, 4> verts;
    double rest_angle, edge_over_height, stiffness;
};
struct SeamGroup {
    int body_a, body_b;
    std::vector<std::array<int, 2>> pairs;
    double stiffness, tolerance;
};
struct Body {
    std::vector<TriRest> tri_rest;
    std::vector<Segment> segments;
    std::vector<Hinge> hinges;
    Kind kind = Kind::Pinned;
    std::vector<Eigen::Vector3d> rest;
    std::vector<Eigen::Vector3d> start;
    std::vector<Eigen::Vector3d> target;       // where fixed points are pulled and guide springs pull
    std::vector<std::array<int, 3>> triangles; // surface, local point indices
    int surface_points = 0;                    // surface points come first
    double thickness = 0.0;                    // contact thickness; 0 when the body is in no contact pair
    double mu = 0.0;                           // solid: shear modulus (Pa); membrane: in-plane shear modulus (N/m)
    double kappa = 0.0;                        // solid: bulk modulus (Pa); membrane: in-plane area modulus (N/m)
    double surface_mu = 0.0;                   // solid composite: optional surface shear modulus (N/m)
    double surface_kappa = 0.0;                // solid composite: optional surface area modulus (N/m)
    double bending = 0.0;                      // discrete-shell bending stiffness (N m)
    std::vector<std::array<int, 4>> tets;
    std::vector<double> shape;  // per tet: row-major 3x3, rest edges inverse times the inverse active stretch
    std::vector<double> volume; // per tet: rest volume
    std::vector<std::array<double, 2>> cell_moduli; // optional per-tet shear and bulk moduli (Pa)
    std::vector<int> fixed;
    double guide = 0.0; // N/m per free point toward its start position
    std::vector<std::pair<int, Eigen::Vector3d>> loads;
};

struct Request {
    std::vector<SeamGroup> seams;
    std::vector<double> pair_friction;
    double tolerance_n = 0.0;
    int iterations = 0;
    int threads = 0;
    int attempts = 0;
    int halvings = 0; // line-search halvings allowed for invalid trials (flipped cells, contact on the way)
    double pin_stiffness = 0.0;
    double pin_tolerance = 0.0;
    double sweep_reach = 0.0; // largest point movement in one trial step near contact
    std::string codegen_directory;
    std::string output_directory;
    std::vector<Body> bodies;
    std::vector<std::array<int, 2>> pairs;
};

struct Reply {
    bool converged = false;
    bool finite = true;
    int newton_steps = 0;
    int retries = 0;
    double residual_n = 0.0;
    double seconds = 0.0;
    std::vector<std::vector<Eigen::Vector3d>> positions;
};

constexpr uint32_t MAGIC = 0x4B53544B;
constexpr uint32_t VERSION = 5;

Request read_request(std::FILE* in);
void write_reply(std::FILE* out, const Reply& reply);
} // namespace kata

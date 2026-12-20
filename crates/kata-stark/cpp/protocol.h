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
enum class AttachmentKind : uint8_t { PointPoint = 0, PointEdge = 1, PointTriangle = 2 };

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
struct PinGroup {
    std::vector<int> points;
    std::vector<Eigen::Vector3d> targets;
    double stiffness = 0.0;
    double tolerance = 0.0;
};
struct AttachmentGroup {
    int body_a = 0;
    int body_b = 0;
    AttachmentKind kind = AttachmentKind::PointPoint;
    std::vector<int> points_a;
    std::vector<int> targets_b;
    std::vector<double> bary_b;
    double stiffness = 0.0;
    double tolerance = 0.0;
};
struct CrossLink {
    int body_a = 0;
    int node_a = 0;
    int body_b = 0;
    int node_b = 0;
    double rest_m = 0.0;
    double stiffness_n_m = 0.0;
    uint8_t tension_only = 0;
};
struct ContactParams {
    double min_stiffness = 1e6;
    double max_stiffness = 1e20;
    double friction_stick_slide_threshold = 0.1;
    bool triangle_point_enabled = true;
    bool edge_edge_enabled = true;
};

struct Body {
    std::vector<TriRest> tri_rest;
    std::vector<Segment> segments;
    std::vector<Hinge> hinges;
    Kind kind = Kind::Pinned;
    std::vector<Eigen::Vector3d> rest;
    std::vector<Eigen::Vector3d> start;
    std::vector<Eigen::Vector3d> target;               // where fixed points are pulled and guide springs pull
    std::vector<std::array<int, 3>> triangles;         // surface, local point indices
    std::vector<std::array<int, 3>> contact_triangles; // optional subset for contact; empty uses triangles
    int surface_points = 0;                            // surface points come first
    double thickness = 0.0;                            // contact thickness; 0 when the body is in no contact pair
    double density = 0.0;                              // kg/m^3 for solids, kg/m^2 for membranes
    double mu = 0.0;                                   // solid: shear (Pa); membrane: in-plane shear (N/m)
    double kappa = 0.0;                                // solid: bulk (Pa); membrane: in-plane area (N/m)
    double surface_mu = 0.0;                           // solid composite: optional surface shear modulus (N/m)
    double surface_kappa = 0.0;                        // solid composite: optional surface area modulus (N/m)
    double bending = 0.0;                              // discrete-shell bending stiffness (N m)
    std::vector<std::array<int, 4>> tets;
    std::vector<double> shape; // per tet: row-major 3x3, rest edges inverse times the inverse active stretch
    std::vector<double> volume;
    std::vector<std::array<double, 2>> cell_moduli; // optional per-tet shear and bulk moduli (Pa)
    std::vector<PinGroup> pin_groups;
    double guide = 0.0;    // N/m per free point toward its target position
    double proximal = 0.0; // N/m per free point toward its start position
    std::vector<std::pair<int, Eigen::Vector3d>> loads;
};

struct Request {
    std::vector<AttachmentGroup> attachments;
    std::vector<CrossLink> links;
    std::vector<double> pair_friction;
    double tolerance_n = 0.0;
    int iterations = 0;
    int threads = 0;
    int attempts = 0;
    int halvings = 0; // line-search halvings allowed for invalid trials (flipped cells, contact on the way)
    double sweep_reach = 0.0;
    Eigen::Vector3d gravity = Eigen::Vector3d::Zero();
    ContactParams contact;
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
constexpr uint32_t VERSION = 6;

Request read_request(std::FILE* in);
void write_reply(std::FILE* out, const Reply& reply);
} // namespace kata

// C interface to disk parameterization: BFF (geometry-central), LSCM, Tutte convex-disk fallback, and SLIM
// (Symmetric Dirichlet local-global with analytic flip-free line search).
#include "geometrycentral/surface/boundary_first_flattening.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "shim.h"

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <queue>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kAreaEps = 1e-18;
constexpr double kMinDetRatio = 1e-12;
constexpr double kSingularFloor = 1e-6;
constexpr double kEnergyRelTol = 1e-6;
constexpr int kMaxBacktracks = 40;

struct TriFrame {
    std::array<uint32_t, 3> v;
    double area3d;
    double weight;
    std::array<double, 3> gx; // d/dx weights on local 3D isometric frame
    std::array<double, 3> gy; // d/dy weights on local 3D isometric frame
};

struct Mat2 {
    double m00, m01, m10, m11;
};

struct Svd2 {
    Mat2 u;
    Mat2 vt;
    double s1;
    double s2;
};

inline double tri_signed_area_2d(const std::vector<std::array<double, 2>>& uv, const std::array<uint32_t, 3>& v) {
    const auto& p0 = uv[v[0]];
    const auto& p1 = uv[v[1]];
    const auto& p2 = uv[v[2]];
    return 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]));
}

inline Mat2 tri_jacobian(const std::vector<std::array<double, 2>>& uv, const TriFrame& tf) {
    Mat2 j{0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 3; k++) {
        const auto& p = uv[tf.v[k]];
        j.m00 += tf.gx[k] * p[0];
        j.m01 += tf.gy[k] * p[0];
        j.m10 += tf.gx[k] * p[1];
        j.m11 += tf.gy[k] * p[1];
    }
    return j;
}

inline double mat2_det(const Mat2& m) { return m.m00 * m.m11 - m.m01 * m.m10; }

inline double mat2_frob_sq(const Mat2& m) { return m.m00 * m.m00 + m.m01 * m.m01 + m.m10 * m.m10 + m.m11 * m.m11; }

// Exact closed-form 2x2 signed SVD for matrices with det(J) > 0: J = U * diag(s1, s2) * V^T, det(U) = det(V) = +1.
inline Svd2 svd2_positive(const Mat2& j) {
    const double e = 0.5 * (j.m00 + j.m11);
    const double f = 0.5 * (j.m00 - j.m11);
    const double g = 0.5 * (j.m10 + j.m01);
    const double h = 0.5 * (j.m10 - j.m01);
    const double q = std::hypot(e, h);
    const double r = std::hypot(f, g);
    const double s1 = q + r;
    const double det = mat2_det(j);
    const double s2 = (s1 > 0.0 && det > 0.0) ? (det / s1) : 0.0;
    const double a1 = (r > 1e-15 * s1) ? std::atan2(g, f) : 0.0;
    const double a2 = (q > 1e-15 * s1) ? std::atan2(h, e) : 0.0;
    const double phi = 0.5 * (a1 + a2);
    const double theta = 0.5 * (a1 - a2);
    const double cp = std::cos(phi);
    const double sp = std::sin(phi);
    const double ct = std::cos(theta);
    const double st = std::sin(theta);
    return Svd2{
        Mat2{cp, -sp, sp, cp},
        Mat2{ct, st, -st, ct},
        s1,
        s2,
    };
}

bool is_single_connected_component(ManifoldSurfaceMesh& mesh) {
    if (mesh.nFaces() == 0)
        return false;
    std::vector<uint8_t> visited(mesh.nFaces(), 0);
    std::queue<Face> queue;
    Face start = mesh.face(0);
    visited[start.getIndex()] = 1;
    queue.push(start);
    size_t seen = 1;
    while (!queue.empty()) {
        Face f = queue.front();
        queue.pop();
        for (Face nb : f.adjacentFaces()) {
            size_t idx = nb.getIndex();
            if (!visited[idx]) {
                visited[idx] = 1;
                seen++;
                queue.push(nb);
            }
        }
    }
    return seen == mesh.nFaces();
}

bool build_frames(const double* xyz, const uint32_t* triangles, size_t faces, std::vector<TriFrame>& frames,
                  double& total_area3d) {
    frames.resize(faces);
    total_area3d = 0.0;
    for (size_t f = 0; f < faces; f++) {
        uint32_t i0 = triangles[3 * f];
        uint32_t i1 = triangles[3 * f + 1];
        uint32_t i2 = triangles[3 * f + 2];
        Vector3 p0{xyz[3 * i0], xyz[3 * i0 + 1], xyz[3 * i0 + 2]};
        Vector3 p1{xyz[3 * i1], xyz[3 * i1 + 1], xyz[3 * i1 + 2]};
        Vector3 p2{xyz[3 * i2], xyz[3 * i2 + 1], xyz[3 * i2 + 2]};
        Vector3 e1 = p1 - p0;
        Vector3 e2 = p2 - p0;
        double x1 = norm(e1);
        double two_area = norm(cross(e1, e2));
        if (!std::isfinite(x1) || !std::isfinite(two_area) || x1 <= 1e-15 || two_area <= kAreaEps) {
            return false;
        }
        double d = dot(e1, e2) / x1;
        double a1 = 1.0 / x1;
        double b1 = -d / two_area;
        double b2 = x1 / two_area;
        frames[f] = TriFrame{
            {i0, i1, i2}, 0.5 * two_area, 0.0, {-a1, a1, 0.0}, {-(b1 + b2), b1, b2},
        };
        total_area3d += 0.5 * two_area;
    }
    if (total_area3d <= kAreaEps)
        return false;
    for (TriFrame& tf : frames) {
        tf.weight = tf.area3d / total_area3d;
    }
    return true;
}

bool has_all_positive_area(const std::vector<std::array<double, 2>>& uv, const std::vector<TriFrame>& frames,
                           double total_area3d) {
    for (const auto& p : uv) {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]))
            return false;
    }
    double total_2d = 0.0;
    for (const TriFrame& tf : frames) {
        double a = tri_signed_area_2d(uv, tf.v);
        if (!std::isfinite(a) || a <= 0.0)
            return false;
        total_2d += a;
    }
    if (total_2d <= kAreaEps)
        return false;
    double avg_scale = total_2d / total_area3d;
    for (const TriFrame& tf : frames) {
        double a = tri_signed_area_2d(uv, tf.v);
        if (a <= kMinDetRatio * avg_scale * tf.area3d)
            return false;
    }
    return true;
}

void rescale_to_area(std::vector<std::array<double, 2>>& uv, const std::vector<TriFrame>& frames, double total_area3d) {
    double total_2d = 0.0;
    for (const TriFrame& tf : frames) {
        total_2d += tri_signed_area_2d(uv, tf.v);
    }
    if (total_2d <= kAreaEps)
        return;
    double scale = std::sqrt(total_area3d / total_2d);
    for (auto& p : uv) {
        p[0] *= scale;
        p[1] *= scale;
    }
}

bool compute_tutte(ManifoldSurfaceMesh& mesh, const std::vector<Vector3>& positions,
                   const std::vector<TriFrame>& frames, double total_area3d, std::vector<std::array<double, 2>>& uv) {
    const size_t n_verts = mesh.nVertices();
    uv.assign(n_verts, {0.0, 0.0});

    BoundaryLoop loop = *mesh.boundaryLoops().begin();
    std::vector<size_t> bdy_verts;
    std::vector<double> edge_lens;
    double raw_perimeter = 0.0;
    for (Halfedge he : loop.adjacentHalfedges()) {
        size_t u = he.tailVertex().getIndex();
        size_t v = he.tipVertex().getIndex();
        double len = norm(positions[v] - positions[u]);
        bdy_verts.push_back(u);
        edge_lens.push_back(len);
        raw_perimeter += len;
    }
    if (bdy_verts.size() < 3)
        return false;
    const double avg_len = raw_perimeter / static_cast<double>(bdy_verts.size());
    const double len_floor = (avg_len > 0.0) ? (1e-9 * avg_len) : 1e-12;
    double perimeter = 0.0;
    for (double& len : edge_lens) {
        len = std::max(len, len_floor);
        perimeter += len;
    }
    if (perimeter <= 0.0)
        return false;

    // BoundaryLoop halfedges orbit clockwise relative to interior faces; negative angles yield CCW interior faces.
    double accum = 0.0;
    for (size_t i = 0; i < bdy_verts.size(); i++) {
        double theta = -2.0 * kPi * (accum / perimeter);
        uv[bdy_verts[i]] = {std::cos(theta), std::sin(theta)};
        accum += edge_lens[i];
    }

    const size_t n_interior = mesh.nInteriorVertices();
    if (n_interior > 0) {
        std::vector<int> int_idx(n_verts, -1);
        int next_int = 0;
        for (Vertex v : mesh.vertices()) {
            if (!v.isBoundary())
                int_idx[v.getIndex()] = next_int++;
        }

        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(n_interior * 7);
        Eigen::VectorXd rhs_u = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n_interior));
        Eigen::VectorXd rhs_v = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n_interior));

        for (Vertex v : mesh.vertices()) {
            int row = int_idx[v.getIndex()];
            if (row < 0)
                continue;
            double deg = 0.0;
            for (Vertex nb : v.adjacentVertices()) {
                deg += 1.0;
                int col = int_idx[nb.getIndex()];
                if (col >= 0) {
                    triplets.emplace_back(row, col, -1.0);
                } else {
                    const auto& p = uv[nb.getIndex()];
                    rhs_u(row) += p[0];
                    rhs_v(row) += p[1];
                }
            }
            triplets.emplace_back(row, row, deg);
        }

        Eigen::SparseMatrix<double> lap(static_cast<Eigen::Index>(n_interior), static_cast<Eigen::Index>(n_interior));
        lap.setFromTriplets(triplets.begin(), triplets.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solver.compute(lap);
        if (solver.info() != Eigen::Success)
            return false;
        Eigen::VectorXd sol_u = solver.solve(rhs_u);
        Eigen::VectorXd sol_v = solver.solve(rhs_v);
        if (solver.info() != Eigen::Success)
            return false;

        for (size_t vi = 0; vi < n_verts; vi++) {
            int row = int_idx[vi];
            if (row >= 0) {
                uv[vi] = {sol_u(row), sol_v(row)};
            }
        }
    }

    if (!has_all_positive_area(uv, frames, total_area3d))
        return false;
    rescale_to_area(uv, frames, total_area3d);
    return true;
}

std::pair<size_t, size_t> farthest_boundary_pair(ManifoldSurfaceMesh& mesh, const std::vector<Vector3>& positions) {
    std::vector<size_t> bdy;
    for (Vertex v : mesh.vertices()) {
        if (v.isBoundary())
            bdy.push_back(v.getIndex());
    }
    if (bdy.size() <= 1024) {
        size_t best_a = bdy[0];
        size_t best_b = bdy[1];
        double best_d2 = -1.0;
        for (size_t i = 0; i < bdy.size(); i++) {
            for (size_t j = i + 1; j < bdy.size(); j++) {
                double d2 = norm2(positions[bdy[i]] - positions[bdy[j]]);
                if (d2 > best_d2) {
                    best_d2 = d2;
                    best_a = bdy[i];
                    best_b = bdy[j];
                }
            }
        }
        return {best_a, best_b};
    }
    auto farthest_from = [&](size_t origin) {
        size_t best = origin;
        double best_d2 = -1.0;
        for (size_t idx : bdy) {
            double d2 = norm2(positions[idx] - positions[origin]);
            if (d2 > best_d2) {
                best_d2 = d2;
                best = idx;
            }
        }
        return best;
    };
    size_t a = farthest_from(bdy[0]);
    size_t b = farthest_from(a);
    a = farthest_from(b);
    return {a, b};
}

bool compute_lscm(ManifoldSurfaceMesh& mesh, const std::vector<Vector3>& positions, const std::vector<TriFrame>& frames,
                  double total_area3d, std::vector<std::array<double, 2>>& uv) {
    const size_t n_verts = mesh.nVertices();
    if (n_verts < 3)
        return false;
    auto [pin_a, pin_b] = farthest_boundary_pair(mesh, positions);
    double pin_dist = norm(positions[pin_b] - positions[pin_a]);
    if (pin_dist <= 1e-12)
        return false;

    uv.assign(n_verts, {0.0, 0.0});
    uv[pin_a] = {0.0, 0.0};
    uv[pin_b] = {pin_dist, 0.0};

    std::vector<int> free_idx(n_verts, -1);
    int n_free = 0;
    for (size_t i = 0; i < n_verts; i++) {
        if (i != pin_a && i != pin_b)
            free_idx[i] = n_free++;
    }
    const int n_dof = 2 * n_free;
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(frames.size() * 36);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n_dof);

    for (const TriFrame& tf : frames) {
        double p1 = 0.0;
        double p2 = 0.0;
        struct LocalDof {
            int idx;
            double c1;
            double c2;
        };
        std::array<LocalDof, 6> dofs{};
        int count = 0;
        for (int k = 0; k < 3; k++) {
            uint32_t vi = tf.v[k];
            double ak = tf.gx[k];
            double bk = tf.gy[k];
            int fi = free_idx[vi];
            if (fi < 0) {
                p1 += ak * uv[vi][0] - bk * uv[vi][1];
                p2 += bk * uv[vi][0] + ak * uv[vi][1];
            } else {
                dofs[count++] = LocalDof{fi, ak, bk};
                dofs[count++] = LocalDof{n_free + fi, -bk, ak};
            }
        }
        const double w = tf.weight;
        for (int r = 0; r < count; r++) {
            rhs(dofs[r].idx) -= w * (dofs[r].c1 * p1 + dofs[r].c2 * p2);
            for (int c = 0; c < count; c++) {
                double val = w * (dofs[r].c1 * dofs[c].c1 + dofs[r].c2 * dofs[c].c2);
                triplets.emplace_back(dofs[r].idx, dofs[c].idx, val);
            }
        }
    }
    const double lscm_reg = 1e-14 / total_area3d;
    for (int i = 0; i < n_dof; i++) {
        triplets.emplace_back(i, i, lscm_reg);
    }

    Eigen::SparseMatrix<double> mat(n_dof, n_dof);
    mat.setFromTriplets(triplets.begin(), triplets.end());
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    solver.compute(mat);
    if (solver.info() != Eigen::Success)
        return false;
    Eigen::VectorXd sol = solver.solve(rhs);
    if (solver.info() != Eigen::Success)
        return false;

    for (size_t i = 0; i < n_verts; i++) {
        int fi = free_idx[i];
        if (fi >= 0) {
            uv[i] = {sol(fi), sol(n_free + fi)};
        }
    }
    return has_all_positive_area(uv, frames, total_area3d);
}

bool compute_bff(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geo, const std::vector<Vector3>& positions,
                 const std::vector<TriFrame>& frames, double total_area3d, std::vector<std::array<double, 2>>& uv) {
    // BFF factorizes the interior block L_ii; when every vertex lies on the boundary, fall back to conformal LSCM.
    if (mesh.nInteriorVertices() == 0) {
        return compute_lscm(mesh, positions, frames, total_area3d, uv);
    }
    try {
        VertexData<Vector2> param = parameterizeBFF(mesh, geo);
        uv.resize(mesh.nVertices());
        for (Vertex v : mesh.vertices()) {
            Vector2 p = param[v];
            uv[v.getIndex()] = {p.x, p.y};
        }
        return has_all_positive_area(uv, frames, total_area3d);
    } catch (const std::exception&) {
        return false;
    } catch (...) {
        return false;
    }
}

double symmetric_dirichlet_energy(const std::vector<std::array<double, 2>>& uv, const std::vector<TriFrame>& frames,
                                  bool& all_positive) {
    all_positive = true;
    double energy = 0.0;
    for (const TriFrame& tf : frames) {
        Mat2 j = tri_jacobian(uv, tf);
        double det = mat2_det(j);
        if (!std::isfinite(det) || det <= 0.0) {
            all_positive = false;
            return std::numeric_limits<double>::infinity();
        }
        double f2 = mat2_frob_sq(j);
        double term = f2 * (1.0 + 1.0 / (det * det));
        if (!std::isfinite(term)) {
            all_positive = false;
            return std::numeric_limits<double>::infinity();
        }
        energy += tf.weight * term;
    }
    return energy;
}

void rescale_optimal_sd(std::vector<std::array<double, 2>>& uv, const std::vector<TriFrame>& frames) {
    double sum_f2 = 0.0;
    double sum_inv_f2 = 0.0;
    for (const TriFrame& tf : frames) {
        Mat2 j = tri_jacobian(uv, tf);
        double det = mat2_det(j);
        if (det <= 0.0)
            return;
        double f2 = mat2_frob_sq(j);
        sum_f2 += tf.weight * f2;
        sum_inv_f2 += tf.weight * (f2 / (det * det));
    }
    if (sum_f2 <= kAreaEps || sum_inv_f2 <= kAreaEps)
        return;
    double scale = std::pow(sum_inv_f2 / sum_f2, 0.25);
    if (!std::isfinite(scale) || scale <= 0.0)
        return;
    for (auto& p : uv) {
        p[0] *= scale;
        p[1] *= scale;
    }
}

double smallest_positive_root(double a, double b, double c) {
    // c = det(J_0) > 0; find smallest t > 0 where a*t^2 + b*t + c = 0.
    constexpr double kInf = std::numeric_limits<double>::infinity();
    if (std::abs(a) <= 1e-18) {
        return (b < 0.0) ? (-c / b) : kInf;
    }
    double disc = b * b - 4.0 * a * c;
    if (disc < 0.0)
        return kInf;
    double sqrt_d = std::sqrt(disc);
    double q = -0.5 * (b + std::copysign(sqrt_d, b));
    double best = kInf;
    if (std::abs(q) > 1e-24) {
        double r1 = q / a;
        double r2 = c / q;
        if (r1 > 0.0)
            best = std::min(best, r1);
        if (r2 > 0.0)
            best = std::min(best, r2);
    } else {
        double r = std::sqrt(std::max(-c / a, 0.0));
        if (r > 0.0)
            best = r;
    }
    return best;
}

double max_flip_free_step(const std::vector<std::array<double, 2>>& uv, const std::vector<std::array<double, 2>>& step,
                          const std::vector<TriFrame>& frames) {
    double t_max = std::numeric_limits<double>::infinity();
    for (const TriFrame& tf : frames) {
        Mat2 j0 = tri_jacobian(uv, tf);
        Mat2 dj = tri_jacobian(step, tf);
        double c = mat2_det(j0);
        double b = j0.m00 * dj.m11 + dj.m00 * j0.m11 - j0.m01 * dj.m10 - dj.m01 * j0.m10;
        double a = mat2_det(dj);
        double root = smallest_positive_root(a, b, c);
        if (root < t_max)
            t_max = root;
    }
    return t_max;
}

size_t run_slim(std::vector<std::array<double, 2>>& uv, const std::vector<TriFrame>& frames, double total_area3d,
                size_t max_iterations) {
    const size_t n_verts = uv.size();
    if (n_verts <= 1 || max_iterations == 0)
        return 0;

    rescale_optimal_sd(uv, frames);
    bool ok = false;
    double energy = symmetric_dirichlet_energy(uv, frames, ok);
    if (!ok)
        return 0;

    // Pin vertex 0 to fix translation; free unknowns are [du_1..du_{V-1}, dv_1..dv_{V-1}].
    const int n_free = static_cast<int>(n_verts - 1);
    const int n_dof = 2 * n_free;
    const double diag_reg = 1e-9 / total_area3d;
    const double step_norm_sq_tol = 1e-24 * total_area3d;

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    bool analyzed = false;
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(frames.size() * 36 + static_cast<size_t>(n_dof));
    std::vector<std::array<double, 2>> step(n_verts, {0.0, 0.0});
    std::vector<std::array<double, 2>> trial(n_verts, {0.0, 0.0});

    size_t iters_run = 0;
    for (size_t iter = 0; iter < max_iterations; iter++) {
        triplets.clear();
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n_dof);
        bool assembly_ok = true;

        for (const TriFrame& tf : frames) {
            Mat2 j = tri_jacobian(uv, tf);
            Svd2 svd = svd2_positive(j);
            constexpr double kMinSafeSingular = 1e-100;
            if (!std::isfinite(svd.s1) || !std::isfinite(svd.s2) || svd.s1 <= kMinSafeSingular ||
                svd.s2 <= kMinSafeSingular) {
                assembly_ok = false;
                break;
            }

            // Symmetric Dirichlet proxy weights w_i^2 = (s_i - s_i^-3) / (s_i - 1) = 1 + s_i^-1 + s_i^-2 + s_i^-3.
            auto proxy_weight_sq = [](double s) {
                double sc = std::max(s, kSingularFloor);
                double inv = 1.0 / sc;
                double inv2 = inv * inv;
                return 1.0 + inv + inv2 + inv2 * inv;
            };
            double w1_sq = proxy_weight_sq(svd.s1);
            double w2_sq = proxy_weight_sq(svd.s2);

            // M = W^2 = U * diag(w1_sq, w2_sq) * U^T (symmetric positive definite).
            double m00 = svd.u.m00 * svd.u.m00 * w1_sq + svd.u.m01 * svd.u.m01 * w2_sq;
            double m01 = svd.u.m00 * svd.u.m10 * w1_sq + svd.u.m01 * svd.u.m11 * w2_sq;
            double m11 = svd.u.m10 * svd.u.m10 * w1_sq + svd.u.m11 * svd.u.m11 * w2_sq;

            // Exact half-gradient of Symmetric Dirichlet wrt J: D = U * diag(s1 - s1^-3, s2 - s2^-3) * V^T.
            double s1_inv = 1.0 / svd.s1;
            double s2_inv = 1.0 / svd.s2;
            double g1 = svd.s1 - (s1_inv * s1_inv) * s1_inv;
            double g2 = svd.s2 - (s2_inv * s2_inv) * s2_inv;
            if (!std::isfinite(w1_sq) || !std::isfinite(w2_sq) || !std::isfinite(g1) || !std::isfinite(g2)) {
                assembly_ok = false;
                break;
            }
            Mat2 d_grad{
                svd.u.m00 * g1 * svd.vt.m00 + svd.u.m01 * g2 * svd.vt.m10,
                svd.u.m00 * g1 * svd.vt.m01 + svd.u.m01 * g2 * svd.vt.m11,
                svd.u.m10 * g1 * svd.vt.m00 + svd.u.m11 * g2 * svd.vt.m10,
                svd.u.m10 * g1 * svd.vt.m01 + svd.u.m11 * g2 * svd.vt.m11,
            };

            const double w = tf.weight;
            for (int p = 0; p < 3; p++) {
                uint32_t vp = tf.v[p];
                if (vp == 0)
                    continue;
                int ip = static_cast<int>(vp - 1);
                rhs(ip) -= w * (tf.gx[p] * d_grad.m00 + tf.gy[p] * d_grad.m01);
                rhs(n_free + ip) -= w * (tf.gx[p] * d_grad.m10 + tf.gy[p] * d_grad.m11);

                for (int q = 0; q < 3; q++) {
                    uint32_t vq = tf.v[q];
                    if (vq == 0)
                        continue;
                    int iq = static_cast<int>(vq - 1);
                    double gpq = w * (tf.gx[p] * tf.gx[q] + tf.gy[p] * tf.gy[q]);
                    triplets.emplace_back(ip, iq, m00 * gpq);
                    triplets.emplace_back(ip, n_free + iq, m01 * gpq);
                    triplets.emplace_back(n_free + ip, iq, m01 * gpq);
                    triplets.emplace_back(n_free + ip, n_free + iq, m11 * gpq);
                }
            }
        }
        if (!assembly_ok)
            break;

        for (int i = 0; i < n_dof; i++) {
            triplets.emplace_back(i, i, diag_reg);
        }

        Eigen::SparseMatrix<double> hess(n_dof, n_dof);
        hess.setFromTriplets(triplets.begin(), triplets.end());
        if (!analyzed) {
            solver.analyzePattern(hess);
            analyzed = true;
        }
        solver.factorize(hess);
        if (solver.info() != Eigen::Success)
            break;

        Eigen::VectorXd delta = solver.solve(rhs);
        if (solver.info() != Eigen::Success || !delta.allFinite())
            break;
        if (delta.squaredNorm() <= step_norm_sq_tol)
            break;

        step[0] = {0.0, 0.0};
        for (int i = 0; i < n_free; i++) {
            step[static_cast<size_t>(i + 1)] = {delta(i), delta(n_free + i)};
        }

        double t_max = max_flip_free_step(uv, step, frames);
        double alpha = std::isfinite(t_max) ? std::min(1.0, 0.8 * t_max) : 1.0;
        bool accepted = false;
        double next_energy = energy;
        for (int bt = 0; bt < kMaxBacktracks; bt++) {
            for (size_t i = 0; i < n_verts; i++) {
                trial[i] = {uv[i][0] + alpha * step[i][0], uv[i][1] + alpha * step[i][1]};
            }
            bool trial_ok = false;
            double trial_energy = symmetric_dirichlet_energy(trial, frames, trial_ok);
            if (trial_ok && trial_energy < energy) {
                next_energy = trial_energy;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted)
            break;

        uv.swap(trial);
        iters_run++;
        double rel_gain = (energy - next_energy) / std::max(energy, 1.0);
        energy = next_energy;
        if (rel_gain < kEnergyRelTol)
            break;
    }
    return iters_run;
}

} // namespace

extern "C" {

// method: 0 = bff, 1 = lscm, 2 = slim. Returns 0 on success.
int32_t kata_unwrap_island(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces, int32_t method,
                           size_t iterations, double* out_uv, int32_t* out_used_tutte_fallback,
                           size_t* out_iterations_run, char* error, size_t error_length) noexcept {
    try {
        if (vertices < 3 || faces == 0) {
            copy_error("island must have at least 3 vertices and 1 triangle", error, error_length);
            return 1;
        }
        for (size_t i = 0; i < 3 * vertices; i++) {
            if (!std::isfinite(xyz[i])) {
                copy_error("island positions contain non-finite coordinates", error, error_length);
                return 1;
            }
        }
        std::vector<std::vector<size_t>> polygons(faces);
        for (size_t f = 0; f < faces; f++) {
            uint32_t a = triangles[3 * f];
            uint32_t b = triangles[3 * f + 1];
            uint32_t c = triangles[3 * f + 2];
            if (a >= vertices || b >= vertices || c >= vertices || a == b || b == c || c == a) {
                copy_error("island contains invalid or degenerate triangle indices", error, error_length);
                return 1;
            }
            polygons[f] = {a, b, c};
        }

        ManifoldSurfaceMesh mesh(polygons);
        if (mesh.nVertices() != vertices) {
            copy_error("island has unreferenced vertices", error, error_length);
            return 1;
        }
        if (!is_single_connected_component(mesh)) {
            copy_error("island is disconnected; split into connected components before unwrapping", error,
                       error_length);
            return 1;
        }

        const size_t n_bdy = mesh.nBoundaryLoops();
        if (n_bdy == 0) {
            copy_error("island is a closed surface with no boundary loop; add seam cuts to open it into a disk", error,
                       error_length);
            return 1;
        }
        if (n_bdy != 1) {
            std::string msg = "island has " + std::to_string(n_bdy) +
                              " boundary loops (expected 1 for a topological disk); add seam cuts to connect them";
            copy_error(msg.c_str(), error, error_length);
            return 1;
        }
        const int64_t chi = static_cast<int64_t>(mesh.nVertices()) - static_cast<int64_t>(mesh.nEdges()) +
                            static_cast<int64_t>(mesh.nFaces());
        if (chi != 1) {
            std::string msg =
                "island is not a topological disk (Euler characteristic V - E + F = " + std::to_string(chi) +
                ", expected 1); add seam cuts to open handles";
            copy_error(msg.c_str(), error, error_length);
            return 1;
        }

        std::vector<TriFrame> frames;
        double total_area3d = 0.0;
        if (!build_frames(xyz, triangles, faces, frames, total_area3d)) {
            copy_error("island contains degenerate zero-area triangles", error, error_length);
            return 1;
        }

        std::vector<Vector3> positions(vertices);
        VertexData<Vector3> vpos(mesh);
        for (size_t i = 0; i < vertices; i++) {
            Vector3 p{xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
            positions[i] = p;
            vpos[mesh.vertex(i)] = p;
        }
        VertexPositionGeometry geo(mesh, vpos);

        std::vector<std::array<double, 2>> uv;
        bool used_tutte = false;
        size_t iters_run = 0;

        if (method == 0) {
            if (!compute_bff(mesh, geo, positions, frames, total_area3d, uv)) {
                if (!compute_tutte(mesh, positions, frames, total_area3d, uv)) {
                    copy_error("BFF and Tutte fallback both failed to produce a valid embedding", error, error_length);
                    return 1;
                }
                used_tutte = true;
            }
        } else if (method == 1) {
            if (!compute_lscm(mesh, positions, frames, total_area3d, uv)) {
                if (!compute_tutte(mesh, positions, frames, total_area3d, uv)) {
                    copy_error("LSCM and Tutte fallback both failed to produce a valid embedding", error, error_length);
                    return 1;
                }
                used_tutte = true;
            }
        } else if (method == 2) {
            bool warm_ok = compute_bff(mesh, geo, positions, frames, total_area3d, uv);
            if (!warm_ok) {
                warm_ok = compute_lscm(mesh, positions, frames, total_area3d, uv);
            }
            if (!warm_ok) {
                if (!compute_tutte(mesh, positions, frames, total_area3d, uv)) {
                    copy_error("SLIM initialization failed: BFF, LSCM, and Tutte fallback all failed", error,
                               error_length);
                    return 1;
                }
                used_tutte = true;
            }
            iters_run = run_slim(uv, frames, total_area3d, iterations);
        } else {
            copy_error("unknown unwrap method", error, error_length);
            return 1;
        }

        if (!has_all_positive_area(uv, frames, total_area3d)) {
            copy_error("parameterization failed flip-free area verification", error, error_length);
            return 1;
        }

        for (size_t i = 0; i < vertices; i++) {
            out_uv[2 * i] = uv[i][0];
            out_uv[2 * i + 1] = uv[i][1];
        }
        *out_used_tutte_fallback = used_tutte ? 1 : 0;
        *out_iterations_run = iters_run;
        return 0;
    } catch (const std::exception& problem) {
        copy_error(problem.what(), error, error_length);
        return 1;
    } catch (...) {
        copy_error("unknown C++ exception in kata_unwrap_island", error, error_length);
        return 1;
    }
}

} // extern "C"

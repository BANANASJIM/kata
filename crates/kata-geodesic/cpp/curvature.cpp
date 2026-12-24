// C interface to geometry-central polygon-native discrete surface curvature:
// signed mean curvature (1/m, outward convex positive) and Gaussian curvature (1/m^2).
#include "geometrycentral/surface/surface_mesh.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "shim.h"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

namespace {

constexpr double kMinArea = 1e-12;
constexpr double kMinEdge = 1e-12;

double corner_angle(const Vector3& u, const Vector3& v, double lu, double lv) {
    if (lu <= kMinEdge || lv <= kMinEdge) {
        return 0.0;
    }
    double cos_theta = clamp(dot(u, v) / (lu * lv), -1.0, 1.0);
    return std::acos(cos_theta);
}

// Accumulates corner angles and Meyer et al. (2003) mixed Voronoi dual areas for one weighted triangle.
void accumulate_weighted_triangle(const std::vector<Vector3>& positions, size_t a, size_t b, size_t c, double weight,
                                  std::vector<double>& angle_sum, std::vector<double>& mixed_area) {
    if (a == b || b == c || c == a) {
        return;
    }
    const Vector3& pa = positions[a];
    const Vector3& pb = positions[b];
    const Vector3& pc = positions[c];

    Vector3 ab = pb - pa;
    Vector3 ac = pc - pa;
    Vector3 bc = pc - pb;
    double lab = norm(ab);
    double lac = norm(ac);
    double lbc = norm(bc);

    double tri_area = 0.5 * norm(cross(ab, ac));
    if (!std::isfinite(tri_area) || tri_area <= kMinArea) {
        return;
    }

    double ang_a = corner_angle(ab, ac, lab, lac);
    double ang_b = corner_angle(-ab, bc, lab, lbc);
    double ang_c = corner_angle(-ac, -bc, lac, lbc);
    angle_sum[a] += weight * ang_a;
    angle_sum[b] += weight * ang_b;
    angle_sum[c] += weight * ang_c;

    double dot_a = dot(ab, ac);
    double dot_b = dot(-ab, bc);
    double dot_c = dot(-ac, -bc);
    if (dot_a < 0.0) {
        mixed_area[a] += weight * (0.5 * tri_area);
        mixed_area[b] += weight * (0.25 * tri_area);
        mixed_area[c] += weight * (0.25 * tri_area);
    } else if (dot_b < 0.0) {
        mixed_area[b] += weight * (0.5 * tri_area);
        mixed_area[a] += weight * (0.25 * tri_area);
        mixed_area[c] += weight * (0.25 * tri_area);
    } else if (dot_c < 0.0) {
        mixed_area[c] += weight * (0.5 * tri_area);
        mixed_area[a] += weight * (0.25 * tri_area);
        mixed_area[b] += weight * (0.25 * tri_area);
    } else {
        double two_area = 2.0 * tri_area;
        double cot_a = dot_a / two_area;
        double cot_b = dot_b / two_area;
        double cot_c = dot_c / two_area;
        double lab2 = lab * lab;
        double lac2 = lac * lac;
        double lbc2 = lbc * lbc;
        mixed_area[a] += weight * (0.125 * (lab2 * cot_c + lac2 * cot_b));
        mixed_area[b] += weight * (0.125 * (lbc2 * cot_a + lab2 * cot_c));
        mixed_area[c] += weight * (0.125 * (lac2 * cot_b + lbc2 * cot_a));
    }
}

// Permutation- and reflection-invariant corner angle and mixed-Voronoi area accumulation so non-planar
// quads and n-gons capture bilinear twist curvature without diagonal bias.
void accumulate_polygon_metrics(const std::vector<Vector3>& positions, const std::vector<size_t>& poly,
                                std::vector<double>& angle_sum, std::vector<double>& mixed_area) {
    const size_t k = poly.size();
    if (k == 3) {
        accumulate_weighted_triangle(positions, poly[0], poly[1], poly[2], 1.0, angle_sum, mixed_area);
    } else if (k == 4) {
        size_t a = poly[0], b = poly[1], c = poly[2], d = poly[3];
        accumulate_weighted_triangle(positions, a, b, c, 0.5, angle_sum, mixed_area);
        accumulate_weighted_triangle(positions, a, c, d, 0.5, angle_sum, mixed_area);
        accumulate_weighted_triangle(positions, b, c, d, 0.5, angle_sum, mixed_area);
        accumulate_weighted_triangle(positions, b, d, a, 0.5, angle_sum, mixed_area);
    } else if (k >= 5) {
        const double weight = 1.0 / static_cast<double>(k);
        for (size_t start = 0; start < k; start++) {
            size_t a = poly[start];
            for (size_t step = 1; step + 1 < k; step++) {
                size_t b = poly[(start + step) % k];
                size_t c = poly[(start + step + 1) % k];
                accumulate_weighted_triangle(positions, a, b, c, weight, angle_sum, mixed_area);
            }
        }
    }
}

// Safe per-face and angle-weighted per-vertex normals skipping zero-area collinear faces so one
// degenerate face cannot inject NaN into adjacent vertices via unit(0).
void compute_safe_normals(const std::vector<Vector3>& positions, const std::vector<std::vector<size_t>>& polygons,
                          std::vector<Vector3>& face_normals, std::vector<uint8_t>& face_valid,
                          std::vector<Vector3>& vertex_normals) {
    const size_t n_faces = polygons.size();
    const size_t n_verts = positions.size();
    face_normals.assign(n_faces, Vector3::zero());
    face_valid.assign(n_faces, 0);
    vertex_normals.assign(n_verts, Vector3::zero());

    for (size_t f = 0; f < n_faces; f++) {
        const auto& poly = polygons[f];
        const size_t k = poly.size();
        Vector3 n_sum = Vector3::zero();
        if (k == 3) {
            n_sum = cross(positions[poly[1]] - positions[poly[0]], positions[poly[2]] - positions[poly[0]]);
        } else {
            for (size_t i = 0; i < k; i++) {
                const Vector3& pa = positions[poly[i]];
                const Vector3& pb = positions[poly[(i + 1) % k]];
                const Vector3& pc = positions[poly[(i + 2) % k]];
                n_sum += cross(pb - pa, pc - pa);
            }
        }
        double n_len = norm(n_sum);
        if (!std::isfinite(n_len) || n_len <= kMinArea) {
            continue;
        }
        Vector3 fn = n_sum / n_len;
        face_normals[f] = fn;
        face_valid[f] = 1;

        for (size_t i = 0; i < k; i++) {
            size_t prev = poly[(i + k - 1) % k];
            size_t curr = poly[i];
            size_t next = poly[(i + 1) % k];
            Vector3 u = positions[next] - positions[curr];
            Vector3 v = positions[prev] - positions[curr];
            double w = corner_angle(u, v, norm(u), norm(v));
            if (std::isfinite(w) && w > 0.0) {
                vertex_normals[curr] += w * fn;
            }
        }
    }

    for (size_t i = 0; i < n_verts; i++) {
        double len = norm(vertex_normals[i]);
        if (std::isfinite(len) && len > kMinEdge) {
            vertex_normals[i] /= len;
        } else {
            vertex_normals[i] = Vector3::zero();
        }
    }
}

// Safe Steiner integrated mean curvature skipping edges adjacent to zero-area faces or non-manifold edges.
double safe_steiner_mean_curvature(const std::vector<Vector3>& positions, const std::vector<Vector3>& face_normals,
                                   const std::vector<uint8_t>& face_valid, Vertex v) {
    double sum = 0.0;
    for (Halfedge he : v.outgoingHalfedges()) {
        Edge e = he.edge();
        if (e.isBoundary() || !e.isManifold()) {
            continue;
        }
        Halfedge e_he = e.halfedge();
        size_t f1 = e_he.face().getIndex();
        size_t f2 = e_he.sibling().face().getIndex();
        if (f1 >= face_valid.size() || f2 >= face_valid.size() || face_valid[f1] == 0 || face_valid[f2] == 0) {
            continue;
        }
        const Vector3& p_tail = positions[e_he.vertex().getIndex()];
        const Vector3& p_tip = positions[e_he.next().vertex().getIndex()];
        Vector3 edge_vec = p_tip - p_tail;
        double len = norm(edge_vec);
        if (!std::isfinite(len) || len <= kMinEdge) {
            continue;
        }
        Vector3 edge_dir = edge_vec / len;
        const Vector3& n1 = face_normals[f1];
        const Vector3& n2 = face_normals[f2];
        double alpha = std::atan2(dot(edge_dir, cross(n1, n2)), dot(n1, n2));
        if (std::isfinite(alpha)) {
            sum += 0.5 * alpha * len;
        }
    }
    return 0.5 * sum;
}

bool validate_polygons(const double* xyz, size_t vertices, const uint32_t* poly_vertices, size_t total_corners,
                       const uint32_t* poly_offsets, size_t faces, std::vector<std::vector<size_t>>& polygons,
                       std::vector<Vector3>& positions, double& scale, char* error, size_t error_length) {
    if (vertices < 3 || faces == 0) {
        copy_error("surface curvature requires at least 3 vertices and 1 polygon", error, error_length);
        return false;
    }
    if (poly_offsets[0] != 0 || poly_offsets[faces] != total_corners) {
        copy_error("polygon offsets do not match total corner count", error, error_length);
        return false;
    }
    positions.resize(vertices);
    for (size_t i = 0; i < vertices; i++) {
        double x = xyz[3 * i];
        double y = xyz[3 * i + 1];
        double z = xyz[3 * i + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            copy_error("surface positions contain non-finite coordinates", error, error_length);
            return false;
        }
        positions[i] = Vector3{x, y, z};
    }

    polygons.resize(faces);
    double edge_sum = 0.0;
    size_t edge_count = 0;
    std::vector<uint8_t> referenced(vertices, 0);
    for (size_t f = 0; f < faces; f++) {
        uint32_t begin = poly_offsets[f];
        uint32_t end = poly_offsets[f + 1];
        if (end < begin || static_cast<size_t>(end) > total_corners || (end - begin) < 3) {
            copy_error("invalid or non-monotonic polygon offsets", error, error_length);
            return false;
        }
        const size_t k = static_cast<size_t>(end - begin);
        polygons[f].resize(k);
        for (size_t c = 0; c < k; c++) {
            uint32_t v = poly_vertices[begin + c];
            if (v >= vertices) {
                copy_error("polygon vertex index out of range", error, error_length);
                return false;
            }
            polygons[f][c] = static_cast<size_t>(v);
            referenced[v] = 1;
        }
        for (size_t a = 0; a < k; a++) {
            for (size_t b = a + 1; b < k; b++) {
                if (polygons[f][a] == polygons[f][b]) {
                    copy_error("polygon contains duplicate vertex indices", error, error_length);
                    return false;
                }
            }
        }
        for (size_t c = 0; c < k; c++) {
            size_t a = polygons[f][c];
            size_t b = polygons[f][(c + 1) % k];
            double len = norm(positions[b] - positions[a]);
            if (len > 0.0 && std::isfinite(len)) {
                edge_sum += len;
                edge_count++;
            }
        }
    }
    for (size_t i = 0; i < vertices; i++) {
        if (referenced[i] == 0) {
            copy_error("surface curvature input contains unreferenced vertices", error, error_length);
            return false;
        }
    }

    // Center and normalize by mean edge length so geometry-central's polygon stiffness cutoff
    // (area > 1e-7) and virtual-vertex COD solver stay translation- and scale-invariant.
    Vector3 centroid = Vector3::zero();
    for (const Vector3& p : positions) {
        centroid += p;
    }
    centroid /= static_cast<double>(vertices);

    scale = (edge_count > 0 && edge_sum > 0.0) ? (edge_sum / static_cast<double>(edge_count)) : 1.0;
    if (!std::isfinite(scale) || scale <= kMinEdge) {
        scale = 1.0;
    }
    for (Vector3& p : positions) {
        p = (p - centroid) / scale;
    }
    return true;
}

} // namespace

extern "C" {

int32_t kata_surface_curvature(const double* xyz, size_t vertices, const uint32_t* poly_vertices, size_t total_corners,
                               const uint32_t* poly_offsets, size_t faces, double* out_mean, double* out_gaussian,
                               uint8_t* out_is_boundary, uint8_t* out_is_non_manifold, char* error,
                               size_t error_length) {
    try {
        std::vector<std::vector<size_t>> polygons;
        std::vector<Vector3> positions;
        double scale = 1.0;
        if (!validate_polygons(xyz, vertices, poly_vertices, total_corners, poly_offsets, faces, polygons, positions,
                               scale, error, error_length)) {
            return -1;
        }

        auto [mesh_ptr, geom_ptr] = makeSurfaceMeshAndGeometry(polygons, positions);
        SurfaceMesh& mesh = *mesh_ptr;
        VertexPositionGeometry& geom = *geom_ptr;

        geom.requireSimplePolygonLaplacian();

        Eigen::MatrixXd coords(static_cast<Eigen::Index>(vertices), 3);
        for (size_t i = 0; i < vertices; i++) {
            coords(static_cast<Eigen::Index>(i), 0) = positions[i].x;
            coords(static_cast<Eigen::Index>(i), 1) = positions[i].y;
            coords(static_cast<Eigen::Index>(i), 2) = positions[i].z;
        }
        Eigen::MatrixXd lx = geom.simplePolygonLaplacian * coords;

        std::vector<Vector3> face_normals;
        std::vector<uint8_t> face_valid;
        std::vector<Vector3> vertex_normals;
        compute_safe_normals(positions, polygons, face_normals, face_valid, vertex_normals);

        std::vector<double> angle_sum(vertices, 0.0);
        std::vector<double> mixed_area(vertices, 0.0);
        for (const auto& poly : polygons) {
            accumulate_polygon_metrics(positions, poly, angle_sum, mixed_area);
        }

        const double inv_scale = 1.0 / scale;
        const double inv_scale_sq = inv_scale * inv_scale;

        for (size_t i = 0; i < vertices; i++) {
            Vertex v = mesh.vertex(i);
            bool non_manifold = !v.isManifold();
            bool boundary = !non_manifold && v.isBoundary();
            out_is_non_manifold[i] = non_manifold ? 1 : 0;
            out_is_boundary[i] = boundary ? 1 : 0;

            double area = mixed_area[i];
            if (non_manifold || !std::isfinite(area) || area <= kMinArea) {
                out_mean[i] = 0.0;
                out_gaussian[i] = 0.0;
                continue;
            }

            if (boundary) {
                // Steiner dihedral curvature avoids the O(h) inward Neumann tangential bias at open borders.
                double steiner = safe_steiner_mean_curvature(positions, face_normals, face_valid, v);
                double h = (steiner / area) * inv_scale;
                out_mean[i] = std::isfinite(h) ? h : 0.0;
                out_gaussian[i] = 0.0;
            } else {
                Vector3 lap{lx(static_cast<Eigen::Index>(i), 0), lx(static_cast<Eigen::Index>(i), 1),
                            lx(static_cast<Eigen::Index>(i), 2)};
                const Vector3& normal = vertex_normals[i];
                double h = (0.5 * dot(lap, normal) / area) * inv_scale;
                double k = ((2.0 * PI - angle_sum[i]) / area) * inv_scale_sq;
                out_mean[i] = std::isfinite(h) ? h : 0.0;
                out_gaussian[i] = std::isfinite(k) ? k : 0.0;
            }
        }
        return 0;
    } catch (const std::exception& exc) {
        copy_error(exc.what(), error, error_length);
        return -1;
    } catch (...) {
        copy_error("unknown C++ exception in kata_surface_curvature", error, error_length);
        return -1;
    }
}

} // extern "C"

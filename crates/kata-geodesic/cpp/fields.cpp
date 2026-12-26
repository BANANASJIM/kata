// C interface to geometry-central surface field and polyline solvers:
// vector heat tangent transport, heat method geodesic distance, tufted Laplacian Fiedler vector,
// marching triangles isolines, and stripe pattern flow polylines.
#include "geometrycentral/numerical/linear_solvers.h"
#include "geometrycentral/surface/direction_fields.h"
#include "geometrycentral/surface/exact_geodesics.h"
#include "geometrycentral/surface/heat_method_distance.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/stripe_patterns.h"
#include "geometrycentral/surface/surface_mesh.h"
#include "geometrycentral/surface/tufted_laplacian.h"
#include "geometrycentral/surface/vector_heat_method.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "shim.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <queue>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

struct KataPolylines {
    std::vector<double> points;
    std::vector<size_t> offsets;
};

namespace {

bool validate_triangles(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                        std::vector<std::vector<size_t>>& polygons, char* error, size_t error_length) {
    if (vertices < 3 || faces == 0) {
        copy_error("surface must have at least 3 vertices and 1 triangle", error, error_length);
        return false;
    }
    for (size_t i = 0; i < 3 * vertices; i++) {
        if (!std::isfinite(xyz[i])) {
            copy_error("surface positions contain non-finite coordinates", error, error_length);
            return false;
        }
    }
    polygons.resize(faces);
    for (size_t f = 0; f < faces; f++) {
        uint32_t a = triangles[3 * f];
        uint32_t b = triangles[3 * f + 1];
        uint32_t c = triangles[3 * f + 2];
        if (a >= vertices || b >= vertices || c >= vertices || a == b || b == c || c == a) {
            copy_error("surface contains invalid or degenerate triangle indices", error, error_length);
            return false;
        }
        polygons[f] = {a, b, c};
    }
    return true;
}

std::vector<size_t> vertex_components(size_t vertices, const uint32_t* triangles, size_t faces, size_t& n_comps) {
    std::vector<std::vector<size_t>> adj(vertices);
    for (size_t f = 0; f < faces; f++) {
        size_t a = triangles[3 * f];
        size_t b = triangles[3 * f + 1];
        size_t c = triangles[3 * f + 2];
        adj[a].push_back(b);
        adj[a].push_back(c);
        adj[b].push_back(a);
        adj[b].push_back(c);
        adj[c].push_back(a);
        adj[c].push_back(b);
    }
    constexpr size_t kUnvisited = std::numeric_limits<size_t>::max();
    std::vector<size_t> comp(vertices, kUnvisited);
    n_comps = 0;
    std::queue<size_t> q;
    for (size_t s = 0; s < vertices; s++) {
        if (comp[s] != kUnvisited)
            continue;
        comp[s] = n_comps;
        q.push(s);
        while (!q.empty()) {
            size_t u = q.front();
            q.pop();
            for (size_t v : adj[u]) {
                if (comp[v] == kUnvisited) {
                    comp[v] = n_comps;
                    q.push(v);
                }
            }
        }
        n_comps++;
    }
    return comp;
}

bool every_component_seeded(const std::vector<size_t>& comp, size_t n_comps, const uint32_t* seeds, size_t n_seeds) {
    std::vector<uint8_t> has_seed(n_comps, 0);
    for (size_t k = 0; k < n_seeds; k++) {
        has_seed[comp[seeds[k]]] = 1;
    }
    return std::all_of(has_seed.begin(), has_seed.end(), [](uint8_t v) { return v != 0; });
}

void build_positions(SurfaceMesh& mesh, const double* xyz, size_t vertices, VertexData<Vector3>& out) {
    out = VertexData<Vector3>(mesh);
    for (size_t i = 0; i < vertices; i++) {
        out[mesh.vertex(i)] = Vector3{xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    }
}

// Preserves exact Euclidean wedge angles at open boundary vertices so flat patches and
// boundary corners do not inject artificial holonomy into the vertex tangent basis or connection.
class UnscaledBoundaryGeometry : public VertexPositionGeometry {
  public:
    using VertexPositionGeometry::VertexPositionGeometry;

  protected:
    void computeCornerScaledAngles() override {
        cornerAnglesQ.ensureHave();
        vertexAngleSumsQ.ensureHave();

        cornerScaledAngles = CornerData<double>(mesh);
        for (Corner c : mesh.corners()) {
            if (c.vertex().isBoundary()) {
                cornerScaledAngles[c] = cornerAngles[c];
            } else {
                double s = 2.0 * PI / vertexAngleSums[c.vertex()];
                cornerScaledAngles[c] = s * cornerAngles[c];
            }
        }
    }
};

double stripe_edge_omega(IntrinsicGeometryInterface& geometry, const VertexData<Vector2>& directionField,
                         const VertexData<double>& frequencies, const Edge& e, bool* crossesSheets = nullptr) {
    geometry.requireEdgeLengths();
    geometry.requireVertexIndices();
    geometry.requireHalfedgeVectorsInVertex();
    geometry.requireTransportVectorsAlongHalfedge();

    Vector2 Xi = Vector2::fromAngle(directionField[e.firstVertex()].arg() / 2.0);
    Vector2 Xj = Vector2::fromAngle(directionField[e.secondVertex()].arg() / 2.0);
    Vector2 rij = geometry.transportVectorsAlongHalfedge[e.halfedge()];

    double s = dot(rij * Xi, Xj) > 0.0 ? 1.0 : -1.0;
    if (crossesSheets) {
        *crossesSheets = (s < 0.0);
    }

    double lij = geometry.edgeLengths[e];
    double phiI = Xi.arg();
    double phiJ = (s * Xj).arg();
    double thetaI = geometry.halfedgeVectorsInVertex[e.halfedge()].arg();
    double thetaJ = thetaI + rij.arg();

    return (lij / 2.0) * (frequencies[e.firstVertex()] * std::cos(phiI - thetaI) +
                          frequencies[e.secondVertex()] * std::cos(phiJ - thetaJ));
}

// Deterministic Knoppel et al. 2015 stripe pattern parameterization avoiding geometry-central's
// process-global std::rand() initialization inside smallestEigenvectorPositiveDefinite.
std::tuple<CornerData<double>, FaceData<int>, FaceData<int>>
compute_stripe_pattern_deterministic(IntrinsicGeometryInterface& geometry, const VertexData<double>& frequencies,
                                     const VertexData<Vector2>& directionField) {
    SurfaceMesh& mesh = geometry.mesh;
    FaceData<int> branchIndices = computeFaceIndex(geometry, directionField, 2);

    VertexData<double> scaledFreqs(mesh);
    for (Vertex v : mesh.vertices()) {
        scaledFreqs[v] = 2.0 * PI * frequencies[v];
    }

    geometry.requireVertexIndices();
    geometry.requireHalfedgeCotanWeights();
    geometry.requireVertexDualAreas();
    geometry.requireTransportVectorsAlongHalfedge();

    const size_t nVerts = mesh.nVertices();
    const Eigen::Index dim = static_cast<Eigen::Index>(2 * nVerts);

    std::vector<Eigen::Triplet<double>> energyTriplets;
    energyTriplets.reserve(12 * mesh.nEdges());
    for (Edge e : mesh.edges()) {
        bool crossesSheet = false;
        double omegaIJ = stripe_edge_omega(geometry, directionField, scaledFreqs, e, &crossesSheet);

        double w = 0.0;
        if (branchIndices[e.halfedge().face()] == 0) {
            w += geometry.halfedgeCotanWeights[e.halfedge()];
        }
        if (!e.isBoundary() && branchIndices[e.halfedge().twin().face()] == 0) {
            w += geometry.halfedgeCotanWeights[e.halfedge().twin()];
        }

        int i = 2 * static_cast<int>(geometry.vertexIndices[e.halfedge().vertex()]);
        int j = 2 * static_cast<int>(geometry.vertexIndices[e.halfedge().twin().vertex()]);

        energyTriplets.emplace_back(i + 0, i + 0, w);
        energyTriplets.emplace_back(i + 1, i + 1, w);
        energyTriplets.emplace_back(j + 0, j + 0, w);
        energyTriplets.emplace_back(j + 1, j + 1, w);

        Vector2 rij = w * Vector2::fromAngle(omegaIJ);
        energyTriplets.emplace_back(i + 0, j + 0, -rij.x);
        energyTriplets.emplace_back(i + 1, j + 0, rij.y);
        energyTriplets.emplace_back(j + 0, i + 0, -rij.x);
        energyTriplets.emplace_back(j + 0, i + 1, rij.y);

        if (crossesSheet) {
            rij *= -1.0;
        }
        energyTriplets.emplace_back(i + 0, j + 1, -rij.y);
        energyTriplets.emplace_back(i + 1, j + 1, -rij.x);
        energyTriplets.emplace_back(j + 1, i + 0, -rij.y);
        energyTriplets.emplace_back(j + 1, i + 1, -rij.x);
    }

    SparseMatrix<double> energyMatrix(dim, dim);
    energyMatrix.setFromTriplets(energyTriplets.begin(), energyTriplets.end());
    SparseMatrix<double> eye(dim, dim);
    eye.setIdentity();
    energyMatrix += 1e-4 * eye;

    std::vector<Eigen::Triplet<double>> massTriplets(2 * nVerts);
    for (size_t i = 0; i < nVerts; i++) {
        double area = geometry.vertexDualAreas[i];
        int idx = static_cast<int>(2 * i);
        massTriplets[2 * i] = Eigen::Triplet<double>(idx, idx, area);
        massTriplets[2 * i + 1] = Eigen::Triplet<double>(idx + 1, idx + 1, area);
    }
    SparseMatrix<double> massMatrix(dim, dim);
    massMatrix.setFromTriplets(massTriplets.begin(), massTriplets.end());

    PositiveDefiniteSolver<double> solver(energyMatrix);
    std::mt19937_64 rng(0x5A17C0DE2026ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    Vector<double> u(dim);
    for (Eigen::Index k = 0; k < dim; k++) {
        u(k) = dist(rng);
    }
    Vector<double> x = u;
    constexpr size_t kPowerIters = 24;
    for (size_t iter = 0; iter < kPowerIters; iter++) {
        solver.solve(x, massMatrix * u);
        double norm_m = std::sqrt(std::abs(x.dot(massMatrix * x)));
        if (norm_m > 0.0) {
            x /= norm_m;
        }
        u = x;
    }
    for (Eigen::Index k = 0; k < dim; k++) {
        if (std::abs(x(k)) > 1e-12) {
            if (x(k) < 0.0) {
                x = -x;
            }
            break;
        }
    }

    VertexData<Vector2> parameterization(mesh);
    for (size_t i = 0; i < nVerts; i++) {
        parameterization[i] = Vector2{x(static_cast<Eigen::Index>(2 * i)), x(static_cast<Eigen::Index>(2 * i + 1))};
        parameterization[i] = parameterization[i].normalize();
    }

    CornerData<double> textureCoordinates(mesh);
    FaceData<int> paramIndices(mesh);
    for (Face f : mesh.faces()) {
        textureCoordinates[f.halfedge().corner()] = parameterization[f.halfedge().vertex()].arg();
        for (Halfedge he : f.adjacentHalfedges()) {
            Vector2 psiI = parameterization[he.vertex()];
            Vector2 psiJ = parameterization[he.next().vertex()];
            double cIJ = (he.edge().halfedge() != he ? -1.0 : 1.0);
            double omegaIJ = cIJ * stripe_edge_omega(geometry, directionField, scaledFreqs, he.edge());

            auto crossesSheets = [&](Halfedge hTarget) {
                Halfedge h = f.halfedge();
                Vector2 Xi = Vector2::fromAngle(directionField[h.vertex()].arg() / 2.0);
                Vector2 Xj = Vector2::fromAngle(directionField[hTarget.vertex()].arg() / 2.0);
                while (h != hTarget) {
                    Vector2 r = geometry.transportVectorsAlongHalfedge[h];
                    Xi = r * Xi;
                    h = h.next();
                }
                return dot(Xi, Xj) <= 0.0;
            };

            if (crossesSheets(he)) {
                psiI = psiI.conj();
                omegaIJ *= -cIJ;
            }
            if (crossesSheets(he.next())) {
                psiJ = psiJ.conj();
                omegaIJ *= cIJ;
            }

            Vector2 rij = Vector2::fromAngle(omegaIJ);
            if (he.next() != f.halfedge()) {
                textureCoordinates[he.next().corner()] =
                    textureCoordinates[he.corner()] + omegaIJ - (rij * psiI / psiJ).arg();
            } else {
                double alpha = textureCoordinates[he.corner()] + omegaIJ - (rij * psiI / psiJ).arg();
                paramIndices[f] =
                    static_cast<int>(std::round((alpha - textureCoordinates[he.next().corner()]) / (2.0 * PI)));
            }
        }
    }

    return std::tie(textureCoordinates, paramIndices, branchIndices);
}

// Chain an undirected polyline edge soup into ordered polylines, preferring straight continuation at junctions.
std::unique_ptr<KataPolylines> chain_undirected_edges(const std::vector<Vector3>& pts,
                                                      const std::vector<std::array<size_t, 2>>& raw_edges) {
    auto out = std::make_unique<KataPolylines>();
    out->offsets.push_back(0);
    if (pts.empty() || raw_edges.empty()) {
        return out;
    }

    // Deduplicate undirected edges and skip self-loops.
    std::vector<std::array<size_t, 2>> edges;
    edges.reserve(raw_edges.size());
    std::unordered_set<uint64_t> seen;
    seen.reserve(raw_edges.size() * 2);
    for (const auto& e : raw_edges) {
        if (e[0] >= pts.size() || e[1] >= pts.size() || e[0] == e[1])
            continue;
        size_t a = std::min(e[0], e[1]);
        size_t b = std::max(e[0], e[1]);
        uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        if (seen.insert(key).second) {
            edges.push_back({a, b});
        }
    }
    if (edges.empty()) {
        return out;
    }

    std::vector<std::vector<size_t>> inc(pts.size());
    for (size_t ei = 0; ei < edges.size(); ei++) {
        inc[edges[ei][0]].push_back(ei);
        inc[edges[ei][1]].push_back(ei);
    }
    std::vector<uint8_t> used(edges.size(), 0);

    auto append_chain = [&](const std::vector<size_t>& chain) {
        if (chain.size() < 2)
            return;
        for (size_t vi : chain) {
            const Vector3& p = pts[vi];
            out->points.push_back(p.x);
            out->points.push_back(p.y);
            out->points.push_back(p.z);
        }
        out->offsets.push_back(out->points.size() / 3);
    };

    auto trace_from = [&](size_t start_v, size_t first_e) {
        used[first_e] = 1;
        size_t curr = (edges[first_e][0] == start_v) ? edges[first_e][1] : edges[first_e][0];
        std::vector<size_t> chain = {start_v, curr};
        size_t prev = start_v;

        while (true) {
            Vector3 in_dir = pts[curr] - pts[prev];
            double in_len = norm(in_dir);
            if (in_len > 1e-15) {
                in_dir = in_dir / in_len;
            }
            size_t best_e = std::numeric_limits<size_t>::max();
            double best_dot = -2.0;
            for (size_t ei : inc[curr]) {
                if (used[ei])
                    continue;
                size_t nb = (edges[ei][0] == curr) ? edges[ei][1] : edges[ei][0];
                Vector3 step = pts[nb] - pts[curr];
                double slen = norm(step);
                double alignment = (in_len > 1e-15 && slen > 1e-15) ? dot(in_dir, step / slen) : 0.0;
                if (alignment > best_dot) {
                    best_dot = alignment;
                    best_e = ei;
                }
            }
            if (best_e == std::numeric_limits<size_t>::max())
                break;
            used[best_e] = 1;
            size_t next = (edges[best_e][0] == curr) ? edges[best_e][1] : edges[best_e][0];
            chain.push_back(next);
            prev = curr;
            curr = next;
            if (curr == start_v || inc[curr].size() != 2) {
                if (curr == start_v)
                    break;
                // Stop at junctions only if all remaining edges are used or we hit an endpoint.
                if (inc[curr].size() == 1)
                    break;
            }
        }
        append_chain(chain);
    };

    // Pass 1: trace open chains starting from endpoints or junctions (degree != 2).
    for (size_t v = 0; v < pts.size(); v++) {
        if (inc[v].size() == 2)
            continue;
        for (size_t ei : inc[v]) {
            if (!used[ei]) {
                trace_from(v, ei);
            }
        }
    }

    // Pass 2: trace closed loops (all vertices degree 2).
    for (size_t ei = 0; ei < edges.size(); ei++) {
        if (!used[ei]) {
            trace_from(edges[ei][0], ei);
        }
    }

    return out;
}

} // namespace

extern "C" {

int32_t kata_vector_heat_field(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                               const uint32_t* seed_vertices, const double* seed_vectors, size_t n_seeds,
                               double* out_vectors, char* error, size_t error_length) noexcept {
    try {
        std::vector<std::vector<size_t>> polygons;
        if (!validate_triangles(xyz, vertices, triangles, faces, polygons, error, error_length)) {
            return 1;
        }
        if (n_seeds == 0) {
            copy_error("vector_heat_field requires at least one seed constraint", error, error_length);
            return 1;
        }
        for (size_t k = 0; k < n_seeds; k++) {
            if (seed_vertices[k] >= vertices) {
                copy_error("seed vertex index out of range", error, error_length);
                return 1;
            }
            double vx = seed_vectors[3 * k];
            double vy = seed_vectors[3 * k + 1];
            double vz = seed_vectors[3 * k + 2];
            if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) ||
                vx * vx + vy * vy + vz * vz <= 1e-24) {
                copy_error("seed tangent vectors must be finite and nonzero", error, error_length);
                return 1;
            }
        }

        size_t n_comps = 0;
        std::vector<size_t> comp = vertex_components(vertices, triangles, faces, n_comps);
        if (!every_component_seeded(comp, n_comps, seed_vertices, n_seeds)) {
            copy_error("every connected component must have at least one vector heat seed", error, error_length);
            return 1;
        }

        ManifoldSurfaceMesh mesh(polygons);
        if (mesh.nVertices() != vertices) {
            copy_error("surface has unreferenced vertices", error, error_length);
            return 1;
        }
        VertexData<Vector3> vpos;
        build_positions(mesh, xyz, vertices, vpos);
        UnscaledBoundaryGeometry geo(mesh, vpos);
        geo.requireVertexTangentBasis();

        std::vector<std::tuple<Vertex, Vector2>> sources;
        sources.reserve(n_seeds);
        for (size_t k = 0; k < n_seeds; k++) {
            Vertex v = mesh.vertex(seed_vertices[k]);
            Vector3 sv{seed_vectors[3 * k], seed_vectors[3 * k + 1], seed_vectors[3 * k + 2]};
            const auto& basis = geo.vertexTangentBasis[v];
            Vector2 t2{dot(sv, basis[0]), dot(sv, basis[1])};
            double len = norm(t2);
            if (!std::isfinite(len) || len <= 1e-12) {
                copy_error("seed vector is orthogonal to the surface tangent plane", error, error_length);
                return 1;
            }
            sources.emplace_back(v, t2 / len);
        }

        VectorHeatMethodSolver solver(geo);
        VertexData<Vector2> field2d = solver.transportTangentVectors(sources);

        for (size_t i = 0; i < vertices; i++) {
            Vertex v = mesh.vertex(i);
            Vector2 f2 = field2d[v];
            const auto& basis = geo.vertexTangentBasis[v];
            Vector3 dir = f2.x * basis[0] + f2.y * basis[1];
            double len = norm(dir);
            if (!std::isfinite(len) || len <= 1e-15) {
                copy_error("vector heat solve produced a degenerate tangent vector", error, error_length);
                return 1;
            }
            dir = dir / len;
            out_vectors[3 * i] = dir.x;
            out_vectors[3 * i + 1] = dir.y;
            out_vectors[3 * i + 2] = dir.z;
        }
        return 0;
    } catch (const std::exception& e) {
        copy_error(e.what(), error, error_length);
        return 1;
    } catch (...) {
        copy_error("unknown C++ exception in kata_vector_heat_field", error, error_length);
        return 1;
    }
}

int32_t kata_nearest_sources(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                             const uint32_t* seeds, size_t count, double band, uint32_t* nearest, char* error,
                             size_t error_length) noexcept {
    try {
        std::vector<std::vector<size_t>> polygons;
        if (!validate_triangles(xyz, vertices, triangles, faces, polygons, error, error_length))
            return 1;
        for (size_t i = 0; i < count; ++i) {
            if (seeds[i] >= vertices) {
                copy_error("seed vertex index out of range", error, error_length);
                return 1;
            }
        }
        size_t components = 0;
        auto labels = vertex_components(vertices, triangles, faces, components);
        if (!every_component_seeded(labels, components, seeds, count)) {
            copy_error("each component needs a seed", error, error_length);
            return 1;
        }
        SurfaceMesh mesh(polygons);
        if (mesh.nVertices() != vertices) {
            copy_error("surface has unreferenced vertices", error, error_length);
            return 1;
        }
        VertexData<Vector3> positions;
        build_positions(mesh, xyz, vertices, positions);
        VertexPositionGeometry geometry(mesh, positions);
        geometry.requireFaceAreas();
        for (Face f : mesh.faces()) {
            if (!(geometry.faceAreas[f] > 0)) {
                copy_error("zero-area triangle", error, error_length);
                return 1;
            }
        }
        std::vector<Vertex> sources;
        for (size_t i = 0; i < count; ++i)
            sources.push_back(mesh.vertex(seeds[i]));
        GeodesicAlgorithmExact solver(mesh, geometry);
        solver.propagate(sources);
        for (Vertex v : mesh.vertices()) {
            auto [source, distance] = solver.closestSource(v);
            if (source >= count || !std::isfinite(distance)) {
                copy_error("geodesic propagation did not reach every vertex", error, error_length);
                return 1;
            }
            if (distance <= band)
                nearest[v.getIndex()] = seeds[source];
        }
        return 0;
    } catch (const std::exception& e) {
        copy_error(e.what(), error, error_length);
        return 1;
    }
}

int32_t kata_heat_distance(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                           const uint32_t* seed_vertices, size_t n_seeds, double* out_distances, char* error,
                           size_t error_length) noexcept {
    try {
        std::vector<std::vector<size_t>> polygons;
        if (!validate_triangles(xyz, vertices, triangles, faces, polygons, error, error_length)) {
            return 1;
        }
        if (n_seeds == 0) {
            copy_error("heat_distance requires at least one seed vertex", error, error_length);
            return 1;
        }
        for (size_t k = 0; k < n_seeds; k++) {
            if (seed_vertices[k] >= vertices) {
                copy_error("seed vertex index out of range", error, error_length);
                return 1;
            }
        }

        size_t n_comps = 0;
        std::vector<size_t> comp = vertex_components(vertices, triangles, faces, n_comps);
        if (!every_component_seeded(comp, n_comps, seed_vertices, n_seeds)) {
            copy_error("every connected component must have at least one distance seed", error, error_length);
            return 1;
        }

        if (n_comps == 1) {
            ManifoldSurfaceMesh mesh(polygons);
            if (mesh.nVertices() != vertices) {
                copy_error("surface has unreferenced vertices", error, error_length);
                return 1;
            }
            VertexData<Vector3> vpos;
            build_positions(mesh, xyz, vertices, vpos);
            VertexPositionGeometry geo(mesh, vpos);

            std::vector<Vertex> seeds;
            seeds.reserve(n_seeds);
            std::vector<uint8_t> seen(vertices, 0);
            for (size_t k = 0; k < n_seeds; k++) {
                uint32_t vi = seed_vertices[k];
                if (!seen[vi]) {
                    seen[vi] = 1;
                    seeds.push_back(mesh.vertex(vi));
                }
            }

            HeatMethodDistanceSolver solver(geo, 1.0, false);
            VertexData<double> dist = solver.computeDistance(seeds);
            for (size_t i = 0; i < vertices; i++) {
                double d = dist[mesh.vertex(i)];
                if (!std::isfinite(d)) {
                    copy_error("heat distance solve produced non-finite values", error, error_length);
                    return 1;
                }
                out_distances[i] = std::max(0.0, d);
            }
            return 0;
        }

        // Solve each connected component independently so per-component diffusion timescales
        // and zero-distance Poisson anchoring are exact for every component.
        std::vector<std::vector<size_t>> comp_verts(n_comps);
        std::vector<size_t> orig_to_local(vertices, 0);
        for (size_t i = 0; i < vertices; i++) {
            size_t c = comp[i];
            orig_to_local[i] = comp_verts[c].size();
            comp_verts[c].push_back(i);
        }
        std::vector<std::vector<std::vector<size_t>>> comp_polys(n_comps);
        for (size_t f = 0; f < faces; f++) {
            size_t a = triangles[3 * f];
            size_t b = triangles[3 * f + 1];
            size_t c_v = triangles[3 * f + 2];
            size_t cid = comp[a];
            comp_polys[cid].push_back({orig_to_local[a], orig_to_local[b], orig_to_local[c_v]});
        }
        std::vector<std::vector<size_t>> comp_seeds(n_comps);
        std::vector<uint8_t> seen(vertices, 0);
        for (size_t k = 0; k < n_seeds; k++) {
            uint32_t vi = seed_vertices[k];
            if (!seen[vi]) {
                seen[vi] = 1;
                comp_seeds[comp[vi]].push_back(orig_to_local[vi]);
            }
        }

        for (size_t c = 0; c < n_comps; c++) {
            if (comp_polys[c].empty()) {
                copy_error("surface has unreferenced vertices", error, error_length);
                return 1;
            }
            ManifoldSurfaceMesh sub_mesh(comp_polys[c]);
            if (sub_mesh.nVertices() != comp_verts[c].size()) {
                copy_error("surface has unreferenced vertices", error, error_length);
                return 1;
            }
            VertexData<Vector3> sub_vpos(sub_mesh);
            for (size_t lv = 0; lv < comp_verts[c].size(); lv++) {
                size_t ov = comp_verts[c][lv];
                sub_vpos[sub_mesh.vertex(lv)] = Vector3{xyz[3 * ov], xyz[3 * ov + 1], xyz[3 * ov + 2]};
            }
            VertexPositionGeometry sub_geo(sub_mesh, sub_vpos);
            std::vector<Vertex> sub_seed_verts;
            sub_seed_verts.reserve(comp_seeds[c].size());
            for (size_t lv : comp_seeds[c]) {
                sub_seed_verts.push_back(sub_mesh.vertex(lv));
            }
            HeatMethodDistanceSolver solver(sub_geo, 1.0, false);
            VertexData<double> dist = solver.computeDistance(sub_seed_verts);
            for (size_t lv = 0; lv < comp_verts[c].size(); lv++) {
                double d = dist[sub_mesh.vertex(lv)];
                if (!std::isfinite(d)) {
                    copy_error("heat distance solve produced non-finite values", error, error_length);
                    return 1;
                }
                out_distances[comp_verts[c][lv]] = std::max(0.0, d);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        copy_error(e.what(), error, error_length);
        return 1;
    } catch (...) {
        copy_error("unknown C++ exception in kata_heat_distance", error, error_length);
        return 1;
    }
}

int32_t kata_tufted_fiedler(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                            double* out_values, char* error, size_t error_length) noexcept {
    try {
        std::vector<std::vector<size_t>> polygons;
        if (!validate_triangles(xyz, vertices, triangles, faces, polygons, error, error_length)) {
            return 1;
        }

        size_t n_comps = 0;
        (void)vertex_components(vertices, triangles, faces, n_comps);
        if (n_comps != 1) {
            copy_error("tufted_fiedler requires a single connected surface component", error, error_length);
            return 1;
        }

        // SurfaceMesh accepts non-manifold edges/vertices and open boundaries; buildTuftedLaplacian
        // constructs the intrinsic Delaunay tufted double cover.
        SurfaceMesh mesh(polygons);
        if (mesh.nVertices() != vertices) {
            copy_error("surface has unreferenced vertices", error, error_length);
            return 1;
        }
        VertexData<Vector3> vpos;
        build_positions(mesh, xyz, vertices, vpos);
        VertexPositionGeometry geo(mesh, vpos);

        SparseMatrix<double> lap;
        SparseMatrix<double> mass;
        std::tie(lap, mass) = buildTuftedLaplacian(mesh, geo, 1e-5);

        const Eigen::Index n = static_cast<Eigen::Index>(vertices);
        Eigen::VectorXd m_diag = mass.diagonal();
        double mean_m = m_diag.sum() / static_cast<double>(n);
        if (!std::isfinite(mean_m) || mean_m <= 0.0) {
            copy_error("tufted Laplacian mass matrix is degenerate", error, error_length);
            return 1;
        }
        double m_floor = 1e-12 * mean_m;
        for (Eigen::Index i = 0; i < n; i++) {
            if (!std::isfinite(m_diag(i)) || m_diag(i) < m_floor) {
                m_diag(i) = m_floor;
            }
        }
        double total_m = m_diag.sum();

        double l_trace = lap.diagonal().sum();
        double shift = 1e-7 * std::max(l_trace / total_m, 1.0);
        SparseMatrix<double> shifted = lap;
        for (Eigen::Index i = 0; i < n; i++) {
            shifted.coeffRef(i, i) += shift * m_diag(i);
        }

        Eigen::SimplicialLDLT<SparseMatrix<double>> solver;
        solver.compute(shifted);
        if (solver.info() != Eigen::Success) {
            copy_error("shifted tufted Laplacian factorization failed", error, error_length);
            return 1;
        }

        // Deterministic initial vector along the mesh's principal spatial axis.
        Eigen::Vector3d mean_p = Eigen::Vector3d::Zero();
        for (size_t i = 0; i < vertices; i++) {
            mean_p += Eigen::Vector3d(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]);
        }
        mean_p /= static_cast<double>(vertices);
        Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
        for (size_t i = 0; i < vertices; i++) {
            Eigen::Vector3d d(xyz[3 * i] - mean_p.x(), xyz[3 * i + 1] - mean_p.y(), xyz[3 * i + 2] - mean_p.z());
            cov += d * d.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> pca(cov);
        Eigen::Vector3d axis =
            (pca.info() == Eigen::Success) ? pca.eigenvectors().col(2) : Eigen::Vector3d(1.0, 0.37, 0.73).normalized();

        auto project_and_normalize = [&](Eigen::VectorXd& vec) -> bool {
            double c = (vec.array() * m_diag.array()).sum() / total_m;
            vec.array() -= c;
            double norm_m = std::sqrt((vec.array().square() * m_diag.array()).sum());
            if (!std::isfinite(norm_m) || norm_m <= 1e-18)
                return false;
            vec /= norm_m;
            return true;
        };

        Eigen::VectorXd x(n);
        for (size_t i = 0; i < vertices; i++) {
            Eigen::Vector3d d(xyz[3 * i] - mean_p.x(), xyz[3 * i + 1] - mean_p.y(), xyz[3 * i + 2] - mean_p.z());
            x(static_cast<Eigen::Index>(i)) = d.dot(axis) + 1e-6 * static_cast<double>(i);
        }
        if (!project_and_normalize(x)) {
            copy_error("failed to initialize Fiedler iteration vector", error, error_length);
            return 1;
        }

        constexpr int kMaxIters = 300;
        constexpr double kTol = 1e-9;
        for (int iter = 0; iter < kMaxIters; iter++) {
            Eigen::VectorXd rhs = m_diag.cwiseProduct(x);
            Eigen::VectorXd y = solver.solve(rhs);
            if (solver.info() != Eigen::Success || !y.allFinite()) {
                copy_error("tufted Fiedler linear solve failed", error, error_length);
                return 1;
            }
            if (!project_and_normalize(y)) {
                copy_error("tufted Fiedler iteration collapsed", error, error_length);
                return 1;
            }
            double diff_pos = (y - x).norm();
            double diff_neg = (y + x).norm();
            x = y;
            if (std::min(diff_pos, diff_neg) < kTol) {
                break;
            }
        }

        // Canonicalize sign deterministically against +Y, then +X, then +Z, then vertex index.
        double orient = 0.0;
        for (int coord : {1, 0, 2}) {
            double proj = 0.0;
            for (size_t i = 0; i < vertices; i++) {
                proj += x(static_cast<Eigen::Index>(i)) * (xyz[3 * i + coord] - mean_p(coord));
            }
            if (std::abs(proj) > 1e-9) {
                orient = proj;
                break;
            }
        }
        if (orient == 0.0) {
            for (Eigen::Index i = 0; i < n; i++) {
                if (std::abs(x(i)) > 1e-12) {
                    orient = x(i);
                    break;
                }
            }
        }
        if (orient < 0.0) {
            x = -x;
        }

        double min_v = x.minCoeff();
        double max_v = x.maxCoeff();
        double span = max_v - min_v;
        if (!std::isfinite(span) || span <= 1e-15) {
            copy_error("tufted Fiedler eigenvector is constant", error, error_length);
            return 1;
        }
        for (size_t i = 0; i < vertices; i++) {
            double val = (x(static_cast<Eigen::Index>(i)) - min_v) / span;
            out_values[i] = std::clamp(val, 0.0, 1.0);
        }
        return 0;
    } catch (const std::exception& e) {
        copy_error(e.what(), error, error_length);
        return 1;
    } catch (...) {
        copy_error("unknown C++ exception in kata_tufted_fiedler", error, error_length);
        return 1;
    }
}

KataPolylines* kata_marching_isolines(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                                      const double* values, const double* isovalues, size_t n_isovalues, char* error,
                                      size_t error_length) noexcept {
    try {
        std::vector<std::vector<size_t>> polygons;
        if (!validate_triangles(xyz, vertices, triangles, faces, polygons, error, error_length)) {
            return nullptr;
        }
        for (size_t i = 0; i < vertices; i++) {
            if (!std::isfinite(values[i])) {
                copy_error("scalar field contains non-finite values", error, error_length);
                return nullptr;
            }
        }
        for (size_t k = 0; k < n_isovalues; k++) {
            if (!std::isfinite(isovalues[k])) {
                copy_error("isovalues must be finite", error, error_length);
                return nullptr;
            }
        }

        auto out = std::make_unique<KataPolylines>();
        out->offsets.push_back(0);
        for (size_t k = 0; k < n_isovalues; k++) {
            double iso = isovalues[k];
            double eps = 1e-12 * std::max(1.0, std::abs(iso));
            auto perturbed = [&](uint32_t vi) -> double {
                double v = values[vi];
                return (std::abs(v - iso) <= eps) ? (iso + eps) : v;
            };

            std::vector<Vector3> iso_pts;
            std::vector<std::array<size_t, 2>> iso_edges;
            std::unordered_map<uint64_t, size_t> edge_node;
            edge_node.reserve(faces);

            auto get_crossing = [&](uint32_t u, uint32_t v) -> size_t {
                uint32_t lo = std::min(u, v);
                uint32_t hi = std::max(u, v);
                uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
                auto it = edge_node.find(key);
                if (it != edge_node.end()) {
                    return it->second;
                }
                double vlo = perturbed(lo);
                double vhi = perturbed(hi);
                double t = std::clamp((iso - vlo) / (vhi - vlo), 0.0, 1.0);
                Vector3 plo{xyz[3 * lo], xyz[3 * lo + 1], xyz[3 * lo + 2]};
                Vector3 phi{xyz[3 * hi], xyz[3 * hi + 1], xyz[3 * hi + 2]};
                size_t id = iso_pts.size();
                iso_pts.push_back((1.0 - t) * plo + t * phi);
                edge_node.emplace(key, id);
                return id;
            };

            for (size_t f = 0; f < faces; f++) {
                uint32_t v[3] = {triangles[3 * f], triangles[3 * f + 1], triangles[3 * f + 2]};
                double fv[3] = {perturbed(v[0]), perturbed(v[1]), perturbed(v[2])};
                size_t hits[2];
                int n_hits = 0;
                for (int e = 0; e < 3; e++) {
                    int next = (e + 1) % 3;
                    if ((fv[e] < iso) != (fv[next] < iso)) {
                        if (n_hits < 2) {
                            hits[n_hits++] = get_crossing(v[e], v[next]);
                        }
                    }
                }
                if (n_hits == 2 && hits[0] != hits[1]) {
                    iso_edges.push_back({hits[0], hits[1]});
                }
            }

            std::unique_ptr<KataPolylines> level_lines = chain_undirected_edges(iso_pts, iso_edges);
            size_t n_lines = level_lines->offsets.size() > 1 ? (level_lines->offsets.size() - 1) : 0;
            size_t base = out->points.size() / 3;
            out->points.insert(out->points.end(), level_lines->points.begin(), level_lines->points.end());
            for (size_t li = 1; li <= n_lines; li++) {
                out->offsets.push_back(base + level_lines->offsets[li]);
            }
        }
        return out.release();
    } catch (const std::exception& e) {
        copy_error(e.what(), error, error_length);
        return nullptr;
    } catch (...) {
        copy_error("unknown C++ exception in kata_marching_isolines", error, error_length);
        return nullptr;
    }
}

KataPolylines* kata_stripe_polylines(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                                     const double* tangent_field, double frequency, char* error,
                                     size_t error_length) noexcept {
    try {
        std::vector<std::vector<size_t>> polygons;
        if (!validate_triangles(xyz, vertices, triangles, faces, polygons, error, error_length)) {
            return nullptr;
        }
        if (!std::isfinite(frequency) || frequency <= 0.0) {
            copy_error("stripe frequency must be finite and positive", error, error_length);
            return nullptr;
        }
        for (size_t i = 0; i < 3 * vertices; i++) {
            if (!std::isfinite(tangent_field[i])) {
                copy_error("tangent field contains non-finite values", error, error_length);
                return nullptr;
            }
        }

        ManifoldSurfaceMesh mesh(polygons);
        if (mesh.nVertices() != vertices) {
            copy_error("surface has unreferenced vertices", error, error_length);
            return nullptr;
        }
        VertexData<Vector3> vpos;
        build_positions(mesh, xyz, vertices, vpos);
        UnscaledBoundaryGeometry geo(mesh, vpos);
        geo.requireVertexTangentBasis();

        // compute_stripe_pattern_deterministic produces isolines perpendicular to the 2-RoSy direction field
        // (stored in power-2 representation z^2). Rotate the requested flow tangent by 90 degrees and square it
        // so stripes run ALONG tangent_field with spacing 1 / frequency.
        VertexData<Vector2> dir_field(mesh);
        for (size_t i = 0; i < vertices; i++) {
            Vertex v = mesh.vertex(i);
            Vector3 t3{tangent_field[3 * i], tangent_field[3 * i + 1], tangent_field[3 * i + 2]};
            const auto& basis = geo.vertexTangentBasis[v];
            Vector2 t2{dot(t3, basis[0]), dot(t3, basis[1])};
            double len = norm(t2);
            if (!std::isfinite(len) || len <= 1e-12) {
                copy_error("tangent field has zero projection onto the surface tangent plane", error, error_length);
                return nullptr;
            }
            t2 = t2 / len;
            Vector2 perp{-t2.y, t2.x};
            dir_field[v] = Vector2{perp.x * perp.x - perp.y * perp.y, 2.0 * perp.x * perp.y};
        }

        VertexData<double> freqs(mesh, frequency);
        CornerData<double> stripe_values;
        FaceData<int> stripe_indices;
        FaceData<int> field_indices;
        std::tie(stripe_values, stripe_indices, field_indices) =
            compute_stripe_pattern_deterministic(geo, freqs, dir_field);

        std::vector<Vector3> raw_pts;
        std::vector<std::array<size_t, 2>> raw_edges;
        std::tie(raw_pts, raw_edges) =
            extractPolylinesFromStripePattern(geo, stripe_values, stripe_indices, field_indices, dir_field, true);

        for (const Vector3& p : raw_pts) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                copy_error("stripe pattern produced non-finite coordinates", error, error_length);
                return nullptr;
            }
        }

        return chain_undirected_edges(raw_pts, raw_edges).release();
    } catch (const std::exception& e) {
        copy_error(e.what(), error, error_length);
        return nullptr;
    } catch (...) {
        copy_error("unknown C++ exception in kata_stripe_polylines", error, error_length);
        return nullptr;
    }
}

size_t kata_polylines_count(const KataPolylines* poly) noexcept {
    return (poly && !poly->offsets.empty()) ? (poly->offsets.size() - 1) : 0;
}

const size_t* kata_polylines_offsets(const KataPolylines* poly) noexcept {
    return (poly && !poly->offsets.empty()) ? poly->offsets.data() : nullptr;
}

const double* kata_polylines_points(const KataPolylines* poly) noexcept {
    return (poly && !poly->points.empty()) ? poly->points.data() : nullptr;
}

void kata_polylines_free(KataPolylines* poly) noexcept { delete poly; }

} // extern "C"

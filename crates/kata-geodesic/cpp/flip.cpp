// A thin C interface to geometry-central's edge flip for Kata: open the caps that Stark's shell bending cannot hinge.
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/utilities/vector3.h"
#include "shim.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

// One cap: an inside vertex with three faces. outcome 1: an outer edge was flipped, from removed to added, and faces
// now hold its two sides; 2: an earlier flip already gave it a fourth face; 0: no outer edge could be flipped.
struct KataCap {
    uint32_t centre;
    int32_t outcome;
    uint32_t removed[2];
    uint32_t added[2];
    uint32_t faces[2];
};

static double smallest_angle(const Vector3& a, const Vector3& b, const Vector3& c) {
    auto corner = [](const Vector3& at, const Vector3& p, const Vector3& q) { return angle(p - at, q - at); };
    return std::min({corner(a, b, c), corner(b, c, a), corner(c, a, b)});
}

extern "C" {

// Flips one outer edge of each cap, choosing the flip whose two new faces have the largest smallest angle and never
// a boundary edge or one whose flip would duplicate an edge. Writes the triangles after the flips (same faces, same
// order) and one record per cap; returns the number of caps, or -1 with a message.
int64_t kata_flip_caps(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                       uint32_t* out_triangles, KataCap* caps, size_t capacity, char* error, size_t error_length) {
    try {
        std::vector<std::vector<size_t>> polygons(faces);
        for (size_t f = 0; f < faces; f++) {
            polygons[f] = {triangles[3 * f], triangles[3 * f + 1], triangles[3 * f + 2]};
        }
        ManifoldSurfaceMesh mesh(polygons);
        if (mesh.nVertices() != vertices) {
            copy_error("the part has points that no triangle uses", error, error_length);
            return -1;
        }
        auto at = [&](Vertex v) {
            size_t i = v.getIndex();
            return Vector3{xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
        };
        std::vector<Vertex> found;
        for (Vertex v : mesh.vertices()) {
            if (!v.isBoundary() && v.degree() == 3)
                found.push_back(v);
        }
        if (found.size() > capacity) {
            copy_error("more caps than points", error, error_length);
            return -1;
        }
        for (size_t k = 0; k < found.size(); k++) {
            Vertex v = found[k];
            KataCap& cap = caps[k];
            cap = KataCap{static_cast<uint32_t>(v.getIndex()), v.degree() == 3 ? 0 : 2, {0, 0}, {0, 0}, {0, 0}};
            if (cap.outcome == 2)
                continue;
            // The outer edge of each face around v, with the smallest angle of the faces its flip would make.
            std::vector<std::pair<double, Edge>> options;
            for (Halfedge h : v.outgoingHalfedges()) {
                Halfedge outer = h.next();
                if (outer.edge().isBoundary())
                    continue;
                Vertex a = outer.tailVertex(), b = outer.tipVertex(), x = outer.twin().next().tipVertex();
                double worst = std::min(smallest_angle(at(v), at(a), at(x)), smallest_angle(at(v), at(x), at(b)));
                options.emplace_back(worst, outer.edge());
            }
            std::sort(options.begin(), options.end(), [](const auto& p, const auto& q) { return p.first > q.first; });
            for (const auto& [worst, e] : options) {
                uint32_t a = static_cast<uint32_t>(e.firstVertex().getIndex());
                uint32_t b = static_cast<uint32_t>(e.secondVertex().getIndex());
                if (!mesh.flip(e))
                    continue;
                cap.outcome = 1;
                cap.removed[0] = a;
                cap.removed[1] = b;
                cap.added[0] = static_cast<uint32_t>(e.firstVertex().getIndex());
                cap.added[1] = static_cast<uint32_t>(e.secondVertex().getIndex());
                cap.faces[0] = static_cast<uint32_t>(e.halfedge().face().getIndex());
                cap.faces[1] = static_cast<uint32_t>(e.halfedge().twin().face().getIndex());
                break;
            }
        }
        for (Face f : mesh.faces()) {
            size_t i = f.getIndex(), c = 0;
            for (Vertex v : f.adjacentVertices()) {
                out_triangles[3 * i + c++] = static_cast<uint32_t>(v.getIndex());
            }
        }
        return static_cast<int64_t>(found.size());
    } catch (const std::exception& problem) {
        copy_error(problem.what(), error, error_length);
        return -1;
    }
}

} // extern "C"

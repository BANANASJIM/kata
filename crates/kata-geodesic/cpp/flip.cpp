// A thin C interface to geometry-central's edge flip for Kata: open the caps that Stark's shell bending cannot hinge.
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/utilities/vector3.h"
#include "shim.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

// Seven numbers per flip: the cap, the removed edge, the added edge and the two faces now on either side of it.
// found: the caps at the start; left: the caps still there at the end.
struct KataFlips {
    std::vector<uint32_t> flips;
    std::vector<uint32_t> found;
    std::vector<uint32_t> left;
};

namespace {

double smallest_angle(const Vector3& a, const Vector3& b, const Vector3& c) {
    auto corner = [](const Vector3& at, const Vector3& p, const Vector3& q) { return angle(p - at, q - at); };
    return std::min({corner(a, b, c), corner(b, c, a), corner(c, a, b)});
}

std::vector<Vertex> caps(ManifoldSurfaceMesh& mesh) {
    std::vector<Vertex> found;
    for (Vertex v : mesh.vertices()) {
        if (!v.isBoundary() && v.degree() == 3)
            found.push_back(v);
    }
    return found;
}

struct Option {
    bool makes_cap; // an inside end of the removed edge would be left with three faces
    double worst;   // the smallest angle of the two new faces
    size_t edge;
    Edge e;
};

// The outer edges of cap v whose flip keeps both new faces facing the way the old pair faced and folds the new edge
// by at most a right angle, best first: no new cap, then the largest smallest angle, then the lowest edge number.
std::vector<Option> options(Vertex v, const std::vector<Vector3>& at) {
    auto p = [&](Vertex u) { return at[u.getIndex()]; };
    std::vector<Option> found;
    for (Halfedge h : v.outgoingHalfedges()) {
        Halfedge outer = h.next(); // a to b in the face (v, a, b)
        if (outer.edge().isBoundary())
            continue;
        Vertex a = outer.tailVertex(), b = outer.tipVertex(), x = outer.twin().next().tipVertex();
        Vector3 old_v = cross(p(a) - p(v), p(b) - p(v)), old_x = cross(p(a) - p(b), p(x) - p(b));
        Vector3 one = cross(p(a) - p(v), p(x) - p(v)), two = cross(p(x) - p(v), p(b) - p(v));
        bool facing = dot(one, old_v) > 0 && dot(one, old_x) > 0 && dot(two, old_v) > 0 && dot(two, old_x) > 0;
        if (!facing || dot(one, two) <= 0)
            continue;
        bool makes_cap = (!a.isBoundary() && a.degree() == 4) || (!b.isBoundary() && b.degree() == 4);
        double worst = std::min(smallest_angle(p(v), p(a), p(x)), smallest_angle(p(v), p(x), p(b)));
        found.push_back(Option{makes_cap, worst, outer.edge().getIndex(), outer.edge()});
    }
    std::sort(found.begin(), found.end(), [](const Option& p, const Option& q) {
        return std::make_tuple(p.makes_cap, -p.worst, p.edge) < std::make_tuple(q.makes_cap, -q.worst, q.edge);
    });
    return found;
}

// One round: each cap, in vertex order, takes its best flip that geometry-central allows.
void sweep(ManifoldSurfaceMesh& mesh, const std::vector<Vector3>& at, KataFlips& out) {
    for (Vertex v : caps(mesh)) {
        if (v.degree() != 3)
            continue;
        for (const Option& o : options(v, at)) {
            Edge e = o.e;
            uint32_t a = static_cast<uint32_t>(e.firstVertex().getIndex());
            uint32_t b = static_cast<uint32_t>(e.secondVertex().getIndex());
            if (!mesh.flip(e))
                continue;
            out.flips.insert(out.flips.end(), {static_cast<uint32_t>(v.getIndex()), a, b,
                                               static_cast<uint32_t>(e.firstVertex().getIndex()),
                                               static_cast<uint32_t>(e.secondVertex().getIndex()),
                                               static_cast<uint32_t>(e.halfedge().face().getIndex()),
                                               static_cast<uint32_t>(e.halfedge().twin().face().getIndex())});
            break;
        }
    }
}

std::vector<uint32_t> numbers(const std::vector<Vertex>& vertices) {
    std::vector<uint32_t> out;
    for (Vertex v : vertices)
        out.push_back(static_cast<uint32_t>(v.getIndex()));
    return out;
}

} // namespace

extern "C" {

// Flips outer edges of caps in rounds until none is left or the caps left repeat, judging the faces on `xyz`.
// Writes the triangles after the flips (same faces, same order). Returns the flips, or null with a message.
KataFlips* kata_flip_caps(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                          uint32_t* out_triangles, char* error, size_t error_length) {
    try {
        std::vector<std::vector<size_t>> polygons(faces);
        for (size_t f = 0; f < faces; f++) {
            polygons[f] = {triangles[3 * f], triangles[3 * f + 1], triangles[3 * f + 2]};
        }
        ManifoldSurfaceMesh mesh(polygons);
        if (mesh.nVertices() != vertices) {
            copy_error("the part has points that no triangle uses", error, error_length);
            return nullptr;
        }
        std::vector<Vector3> at(vertices);
        for (size_t i = 0; i < vertices; i++) {
            at[i] = Vector3{xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
        }
        auto out = std::make_unique<KataFlips>();
        out->found = numbers(caps(mesh));
        // A flip can make a new cap next to the one it opened; stop when no cap is left or a set of caps repeats.
        std::set<std::vector<uint32_t>> seen{out->found};
        for (std::vector<uint32_t> now = out->found; !now.empty();) {
            sweep(mesh, at, *out);
            now = numbers(caps(mesh));
            if (!seen.insert(now).second)
                break;
        }
        out->left = numbers(caps(mesh));
        for (Face f : mesh.faces()) {
            size_t i = f.getIndex(), c = 0;
            for (Vertex v : f.adjacentVertices()) {
                out_triangles[3 * i + c++] = static_cast<uint32_t>(v.getIndex());
            }
        }
        return out.release();
    } catch (const std::exception& problem) {
        copy_error(problem.what(), error, error_length);
        return nullptr;
    }
}

// which: 0 flips, 1 caps found, 2 caps left.
const uint32_t* kata_flips_data(const KataFlips* flips, int32_t which, size_t* count) {
    const std::vector<uint32_t>& data = which == 0 ? flips->flips : which == 1 ? flips->found : flips->left;
    *count = data.size();
    return data.data();
}

void kata_flips_free(KataFlips* flips) { delete flips; }

} // extern "C"

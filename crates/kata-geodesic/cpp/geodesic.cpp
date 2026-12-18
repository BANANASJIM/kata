// A thin C interface to geometry-central's traceGeodesic for Kata.
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/trace_geodesic.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

struct KataGeodesic {
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geometry;
};

struct KataTrace {
  uint32_t face;
  double bary[3];
  double point[3];
  double traced;
  int32_t hit_boundary;
  int32_t folded;
  uint32_t fold_from;
  uint32_t fold_to;
};

static void copy_error(const char* text, char* error, size_t length) {
  if (length == 0) return;
  std::strncpy(error, text, length - 1);
  error[length - 1] = '\0';
}

extern "C" {

KataGeodesic* kata_geodesic_new(const double* xyz, size_t vertices, const uint32_t* triangles, size_t faces,
                                char* error, size_t error_length) {
  try {
    std::vector<std::vector<size_t>> polygons(faces);
    for (size_t f = 0; f < faces; f++) {
      polygons[f] = {triangles[3 * f], triangles[3 * f + 1], triangles[3 * f + 2]};
    }
    auto surface = std::make_unique<KataGeodesic>();
    surface->mesh = std::make_unique<ManifoldSurfaceMesh>(polygons);
    if (surface->mesh->nVertices() != vertices) {
      copy_error("the support has points that no triangle uses", error, error_length);
      return nullptr;
    }
    VertexData<Vector3> positions(*surface->mesh);
    for (size_t v = 0; v < vertices; v++) {
      positions[surface->mesh->vertex(v)] = Vector3{xyz[3 * v], xyz[3 * v + 1], xyz[3 * v + 2]};
    }
    surface->geometry = std::make_unique<VertexPositionGeometry>(*surface->mesh, positions);
    surface->geometry->requireFaceNormals();
    return surface.release();
  } catch (const std::exception& problem) {
    copy_error(problem.what(), error, error_length);
    return nullptr;
  }
}

void kata_geodesic_free(KataGeodesic* surface) { delete surface; }

// Walks the barycentric displacement `step` from `bary` in `face`. Returns 0 on success.
int32_t kata_geodesic_trace(const KataGeodesic* surface, uint32_t face, const double bary[3], const double step[3],
                            KataTrace* out) {
  try {
    TraceOptions options;
    options.includePath = true;
    Face start = surface->mesh->face(face);
    TraceGeodesicResult result = traceGeodesic(*surface->geometry, start, Vector3{bary[0], bary[1], bary[2]},
                                               Vector3{step[0], step[1], step[2]}, options);
    SurfacePoint end = result.endPoint.inSomeFace();
    Vector3 point = end.interpolate(surface->geometry->vertexPositions);
    out->face = static_cast<uint32_t>(end.face.getIndex());
    for (int k = 0; k < 3; k++) out->bary[k] = end.faceCoords[k];
    out->point[0] = point.x;
    out->point[1] = point.y;
    out->point[2] = point.z;
    out->hit_boundary = result.hitBoundary ? 1 : 0;
    out->traced = result.length;
    out->folded = 0;
    // The first edge crossed whose two faces turn back by more than a right angle.
    for (const SurfacePoint& crossing : result.pathPoints) {
      if (crossing.type != SurfacePointType::Edge || crossing.edge.isBoundary()) continue;
      Face a = crossing.edge.halfedge().face();
      Face b = crossing.edge.halfedge().twin().face();
      if (dot(surface->geometry->faceNormals[a], surface->geometry->faceNormals[b]) < 0.) {
        out->folded = 1;
        out->fold_from = static_cast<uint32_t>(a.getIndex());
        out->fold_to = static_cast<uint32_t>(b.getIndex());
        break;
      }
    }
    return 0;
  } catch (const std::exception&) {
    return 1;
  }
}

}  // extern "C"

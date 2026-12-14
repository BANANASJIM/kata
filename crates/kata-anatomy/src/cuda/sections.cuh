#pragma once
#include "vectors.cuh"
#include <thrust/binary_search.h>
#include <thrust/scan.h>

namespace sections {
struct Hit {
    double at;
    Index corner;
    double weight, slope;
};

struct Point {
    V position, derivative;
    Index corner;
    double weight;
    bool descending;
};

struct Slice {
    const V *points;
    const Index *indices;
    const double *cuts;
    Index count;
    V origin, normal;

    __device__ Index above(double z) const {
        return thrust::upper_bound(thrust::seq, cuts, cuts + count, z) - cuts;
    }

    template <class Emit> __device__ Index intersect(Index face, Emit emit) const {
        V p[3];
        double z[3];
        for (int i = 0; i < 3; ++i) {
            p[i] = points[indices[3 * face + i]] - origin;
            z[i] = p[i].dot(normal);
        }
        Index first = above(fmin(z[0], fmin(z[1], z[2])));
        Index end = above(fmax(z[0], fmax(z[1], z[2])));
        for (Index row = first; row < end; ++row) {
            Point pair[2];
            int k = 0;
            for (int i = 0; i < 3; ++i) {
                int j = (i + 1) % 3;
                if ((z[i] < cuts[row]) == (z[j] < cuts[row]))
                    continue;
                // Start on the high side in both triangles so their common endpoint coincides.
                int hi = z[i] > z[j] ? i : j, lo = i + j - hi;
                double height = z[hi] - z[lo];
                double t = (z[hi] - cuts[row]) / height;
                V pos = p[hi] + (p[lo] - p[hi]) * t;
                pair[k++] = {pos, (p[hi] - p[lo]) * (1. / height), 3 * face + i, i == hi ? t : 1. - t, i == hi};
            }
            emit(row - first, row, pair);
        }
        return end - first;
    }
};

using Measure = void (*)(Slice, Index, const Index *, Index, const std::vector<V> &);

void run(Measure measure) {
    Index n = read_one<Index>(), faces = read_one<Index>(), count = read_one<Index>();
    V origin = read_one<V>(), normal = read_one<V>();
    auto axes = read_array<V>(read_one<Index>());
    Buffer<double> cuts = read_array<double>(count);
    Buffer<V> points = read_array<V>(n);
    Buffer<Index> triangles = read_array<Index>(faces * 3), offsets(faces + 1);
    Slice slice{ptr(points), ptr(triangles), ptr(cuts), count, origin, normal};
    auto start = ptr(offsets);
    each(faces, [=] __device__(Index i) {
        start[i + 1] = slice.intersect(i, [](Index, Index, Point *) {});
    });
    thrust::inclusive_scan(offsets.begin(), offsets.end(), offsets.begin());
    Index total = offsets.back();
    if (total)
        measure(slice, faces, start, total, axes);
}
} // namespace sections

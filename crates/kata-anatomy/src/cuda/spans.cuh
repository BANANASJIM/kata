#pragma once
#include "vectors.cuh"
#include <thrust/binary_search.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

namespace spans {
struct Hit {
    double at;
    Index corner;
    double weight, slope;
};

struct Span {
    Index row;
    Hit low, high;
    __host__ __device__ bool operator<(const Span &other) const {
        if (row != other.row)
            return row < other.row;
        if (low.at != other.low.at)
            return low.at < other.low.at;
        return low.corner < other.low.corner;
    }
};

struct Slice {
    const V *points;
    const Index *indices;
    const double *cuts;
    Index count;
    V origin, normal, axis;

    __device__ Index above(double z) const {
        return thrust::upper_bound(thrust::seq, cuts, cuts + count, z) - cuts;
    }

    __device__ Index intersect(Index face, Span *out) const {
        V p[3];
        double z[3];
        for (int i = 0; i < 3; ++i) {
            p[i] = points[indices[3 * face + i]] - origin;
            z[i] = p[i].dot(normal);
        }
        Index first = above(fmin(z[0], fmin(z[1], z[2])));
        Index end = above(fmax(z[0], fmax(z[1], z[2])));
        if (!out)
            return end - first;
        for (Index row = first; row < end; ++row) {
            Hit hits[2];
            V xy[2];
            int k = 0;
            for (int i = 0; i < 3; ++i) {
                int j = (i + 1) % 3;
                if ((z[i] < cuts[row]) == (z[j] < cuts[row]))
                    continue;
                // Start on the high side in both triangles so their common endpoint coincides.
                int hi = z[i] > z[j] ? i : j, lo = i + j - hi;
                double t = (z[hi] - cuts[row]) / (z[hi] - z[lo]);
                xy[k] = p[hi] + (p[lo] - p[hi]) * t;
                double slope = (p[hi] - p[lo]).dot(axis) / (z[hi] - z[lo]);
                hits[k] = {xy[k].dot(axis), 3 * face + i, i == hi ? t : 1. - t, slope};
                ++k;
            }
            int a = hits[0].at > hits[1].at;
            bool point = (xy[1] - xy[0]).square() == 0.;
            out[row - first] = {point ? count : row, hits[a], hits[1 - a]};
        }
        return end - first;
    }
};

void sweep(Slice slice, Index view, Index faces, const Index *start, Buffer<Span> &intervals) {
    Index total = intervals.size(), count = slice.count;
    auto data = ptr(intervals);
    each(faces, [=] __device__(Index i) {
        if (start[i] != start[i + 1])
            slice.intersect(i, data + start[i]);
    });
    thrust::sort(intervals.begin(), intervals.end());
    // Only the first thread of each row writes. Row keys stay immutable during the sweep.
    Buffer<unsigned char> discard(total);
    auto skip = ptr(discard);
    each(total, [=] __device__(Index i) {
        Index row = data[i].row;
        if (row == count) {
            skip[i] = 1;
            return;
        }
        if (i && row == data[i - 1].row)
            return;
        Index last = i;
        for (Index j = i + 1; j < total && data[j].row == row; ++j) {
            if (data[j].low.at > data[last].high.at) {
                last = j;
            } else {
                if (data[j].high.at > data[last].high.at)
                    data[last].high = data[j].high;
                skip[j] = 1;
            }
        }
    });
    auto end = thrust::remove_if(intervals.begin(), intervals.end(), discard.begin(),
                                 [] __device__(unsigned char flag) { return flag != 0; });
    each(end - intervals.begin(), [=] __device__(Index i) { data[i].row += view * count; });
    thrust::host_vector<Span> result(intervals.begin(), end);
    fwrite(result.data(), sizeof(Span), result.size(), stdout);
}

void run() {
    Index n = read_one<Index>(), faces = read_one<Index>(), count = read_one<Index>();
    V origin = read_one<V>(), normal = read_one<V>();
    auto axes = read_array<V>(read_one<Index>());
    Buffer<double> cuts = read_array<double>(count);
    Buffer<V> points = read_array<V>(n);
    Buffer<Index> triangles = read_array<Index>(faces * 3), offsets(faces + 1);
    Slice slice{ptr(points), ptr(triangles), ptr(cuts), count, origin, normal, {}};
    auto start = ptr(offsets);
    each(faces, [=] __device__(Index i) { start[i + 1] = slice.intersect(i, nullptr); });
    thrust::inclusive_scan(offsets.begin(), offsets.end(), offsets.begin());
    Index total = offsets.back();
    if (!total)
        return;
    // Directions share one mesh transfer and row allocation. Keep scratch space independent of view count.
    Buffer<Span> intervals(total);
    for (Index view = 0; view < axes.size(); ++view) {
        slice.axis = axes[view];
        sweep(slice, view, faces, start, intervals);
    }
}
} // namespace spans

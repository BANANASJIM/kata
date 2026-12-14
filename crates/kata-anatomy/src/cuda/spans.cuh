#pragma once
#include "sections.cuh"
#include <thrust/remove.h>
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

void sweep(sections::Slice slice, Index view, V axis, Index faces, const Index *start, Buffer<Span> &intervals) {
    Index total = intervals.size(), count = slice.count;
    auto data = ptr(intervals);
    each(faces, [=] __device__(Index i) {
        if (start[i] == start[i + 1])
            return;
        slice.intersect(i, [=](Index offset, Index row, const sections::Point *pair) {
            Hit hits[2];
            for (int k = 0; k < 2; ++k) {
                auto p = pair[k];
                hits[k] = {p.position.dot(axis), p.corner, p.weight, p.derivative.dot(axis)};
            }
            int a = hits[0].at > hits[1].at;
            bool point = (pair[1].position - pair[0].position).square() == 0.;
            data[start[i] + offset] = {point ? count : row, hits[a], hits[1 - a]};
        });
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

void measure(sections::Slice slice, Index faces, const Index *start, Index total, const std::vector<V> &axes) {
    // Share the mesh and scratch space across views.
    Buffer<Span> intervals(total);
    for (Index view = 0; view < axes.size(); ++view)
        sweep(slice, view, axes[view], faces, start, intervals);
}
} // namespace spans

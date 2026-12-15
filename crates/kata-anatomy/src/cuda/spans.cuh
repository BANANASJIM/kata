#pragma once
#include "sections.cuh"
#include <thrust/copy.h>
#include <thrust/sort.h>

namespace spans {
using sections::Hit;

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

void merge(Buffer<Span> &intervals, Index view, Index count) {
    thrust::sort(intervals.begin(), intervals.end());
    Index total = intervals.size();
    auto data = ptr(intervals);
    auto first = thrust::counting_iterator<Index>(0);
    Buffer<Index> prefix(total), ends(total);
    // A nested interval can end before an earlier one. Keep the first owner of each running maximum.
    thrust::inclusive_scan_by_key(
        intervals.begin(), intervals.end(), first, prefix.begin(),
        [] __device__(const Span &a, const Span &b) -> bool { return a.row == b.row; },
        [=] __device__(Index a, Index b) -> Index { return data[a].high.at >= data[b].high.at ? a : b; });
    auto high = ptr(prefix);
    auto end = thrust::copy_if(first, first + total, ends.begin(), [=] __device__(Index i) -> bool {
        return data[i].row != count && (i + 1 == total || data[i].row != data[i + 1].row ||
                                        data[i + 1].low.at > data[high[i]].high.at);
    });
    Buffer<Span> merged(end - ends.begin());
    auto last = ptr(ends);
    auto out = ptr(merged);
    each(merged.size(), [=] __device__(Index i) {
        const Span &head = data[i ? last[i - 1] + 1 : 0];
        out[i] = {head.row + view * count, head.low, data[high[last[i]]].high};
    });
    thrust::host_vector<Span> result = merged;
    fwrite(result.data(), sizeof(Span), result.size(), stdout);
}

void sweep(sections::Slice slice, Index view, V axis, Index faces, const Index *start, Buffer<Span> &intervals) {
    Index count = slice.count;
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
    merge(intervals, view, count);
}

void measure(sections::Slice slice, Index faces, const Index *start, Index total, const std::vector<V> &axes) {
    // Share the mesh and scratch space across views.
    Buffer<Span> intervals(total);
    for (Index view = 0; view < axes.size(); ++view)
        sweep(slice, view, axes[view], faces, start, intervals);
}
} // namespace spans

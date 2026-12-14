#pragma once
#include "sections.cuh"
#include "turns.cuh"
#include <thrust/copy.h>
#include <thrust/sort.h>

namespace contours {
struct Node {
    Index row, low, high, slot;
    __host__ __device__ bool operator<(const Node &other) const {
        if (row != other.row)
            return row < other.row;
        if (low != other.low)
            return low < other.low;
        if (high != other.high)
            return high < other.high;
        return slot < other.slot;
    }
    __device__ bool same(Node b) const { return row == b.row && low == b.low && high == b.high; }
};

struct Sample {
    V position;
    Index corner;
    double weight;
};
struct Segment {
    Sample ends[2];
    Index next;
    bool incoming, visited;
};
struct Record {
    Index row, count, closed;
    double length, area;
    Sample point;
};

void link(Index count, Node *nodes, Segment *parts) {
    // Pair only opposite crossings of a shared edge. A branch or inconsistent winding breaks the path.
    each(count, [=] __device__(Index i) {
        if (i + 1 == count)
            return;
        auto a = nodes[i], b = nodes[i + 1];
        if (!a.same(b) || (i && a.same(nodes[i - 1])) || (i + 2 < count && a.same(nodes[i + 2])))
            return;
        if ((a.slot ^ b.slot) & 1) {
            Index from = (a.slot & 1 ? a : b).slot / 2;
            Index to = (a.slot & 1 ? b : a).slot / 2;
            parts[from].next = to;
            parts[to].incoming = true;
        }
    });
}

void walk(Index count, const Node *nodes, Segment *parts, Record *out, turns::Station *stations, V origin,
          V normal) {
    // Two endpoint slots per segment suffice even when every segment is an open path.
    each(count, [=] __device__(Index i) {
        Index row = nodes[i].row;
        if (i && row == nodes[i - 1].row)
            return;
        Index pos = i;
        for (int cycles = 0; cycles < 2; ++cycles) {
            for (Index j = i; j < count && nodes[j].row == row; ++j) {
                Index first = nodes[j].slot / 2;
                if (parts[first].visited || (!cycles && parts[first].incoming))
                    continue;
                Index current = first, head = pos;
                double length = 0., area = 0.;
                auto append = [&](Sample p) {
                    if (stations)
                        stations[pos] = {head, length};
                    out[pos++].point = {p.position + origin, p.corner, p.weight};
                };
                do {
                    auto &seg = parts[current];
                    seg.visited = true;
                    auto a = seg.ends[0], b = seg.ends[1];
                    double d = (a.position - b.position).square();
                    if (d > 0.) {
                        append(a);
                        length += sqrt(d);
                        area += a.position.cross(b.position).dot(normal);
                    }
                    current = seg.next;
                    if (current == count && pos > head)
                        append(b);
                } while (current != count && current != first);
                if (pos > head) {
                    auto &line = out[head];
                    line.row = row;
                    line.count = pos - head;
                    line.closed = current == first;
                    line.length = length;
                    line.area = area * .5;
                }
            }
        }
    });
}

struct Range {
    sections::Hit low, high;
};

thrust::host_vector<Range> project(sections::Slice slice, const Record *paths, Index count,
                                  const std::vector<V> &axes) {
    if (axes.empty())
        return {};
    Buffer<Index> heads(count);
    auto start = thrust::counting_iterator<Index>(0);
    auto end = thrust::copy_if(start, start + count, heads.begin(),
                               [=] __device__(Index i) { return paths[i].count != 0; });
    Index views = axes.size();
    Buffer<Range> ranges((end - heads.begin()) * views);
    Buffer<V> directions = axes;
    auto lines = ptr(heads);
    auto data = ptr(ranges);
    auto view = ptr(directions);
    each(ranges.size(), [=] __device__(Index i) {
        V axis = view[i % views];
        Index head = lines[i / views];
        auto low = paths[head].point, high = low;
        for (Index j = 1; j < paths[head].count; ++j) {
            auto p = paths[head + j].point;
            if ((p.position - low.position).dot(axis) < 0.)
                low = p;
            if ((p.position - high.position).dot(axis) > 0.)
                high = p;
        }
        auto hit = [=](Sample p) {
            Index edge = p.corner, next = edge / 3 * 3 + (edge + 1) % 3;
            V a = slice.points[slice.indices[edge]] - slice.origin;
            V b = slice.points[slice.indices[next]] - slice.origin;
            double slope = (b - a).dot(axis) / (b.dot(slice.normal) - a.dot(slice.normal));
            return sections::Hit{(p.position - slice.origin).dot(axis), edge, p.weight, slope};
        };
        data[i] = {hit(low), hit(high)};
    });
    return ranges;
}

struct Trace {
    double step;
    void operator()(sections::Slice slice, Index faces, const Index *start, Index total,
                    const std::vector<V> &axes) const;
};

void Trace::operator()(sections::Slice slice, Index faces, const Index *start, Index total,
                       const std::vector<V> &axes) const {
    Index count = total * 2;
    Buffer<Node> keys(count);
    Buffer<Segment> segments(total);
    auto nodes = ptr(keys);
    auto parts = ptr(segments);
    each(faces, [=] __device__(Index i) {
        if (start[i] == start[i + 1])
            return;
        slice.intersect(i, [=](Index offset, Index row, const sections::Point *pair) {
            Index id = start[i] + offset;
            parts[id].next = count;
            for (int k = 0; k < 2; ++k) {
                auto p = pair[k];
                Index a = slice.indices[p.corner], b = slice.indices[3 * i + (p.corner + 1) % 3];
                Index end = !p.descending;
                Index slot = 2 * id + end;
                nodes[slot] = {row, a < b ? a : b, a < b ? b : a, slot};
                parts[id].ends[end] = {p.position, p.corner, p.weight};
            }
        });
    });
    thrust::sort(keys.begin(), keys.end());
    link(count, nodes, parts);
    Buffer<Record> output(count);
    Buffer<turns::Station> stations(step ? count : 0);
    walk(count, nodes, parts, ptr(output), step ? ptr(stations) : nullptr, slice.origin, slice.normal);
    thrust::host_vector<Record> result(output);
    auto ranges = project(slice, ptr(output), count, axes);
    auto angles = turns::measure(ptr(output), stations, slice.normal, step);
    Index offset = 0;
    for (Index i = 0; i < count;) {
        Index size = result[i].count;
        if (size) {
            fwrite(result.data() + i, sizeof(Record), size, stdout);
            if (!axes.empty()) {
                fwrite(ranges.data() + offset, sizeof(Range), axes.size(), stdout);
                offset += axes.size();
            }
            if (step)
                fwrite(angles.data() + i, sizeof(double), size, stdout);
        }
        i += size ? size : 1;
    }
}

} // namespace contours

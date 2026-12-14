#pragma once
#include "vectors.cuh"

namespace turns {
struct Station {
    Index head;
    double distance;
};

template <class Record>
__device__ V sample(const Record *path, const Station *stations, double distance) {
    Index lo = 0, hi = path->count;
    while (lo + 1 < hi) {
        Index mid = (lo + hi) / 2;
        if (stations[mid].distance <= distance)
            lo = mid;
        else
            hi = mid;
    }
    V a = path[lo].point.position;
    if (distance == stations[lo].distance)
        return a;
    double end = hi == path->count ? path->length : stations[hi].distance;
    V b = path[hi % path->count].point.position;
    return a + (b - a) * ((distance - stations[lo].distance) / (end - stations[lo].distance));
}

template <class Record>
thrust::host_vector<double> measure(const Record *paths, Buffer<Station> &points, V normal, double step) {
    if (points.empty())
        return {};
    Buffer<double> angles(points.size());
    auto stations = ptr(points);
    auto out = ptr(angles);
    each(points.size(), [=] __device__(Index i) {
        auto [head, at] = stations[i];
        auto path = paths + head;
        out[i] = NAN;
        double length = path->length;
        if (path->closed ? 2. * step >= length : at < step || length - at < step)
            return;
        V a = sample(path, stations + head, at < step ? at - step + length : at - step);
        V c = sample(path, stations + head, at + step > length ? at + step - length : at + step);
        V b = paths[i].point.position;
        V u = b - a, v = c - b;
        if (u.square() && v.square())
            out[i] = atan2(u.cross(v).dot(normal), u.dot(v));
    });
    return angles;
}
} // namespace turns

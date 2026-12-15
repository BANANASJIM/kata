#pragma once
#include "../tissue/cuda/vectors.cuh"
#include "stencil.cuh"
#include <cublas_v2.h>
#include <thrust/count.h>

namespace bending {
// Cut boundaries have an unpaired flux even for a planar affine displacement.
__device__ bool interior(const stencil::Corner *start, const stencil::Corner *end) {
    for (auto p = start; p < end; ++p) {
        Index left = 0, right = 0;
        for (auto q = start; q < end; ++q) {
            left += (p->b == q->b) + (p->b == q->c);
            right += (p->c == q->b) + (p->c == q->c);
        }
        if (left != 2 || right != 2)
            return false;
    }
    return true;
}

void run(cublasHandle_t handle) {
    Index n = read_one<Index>(), corners = read_one<Index>(), k = read_one<Index>();
    Buffer<V> points = read_array<V>(n);
    auto keys = read_array<Index>(corners);
    Gather neighbors(n, keys);
    Buffer<Index> indices(keys);
    Buffer<stencil::Corner> links(corners);
    Buffer<double> areas(n);
    auto rows = ptr(neighbors.starts), slots = ptr(neighbors.slots), faces = ptr(indices);
    auto x = ptr(points);
    auto ring = ptr(links);
    auto mass = ptr(areas);
    each(n, [=] __device__(Index i) {
        double area = 0.;
        for (Index j = rows[i]; j < rows[i + 1]; ++j) {
            V cross;
            double twice;
            ring[j] = stencil::corner(slots[j], faces, x, twice, cross, 1., {});
            if (!twice)
                return;
            area += twice / 6.;
        }
        if (interior(ring + rows[i], ring + rows[i + 1]))
            mass[i] = area;
    });
    Index stride = 3 * k;
    Buffer<float> input = read_array<float>(n * stride), scaled(n * stride), gram(k * k);
    auto u = ptr(input), l = ptr(scaled);
    each(n * stride, [=] __device__(Index id) {
        Index i = id / stride;
        if (!mass[i])
            return;
        auto column = u + id % stride;
        double center = u[id], delta = 0.;
        for (Index j = rows[i]; j < rows[i + 1]; ++j) {
            auto [b, c, wb, wc] = ring[j];
            delta += wb * (column[b * stride] - center) + wc * (column[c * stride] - center);
        }
        l[id] = static_cast<float>(delta * rsqrt(mass[i]));
    });
    float one = 1.f, zero = 0.f;
    if (cublasSgemm_64(handle, CUBLAS_OP_N, CUBLAS_OP_T, k, k, 3 * n, &one, l, k, l, k, &zero, ptr(gram), k))
        throw std::runtime_error("Bending energy product failed");
    Index samples = thrust::count_if(areas.begin(), areas.end(), [] __device__(double a) { return a > 0.; });
    double area = thrust::reduce(areas.begin(), areas.end());
    fwrite(&samples, sizeof(samples), 1, stdout);
    fwrite(&area, sizeof(area), 1, stdout);
    thrust::host_vector<float> host = gram;
    fwrite(host.data(), sizeof(float), host.size(), stdout);
}
}

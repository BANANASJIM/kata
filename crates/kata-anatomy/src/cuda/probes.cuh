#pragma once
#include "vectors.cuh"
#include <cublas_v2.h>
#include <thrust/extrema.h>

namespace probes {
struct Pick {
    Index row;
    double reduction;
};

__device__ double dot(const double *a, const double *b, Index columns) {
    double value = 0.;
    for (Index j = 0; j < columns; ++j)
        value += a[j] * b[j];
    return value;
}

// Rows of P and Q are a S and a S G, with measurement a, posterior control
// covariance S and target Gram matrix G. This avoids a sample-by-sample matrix.
void run(cublasHandle_t handle) {
    Index n = read_one<Index>(), m = read_one<Index>(), k = read_one<Index>(), count = read_one<Index>();
    Buffer<double> data = read_array<double>(n * k), targets = read_array<double>(m * k);
    Buffer<double> noise = read_array<double>(n), gram(k * k), posterior = data, weighted(n * k);
    auto a = ptr(data), b = ptr(targets), g = ptr(gram), p = ptr(posterior), q = ptr(weighted);
    double one = 1., zero = 0.;
    if (cublasDgemm_64(handle, CUBLAS_OP_N, CUBLAS_OP_T, k, k, m, &one, b, k, b, k, &zero, g, k) ||
        (n && cublasDgemm_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, k, n, k, &one, g, k, a, k, &zero, q, k)))
        throw std::runtime_error("Probe response product failed");
    double prior = sum(k, [=] __device__(Index i) -> double { return g[i * (k + 1)]; });
    Buffer<double> scores(n), total(n);
    auto gain = ptr(scores), variance = ptr(total), sigma = ptr(noise);
    std::vector<Pick> order;
    while (order.size() < count) {
        each(n, [=] __device__(Index i) {
            if (gain[i] < 0.)
                return;
            Index row = i * k;
            variance[i] = sigma[i] * sigma[i] + dot(a + row, p + row, k);
            gain[i] = fmax(0., dot(p + row, q + row, k) / variance[i]);
        });
        auto it = thrust::max_element(scores.begin(), scores.end());
        double best = *it;
        if (best <= 0.)
            break;
        Index chosen = it - scores.begin();
        order.push_back({chosen, best});
        *it = -1.;
        each(n, [=] __device__(Index i) {
            if (gain[i] < 0.)
                return;
            Index row = i * k, pivot = chosen * k;
            double w = dot(a + row, p + pivot, k) / variance[chosen];
            for (Index j = 0; j < k; ++j) {
                p[row + j] -= w * p[pivot + j];
                q[row + j] -= w * q[pivot + j];
            }
        });
    }
    fwrite(&prior, sizeof(prior), 1, stdout);
    fwrite(order.data(), sizeof(Pick), order.size(), stdout);
}
}

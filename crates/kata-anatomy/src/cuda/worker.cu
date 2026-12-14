#include "../tissue/cuda/solve.cuh"
#include "register.cuh"
#include "basis.cuh"
#include <string_view>

int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Expected an anatomy job");
        cudaDeviceProp device{};
        if (cudaGetDeviceProperties(&device, 0) != cudaSuccess)
            throw std::runtime_error("CUDA device query failed");
        puts(device.name);
        std::string_view job(argv[1]);
        if (job == "tissue")
            solve();
        else if (job == "register")
            register_points();
        else if (job == "basis" || job == "estimate" || job == "spline") {
            cublasHandle_t handle;
            if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cuBLAS initialization failed");
            if (job == "spline")
                fit_spline(handle);
            else
                registration_basis(handle, job == "estimate", device.l2CacheSize);
            cublasDestroy(handle);
        } else
            throw std::runtime_error("Unknown anatomy job");
        return 0;
    } catch (const std::exception &error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

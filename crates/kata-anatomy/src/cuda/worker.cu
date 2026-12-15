#include "../tissue/cuda/drape.cuh"
#include "../tissue/cuda/solve.cuh"
#include "register.cuh"
#include "basis.cuh"
#include "bending.cuh"
#include "spans.cuh"
#include "contours.cuh"
#include "rays.cuh"
#include "nearest.cuh"
#include "response.cuh"
#include "probes.cuh"
#include "visibility.cuh"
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
        constexpr std::string_view prefix = "local_";
        bool compact = job.substr(0, prefix.size()) == prefix;
        if (compact)
            job.remove_prefix(prefix.size());
        if (job == "tissue")
            solve();
        else if (job == "nearest")
            nearest::run();
        else if (job == "visibility")
            visibility::run();
        else if (job == "response")
            response::run();
        else if (job == "spans")
            sections::run(spans::measure);
        else if (job == "contours")
            sections::run(contours::Trace{read_one<double>()});
        else if (job == "rays" || job == "ray_layers")
            rays::run(job == "ray_layers");
        else if (job == "drape")
            drape::run();
        else if (job == "register")
            register_points(compact);
        else if (job == "jacobian" || job == "basis" || job == "estimate" || job == "spline" || job == "probes" || job == "bending") {
            cublasHandle_t handle;
            if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cuBLAS initialization failed");
            if (job == "spline")
                fit_spline(handle, compact);
            else if (job == "probes")
                probes::run(handle);
            else if (job == "bending")
                bending::run(handle);
            else
                registration_basis(handle, job, device.l2CacheSize, compact);
            cublasDestroy(handle);
        } else
            throw std::runtime_error("Unknown anatomy job");
        return 0;
    } catch (const std::exception &error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

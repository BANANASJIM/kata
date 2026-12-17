#include "rays.cuh"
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
        if (job == "rays" || job == "ray_layers")
            rays::run(job == "ray_layers");
        else
            throw std::runtime_error("Unknown anatomy job");
        return 0;
    } catch (const std::exception &error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

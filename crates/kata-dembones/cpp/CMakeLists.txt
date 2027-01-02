cmake_minimum_required(VERSION 3.16)
project(kata_dembones LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The static library ends up inside the Python extension.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# With the configuration named, Visual Studio adds no folder for it.
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/lib)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Eigen3_ROOT names another copy than the one of pixi.
find_package(Eigen3 REQUIRED NO_MODULE)
add_library(kata_dembones STATIC dembones_shim.cpp)
target_include_directories(kata_dembones SYSTEM PRIVATE "${DEM_BONES_DIR}/include")
target_link_libraries(kata_dembones PRIVATE Eigen3::Eigen)

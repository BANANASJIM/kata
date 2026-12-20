cmake_minimum_required(VERSION 3.16)
project(kata_dembones LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The static library ends up inside the Python extension.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Reuse the vendored Eigen copy from Stark so nothing is fetched at configure time.
add_library(kata_dembones STATIC dembones_shim.cpp)
target_include_directories(kata_dembones SYSTEM PRIVATE ${DEM_BONES_DIR}/include ${EIGEN_DIR})

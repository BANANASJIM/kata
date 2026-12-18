cmake_minimum_required(VERSION 3.16)
project(kata_geodesic LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The static libraries end up inside the Python extension.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# One Eigen for everything: the copy Stark vendors (as kata-stark uses), so nothing is fetched at
# configure time and the build does not depend on what the machine has installed.
add_library(Eigen3::Eigen INTERFACE IMPORTED)
set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES ${EIGEN_DIR})
add_subdirectory(${GEOMETRY_CENTRAL_DIR} geometry-central EXCLUDE_FROM_ALL)

add_library(kata_geodesic STATIC geodesic.cpp flip.cpp)
target_link_libraries(kata_geodesic PRIVATE geometry-central)

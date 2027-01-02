cmake_minimum_required(VERSION 3.16)
project(kata_geodesic LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The static libraries end up inside the Python extension.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
# Keep the Release libraries where Cargo links them even with Visual Studio's multi-config generator.
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_ARCHIVE_OUTPUT_DIRECTORY}")
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Use the Eigen headers provided by pixi (or EIGEN_DIR) so nothing is fetched at configure time.
add_library(Eigen3::Eigen INTERFACE IMPORTED)
set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${EIGEN_DIR}")
add_subdirectory("${GEOMETRY_CENTRAL_DIR}" geometry-central EXCLUDE_FROM_ALL)

add_library(kata_geodesic STATIC curvature.cpp geodesic.cpp flip.cpp unwrap.cpp fields.cpp)
target_link_libraries(kata_geodesic PRIVATE geometry-central)

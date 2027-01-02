cmake_minimum_required(VERSION 3.16)
project(kata_geodesic LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The static libraries end up inside the Python extension.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# With the configuration named, Visual Studio adds no folder for it.
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/lib)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Found here so that geometry-central does not download its own. Eigen3_ROOT names another copy than the one of pixi.
find_package(Eigen3 REQUIRED NO_MODULE)
add_subdirectory("${GEOMETRY_CENTRAL_DIR}" geometry-central EXCLUDE_FROM_ALL)

add_library(kata_geodesic STATIC curvature.cpp geodesic.cpp flip.cpp unwrap.cpp fields.cpp)
target_link_libraries(kata_geodesic PRIVATE geometry-central)

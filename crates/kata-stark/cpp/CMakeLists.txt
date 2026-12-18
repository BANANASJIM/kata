cmake_minimum_required(VERSION 3.16)
project(kata_stark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Always use the Eigen and fmt that Stark vendors, so the build does not depend on what the machine has installed.
set(CMAKE_DISABLE_FIND_PACKAGE_Eigen3 ON)
set(CMAKE_DISABLE_FIND_PACKAGE_fmt ON)
set(STARK_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(STARK_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STARK_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
add_subdirectory(${STARK_DIR} stark EXCLUDE_FROM_ALL)

add_executable(kata-stark main.cpp protocol.cpp energies.cpp sweep.cpp)
target_link_libraries(kata-stark PRIVATE stark)
# The reply names the Stark this program was built from, so Kata can check it is the one it expects.
target_compile_definitions(kata-stark PRIVATE KATA_STARK_COMMIT="${KATA_STARK_COMMIT}")
target_include_directories(kata-stark PRIVATE ${STARK_DIR}/stark/include ${STARK_DIR}/stark/src)
install(TARGETS kata-stark RUNTIME DESTINATION bin)

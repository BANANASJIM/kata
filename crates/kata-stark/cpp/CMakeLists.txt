cmake_minimum_required(VERSION 3.16)
project(kata_stark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# One Eigen for everything: the copy Stark vendors, so the build does not depend on what the machine has installed.
add_library(Eigen3::Eigen INTERFACE IMPORTED)
set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES ${STARK_DIR}/stark/extern/symx/extern/Eigen)
set(CMAKE_DISABLE_FIND_PACKAGE_fmt ON)
set(STARK_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(STARK_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STARK_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
# SymX, inside Stark, writes its energies as C++ and runs this compiler on them.
set(SYMX_COMPILER_PATH "${CMAKE_CXX_COMPILER}" CACHE STRING "" FORCE)
add_subdirectory(${STARK_DIR} stark EXCLUDE_FROM_ALL)

# Tight-Inclusion for continuous collision checks; it logs through spdlog, pinned beside it so nothing is fetched.
set(SPDLOG_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(${SPDLOG_DIR} spdlog EXCLUDE_FROM_ALL)
set_target_properties(spdlog PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_subdirectory(${TIGHT_INCLUSION_DIR} tight_inclusion EXCLUDE_FROM_ALL)

add_executable(kata-stark main.cpp protocol.cpp energies.cpp hinges.cpp slides.cpp sweep.cpp)
target_link_libraries(kata-stark PRIVATE stark tight_inclusion::tight_inclusion)
# The reply names the Stark this program was built from, so Kata can check it is the one it expects.
target_compile_definitions(kata-stark PRIVATE KATA_STARK_COMMIT="${KATA_STARK_COMMIT}")
target_include_directories(kata-stark PRIVATE ${STARK_DIR}/stark/include ${STARK_DIR}/stark/src)
# The energies are the same for every problem, so they are compiled here and not on the machine of the user.
set(ENERGIES ${CMAKE_CURRENT_BINARY_DIR}/energies)
add_custom_command(TARGET kata-stark POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E rm -rf ${ENERGIES}
    COMMAND kata-stark --energies ${ENERGIES} > ${CMAKE_CURRENT_BINARY_DIR}/energies.log 2>&1
    COMMENT "Compiling Stark's energies")
install(TARGETS kata-stark RUNTIME DESTINATION bin)
install(DIRECTORY ${ENERGIES} DESTINATION bin FILES_MATCHING PATTERN "*.so" PATTERN "*.dll")

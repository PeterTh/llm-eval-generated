cmake_minimum_required(VERSION 3.10)
project(stencil3d_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(stencil3d stencil3d.cpp)

# Enable optimizations (no -ffast-math: floating-point semantics, including
# summation order, must match the original code)
target_compile_options(stencil3d PRIVATE -O3 -march=native -Wall -Wextra)
target_link_libraries(stencil3d PRIVATE OpenMP::OpenMP_CXX)

# Link math library
target_link_libraries(stencil3d PRIVATE m)

cmake_minimum_required(VERSION 3.10)
project(matmul_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MPI REQUIRED CXX)

add_executable(matmul matmul.cpp)

# Enable optimizations (vectorised FMA kernel; fast-math permits the
# reassociation/contraction needed for full SIMD utilisation. Per-element
# k-order is preserved by the ikj panel decomposition.)
target_compile_options(matmul PRIVATE -O3 -march=native -ffast-math -Wall -Wextra)

target_link_libraries(matmul PRIVATE MPI::MPI_CXX m)

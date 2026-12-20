cmake_minimum_required(VERSION 3.10)
project(matmul_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(matmul matmul.cpp)

# Keep separate multiply/add rounding for the original result hashes.
target_compile_options(matmul PRIVATE -ffp-contract=off -O3 -march=native -Wall -Wextra)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # Let SLP vectorize adjacent columns without reshuffling the k loop.
    target_compile_options(matmul PRIVATE -fno-tree-loop-vectorize)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
target_link_libraries(matmul PRIVATE MPI::MPI_CXX m)

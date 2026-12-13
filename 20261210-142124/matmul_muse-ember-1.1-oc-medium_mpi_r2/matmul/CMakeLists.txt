cmake_minimum_required(VERSION 3.10)
project(matmul_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# MPI is required: the benchmark always runs as an MPI program
# (world size 1 when launched without mpirun).
find_package(MPI REQUIRED)

add_executable(matmul matmul.cpp)

# Enable optimizations
target_compile_options(matmul PRIVATE -O3 -march=native -Wall -Wextra -ffp-contract=fast)
target_link_libraries(matmul PRIVATE MPI::MPI_CXX m)

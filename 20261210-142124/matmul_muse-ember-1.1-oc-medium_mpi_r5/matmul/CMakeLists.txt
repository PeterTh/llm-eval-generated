cmake_minimum_required(VERSION 3.10)
project(matmul_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MPI REQUIRED)

add_executable(matmul matmul.cpp)

# Enable optimizations. -ffp-contract=off keeps each multiply-add rounded
# exactly as in the sequential code, so results are bitwise identical for
# any rank count / paneling (same k-order accumulation per element).
target_compile_options(matmul PRIVATE -O3 -march=native -Wall -Wextra -ffp-contract=off)

# MPI for distributed-memory parallelism, plus math library
target_link_libraries(matmul PRIVATE MPI::MPI_CXX m)

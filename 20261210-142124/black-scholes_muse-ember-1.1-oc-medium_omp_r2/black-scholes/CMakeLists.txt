cmake_minimum_required(VERSION 3.10)
project(black_scholes_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(black_scholes black_scholes.cpp)

# OpenMP (required): multicore shared-memory parallelism. Unconditional --
# no fallback build without OpenMP.
find_package(OpenMP REQUIRED)

# Enable optimizations
target_compile_options(black_scholes PRIVATE -O3 -march=native -Wall -Wextra -fno-math-errno)
target_link_libraries(black_scholes PRIVATE OpenMP::OpenMP_CXX m)

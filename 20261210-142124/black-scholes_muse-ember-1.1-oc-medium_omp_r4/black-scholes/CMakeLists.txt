cmake_minimum_required(VERSION 3.10)
project(black_scholes_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(black_scholes black_scholes.cpp)

# Enable optimizations. -fno-math-errno preserves IEEE results for the
# values used here while letting the compiler emit direct sqrt / libm
# calls without errno handling.
target_compile_options(black_scholes PRIVATE -O3 -march=native -fno-math-errno -Wall -Wextra)

# OpenMP (multicore shared-memory parallelism) and math library
target_link_libraries(black_scholes PRIVATE OpenMP::OpenMP_CXX m)

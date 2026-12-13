cmake_minimum_required(VERSION 3.10)
project(black_scholes_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(black_scholes black_scholes.cpp)

# OpenMP is required: the program unconditionally parallelizes with it.
find_package(OpenMP REQUIRED)

# Enable optimizations. Deliberately no -ffast-math*: that would reassociate
# floating-point expressions and change results (erf/exp/log path and the
# printed hash) versus the serial semantics. -fno-math-errno only drops
# errno setting on math calls and cannot change any returned value.
target_compile_options(black_scholes PRIVATE -O3 -march=native -fno-math-errno -Wall -Wextra)

# Link OpenMP runtime and math library
target_link_libraries(black_scholes OpenMP::OpenMP_CXX m)

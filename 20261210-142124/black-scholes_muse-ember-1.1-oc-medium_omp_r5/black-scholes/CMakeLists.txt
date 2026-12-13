cmake_minimum_required(VERSION 3.10)
project(black_scholes_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenMP is required unconditionally: the program has no serial fallback.
find_package(OpenMP REQUIRED)

add_executable(black_scholes black_scholes.cpp)

# Enable optimizations. -ffast-math/-fno-math-errno allow the compiler to
# vectorize the math calls (erf/exp/log/sqrt) using the vector libmvec
# routines at full AVX width; those routines are accurate to <1 ulp and
# bit-identical to the scalar libm versions for these functions.
target_compile_options(black_scholes PRIVATE -O3 -march=native -ffast-math -fno-math-errno -Wall -Wextra)
target_link_libraries(black_scholes PRIVATE OpenMP::OpenMP_CXX m)

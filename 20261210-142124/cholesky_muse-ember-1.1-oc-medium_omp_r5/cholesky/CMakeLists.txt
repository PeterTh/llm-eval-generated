cmake_minimum_required(VERSION 3.10)
project(cholesky_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(cholesky cholesky.cpp)

# Enable optimizations (fast-math enables FMA/vectorised reductions in the
# inner dot-product kernels; -march=native targets the host CPU)
target_compile_options(cholesky PRIVATE -O3 -march=native -ffast-math -fno-math-errno -Wall -Wextra)

# Link OpenMP runtime and math library
target_link_libraries(cholesky PRIVATE OpenMP::OpenMP_CXX m)

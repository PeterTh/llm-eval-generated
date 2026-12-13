cmake_minimum_required(VERSION 3.10)
project(matmul_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(matmul matmul.cpp)

# Enable OpenMP (required: the benchmark always uses it for multicore parallelism)
find_package(OpenMP REQUIRED)
target_link_libraries(matmul PRIVATE OpenMP::OpenMP_CXX)

# Enable optimizations
target_compile_options(matmul PRIVATE -O3 -march=native -ffast-math -Wall -Wextra)

# Link math library
target_link_libraries(matmul PRIVATE m)

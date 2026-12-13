cmake_minimum_required(VERSION 3.10)
project(cholesky_benchmark)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(cholesky cholesky.cpp)

# Enable OpenMP (required: the program is unconditionally parallel)
find_package(OpenMP REQUIRED)

# Enable optimizations
target_compile_options(cholesky PRIVATE -O3 -march=native -ffast-math -Wall -Wextra)

# Link OpenMP runtime and math library
target_link_libraries(cholesky OpenMP::OpenMP_CXX m)

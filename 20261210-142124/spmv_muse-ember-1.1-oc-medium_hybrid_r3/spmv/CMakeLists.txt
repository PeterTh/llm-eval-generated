cmake_minimum_required(VERSION 3.18)
project(spmv_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Detect the installed accelerator architecture (e.g. sm_86 for RTX 3090).
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED)

# Only spmv.cpp / CMakeLists.txt may be changed, so the single source is
# compiled as a CUDA translation unit (it contains __global__ kernels and
# CUDA runtime calls alongside MPI/OpenMP host code).
set_source_files_properties(spmv.cpp PROPERTIES LANGUAGE CUDA)

add_executable(spmv spmv.cpp)

target_include_directories(spmv PRIVATE ${MPI_CXX_INCLUDE_DIRS})
target_compile_options(spmv PRIVATE
    -O3
    --use_fast_math
    -Xcompiler=-O3,-march=native,-fopenmp,-Wall,-Wextra
    -lineinfo)
target_link_options(spmv PRIVATE -fopenmp)
target_link_libraries(spmv PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX)

cmake_minimum_required(VERSION 3.20)
# Prefer the active toolkit over a potentially older distribution nvcc.
if(NOT CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
project(cholesky_benchmark LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set_source_files_properties(cholesky.cpp PROPERTIES LANGUAGE CUDA)
add_executable(cholesky cholesky.cpp)
target_compile_features(cholesky PRIVATE cuda_std_17)
target_compile_options(cholesky PRIVATE -O3 -Xcompiler=-Wall,-Wextra)
target_link_libraries(cholesky PRIVATE CUDA::cublas CUDA::cusolver)

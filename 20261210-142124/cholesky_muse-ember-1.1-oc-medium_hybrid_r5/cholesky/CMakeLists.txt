cmake_minimum_required(VERSION 3.18)
project(cholesky_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Fat binaries for the accelerator types used on the cluster (RTX 3090=sm_86,
# A100=sm_80, plus newer parts); avoids a hard dependency on one exact GPU.
set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(cholesky cholesky.cpp)
# The single existing source file contains both host (MPI/OpenMP) and device
# (CUDA) code, so compile it as a CUDA translation unit with nvcc.
set_source_files_properties(cholesky.cpp PROPERTIES LANGUAGE CUDA)

target_compile_options(cholesky PRIVATE
    -O3
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-fopenmp,-march=native>
    $<$<COMPILE_LANGUAGE:CUDA>:--restrict>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)
target_link_libraries(cholesky PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX m)
set_target_properties(cholesky PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

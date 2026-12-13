cmake_minimum_required(VERSION 3.18)
# CUDA is required: cholesky.cpp is compiled as a CUDA TU (host code +
# kernels in a single translation unit, no new source files).
project(cholesky_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    # Build for the detected GPU (fall back to a broad set incl. sm_86).
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

set_source_files_properties(cholesky.cpp PROPERTIES LANGUAGE CUDA)

add_executable(cholesky cholesky.cpp)

target_compile_options(cholesky PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler;-O3;-Xcompiler;-march=native>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler;-fopenmp>
)

target_link_libraries(cholesky PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX CUDA::cudart m)

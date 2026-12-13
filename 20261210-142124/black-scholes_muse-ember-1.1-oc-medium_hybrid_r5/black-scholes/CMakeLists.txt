cmake_minimum_required(VERSION 3.18)
project(black_scholes_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Build for the GPU(s) present on the build/run machine (fits accelerator
# clusters where compute nodes are homogeneous). Respect an explicit
# -DCMAKE_CUDA_ARCHITECTURES=... if the user supplies one.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# black_scholes.cpp is a single-file hybrid MPI+OpenMP+CUDA program:
# compile/link it as CUDA so it may contain __global__ kernels without
# adding any new source files. Executable name is unchanged.
set_source_files_properties(black_scholes.cpp PROPERTIES LANGUAGE CUDA)

add_executable(black_scholes black_scholes.cpp)
set_target_properties(black_scholes PROPERTIES LINKER_LANGUAGE CUDA)

# Optimizations (-O3, host OpenMP flag passed through nvcc). Deliberately
# no --use_fast_math: erf/log/exp must keep full double accuracy.
target_compile_options(black_scholes PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=${OpenMP_CXX_FLAGS};--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra>
)
target_link_options(black_scholes PRIVATE
    $<$<LINK_LANGUAGE:CUDA>:-fopenmp>
)

target_link_libraries(black_scholes PRIVATE MPI::MPI_CXX CUDA::cudart)

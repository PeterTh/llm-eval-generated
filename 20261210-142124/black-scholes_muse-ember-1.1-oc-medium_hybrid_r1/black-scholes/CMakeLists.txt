cmake_minimum_required(VERSION 3.18)
project(black_scholes_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Use the installed GPU's architecture (e.g. sm_86 for RTX 3090).
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(black_scholes black_scholes.cpp)
# Compile the single source file with nvcc so it can contain CUDA kernels,
# while its host code uses MPI and OpenMP.
set_source_files_properties(black_scholes.cpp PROPERTIES LANGUAGE CUDA)

target_include_directories(black_scholes PRIVATE ${MPI_CXX_INCLUDE_PATH})

# Enable optimizations.  Host-side flags go through -Xcompiler because the
# file is compiled by nvcc; this also enables OpenMP on the host code.
target_compile_options(black_scholes PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-march=native,-fopenmp>
  $<$<COMPILE_LANGUAGE:CUDA>:--restrict>
)

target_link_libraries(black_scholes PRIVATE MPI::MPI_CXX)
# OpenMP runtime for the host code compiled through nvcc.
target_link_libraries(black_scholes PRIVATE gomp)
target_link_libraries(black_scholes PRIVATE m)

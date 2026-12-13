cmake_minimum_required(VERSION 3.18)
project(stencil3d_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Build for the GPU(s) present on this machine (e.g. sm_86 for RTX 3090).
set(CMAKE_CUDA_ARCHITECTURES native)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

# stencil3d.cpp contains both host (MPI/OpenMP) and device (CUDA) code and
# is compiled by nvcc; no separate .cu file is introduced.
set_source_files_properties(stencil3d.cpp PROPERTIES LANGUAGE CUDA)

add_executable(stencil3d stencil3d.cpp)

target_compile_options(stencil3d PRIVATE
  -O3
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=native>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
)

# OpenMP runtime for the host pass of nvcc, and CUDA runtime.
target_link_options(stencil3d PRIVATE -fopenmp)

target_link_libraries(stencil3d PRIVATE MPI::MPI_CXX CUDA::cudart gomp m)

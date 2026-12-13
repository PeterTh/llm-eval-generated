cmake_minimum_required(VERSION 3.10)
project(stencil3d_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# MPI (slab decomposition + halo exchange / gather / reductions)
find_package(MPI REQUIRED)
# OpenMP (host-side parallel validation scan and buffer preparation)
find_package(OpenMP REQUIRED)
# CUDA runtime (stencil and initialisation kernels)
find_package(CUDAToolkit REQUIRED)

# The single existing source file is compiled as CUDA so that the device
# kernels and the MPI/OpenMP host code live in one translation unit
# (no new files may be added).  -fopenmp is forwarded to the host compiler.
set_source_files_properties(stencil3d.cpp PROPERTIES LANGUAGE CUDA)

# Optimise for the accelerators present on typical nodes of the cluster
# (Ampere/Ada/Hopper generation); a fat binary keeps the build portable.
set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")

add_executable(stencil3d stencil3d.cpp)

target_compile_options(stencil3d PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler;-fopenmp>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra;-fopenmp>
)

target_link_libraries(stencil3d PRIVATE
    MPI::MPI_CXX
    OpenMP::OpenMP_CXX
    CUDA::cudart
    m
)

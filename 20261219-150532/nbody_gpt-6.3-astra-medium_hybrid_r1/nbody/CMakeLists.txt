cmake_minimum_required(VERSION 3.20)
# Prefer the active toolkit over a possibly older distribution wrapper.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
    find_program(CMAKE_CUDA_COMPILER nvcc HINTS /usr/local/cuda/bin)
endif()
# Use the local GPU architecture when available. Cluster builds can specify
# CMAKE_CUDA_ARCHITECTURES explicitly for the compute nodes.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(detect_architectures ON)
endif()
project(nbody_benchmark LANGUAGES CXX CUDA)
if(detect_architectures AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    string(REPLACE "-real" "" gpu_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    set(CMAKE_CUDA_ARCHITECTURES "${gpu_archs}" CACHE STRING "CUDA architectures" FORCE)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set_source_files_properties(nbody.cpp PROPERTIES LANGUAGE CUDA)
add_executable(nbody nbody.cpp)
set_target_properties(nbody PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_compile_definitions(nbody PRIVATE OMPI_SKIP_MPICXX MPICH_SKIP_MPICXX)
target_compile_options(nbody PRIVATE -O3 -Xcompiler=${OpenMP_CXX_FLAGS})
target_link_libraries(nbody PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX m)

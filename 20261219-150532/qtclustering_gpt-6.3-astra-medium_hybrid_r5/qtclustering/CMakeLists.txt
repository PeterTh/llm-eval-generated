cmake_minimum_required(VERSION 3.18)

# Prefer the toolkit selected by the system CUDA symlink when installed.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX}
   AND EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(detect_gpu ON)
endif()
project(qtclustering LANGUAGES CXX CUDA)
if(detect_gpu AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    # Keep PTX for forward compatibility and retain the selection on reconfigure.
    string(REPLACE "-real" "" gpu_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    set(CMAKE_CUDA_ARCHITECTURES "${gpu_archs}" CACHE STRING "CUDA architectures" FORCE)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set_source_files_properties(qtclustering.cpp PROPERTIES LANGUAGE CUDA)
add_executable(qtclustering qtclustering.cpp)
set_target_properties(qtclustering PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_compile_definitions(qtclustering PRIVATE OMPI_SKIP_MPICXX MPICH_SKIP_MPICXX)
target_compile_options(qtclustering PRIVATE -O3 -Xcompiler=${OpenMP_CXX_FLAGS},-march=native,-Wall,-Wextra)
target_link_libraries(qtclustering PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX m)

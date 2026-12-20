cmake_minimum_required(VERSION 3.20)
# Use the detected GPUs on accelerator nodes. Respect explicit cross-build
# targets and retain the compiler default on GPU-less build hosts.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(detect_gpu_arch ON)
endif()
project(qtclustering LANGUAGES CXX CUDA)
if(detect_gpu_arch AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    string(REPLACE "-real" "" gpu_arch "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    set(CMAKE_CUDA_ARCHITECTURES "${gpu_arch}" CACHE STRING "CUDA architectures" FORCE)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set_source_files_properties(qtclustering.cpp PROPERTIES LANGUAGE CUDA)
add_executable(qtclustering qtclustering.cpp)
set_target_properties(qtclustering PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_compile_definitions(qtclustering PRIVATE OMPI_SKIP_MPICXX MPICH_SKIP_MPICXX)
target_compile_options(qtclustering PRIVATE -O3
    -Xcompiler=-march=native,${OpenMP_CXX_FLAGS})
target_link_libraries(qtclustering PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX m)

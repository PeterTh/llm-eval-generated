cmake_minimum_required(VERSION 3.20)
# Include native device code when configuring on an accelerator node.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(use_local_gpu ON)
endif()
project(cahn_hilliard_benchmark LANGUAGES CXX CUDA)

if(use_local_gpu AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    string(REPLACE "-real" "" gpu_arch "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    set(CMAKE_CUDA_ARCHITECTURES "${gpu_arch}" CACHE STRING "CUDA target architectures" FORCE)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set_source_files_properties(cahn_hilliard.cpp PROPERTIES LANGUAGE CUDA)
add_executable(cahn_hilliard cahn_hilliard.cpp)
set_target_properties(cahn_hilliard PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_compile_definitions(cahn_hilliard PRIVATE OMPI_SKIP_MPICXX MPICH_SKIP_MPICXX)
target_compile_options(cahn_hilliard PRIVATE -O3 -Xcompiler=${OpenMP_CXX_FLAGS})
target_link_libraries(cahn_hilliard PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX)

cmake_minimum_required(VERSION 3.20)
project(cahn_hilliard_benchmark LANGUAGES CXX)

# CUDA 12.0 rejects GCC 13 on systems that also ship a supported GCC 12.
if(NOT CMAKE_CUDA_HOST_COMPILER AND NOT DEFINED ENV{CUDAHOSTCXX}
   AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    find_program(CUDA_GXX12 g++-12)
    if(CUDA_GXX12)
        set(CMAKE_CUDA_HOST_COMPILER "${CUDA_GXX12}")
    endif()
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(detect_gpu ON)
endif()
enable_language(CUDA)
# Keep PTX for newer devices and honor explicit cross-compilation targets.
if(detect_gpu AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    string(REPLACE "-real" "" gpu_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    set(CMAKE_CUDA_ARCHITECTURES "${gpu_archs}" CACHE STRING "CUDA architectures" FORCE)
endif()
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set_source_files_properties(cahn_hilliard.cpp PROPERTIES LANGUAGE CUDA)
add_executable(cahn_hilliard cahn_hilliard.cpp)
set_target_properties(cahn_hilliard PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_compile_options(cahn_hilliard PRIVATE -O3 -Xcompiler=${OpenMP_CXX_FLAGS})
target_compile_definitions(cahn_hilliard PRIVATE OMPI_SKIP_MPICXX MPICH_SKIP_MPICXX)
target_link_libraries(cahn_hilliard PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX m)

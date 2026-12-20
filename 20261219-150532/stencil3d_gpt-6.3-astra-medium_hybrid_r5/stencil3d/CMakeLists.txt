cmake_minimum_required(VERSION 3.18)
project(stencil3d_benchmark LANGUAGES CXX)

# CUDA 12.0 on distributions with GCC 13 needs an older host compiler.
if(NOT CMAKE_CUDA_HOST_COMPILER AND NOT DEFINED ENV{CUDAHOSTCXX}
   AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    find_program(GCC12_HOST g++-12)
    if(GCC12_HOST)
        set(CMAKE_CUDA_HOST_COMPILER "${GCC12_HOST}")
    endif()
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(detect_architectures TRUE)
endif()
enable_language(CUDA)
if(detect_architectures AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    # Include PTX for forward compatibility as well as native device code.
    string(REPLACE "-real" "" detected "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    set(CMAKE_CUDA_ARCHITECTURES "${detected}" CACHE STRING "CUDA targets" FORCE)
endif()
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set_source_files_properties(stencil3d.cpp PROPERTIES LANGUAGE CUDA)
add_executable(stencil3d stencil3d.cpp)
set_target_properties(stencil3d PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_compile_definitions(stencil3d PRIVATE OMPI_SKIP_MPICXX MPICH_SKIP_MPICXX)
target_compile_options(stencil3d PRIVATE -O3 -Xcompiler=${OpenMP_CXX_FLAGS})
target_link_libraries(stencil3d PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX m)

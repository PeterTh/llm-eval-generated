cmake_minimum_required(VERSION 3.20)
# Prefer the active toolkit over a potentially older distribution nvcc.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX}
   AND EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(use_detected_arch ON)
endif()
project(black_scholes_benchmark LANGUAGES CXX CUDA)
if(use_detected_arch AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    string(REPLACE "-real" "" detected_arch "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    set(CMAKE_CUDA_ARCHITECTURES "${detected_arch}" CACHE STRING "CUDA architectures" FORCE)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set_source_files_properties(black_scholes.cpp PROPERTIES LANGUAGE CUDA)
add_executable(black_scholes black_scholes.cpp)
set_target_properties(black_scholes PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_compile_options(black_scholes PRIVATE -O3 -Xcompiler=${OpenMP_CXX_FLAGS})
target_link_libraries(black_scholes PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX m)

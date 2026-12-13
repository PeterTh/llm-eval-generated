cmake_minimum_required(VERSION 3.18)

# Prefer a newer CUDA toolkit when available (host-compiler compatibility);
# fall back to CMake's default detection otherwise.
if(NOT CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "CUDA compiler" FORCE)
endif()

# Must be set before project(): build native SASS for the installed GPU
# (RTX 3090, sm_86) instead of falling back to PTX that needs JIT at startup.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86")
endif()

project(nbody_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

# The existing source file is compiled directly with nvcc as CUDA code
# (no separate .cu file is introduced).
set_source_files_properties(nbody.cpp PROPERTIES LANGUAGE CUDA)

add_executable(nbody nbody.cpp)

# Double-precision semantics are preserved: no --use_fast_math.
target_compile_options(nbody PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --fmad=true>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

target_link_libraries(nbody PRIVATE CUDA::cudart m)

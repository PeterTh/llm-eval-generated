cmake_minimum_required(VERSION 3.18)
project(black_scholes_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Compile for the GPU present at build time (falls back to sm_86).
if(NOT CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    set(CMAKE_CUDA_ARCHITECTURES native)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 86)
  endif()
endif()

# black_scholes.cpp contains the CUDA kernel and is compiled by nvcc.
set_source_files_properties(black_scholes.cpp PROPERTIES LANGUAGE CUDA)

add_executable(black_scholes black_scholes.cpp)

# Enable optimizations
target_compile_options(black_scholes PRIVATE -O3 -Wall -Wextra)

# CUDA runtime (kernel launches / memory management)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(black_scholes PRIVATE CUDA::cudart)

# Link math library
target_link_libraries(black_scholes PRIVATE m)

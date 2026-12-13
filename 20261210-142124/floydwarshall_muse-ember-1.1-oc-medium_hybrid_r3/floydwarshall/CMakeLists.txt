cmake_minimum_required(VERSION 3.18)
project(floydwarshall_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(floydwarshall floydwarshall.cpp)
# The single translation unit contains both host (MPI/OpenMP) and device
# (CUDA kernel) code, so it must be compiled by nvcc as CUDA via the
# existing source file -- no new files are introduced.
set_source_files_properties(floydwarshall.cpp PROPERTIES LANGUAGE CUDA)

set_target_properties(floydwarshall PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF)

target_compile_options(floydwarshall PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=native>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
  $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-O3>
  $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-march=native>
  $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-Wall>
  $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-Wextra>)

target_link_libraries(floydwarshall PRIVATE MPI::MPI_CXX CUDA::cudart m)
# -fopenmp reaches the host linker via OpenMP::OpenMP_CXX (the nvcc
# -Xcompiler=-fopenmp compile flag above enables OpenMP at compile time).
if(TARGET OpenMP::OpenMP_CXX)
  target_link_libraries(floydwarshall PRIVATE OpenMP::OpenMP_CXX)
endif()

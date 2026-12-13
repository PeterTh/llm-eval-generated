cmake_minimum_required(VERSION 3.18)
project(spmv_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Build the existing spmv.cpp source as CUDA (no new files, executable
# name unchanged) and target the host GPU architecture natively.
set_source_files_properties(spmv.cpp PROPERTIES LANGUAGE CUDA)
set(CMAKE_CUDA_ARCHITECTURES native)

add_executable(spmv spmv.cpp)

target_compile_options(spmv PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-use_fast_math;-lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra>)

# Link math library (CUDA runtime is linked automatically by nvcc)
target_link_libraries(spmv PRIVATE m)

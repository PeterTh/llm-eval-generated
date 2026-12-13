cmake_minimum_required(VERSION 3.15)
project(spmv_benchmark LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 3090 (Ampere, sm_86) on the target machine; native detection as fallback
# is unnecessary since the architecture is fixed, and an explicit value keeps
# the build deterministic.
set(CMAKE_CUDA_ARCHITECTURES "86")
find_package(CUDAToolkit REQUIRED)

# The CUDA implementation lives in the existing spmv.cpp; compile it as CUDA
# rather than introducing new files.
set_source_files_properties(spmv.cpp PROPERTIES LANGUAGE CUDA)

add_executable(spmv spmv.cpp)

# Enable optimizations
target_compile_options(spmv PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;-lineinfo>
)

# Link math library
target_link_libraries(spmv PRIVATE m CUDA::cudart)

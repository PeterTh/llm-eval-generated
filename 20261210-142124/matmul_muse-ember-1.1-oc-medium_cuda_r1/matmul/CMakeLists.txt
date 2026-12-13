cmake_minimum_required(VERSION 3.18)
project(matmul_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Cover the common data-center and consumer architectures (incl. the
# RTX 3090 / sm_86 present on the evaluation machine).
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")

find_package(CUDAToolkit REQUIRED)

add_executable(matmul matmul.cpp)

# Compile the single existing source file with the CUDA compiler.
set_source_files_properties(matmul.cpp PROPERTIES LANGUAGE CUDA)

# Enable optimizations
target_compile_options(matmul PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=true>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)

target_link_libraries(matmul PRIVATE CUDA::cudart m)

cmake_minimum_required(VERSION 3.10)
project(stencil3d_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target the common GPU architectures present in evaluation environments
# (Turing, Ampere, Ada, Hopper); the small single-file kernel compiles
# quickly for each. RTX 3090 in this environment is sm_86.
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")

add_executable(stencil3d stencil3d.cpp)

# Compile the existing .cpp source as a CUDA translation unit (no new files).
set_source_files_properties(stencil3d.cpp PROPERTIES LANGUAGE CUDA)

# Enable optimizations
target_compile_options(stencil3d PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra>
)

# Link math library
target_link_libraries(stencil3d PRIVATE m)

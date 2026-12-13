cmake_minimum_required(VERSION 3.18)
project(stencil3d_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Build for the GPU present on this machine (fall back to common archs).
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
  set(CMAKE_CUDA_ARCHITECTURES "native")
else()
  set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;90")
endif()

# Compile the single translation unit as CUDA (file name is unchanged).
set_source_files_properties(stencil3d.cpp PROPERTIES LANGUAGE CUDA)

add_executable(stencil3d stencil3d.cpp)
set_target_properties(stencil3d PROPERTIES LINKER_LANGUAGE CUDA)

# Enable optimizations. No --use_fast_math: floating-point division and
# summation order must match the serial reference exactly.
target_compile_options(stencil3d PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3;-march=native;-Wall;-Wextra>
)

# Link math library
target_link_libraries(stencil3d m)

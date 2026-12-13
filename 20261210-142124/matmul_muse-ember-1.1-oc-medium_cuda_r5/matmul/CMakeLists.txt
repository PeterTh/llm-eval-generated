cmake_minimum_required(VERSION 3.18)
project(matmul_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Compile the single source file as CUDA (it contains both host and kernel code).
set_source_files_properties(matmul.cpp PROPERTIES LANGUAGE CUDA)

# Build for the GPU architecture of the machine doing the build when
# supported; fall back to a set of common architectures otherwise.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    set(CMAKE_CUDA_ARCHITECTURES "native")
else()
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")
endif()

add_executable(matmul matmul.cpp)

# Enable optimizations
target_compile_options(matmul PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=true>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra>)

# Link math library
target_link_libraries(matmul PRIVATE m)

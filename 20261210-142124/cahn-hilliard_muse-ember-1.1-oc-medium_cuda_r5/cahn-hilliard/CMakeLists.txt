cmake_minimum_required(VERSION 3.10)
project(cahn_hilliard_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Compile the existing .cpp source as CUDA (no new files, same target name).
set_source_files_properties(cahn_hilliard.cpp PROPERTIES LANGUAGE CUDA)

# Target the GPU present at build time (falls back to a broad fat binary
# would only slow the build; "native" picks the detected architecture).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "native")
endif()

add_executable(cahn_hilliard cahn_hilliard.cpp)

# Enable optimizations (CUDA options only go to the CUDA compiler,
# host-only flags only to the host compiler).
target_compile_options(cahn_hilliard PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=true>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-march=native>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
)

# Link math library
target_link_libraries(cahn_hilliard PRIVATE m)

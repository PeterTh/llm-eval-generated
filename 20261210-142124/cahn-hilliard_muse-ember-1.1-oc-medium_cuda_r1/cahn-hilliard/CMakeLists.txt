cmake_minimum_required(VERSION 3.10)
project(cahn_hilliard_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Build for the GPU architecture present on this machine (fall back to a
# small set of common architectures if native detection is unavailable).
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
  set(CMAKE_CUDA_ARCHITECTURES native)
else()
  set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
endif()

add_executable(cahn_hilliard cahn_hilliard.cpp)

# The single translation unit uses CUDA kernels; compile it as CUDA.
set_source_files_properties(cahn_hilliard.cpp PROPERTIES LANGUAGE CUDA)

target_compile_options(cahn_hilliard PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --fmad=true -lineinfo>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>)

target_link_libraries(cahn_hilliard PRIVATE m)

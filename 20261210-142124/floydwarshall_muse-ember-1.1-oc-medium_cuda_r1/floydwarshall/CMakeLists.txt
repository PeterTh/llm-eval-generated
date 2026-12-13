cmake_minimum_required(VERSION 3.10)
project(floydwarshall_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Build for the GPU present on the build machine (falls back gracefully
# via a broad fatbin list if native detection is unavailable).
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.18")
  set(CMAKE_CUDA_ARCHITECTURES "native")
else()
  set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90")
endif()

add_executable(floydwarshall floydwarshall.cpp)

# Compile the existing source file as CUDA (no new files, same target name).
set_source_files_properties(floydwarshall.cpp PROPERTIES LANGUAGE CUDA)

# Enable optimizations
target_compile_options(floydwarshall PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xptxas=-O3 --expt-relaxed-constexpr>)

# Link math library
target_link_libraries(floydwarshall PRIVATE m)

cmake_minimum_required(VERSION 3.10)
project(roomsim_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set_source_files_properties(roomsim.cpp PROPERTIES LANGUAGE CUDA)

add_executable(roomsim roomsim.cpp)

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set_target_properties(roomsim PROPERTIES CUDA_ARCHITECTURES native)
else()
    set_target_properties(roomsim PROPERTIES CUDA_ARCHITECTURES 86)
endif()

target_compile_options(roomsim PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

target_link_libraries(roomsim PRIVATE CUDA::cudart m)

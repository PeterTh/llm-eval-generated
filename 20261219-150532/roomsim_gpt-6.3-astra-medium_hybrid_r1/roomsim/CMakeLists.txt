cmake_minimum_required(VERSION 3.20)
# Prefer the toolkit selected by the system CUDA symlink when multiple
# versions are installed. Respect explicit compiler/toolchain selections.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX}
   AND EXISTS "/usr/local/cuda/bin/nvcc" AND NOT CMAKE_TOOLCHAIN_FILE)
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS}
   AND NOT CMAKE_TOOLCHAIN_FILE)
    set(roomsim_detect_arch ON)
endif()
project(roomsim_benchmark LANGUAGES CXX CUDA)
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

if(roomsim_detect_arch AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
    # Include PTX for forward compatibility with newer cluster GPUs.
    string(REPLACE "-real" "" roomsim_arch "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    set(CMAKE_CUDA_ARCHITECTURES "${roomsim_arch}" CACHE STRING "CUDA architectures" FORCE)
endif()

set_source_files_properties(roomsim.cpp PROPERTIES LANGUAGE CUDA)
add_executable(roomsim roomsim.cpp)
set_target_properties(roomsim PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_compile_definitions(roomsim PRIVATE OMPI_SKIP_MPICXX MPICH_SKIP_MPICXX)
target_compile_options(roomsim PRIVATE -O3 -Xcompiler=-march=native
    -Xcompiler=${OpenMP_CXX_FLAGS})
target_link_libraries(roomsim PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX m)
